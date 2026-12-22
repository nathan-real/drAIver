"""Estime la vitesse de la voiture à partir de l'image de la route seule (option --target-speed de main.py).

Le modèle regarde 4 images prises en ~0,04 s et mesure de combien la route a défilé. Il est entraîné par
train_vitesse.py avec les enregistrements de enregistrer_vitesse.py. Le compteur du jeu ne sert qu'à l'entraînement.

La cadence de capture varie un peu : le réseau prédit donc un défilement, que l'on divise par la durée réelle entre
la première et la dernière image pour obtenir des km/h.
"""

import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn

MODEL_PATH = "model_vitesse.pth"
FRAME_SIZE = (320, 180)
BAND = (80, 132)  # Lignes gardées sur 180 : de l'horizon jusqu'au-dessus du compteur (qui commence à 132,5)

N_FRAMES = 4
NOMINAL_SPAN = 3 / 79  # Durée normale entre la 1re et la 4e image (enregistrements à 79 images/s)
MAX_SPAN = 0.10  # Au-delà, la capture est trop lente pour voir le défilement : pas de réponse
MAX_AGE = 0.25  # Image plus vieille que ça : capture bloquée, pas de réponse
WINDOWS = (0, 3, 6)  # Trois estimations par appel, sur des images un peu plus anciennes
SMOOTHING_CALLS = 3  # Médiane sur les 3 derniers appels (0,2 s) x 3 estimations


def road_band(frame):
    """Bande de route en gris, à partir d'une image du jeu de 1280 × 720."""
    code = cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    top, bottom = BAND[0] * 4, BAND[1] * 4  # 720 = 4 × 180 : on découpe avant de réduire, c'est plus rapide
    gray = cv2.cvtColor(frame[top:bottom], code)
    return cv2.resize(gray, (FRAME_SIZE[0], BAND[1] - BAND[0]), interpolation=cv2.INTER_AREA)


class SpeedNet(nn.Module):
    """4 bandes de route (lot, 4, 52, 320), de la plus récente à la plus ancienne -> défilement (1 = 100 km/h)."""

    def __init__(self):
        super().__init__()

        def block(inputs, outputs, kernel):
            return [nn.Conv2d(inputs, outputs, kernel, 2, kernel // 2), nn.BatchNorm2d(outputs), nn.ReLU()]

        self.layers = nn.Sequential(
            *block(N_FRAMES, 32, 5), *block(32, 48, 5), *block(48, 64, 3), *block(64, 96, 3),
            nn.AdaptiveAvgPool2d((4, 10)), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(96 * 4 * 10, 128), nn.ReLU(), nn.Linear(128, 1),
        )

    def forward(self, bands):
        x = bands.float() / 255
        # Même luminosité et même contraste partout : l'ombre d'une forêt ne doit pas changer la vitesse
        x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-3)
        return self.layers(x).squeeze(1)


def to_kmh(output, span):
    return output * 100 * NOMINAL_SPAN / span


class LiveSpeed:
    """Capture le jeu en continu, dans un fil séparé, et estime la vitesse à la demande.

    Remplace CaptureJeu dans main.py : grab() rend la dernière image capturée."""

    def __init__(self, device, model_path=MODEL_PATH, source_factory=None):
        if source_factory is None:
            from fenetre_jeu import CaptureJeu as source_factory
        self.device = device
        self.model = SpeedNet().to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        self._estimate([np.zeros((len(WINDOWS), N_FRAMES, BAND[1] - BAND[0], FRAME_SIZE[0]), np.uint8)][0])  # Préchauffe

        self.recent = deque(maxlen=SMOOTHING_CALLS)
        self._bands = deque(maxlen=N_FRAMES + max(WINDOWS))  # (heure, bande), de la plus ancienne à la plus récente
        self._frame = None
        self._error = None
        self._count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._capture, args=(source_factory,), daemon=True)
        self._thread.start()
        limit = time.perf_counter() + 5
        while self._frame is None:
            if self._error or time.perf_counter() > limit:
                raise self._error or RuntimeError("Aucune image du jeu reçue.")
            time.sleep(0.01)

    def _capture(self, source_factory):
        try:
            source = source_factory()  # Créée ici : mss doit être utilisé par le fil qui l'a créé
            while not self._stop.is_set():
                frame = source.grab()
                now = time.perf_counter()
                band = road_band(frame)
                with self._lock:
                    self._frame = frame
                    self._bands.append((now, band))
                    self._count += 1
        except Exception as error:  # noqa: BLE001 : transmise au programme principal par grab()
            self._error = error

    def _estimate(self, batch):
        with torch.no_grad():
            return self.model(torch.from_numpy(batch).to(self.device)).cpu().numpy()

    def grab(self):
        if self._error:
            raise self._error
        with self._lock:
            return self._frame

    @property
    def count(self):
        """Nombre d'images capturées depuis le début."""
        return self._count

    def speed(self):
        """Vitesse en km/h, ou None si la capture est trop lente ou vient de démarrer."""
        with self._lock:
            bands = list(self._bands)[::-1]  # La plus récente d'abord
        if len(bands) < N_FRAMES + max(WINDOWS) or time.perf_counter() - bands[0][0] > MAX_AGE:
            self.recent.clear()
            return None
        groups = [bands[w : w + N_FRAMES] for w in WINDOWS]
        spans = np.array([g[0][0] - g[-1][0] for g in groups])
        if spans.max() > MAX_SPAN:
            self.recent.clear()
            return None
        self.recent.append(to_kmh(self._estimate(np.stack([[b for _, b in g] for g in groups])), spans))
        return max(0.0, float(np.median(np.concatenate(self.recent))))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
