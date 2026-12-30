"""Le vrai jeu, vu par le RL de vitesse : capture, les trois modèles supervisés, route et manette virtuelle.

Aucun de ces modèles n'est modifié par l'entraînement : model.pth garde le volant.
"""

import time

import cv2
import torch

import conducteur
import virage_loin
from model import SteeringNet
from processing import process_frame
from regle_vitesse import image_change
from vitesse_visee import STEER_STRAIGHT, STEER_TURN

from .calibration import Calibration
from .config import CALIBRATION_PATH, EnvConfig, VisionConfig
from .speed_env import Reading
from .vision import RoadAnalyzer, SpeedReading

STEERING_MODEL = "model.pth"
AHEAD_MODEL = "model_virage.pth"


class SteadyCapture:
    """Capture qui survit à un changement d'écran ou de taille de la fenêtre du jeu : elle la replace et continue.

    Sans cela, se connecter avec Moonlight arrête toute la session (23/12/2026) : le serveur crée un écran virtuel
    aux dimensions du téléphone, et Windows y déplace et réduit la fenêtre."""

    def __init__(self, source=None, replace=None, sleep=time.sleep):
        """source, replace : remplacés par des faux dans les tests."""
        import fenetre_jeu

        from mss.exception import ScreenShotError

        self.window_error, self.screen_error, self.sleep = fenetre_jeu.ErreurFenetre, ScreenShotError, sleep
        self.source = source or fenetre_jeu.CaptureJeu()
        self.replace = replace or (lambda: fenetre_jeu.placer_fenetre(self.source.hwnd))
        self.broken = self.disturbed = False

    def grab(self):
        while True:
            try:
                frame = self.source.grab()
                self.broken = False
                return frame
            except (self.window_error, self.screen_error) as error:
                if not self.broken:
                    print(f"\nCapture interrompue : {error}\nJe replace la fenêtre du jeu.")
                self.broken = self.disturbed = True
                try:
                    self.replace()
                    if isinstance(error, self.screen_error):
                        self.reopen()  # L'ancien écran n'existe plus
                except (self.window_error, self.screen_error):
                    self.sleep(1.0)  # Fenêtre réduite, en plein écran ou fermée : nouvel essai

    def reopen(self):
        self.sleep(1.0)  # Le temps que Windows finisse de changer d'écran
        self.source = type(self.source)()

    def problem(self):
        """Message si la taille a changé depuis le dernier appel (même si c'est déjà réparé), sinon None."""
        if self.broken or self.disturbed:
            self.disturbed = self.broken
            return "Slow Roads, écran ou taille modifiés"
        return None


class GameWorld:
    realtime = True  # La voiture roule pendant les calculs, contrairement aux mondes simulés
    clock = staticmethod(time.perf_counter)
    sleep = staticmethod(time.sleep)

    def __init__(self, device, live=None, pad=None, hwnd=None, calibration=CALIBRATION_PATH,
                 steering_model=STEERING_MODEL, steering_gain=1.0, far_model=None):
        """live, pad, hwnd : remplacés par des faux dans les tests.
        steering_gain : multiplie le volant envoyé au jeu, sans changer celui que voient la règle et le journal.
        far_model : model_virage_loin.pth, pour que la règle ralentisse jusqu'à 1,5 s avant un virage serré."""
        self.device = device
        self.wheels = {steering_model: self._load(steering_model)}
        self.steering_model = self.wheels[steering_model]
        self.ahead_model = self._load(AHEAD_MODEL)
        self.far_model = virage_loin.load(far_model, device) if far_model else None
        self.analyzer = RoadAnalyzer(Calibration.load(calibration))
        self.frame_size = VisionConfig().frame_size
        self.previous = None
        self.hwnd = hwnd
        self.capture = None
        if live is None:
            import fenetre_jeu
            from vitesse_image import LiveSpeed

            from .windows_io import VirtualGamepad

            config = EnvConfig()

            def source():
                self.capture = SteadyCapture()
                return self.capture

            live = LiveSpeed(device, source_factory=source)
            pad = VirtualGamepad(config.respawn_mode, config.respawn_button, config.respawn_key)
            self.hwnd = fenetre_jeu.trouver_fenetre()
        self.live, self.pad = live, pad
        self.steering_gain = steering_gain
        self.menus = None
        self.neutral, self.respawn = pad.neutral, pad.respawn

    def _load(self, path):
        saved = torch.load(path, map_location=self.device)
        if conducteur.is_driver(saved):
            return conducteur.build(saved, self.device)
        model = SteeringNet().to(self.device)
        model.load_state_dict(saved)
        return model.eval()

    def use_steering(self, path):
        """Change de volant sans rien recharger d'autre : comparaison de deux modèles dans la même session."""
        if path not in self.wheels:
            self.wheels[path] = self._load(path)
        self.steering_model = self.wheels[path]

    @staticmethod
    def _run(model, image):
        """(direction, 50 valeurs internes) : la description de la route juste avant les dernières couches."""
        inside = model.regressor[:6](model.features(image))
        return model.regressor[6:](inside), inside

    def send(self, steering, gas, brake):
        self.pad.send(min(max(steering * self.steering_gain, -1.0), 1.0), gas, brake)

    def read(self):
        frame = self.live.grab()
        frame = frame[..., :3] if frame.shape[2] == 4 else frame
        # Même préparation que main.py : le modèle doit voir exactement la même image
        processed = process_frame(cv2.resize(frame, (128, 72), interpolation=cv2.INTER_LINEAR))
        change = image_change(self.previous, processed) if self.previous is not None else None
        self.previous = processed
        image = torch.from_numpy(processed).permute(2, 0, 1).unsqueeze(0).to(self.device)
        kmh, pedals = self.live.speed(), None
        with torch.no_grad():
            if isinstance(self.steering_model, conducteur.DriverNet):
                speed = torch.tensor([float("nan") if kmh is None else kmh], device=self.device)
                steering, axis = self.steering_model.drive(image, speed)
                steering, inside = steering[:, None], torch.zeros(1, 50, device=self.device)
                pedals = axis.item() if self.steering_model.pedals else None
            else:
                steering, inside = self._run(self.steering_model, image)
            ahead, inside_ahead = self._run(self.ahead_model, image)
            values = torch.cat([steering[0], ahead[0], inside[0], inside_ahead[0]]).cpu().numpy()
            announced = float(values[1])
            if self.far_model is not None:
                # Remis à l'échelle du braquage, celle que lit la règle : STEER_STRAIGHT = droit, STEER_TURN = serré
                turn = self.far_model.turn(image).item()
                announced = STEER_STRAIGHT + turn * (STEER_TURN - STEER_STRAIGHT)
        road = self.analyzer.analyze(cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_AREA),
                                     time.perf_counter(), SpeedReading(0.0, 0))  # Vitesse : voir vitesse_image.py
        return Reading(float(values[0]), announced, kmh, road.road_left, road.road_right,
                       change, values[2:], road.position, pedals)

    def start_route(self, seed=None):
        """Relance la route `seed` à 0 km par les menus du jeu, ou une nouvelle si None. Retourne sa seed."""
        self.neutral()
        seed = self._menus().start_route(seed)
        self.previous = None
        return seed

    def _menus(self):
        if self.menus is None:
            from .menus import GameMenus, WindowsHands

            self.menus = GameMenus(self.live.grab, WindowsHands(self.hwnd))
        return self.menus

    def take_focus(self):
        """Clique sur le ciel pour redonner la main au jeu. Refuse si une fenêtre le recouvre."""
        self._menus().hands.take_focus()

    def covered_by(self):
        import fenetre_jeu

        problem = self.capture.problem() if self.capture else None
        return problem or (fenetre_jeu.fenetre_par_dessus(self.hwnd) if self.hwnd else None)

    def has_focus(self):
        import fenetre_jeu

        return fenetre_jeu.jeu_au_premier_plan(self.hwnd) if self.hwnd else True

    def close(self):
        self.live.close()
