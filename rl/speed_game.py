"""Le vrai jeu, vu par le RL de vitesse : capture, les trois modèles supervisés, route et manette virtuelle.

Aucun de ces modèles n'est modifié par l'entraînement : model.pth garde le volant.
"""

import time

import cv2
import torch

from model import SteeringNet
from processing import process_frame
from regle_vitesse import image_change

from .calibration import Calibration
from .config import CALIBRATION_PATH, EnvConfig, VisionConfig
from .speed_env import Reading
from .vision import RoadAnalyzer, SpeedReading

STEERING_MODEL = "model.pth"
AHEAD_MODEL = "model_virage.pth"


class GameWorld:
    clock = staticmethod(time.perf_counter)
    sleep = staticmethod(time.sleep)

    def __init__(self, device, live=None, pad=None, hwnd=None, calibration=CALIBRATION_PATH):
        """live, pad, hwnd : remplacés par des faux dans les tests."""
        self.device = device
        self.steering_model = self._load(STEERING_MODEL)
        self.ahead_model = self._load(AHEAD_MODEL)
        self.analyzer = RoadAnalyzer(Calibration.load(calibration))
        self.frame_size = VisionConfig().frame_size
        self.previous = None
        self.hwnd = hwnd
        if live is None:
            import fenetre_jeu
            from vitesse_image import LiveSpeed

            from .windows_io import VirtualGamepad

            config = EnvConfig()
            live = LiveSpeed(device)
            pad = VirtualGamepad(config.respawn_mode, config.respawn_button, config.respawn_key)
            self.hwnd = fenetre_jeu.trouver_fenetre()
        self.live, self.pad = live, pad
        self.send, self.neutral, self.respawn = pad.send, pad.neutral, pad.respawn

    def _load(self, path):
        model = SteeringNet().to(self.device)
        model.load_state_dict(torch.load(path, map_location=self.device))
        return model.eval()

    @staticmethod
    def _run(model, image):
        """(direction, 50 valeurs internes) : la description de la route juste avant les dernières couches."""
        inside = model.regressor[:6](model.features(image))
        return model.regressor[6:](inside), inside

    def read(self):
        frame = self.live.grab()
        frame = frame[..., :3] if frame.shape[2] == 4 else frame
        # Même préparation que main.py : le modèle doit voir exactement la même image
        processed = process_frame(cv2.resize(frame, (128, 72), interpolation=cv2.INTER_LINEAR))
        change = image_change(self.previous, processed) if self.previous is not None else None
        self.previous = processed
        image = torch.from_numpy(processed).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            steering, inside = self._run(self.steering_model, image)
            ahead, inside_ahead = self._run(self.ahead_model, image)
            values = torch.cat([steering[0], ahead[0], inside[0], inside_ahead[0]]).cpu().numpy()
        road = self.analyzer.analyze(cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_AREA),
                                     time.perf_counter(), SpeedReading(0.0, 0))  # Vitesse : voir vitesse_image.py
        return Reading(float(values[0]), float(values[1]), self.live.speed(), road.road_left, road.road_right,
                       change, values[2:])

    def covered_by(self):
        import fenetre_jeu

        return fenetre_jeu.fenetre_par_dessus(self.hwnd) if self.hwnd else None

    def has_focus(self):
        import fenetre_jeu

        return fenetre_jeu.jeu_au_premier_plan(self.hwnd) if self.hwnd else True

    def close(self):
        self.live.close()
