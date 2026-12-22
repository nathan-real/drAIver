"""Environnement de conduite : relie l'écran, la manette, la vision et la récompense.

Cycle d'une image (15 par seconde) :
    action du réseau -> manette -> attente du prochain "tick" -> capture d'écran
    -> vision (route, vitesse) -> récompense -> nouvelle observation

Pédales : en mode « toujours à fond » (EnvConfig.full_throttle), le réseau ne commande que la
direction et le frein ; la voiture accélère dès qu'elle ne freine pas (action_to_controls).

L'observation donnée au réseau est la pile des N dernières images (image courante + N-1
précédentes), au format uint8 de forme (3*N, 27, 128). Chaque image subit EXACTEMENT le
même traitement qu'à l'entraînement supervisé (redimensionnement 128 x 72 puis
process_frame), ce qui permet de réutiliser le modèle de départ.
"""

import time
from collections import deque

import cv2
import numpy as np

from processing import process_frame

from .config import FRAME_TIME, MODEL_FRAME_SIZE, EnvConfig
from .reward import RewardTracker
from .vision import RoadAnalyzer


class RespawnError(RuntimeError):
    """La voiture n'a pas pu être remise sur la route automatiquement."""


def to_model_frame(frame_bgr):
    """Image 16:9 pleine résolution -> image (27, 128, 3) en uint8 (YUV), comme à l'entraînement."""
    small = cv2.resize(frame_bgr, MODEL_FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
    processed = process_frame(small)  # float32 entre 0 et 1, rogné et en YUV
    return np.rint(processed * 255.0).astype(np.uint8)  # Exact : les valeurs sont des k / 255


class FrameStack:
    """Garde les dernières images et les empile par canaux : [la plus ancienne ... la plus récente]."""

    def __init__(self, n_stack=4, stride=1):
        self.n_stack, self.stride = n_stack, stride
        self.frames = deque(maxlen=(n_stack - 1) * stride + 1)

    def reset(self, frame):
        # Début d'épisode : pas d'historique, on répète la première image (= aucun mouvement)
        self.frames.clear()
        for _ in range(self.frames.maxlen):
            self.frames.append(frame)

    def push(self, frame):
        self.frames.append(frame)

    def get(self):
        picked = [self.frames[-1 - k * self.stride] for k in range(self.n_stack - 1, -1, -1)]
        return np.concatenate([f.transpose(2, 0, 1) for f in picked], axis=0)  # (3N, H, L)


def resolve_pedals(throttle, brake):
    """Accélérateur et frein ne s'utilisent pas ensemble : la pédale la plus enfoncée l'emporte."""
    return (0.0, brake) if brake > throttle else (throttle, 0.0)


def action_to_controls(action, config=None):
    """Action du réseau (déjà bornée) -> (direction, accélérateur, frein) pour la manette.

    - 2 valeurs, mode « toujours à fond » : (direction, frein 0 ou 1). 1 : frein à brake_force et
      accélérateur relâché ; 0 : accélérateur à max_throttle et pas de frein.
    - 3 valeurs, ancien mode : (direction, accélérateur, frein), la pédale la plus enfoncée l'emporte."""
    config = config or EnvConfig()
    values = [float(value) for value in action]
    if len(values) == 2:
        steering, brake = values
        if brake > 0.5:
            return steering, 0.0, config.brake_force
        return steering, config.max_throttle, 0.0
    steering, throttle, brake = values
    return (steering, *resolve_pedals(throttle, brake))


class DrivingEnv:
    def __init__(self, screen, pad, analyzer=None, reward=None, config=None, clock=time.perf_counter, sleep=time.sleep):
        self.screen, self.pad = screen, pad
        self.analyzer = analyzer or RoadAnalyzer()
        self.reward = reward or RewardTracker()
        self.config = config or EnvConfig()
        self.clock, self.sleep = clock, sleep
        self.stack = FrameStack(self.config.n_stack, self.config.stack_stride)
        self.steps = 0
        self.lag_count = 0
        self._next_tick = 0.0

    # ----- Outils -----

    def _vision_frame(self, frame_bgr):
        return cv2.resize(frame_bgr, self.analyzer.config.frame_size, interpolation=cv2.INTER_AREA)

    def _wait_tick(self):
        # Maintient la cadence : une image toutes les FRAME_TIME secondes
        self._next_tick += FRAME_TIME
        wait = self._next_tick - self.clock()
        if wait > 0:
            self.sleep(wait)
        else:
            self.lag_count += 1
            if wait < -FRAME_TIME:  # Trop de retard : on repart de maintenant
                self._next_tick = self.clock()

    def _capture(self):
        """Image, heure et vitesse. Dans le vrai jeu, la vitesse vient du compteur en tâche de fond
        (ScreenGrabber.speed_reading) ; dans le simulateur, elle est mesurée par l'analyse (None)."""
        frame = self.screen.grab()
        speed = self.screen.speed_reading() if hasattr(self.screen, "speed_reading") else None
        return frame, self.clock(), speed

    def _analyze(self, frame, now, speed):
        return self.analyzer.analyze(self._vision_frame(frame), now, speed)

    def _is_on_road(self):
        # Vérifie par la vision que la voiture est bien revenue sur la route
        good = 0
        for _ in range(4):
            self._wait_tick()
            result = self._analyze(*self._capture())
            good += result.road_score >= self.config.respawn_min_road
        return good >= 3

    # ----- Jeu recouvert par une autre fenêtre -----

    def covered_by(self):
        """Nom de la fenêtre qui recouvre le jeu, ou None (toujours None dans le simulateur)."""
        return self.screen.covered_by() if hasattr(self.screen, "covered_by") else None

    def has_focus(self):
        return self.screen.has_focus() if hasattr(self.screen, "has_focus") else True

    # ----- Interface -----

    def reset(self):
        """Remet la voiture sur la route et retourne la première observation."""
        cfg = self.config
        self.pad.neutral()
        for _ in range(cfg.respawn_retries):
            self.pad.respawn()
            self.sleep(cfg.respawn_settle_s)
            self._next_tick = self.clock()
            if self._is_on_road():
                break
        else:
            self.pad.neutral()
            raise RespawnError(
                f"La voiture n'est pas revenue sur la route après {cfg.respawn_retries} tentatives. "
                "Vérifiez le bouton de respawn (EnvConfig.respawn_button / respawn_key) et la calibration."
            )

        self.analyzer.reset()
        self.reward.reset()
        self.steps = 0

        # Premières images, voiture à l'arrêt : remplissent l'historique et la mesure de vitesse
        for index in range(cfg.n_stack):
            self._wait_tick()
            frame, now, speed = self._capture()
            self._analyze(frame, now, speed)
            model_frame = to_model_frame(frame)
            if index == 0:
                self.stack.reset(model_frame)
            else:
                self.stack.push(model_frame)
        return self.stack.get()

    def unstick(self):
        """Déblocage : R, puis, sans IA, tout droit à fond pendant unstick_seconds (idée de Nathan).

        Utilisé quand la voiture reste coincée au même endroit. Appeler reset() ensuite."""
        cfg = self.config
        self.pad.neutral()
        self.pad.respawn()  # Dégage d'abord la voiture de l'obstacle
        self.sleep(cfg.respawn_settle_s)
        end = self.clock() + cfg.unstick_seconds
        while self.clock() < end:
            self.pad.send(0.0, cfg.unstick_throttle, 0.0)
            self.sleep(FRAME_TIME)
        self.pad.neutral()

    def step(self, action):
        """action : (direction, frein) en mode « toujours à fond », ou (direction, accélérateur, frein),
        déjà bornés (direction -1..1, pédales 0..1).

        Retourne (observation, récompense, terminated, truncated, info)."""
        full_throttle = len(action) == 2
        steering, throttle, brake = action_to_controls(action, self.config)
        self.pad.send(steering, throttle, brake)

        self._wait_tick()
        frame, now, speed = self._capture()
        vision = self._analyze(frame, now, speed)
        # Mode « toujours à fond » : la récompense dépend du frein appliqué, pas de la vitesse mesurée
        outcome = self.reward.step(vision, brake if full_throttle else None)
        self.stack.push(to_model_frame(frame))
        self.steps += 1

        truncated = (not outcome.terminated) and self.steps >= self.config.max_episode_steps
        info = {
            "speed": vision.speed,
            "steering": steering,
            "road_left": vision.road_left,
            "road_right": vision.road_right,
            "road_score": vision.road_score,
            "off_road": vision.off_road,
            "reason": outcome.reason,
            "reward_parts": outcome.parts,
            "pedals": (throttle, brake),
        }
        return self.stack.get(), outcome.value, outcome.terminated, truncated, info

    def close(self):
        self.pad.neutral()
        if hasattr(self.screen, "close"):
            self.screen.close()  # Arrête le compteur de vitesse en tâche de fond
