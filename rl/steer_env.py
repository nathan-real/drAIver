"""RL du volant : le modèle supervisé tourne le volant, l'IA y ajoute une petite correction.

Pourquoi (HISTORIQUE, étape 27) : dans nos chronos, 61 des 83 chocs commencent par une voiture qui s'écarte vers l'extérieur
d'un virage. Le modèle supervisé tourne trop mollement, et plus de clips n'y changent rien : il fait la moyenne de nos
gestes. Le RL, lui, juge le résultat : la voiture reste-t-elle sur la route ?

Toutes les `decision_frames` images (~0,27 s), l'IA choisit une correction entre -max_correction et +max_correction.
Avec `buttons`, elle choisit entre 5 valeurs seulement (idée de Nathan) : rien, ou une correction assez forte pour que son
effet se voie. Avec 0, on retrouve exactement le volant supervisé : c'est le point de départ, et la référence à battre. La vitesse est
choisie par la règle, qui ne voit que le volant supervisé : elle vise donc la même vitesse avec et sans correction.

Points : on ne gagne rien, on évite de perdre.
- près du bord : jusqu'à 1 point par ~0,5 s, rien dans la moitié centrale de la route ;
- chocs, sorties, voiture bloquée : mêmes punitions que le RL de vitesse (15 à 40, et 30) ;
- un très petit coût quand la correction est forte ou change beaucoup, pour ne pas zigzaguer sans raison.
"""

from collections import deque
from dataclasses import dataclass, fields

import numpy as np

import virage_loin

from .speed_env import N_FEATURES, POINT_FRAMES, SpeedConfig, SpeedEnv

LAGS = (0, 2, 4, 8, 15)  # Images passées vues par l'IA : de maintenant à 1 s avant
N_STEER_SCALARS = 5 * len(LAGS) + 3


@dataclass
class SteerConfig(SpeedConfig):
    # 105 / 85 (« règle +25 ») : 6 à 8 chocs sur 6,5 km. À 105 / 70, il n'y en a presque pas : rien à apprendre
    base_straight: float = 105.0
    base_turn: float = 85.0
    strong_brake: bool = True
    steering_model: str = "model_rapide.pth"
    far_model: str = virage_loin.MODEL_PATH

    decision_frames: int = 4  # ~0,27 s : Nathan donne des coups de volant d'environ 0,5 s
    loop_short_steps: int = 32  # ~8 s, comme le RL de vitesse
    max_correction: float = 0.3
    buttons: bool = True  # 5 choix : -0,30, -0,15, 0, +0,15, +0,30. False : valeur libre (essai du 26/12/2026)
    correction_step: float = 0.15  # Changement maximal par image : 2 images pour atteindre la correction maximale

    edge_free: float = 0.5  # Place à partir de laquelle on perd des points (0 = milieu, 1 = bord)
    edge_max: float = 1.5  # Perte maximale : 1 au bord, 1,5 dehors
    effort_cost: float = 0.1  # Points par ~0,5 s à la correction maximale
    change_cost: float = 0.1  # Points pour passer d'une correction maximale à l'autre


def load_steer_config(saved):
    known = {f.name for f in fields(SteerConfig)}
    # Les modèles d'avant les boutons ne contiennent pas ce réglage
    return SteerConfig(**{"buttons": False, **{k: v for k, v in saved.items() if k in known}})


class SteerEnv(SpeedEnv):
    def __init__(self, world, config=None):
        super().__init__(world, config or SteerConfig())
        self.goal = 0.0  # Correction choisie, atteinte en 1 à 2 images
        self.places = deque(maxlen=max(LAGS) + 1)
        self.place = 0.0

    @property
    def obs_size(self):
        return N_STEER_SCALARS + N_FEATURES

    def reset(self):
        self.goal = self.correction = self.place = 0.0
        self.places.clear()
        return super().reset()

    def _steer(self, r):
        step = self.config.correction_step
        self.correction += float(np.clip(self.goal - self.correction, -step, step))
        return float(np.clip(r.steering + self.correction, -1.0, 1.0))

    def _edge_cost(self, r):
        cfg = self.config
        distance = abs(self.place)
        if min(r.road_left, r.road_right) < 0.5:  # Un côté déjà dehors, même si la place est mal mesurée
            distance = max(distance, 1.0)
        return min(max((distance - cfg.edge_free) / (1 - cfg.edge_free), 0.0), cfg.edge_max) / POINT_FRAMES

    def _frame(self):
        r, speed, gas, brake = super()._frame()
        if r.position is not None:  # Route non vue : on garde la dernière place connue
            self.place = r.position
        self.places.append((speed / 100, r.steering, self.correction / self.config.max_correction, r.ahead, self.place))
        cost = self._edge_cost(r)
        self.edge_points += cost
        self.edge_frames += min(r.road_left, r.road_right) < 0.5
        self.efforts.append(abs(self.correction) / self.config.max_correction)
        if self.monitor is not None:
            self.monitor.steer = (self.correction, self.config.max_correction, self.place, cost)
        return r, speed, gas, brake

    edge_points, edge_frames, efforts = 0.0, 0, []

    def observation(self):
        frames = [self.places[max(-1 - lag, -len(self.places))] for lag in LAGS]
        scalars = [v for frame in frames for v in frame]
        scalars += [self.goal / self.config.max_correction, self.last.road_left, self.last.road_right]
        return np.concatenate([np.asarray(scalars, np.float32), self.last.features]).astype(np.float32)

    def step(self, action):
        """action : correction voulue (1 = max_correction). Retourne (observation, récompense, terminé, info)."""
        cfg = self.config
        before, self.goal = self.goal, float(np.clip(action, -1.0, 1.0)) * cfg.max_correction
        self.edge_points, self.edge_frames, self.efforts = 0.0, 0, []
        obs, _, terminated, info = super().step(0.0)  # 0 : la vitesse visée reste celle de la règle
        effort = cfg.effort_cost * float(np.sum(np.square(self.efforts))) / POINT_FRAMES
        change = cfg.change_cost * abs(self.goal - before) / (2 * cfg.max_correction)
        reward = -info["penalty"] - self.edge_points - effort - change
        info.update(correction=self.goal, edge_points=self.edge_points, edge_frames=self.edge_frames, place=self.place)
        return obs, reward, terminated, info
