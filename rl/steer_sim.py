"""Petit monde simulé pour vérifier le RL du volant : une voiture qui peut s'écarter de la route.

Le « volant supervisé » de ce monde a le défaut vu dans le jeu : il tourne trop peu et un peu tard dans les virages.
Ce monde sert à trouver les bugs. Réussir ici ne prouve PAS que l'IA réussira dans Slow Roads.
"""

import numpy as np

from .config import FRAME_TIME
from .speed_env import N_FEATURES, Reading

HALF_WIDTH = 2.5  # Mètres entre le milieu de la route et la place où la voiture touche le bord
BARRIER = 3.3  # Une barrière, d'un côté ou de l'autre
PREVIEW_M = (0, 10, 20, 30, 45)  # Distances où l'IA voit la courbure de la route


class ToySteerWorld:
    def __init__(self, seed=0, weakness=0.7, delay=2):
        self.rng = np.random.default_rng(seed)
        self.weakness, self.delay = weakness, delay  # Force du volant supervisé, et son retard en images
        self.mix = np.random.default_rng(123).normal(0, 1, (len(PREVIEW_M) + 3, N_FEATURES)) / 3  # Description de la route
        self.time = self.distance = self.kmh = 0.0
        self.controls = (0.0, 0.0, 0.0)
        self.side = self.heading = self.wheel = 0.0  # Écart au milieu (m, + = droite), cap (rad), volant réel
        self.hits = self.respawns = 0
        self.points = [(0.0, 0.0)]  # (distance, courbure), reliés par des droites
        self.steers = [0.0] * (delay + 1)
        self._extend()

    def _extend(self):
        while self.points[-1][0] < self.distance + 400:
            start = self.points[-1][0] + self.rng.uniform(15, 120)
            sharp = self.rng.uniform(0.004, 0.022) * self.rng.choice([-1, 1])
            length = self.rng.uniform(15, 50)
            self.points += [(start, 0.0), (start + 12, sharp), (start + 12 + length, sharp), (start + 24 + length, 0.0)]
        while len(self.points) > 2 and self.points[1][0] < self.distance - 20:
            self.points.pop(0)

    def curvature(self, ahead=0.0):
        x, y = zip(*self.points)
        return float(np.interp(self.distance + ahead, x, y))

    # ----- Interface du monde -----

    def clock(self):
        return self.time

    def send(self, steering, throttle, brake):
        self.controls = (steering, throttle, brake)

    def neutral(self):
        self.controls = (0.0, 0.0, 0.0)

    def respawn(self):
        self.respawns += 1
        self.kmh = self.side = self.heading = self.wheel = 0.0

    def sleep(self, seconds):
        for _ in range(max(1, round(seconds / FRAME_TIME))):
            self._advance()

    def _advance(self):
        steering, gas, brake = self.controls
        v = self.kmh / 100
        rate = 34.4 * gas - 17.8 * gas * v - 28.7 * brake - 26.4 * v + 14.7 * min(v, 0.9) ** 2 + 4.7
        self.kmh = float(np.clip(self.kmh + rate * FRAME_TIME, 0, 200))
        self.wheel += 0.4 * (steering - self.wheel)  # Le volant met ~0,15 s à suivre
        speed = self.kmh / 3.6
        turn = 0.04 / (1 + (speed / 30) ** 2)  # Plus on va vite, moins le même volant fait tourner
        self.heading += speed * FRAME_TIME * (self.wheel * turn - self.curvature())
        self.heading = float(np.clip(self.heading, -0.8, 0.8))
        self.side += speed * FRAME_TIME * np.sin(self.heading)
        if abs(self.side) > BARRIER and self.kmh > 20:  # Choc : grosse perte de vitesse, renvoyé vers la route
            self.hits += 1
            self.kmh -= min(self.kmh, self.rng.uniform(18, 45))
            self.side, self.heading = float(np.sign(self.side)) * 1.8, 0.0
        self.distance += speed * FRAME_TIME
        self.time += FRAME_TIME
        self._extend()

    def read(self):
        speed = max(self.kmh / 3.6, 1.0)
        turn = 0.04 / (1 + (speed / 30) ** 2)
        wanted = self.weakness * self.curvature(6.0) / turn - 0.10 * self.side - 1.2 * self.heading
        self.steers = self.steers[1:] + [float(np.clip(wanted, -1, 1))]
        ahead = max((self.curvature(d) for d in (10, 20, 30)), key=abs) / 0.022 * 0.6
        seen = np.array([*(self.curvature(d) / 0.02 for d in PREVIEW_M), self.side / HALF_WIDTH, self.heading * 5, 1.0])
        features = (seen @ self.mix + self.rng.normal(0, 0.1, N_FEATURES)).astype(np.float32)
        noise = self.rng.normal(0, 0.03, 3)
        place = self.side / HALF_WIDTH
        return Reading(self.steers[0] + noise[0], ahead + noise[1], max(0.0, self.kmh + self.rng.normal(0, 3)),
                       float(place > -1), float(place < 1), change=1.0 if self.kmh < 1 else 20.0, features=features,
                       position=float(np.clip(place + noise[2], -2, 2)))
