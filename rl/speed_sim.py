"""Petit monde simulé, sans image, pour tester le RL de vitesse en quelques secondes.

La voiture suit les réactions mesurées dans les enregistrements de Nathan (accélérateur, frein). La route est une
suite de lignes droites et de virages. Certains virages passent vite, d'autres non, ALORS QUE LE BRAQUAGE EST LE MÊME :
la règle ne peut pas les distinguer, mais la « description de la route » le montre. L'IA doit donc apprendre à
rouler vite dans les uns et à ralentir dans les autres. Ce n'est pas une imitation de Slow Roads.
"""

import numpy as np

from .config import FRAME_TIME
from .speed_env import N_FEATURES, Reading

ANNOUNCE_M = 14.0  # Distance à laquelle un virage est annoncé (~0,6 s à 80 km/h)
SEE_M = 40.0  # Distance à laquelle on voit s'il est facile ou difficile


class ToySound:
    """Le son des chocs du petit monde, comme son_jeu.GameSound."""

    name, error = "simulation", None

    def __init__(self):
        self.peak = 0.0

    def take(self):
        peak, self.peak = self.peak, 0.0
        return peak

    def close(self):
        pass


class ToyWorld:
    def __init__(self, seed=0, hills=True):
        self.rng = np.random.default_rng(seed)
        self.hills = hills
        self.time = self.distance = 0.0
        self.kmh = 0.0
        self.controls = (0.0, 0.0, 0.0)
        self.off_until = -1.0
        self.respawns = self.hits = self.leaves = 0  # Vrais chocs et vraies sorties, pour vérifier l'IA
        self.edge_until = -1.0  # Roues dans l'herbe ou contre la barrière, sans quitter la route
        self.sound = ToySound()
        self.segments = []  # (début, fin, braquage signé, vitesse maximale)
        self._extend()

    def _extend(self):
        start = self.segments[-1][1] if self.segments else 0.0
        while start < self.distance + 400:
            straight = self.rng.uniform(20, 150)
            self.segments.append((start, start + straight, 0.0, 250.0))
            start += straight
            sharp, hard = self.rng.uniform(0.4, 0.8), self.rng.random() < 0.4
            limit = (100 if hard else 150) - 40 * sharp
            length = self.rng.uniform(25, 70)
            self.segments.append((start, start + length, sharp * self.rng.choice([-1, 1]), limit))
            start += length
        self.segments = [s for s in self.segments if s[1] > self.distance - 50]

    def _segment(self, position):
        return next(s for s in self.segments if s[0] <= position < s[1])

    # ----- Interface du monde -----

    def clock(self):
        return self.time

    def send(self, steering, throttle, brake):
        self.controls = (steering, throttle, brake)

    def neutral(self):
        self.controls = (0.0, 0.0, 0.0)

    def respawn(self):
        self.respawns += 1
        self.kmh, self.off_until = 0.0, -1.0

    def sleep(self, seconds):
        for _ in range(max(1, round(seconds / FRAME_TIME))):
            self._advance()

    def _advance(self):
        _, gas, brake = self.controls
        v = self.kmh / 100
        slope = 5 * np.sin(self.distance / 180) if self.hills else 0.0
        rate = 34.4 * gas - 17.8 * gas * v - 28.7 * brake - 26.4 * v + 14.7 * min(v, 0.9) ** 2 + 4.7 + slope
        if self.time < self.off_until:
            rate -= 40
        self.kmh = float(np.clip(self.kmh + rate * FRAME_TIME, 0, 200))
        self.distance += self.kmh / 3.6 * FRAME_TIME
        self.time += FRAME_TIME
        self._extend()
        excess = self.kmh - self._segment(self.distance)[3]
        if excess > 0 and self.time >= self.off_until and self.rng.random() < 0.02 * excess * FRAME_TIME * 5:
            if self.rng.random() < 0.7:  # Barrière : grosse perte de vitesse, la voiture reste sur la route
                self.hits += 1
                hit = self.rng.uniform(18, 50)
                self.kmh -= min(self.kmh, hit)
                self.sound.peak = max(self.sound.peak, hit / 150)  # 0,12 à 0,33
                self.edge_until = self.time + 0.4
            else:
                self.leaves += 1
                self.off_until = self.time + (3.0 if self.rng.random() < 0.5 else 6.0)  # Revient seule, ou pas
        elif self._segment(self.distance)[2] and self.rng.random() < 0.01:  # Mord dans l'herbe, sans conséquence
            self.edge_until = max(self.edge_until, self.time + 0.4)

    def read(self):
        here = self._segment(self.distance)
        coming = self._segment(self.distance + ANNOUNCE_M)
        seen = next((s for s in self.segments if s[1] > self.distance and s[0] < self.distance + SEE_M and s[2]), None)
        features = self.rng.normal(0, 0.3, N_FEATURES).astype(np.float32)
        if seen is not None:
            easy = seen[3] + 40 * abs(seen[2]) > 125
            features[:10] += 1.5 if easy else -1.5
            features[10:20] += 1.5
        noise = self.rng.normal(0, 0.03, 2)
        road = 0.0 if self.time < self.off_until else 1.0
        left = 0.0 if self.time < self.edge_until else road
        return Reading(here[2] + noise[0], coming[2] + noise[1], max(0.0, self.kmh + self.rng.normal(0, 3)), left, road,
                       change=1.0 if self.kmh < 1 else 20.0, features=features)


class RouteWorld(ToyWorld):
    """ToyWorld avec des routes qu'on peut relancer, comme avec la seed du jeu. Les accidents, eux, gardent leur hasard."""

    def __init__(self, seed=0, hills=True):
        self.road_rng = np.random.default_rng([seed, 1])
        self.wheel = None
        super().__init__(seed, hills)

    def use_steering(self, path):
        self.wheel = path  # Sans effet ici : seulement pour vérifier l'ordre des essais

    def _extend(self):
        usual, self.rng = self.rng, self.road_rng
        super()._extend()
        self.rng = usual

    def start_route(self, seed=None):
        seed = seed or f"{self.rng.integers(2**32):08x}"
        self.road_rng = np.random.default_rng(int(seed, 16))
        self.kmh = self.distance = 0.0
        self.off_until = self.edge_until = -1.0
        self.segments = []
        self._extend()
        self.time += 10  # Menus et chargement
        return seed
