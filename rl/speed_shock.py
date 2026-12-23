"""Repère les chocs contre une barrière : la voiture revient sur la route bien plus lente qu'elle ne l'a quittée.

Idée du groupe (23/12/2026). Une barrière renvoie la voiture sur la route : la sortie est trop brève pour les seuils
de SpeedEnv. Dans l'herbe, au contraire, la voiture ne perd presque pas de vitesse, et on ne veut pas la punir.

Difficulté : dans l'herbe, la vitesse estimée à l'image se trompe dans les deux sens (53 -> 83 -> 57, ou 69 -> 57 -> 71
en moins d'une seconde). On juge donc un PASSAGE HORS ROUTE en entier, une fois la voiture revenue :

  perte = vitesse sur la route avant - vitesse sur la route après - ce que les pédales expliquent

Un choc = l'un des trois :
  - une chute brutale pendant le passage (condition hors route : idée de Nathan) ET une perte confirmée, même petite ;
  - une grosse perte, même sans chute brutale ;
  - une chute très violente : les erreurs d'estimation vues jusqu'ici ne dépassent pas ~13 km/h.
"""

from collections import deque
from statistics import median

from .config import FRAME_TIME

WINDOW = 8  # Images : durée d'une chute (~0,5 s), et temps passé sur la route avant de mesurer
CONFIRM = 3  # Images pendant lesquelles la vitesse doit rester basse
BRAKE_LAG = 4  # Le frein agit, et se voit dans l'estimation, avec un peu de retard
AFTER = 4  # Images mesurées sur la route après le retour


def speed_change(kmh, gas, brake):
    """Changement de vitesse en une image, d'après les pédales (formule mesurée dans 26 min de conduite de Nathan)."""
    v = kmh / 100
    rate = 34.4 * gas - 17.8 * gas * v - 28.7 * brake - 26.4 * v + 14.7 * min(v, 0.9) ** 2 + 4.7
    return rate * FRAME_TIME


class RoadSpeed:
    """Vitesse pour choisir les pédales. Hors route, l'estimation monte à tort (75 -> 113) et la règle freinait pour rien.

    Hors route, et juste après, la vitesse ne peut donc pas dépasser celle que les pédales expliquent. Les baisses
    restent acceptées : la voiture ralentit vraiment dans un choc. Le détecteur de chocs, lui, garde la vitesse brute :
    avec celle-ci, il retrouve moins de chocs (11 au lieu de 14 sur les 17 signalés dans deux chronos)."""

    HOLD = 4  # Images encore protégées après le retour : l'estimation porte sur les 0,2 s d'avant

    def __init__(self):
        self.reset()

    def reset(self):
        self.speed, self.back = None, self.HOLD + 1

    def step(self, kmh, gas, brake, off_road):
        """gas, brake : pédales de l'image précédente."""
        self.back = 0 if off_road else self.back + 1
        if kmh is not None and self.speed is not None and self.back <= self.HOLD:
            kmh = min(kmh, max(0.0, self.speed + speed_change(self.speed, gas, brake)))
        self.speed = kmh
        return kmh


class ShockDetector:
    def __init__(self, share=0.12, lowest=7.0, highest=12.0, confirmed=2.0, big=10.0, violent=18.0):
        self.share, self.lowest, self.highest = share, lowest, highest  # Chute brutale : 12 % de la vitesse, 7 à 12 km/h
        self.confirmed, self.big = confirmed, big  # Perte qui confirme une chute ; perte qui suffit seule
        self.violent = violent  # Chute qui suffit seule
        self.reset()

    def reset(self):
        self.speeds = deque(maxlen=2 * WINDOW + CONFIRM)
        self.losses = deque(maxlen=WINDOW + CONFIRM + BRAKE_LAG)
        self.road = deque(maxlen=WINDOW)  # Vitesses sur la route
        self._end_passage()

    def _end_passage(self):
        self.before = None  # Vitesse sur la route avant le passage en cours, ou None
        self.expected = 0.0  # Vitesse prévue par les pédales seules
        self.drop = 0.0  # Plus grosse chute brutale du passage
        self.back = 0  # Images passées sur la route depuis le retour

    def _sudden_drop(self):
        if len(self.speeds) < self.speeds.maxlen:
            return 0.0
        speeds = list(self.speeds)
        now = max(speeds[-CONFIRM:])
        # Plutôt basse que haute : l'herbe fait parfois croire à une accélération (90 -> 120 -> 90)
        before = min(sorted(speeds[:WINDOW])[WINDOW // 4], max(speeds[WINDOW - 2 : WINDOW + 2]))
        lost = before - now - sum(self.losses)
        return lost if lost >= min(max(self.share * before, self.lowest), self.highest) else 0.0

    def step(self, kmh, gas, brake, off_road):
        """À appeler à chaque image. Retourne la vitesse perdue dans le choc (km/h), ou 0.

        Le choc est annoncé environ 0,5 s après le retour sur la route."""
        if kmh is None:
            self.reset()
            return 0.0
        self.speeds.append(kmh)
        self.losses.append(max(0.0, -speed_change(kmh, gas, brake)))

        if self.before is None:
            if not off_road:
                self.road.append(kmh)
                return 0.0
            if len(self.road) < self.road.maxlen:
                return 0.0
            self._end_passage()
            self.before = self.expected = median(self.road)
        self.back = 0 if off_road else self.back + 1
        if self.back < WINDOW - 1:
            self.expected = max(0.0, self.expected + speed_change(self.expected, gas, brake))
        self.drop = max(self.drop, self._sudden_drop())
        if self.back < WINDOW:
            return 0.0

        after = median(list(self.speeds)[-AFTER:])
        lost, drop = min(self.before, self.expected) - after, self.drop
        self._end_passage()
        self.road.clear()
        self.road.extend(list(self.speeds)[-WINDOW:])
        if lost >= self.big or drop >= self.violent or (drop and lost >= self.confirmed):
            return max(lost, drop)
        return 0.0
