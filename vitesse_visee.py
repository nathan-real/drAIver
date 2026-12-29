"""Vitesse à viser selon le virage, sans apprentissage (option --target-speed de main.py).

Trois modèles, un rôle chacun : model.pth donne la direction, model_virage.pth annonce le braquage dans ~0,5 s,
model_vitesse.pth estime la vitesse à l'image. Cette règle compare la vitesse à celle qu'il faudrait :
  - trop lent : accélérateur (y compris en montée) ;
  - un peu trop rapide : on lève le pied ;
  - beaucoup trop rapide : on freine (y compris en descente).

Réglages (22/12/2026) : Nathan prend les virages serrés entre 85 et 115 km/h, mais l'IA n'y arrive pas (110 en ligne
droite et 85 en virage : 9 sorties en 5 min). La règle à 2 sorties (--speed-rule --anticipate) roulait bien moins vite,
vers 60 à 70 km/h en simulation : on part de là, pour remonter ensuite. Lever le pied fait perdre ~7 km/h par seconde,
freiner à 0,9 environ 30.
"""

from regle_vitesse import SpeedRule

SPEED_STRAIGHT = 80.0  # km/h en ligne droite
SPEED_TURN = 60.0  # km/h en virage serré
STEER_STRAIGHT = 0.15  # Jusqu'à ce braquage (actuel ou annoncé), on est « en ligne droite »
STEER_TURN = 0.6  # À partir de ce braquage, virage serré
TARGET_RISE = 10.0  # La vitesse visée baisse tout de suite, mais remonte de 10 km/h par seconde au plus : sinon la
# voiture accélère à fond entre deux virages qui s'enchaînent, et arrive trop vite dans le second

MAX_SPEED_RISE = 60.0  # km/h par seconde : une estimation qui monte plus vite est fausse (91 -> 194 -> 93 vu en jeu)
FRAME_TIME = 1 / 15

GAS_HOLD = 0.28  # Accélérateur qui tient ~70 km/h sur le plat
GAS_GAIN = 0.03  # Accélérateur en plus par km/h manquant : coupé à ~9 km/h de trop
GAS_MAX = 0.8

BRAKE_OVER = 8.0  # On freine à partir de cet excès de vitesse, en km/h
BRAKE_MIN = 0.3
BRAKE_GAIN = 0.05  # Frein en plus par km/h d'excès : 0,9 à 20 km/h de trop
BRAKE_MAX = 0.9


class TargetSpeedRule:
    rise, gas_max = TARGET_RISE, GAS_MAX  # Réglables par le RL des réglages (rl/speed_settings.py)

    def __init__(self, straight=None, turn=None):
        # Vitesses visées : celles du haut du fichier, sauf si on en donne d'autres (RL de vitesse)
        self.straight = SPEED_STRAIGHT if straight is None else straight
        self.turn = SPEED_TURN if turn is None else turn
        self.fallback = SpeedRule()  # Si la vitesse est inconnue : l'ancienne règle, avec l'annonce des virages
        self.reset()

    def reset(self):
        """À appeler quand l'IA reprend la main."""
        self.recent, self.recent_ahead = [], []
        self.base = self.target = self.straight
        self.speed = None  # Vitesse retenue, sans les hausses impossibles
        self.fallback.reset()

    def wanted(self, amount):
        """Vitesse pour une force de virage de 0 (ligne droite) à 1 (virage serré)."""
        return self.straight + amount * (self.turn - self.straight)

    def pedals(self, steering, ahead, kmh, offset=0.0, lowest=0.0, highest=250.0):
        """Retourne (accélérateur, frein). kmh : vitesse estimée, ou None si elle est inconnue.

        offset : écart ajouté à la vitesse visée par le RL de vitesse, entre `lowest` et `highest` km/h."""
        now = SpeedRule._smooth(self.recent, steering)
        coming = SpeedRule._smooth(self.recent_ahead, ahead)
        fallback = self.fallback.pedals(steering, ahead)  # Toujours à jour, pour prendre le relais sans à-coup

        turn = max(abs(now), abs(coming))
        amount = min(max((turn - STEER_STRAIGHT) / (STEER_TURN - STEER_STRAIGHT), 0.0), 1.0)
        wanted = self.wanted(amount)
        self.base = min(wanted, self.base + self.rise * FRAME_TIME)
        self.target = min(max(self.base + offset, lowest), highest)
        if kmh is None:
            self.speed = None
            return fallback

        self.speed = kmh if self.speed is None else min(kmh, self.speed + MAX_SPEED_RISE * FRAME_TIME)
        excess = self.speed - self.target
        if excess > BRAKE_OVER:
            return 0.0, min(BRAKE_MIN + BRAKE_GAIN * (excess - BRAKE_OVER), BRAKE_MAX)
        return min(max(GAS_HOLD - GAS_GAIN * excess, 0.0), self.gas_max), 0.0
