"""Vitesse à viser selon le virage, sans apprentissage (option --target-speed de main.py).

Trois modèles, un rôle chacun : model.pth donne la direction, model_virage.pth annonce le braquage dans ~0,5 s,
model_vitesse.pth estime la vitesse à l'image. Cette règle compare la vitesse à celle qu'il faudrait :
  - trop lent : accélérateur (y compris en montée) ;
  - un peu trop rapide : on lève le pied ;
  - beaucoup trop rapide : on freine (y compris en descente).

Réglages tirés des 26 min d'enregistrement de Nathan (22/12/2026) : en virage serré, il roule le plus souvent entre
85 et 115 km/h ; vers 100 km/h, ~0,45 d'accélérateur tient la vitesse ; lever le pied fait perdre ~7 km/h par
seconde, freiner à 0,9 environ 30.
"""

from regle_vitesse import SpeedRule

SPEED_STRAIGHT = 110.0  # km/h en ligne droite
SPEED_TURN = 85.0  # km/h en virage serré
STEER_STRAIGHT = 0.15  # Jusqu'à ce braquage (actuel ou annoncé), on est « en ligne droite »
STEER_TURN = 0.6  # À partir de ce braquage, virage serré

GAS_HOLD = 0.45  # Accélérateur qui tient la vitesse sur le plat
GAS_GAIN = 0.03  # Accélérateur en plus par km/h manquant : coupé à 15 km/h de trop
GAS_MAX = 0.8

BRAKE_OVER = 8.0  # On freine à partir de cet excès de vitesse, en km/h
BRAKE_MIN = 0.3
BRAKE_GAIN = 0.05  # Frein en plus par km/h d'excès : 0,9 à 20 km/h de trop
BRAKE_MAX = 0.9


class TargetSpeedRule:
    def __init__(self):
        self.fallback = SpeedRule()  # Si la vitesse est inconnue : l'ancienne règle, avec l'annonce des virages
        self.reset()

    def reset(self):
        """À appeler quand l'IA reprend la main."""
        self.recent, self.recent_ahead = [], []
        self.target = SPEED_STRAIGHT
        self.fallback.reset()

    def pedals(self, steering, ahead, kmh):
        """Retourne (accélérateur, frein). kmh : vitesse estimée, ou None si elle est inconnue."""
        now = SpeedRule._smooth(self.recent, steering)
        coming = SpeedRule._smooth(self.recent_ahead, ahead)
        fallback = self.fallback.pedals(steering, ahead)  # Toujours à jour, pour prendre le relais sans à-coup

        turn = max(abs(now), abs(coming))
        amount = min(max((turn - STEER_STRAIGHT) / (STEER_TURN - STEER_STRAIGHT), 0.0), 1.0)
        self.target = SPEED_STRAIGHT + amount * (SPEED_TURN - SPEED_STRAIGHT)
        if kmh is None:
            return fallback

        excess = kmh - self.target
        if excess > BRAKE_OVER:
            return 0.0, min(BRAKE_MIN + BRAKE_GAIN * (excess - BRAKE_OVER), BRAKE_MAX)
        return min(max(GAS_HOLD - GAS_GAIN * excess, 0.0), GAS_MAX), 0.0
