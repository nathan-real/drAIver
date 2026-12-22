"""Règle de vitesse simple, sans apprentissage (option --speed-rule de main.py).

Le modèle supervisé ne donne que la direction. Cette règle en déduit les pédales :
  - la voiture va à peu près droit : accélérateur à THROTTLE_STRAIGHT ;
  - plus le modèle braque, plus l'accélérateur baisse, jusqu'à THROTTLE_TURN ;
  - virage serré : un seul coup de frein, puis plus rien jusqu'à la sortie du virage. Sans cette limite,
    la voiture s'arrêterait dans les longs virages.

Limite connue : elle réagit au braquage, elle n'anticipe pas. Après une longue ligne droite, elle peut freiner
trop tard. Elle sert aussi de référence : un modèle RL n'a d'intérêt que s'il fait mieux.

Seuils choisis sur la session de test, avec la direction prédite par model.pth (22/12/2026) : elle vaut 0,28 en
médiane (sans le signe) et dépasse 0,7 environ 4 fois par minute, 2,6 % du temps. À ajuster après essai dans le jeu.
"""

THROTTLE_STRAIGHT = 0.4  # Accélérateur en ligne droite. À 0,6 : 11 sorties en 5 min, contre 2 à 0,4 (22/12/2026)
THROTTLE_TURN = 0.3  # Accélérateur en virage serré (main.py seul : 0,4 partout)
STEER_STRAIGHT = 0.15  # Jusqu'à ce braquage, on est « en ligne droite »
STEER_TURN = 0.5  # À partir de ce braquage, l'accélérateur est au plus bas

STEER_BRAKE = 0.7  # Braquage qui déclenche le coup de frein
STEER_REARM = (
    0.4  # Il faut repasser sous ce braquage pour avoir droit à un nouveau coup de frein
)
BRAKE_FORCE = 0.9  # Force médiane de nos freinages humains
BRAKE_FRAMES = 5  # ~0,3 s à 15 images/s, plus court que nos freinages (0,6 s) car on est déjà dans le virage

SMOOTHING_FRAMES = (
    3  # Moyenne sur 0,2 s : une seule prédiction bizarre ne doit pas faire freiner
)


class SpeedRule:
    def __init__(self, use_brake=True):
        # use_brake=False : même accélérateur, sans les coups de frein, pour mesurer l'effet du frein seul
        self.use_brake = use_brake
        self.reset()

    def reset(self):
        """À appeler quand l'IA reprend la main."""
        self.recent = []
        self.brake_left = 0
        self.armed = True

    def pedals(self, steering):
        """Retourne (accélérateur, frein) pour la direction prédite, entre -1 et 1. À appeler à chaque image."""
        self.recent = (self.recent + [abs(steering)])[-SMOOTHING_FRAMES:]
        turn = (
            sum(self.recent) / SMOOTHING_FRAMES
        )  # Au démarrage, les images manquantes comptent pour 0

        if turn < STEER_REARM:
            self.armed = True
        elif turn > STEER_BRAKE and self.armed:
            self.armed = False
            self.brake_left = BRAKE_FRAMES if self.use_brake else 0

        if self.brake_left > 0:
            self.brake_left -= 1
            return 0.0, BRAKE_FORCE

        # 0 en ligne droite, 1 en virage serré
        amount = min(
            max((turn - STEER_STRAIGHT) / (STEER_TURN - STEER_STRAIGHT), 0.0), 1.0
        )
        return THROTTLE_STRAIGHT + amount * (THROTTLE_TURN - THROTTLE_STRAIGHT), 0.0
