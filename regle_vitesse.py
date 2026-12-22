"""Règle de vitesse simple, sans apprentissage (option --speed-rule de main.py).

Le modèle supervisé ne donne que la direction. Cette règle en déduit les pédales :
  - la voiture va à peu près droit : accélérateur à THROTTLE_STRAIGHT ;
  - plus le modèle braque, plus l'accélérateur baisse, jusqu'à THROTTLE_TURN ;
  - virage serré : un seul coup de frein, puis plus rien jusqu'à la sortie du virage. Sans cette limite,
    la voiture s'arrêterait dans les longs virages.

Avec --anticipate, un second modèle (model_virage.pth, voir train_virage.py) annonce le braquage qui arrive dans
~0,5 s. L'accélérateur suit alors le plus fort des deux braquages, actuel ou annoncé, et le coup de frein peut partir
avant le virage. Sans lui, la règle réagit au virage et freine souvent trop tard.

Limite connue : elle ne connaît pas la vitesse, donc ne voit pas qu'une descente accélère la voiture. Elle sert aussi de référence : un modèle RL n'a d'intérêt que s'il fait mieux.

Seuils choisis sur la session de test, avec la direction prédite par model.pth (22/12/2026) : elle vaut 0,28 en
médiane (sans le signe) et dépasse 0,7 environ 4 fois par minute, 2,6 % du temps. À ajuster après essai dans le jeu.
"""

THROTTLE_STRAIGHT = 0.4  # Accélérateur en ligne droite. À 0,6 : 11 sorties en 5 min, contre 2 à 0,4 (22/12/2026)
THROTTLE_TURN = 0.3  # Accélérateur en virage serré (main.py seul : 0,4 partout)
STEER_STRAIGHT = 0.15  # Jusqu'à ce braquage, on est « en ligne droite »
STEER_TURN = 0.5  # À partir de ce braquage, l'accélérateur est au plus bas

STEER_BRAKE = 0.7  # Braquage qui déclenche le coup de frein
STEER_BRAKE_AHEAD = 0.55  # Pareil pour le braquage annoncé : plus bas, car le modèle annonce des valeurs plus prudentes
STEER_REARM = (
    0.4  # Il faut repasser sous ce braquage pour avoir droit à un nouveau coup de frein
)
BRAKE_FORCE = 0.9  # Force médiane de nos freinages humains
BRAKE_FRAMES = 5  # ~0,3 s à 15 images/s, plus court que nos freinages (0,6 s) car on est déjà dans le virage

SMOOTHING_FRAMES = (
    3  # Moyenne sur 0,2 s : une seule prédiction bizarre ne doit pas faire freiner
)

# Relance d'une voiture arrêtée (vu par Nathan en montée, dans un virage : frein + accélérateur à 0,3). On la reconnaît
# à l'image qui ne change presque plus. En roulant, l'écart entre deux images n'est jamais descendu sous 8 dans nos
# enregistrements ; aucun ne montre la voiture arrêtée, donc le seuil reste à vérifier dans le jeu.
STOPPED_CHANGE = 4.0  # Écart moyen entre deux images (sur 255) sous lequel la voiture est jugée arrêtée
STOPPED_FRAMES = 15  # ... pendant ~1 s
RESTART_THROTTLE = 0.6
RESTART_FRAMES = 30  # ~2 s d'accélération sans freiner


def image_change(previous, current):
    """Écart moyen de luminosité (sur 255) entre deux images sorties de process_frame."""
    return float(abs(current[:, :, 0] - previous[:, :, 0]).mean() * 255)


class SpeedRule:
    def __init__(self, use_brake=True):
        # use_brake=False : même accélérateur, sans les coups de frein, pour mesurer l'effet du frein seul
        self.use_brake = use_brake
        self.reset()

    def reset(self):
        """À appeler quand l'IA reprend la main."""
        self.recent = []
        self.recent_ahead = []
        self.brake_left = 0
        # Droit au coup de frein, séparé par côté : dans un enchaînement gauche-droite, chaque virage a le sien
        self.armed = {-1: True, 1: True}
        self.stopped_run = 0
        self.restart_left = 0
        # Ce qui se déclenche à cette image : coup de frein "turn" (braquage actuel) ou "ahead" (annoncé),
        # "restart" (relance d'une voiture arrêtée) ou "" (rien)
        self.event = ""

    @staticmethod
    def _smooth(recent, value):
        recent.append(value)
        del recent[:-SMOOTHING_FRAMES]
        return sum(recent) / SMOOTHING_FRAMES  # Au démarrage, les images manquantes comptent pour 0

    def pedals(self, steering, ahead=0.0, change=None):
        """Retourne (accélérateur, frein). À appeler à chaque image.

        steering : direction prédite, entre -1 et 1. ahead : direction annoncée dans ~0,5 s (0 sans --anticipate).
        change : résultat de image_change, pour reconnaître une voiture arrêtée (None : pas de relance)."""
        now = self._smooth(self.recent, steering)
        ahead = self._smooth(self.recent_ahead, ahead)

        self.event = ""
        self.stopped_run = self.stopped_run + 1 if change is not None and change < STOPPED_CHANGE else 0
        if self.stopped_run >= STOPPED_FRAMES and self.restart_left == 0:
            self.event = "restart"
            self.restart_left = RESTART_FRAMES
            self.brake_left = 0
        if self.restart_left > 0:
            self.restart_left -= 1
            return RESTART_THROTTLE, 0.0

        for side in (-1, 1):
            if max(now * side, ahead * side) < STEER_REARM:
                self.armed[side] = True
            elif self.armed[side] and (now * side > STEER_BRAKE or ahead * side > STEER_BRAKE_AHEAD):
                self.armed[side] = False
                self.event = "turn" if now * side > STEER_BRAKE else "ahead"
                self.brake_left = BRAKE_FRAMES if self.use_brake else 0

        if self.brake_left > 0:
            self.brake_left -= 1
            return 0.0, BRAKE_FORCE

        # 0 en ligne droite, 1 en virage serré
        turn = max(abs(now), abs(ahead))
        amount = min(max((turn - STEER_STRAIGHT) / (STEER_TURN - STEER_STRAIGHT), 0.0), 1.0)
        return THROTTLE_STRAIGHT + amount * (THROTTLE_TURN - THROTTLE_STRAIGHT), 0.0
