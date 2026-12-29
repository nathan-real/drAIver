"""RL des réglages de vitesse : l'IA choisit 4 nombres et les garde pendant tout un essai de 3,3 km (~2 min 30).

Pourquoi (HISTORIQUE, étape 28) : le RL précédent changeait d'écart au hasard chaque seconde. En 1 s, la voiture n'a pas le
temps de changer de vitesse : l'IA voyait la distance gagnée, jamais les chocs causés. Ici, un réglage dure assez longtemps
pour que ses chocs se voient.

Les 4 réglages : vitesse visée en ligne droite, en virage moyen, en virage serré, et anticipation (2 = un virage annoncé
compte deux fois plus, donc la voiture ralentit plus tôt ; 0,5 = deux fois moins).

Points d'un essai, en SECONDES gagnées par rapport à une voiture qui roulerait à 78 km/h sans choc :
    points = distance / 78 km/h  -  temps écoulé  -  2 s par frottement, 10 par choc, 15 par gros choc, 10 par sortie
Les contacts sont ENTENDUS (son_jeu.py) ; sans le son (tests), un choc est deviné à la vitesse et coûte 10 s.
Un essai part à l'arrêt : même la règle de départ perd donc quelques secondes, les mêmes pour tous les essais.
Le temps passé hors route ou à repartir après la touche R compte, mais la distance hors route ne rapporte rien.
"""

from dataclasses import dataclass

import virage_loin
from vitesse_visee import STEER_STRAIGHT, TargetSpeedRule

from .config import FRAME_TIME
from .speed_env import POINT_FRAMES, SpeedConfig, SpeedEnv

NAMES = ("straight", "middle", "turn", "anticipation")
START = (105.0, 87.5, 70.0, 1.0)  # Exactement la règle 105 / 70 (5 min 02, 0 choc)
SPREAD = (8.0, 8.0, 8.0, 0.3)  # Taille des essais autour du réglage actuel
LOWEST = (85.0, 65.0, 55.0, 0.4)
HIGHEST = (130.0, 115.0, 95.0, 2.0)

REFERENCE_KMH = 78.0  # Vitesse moyenne de la règle de départ, respectée sans choc = 0 point
ACCIDENT_S = 10.0  # Secondes que Nathan accepte de perdre pour éviter un choc (28/12/2026)


@dataclass
class SettingsConfig(SpeedConfig):
    base_straight: float = START[0]
    base_turn: float = START[2]
    strong_brake: bool = True
    steering_model: str = "model_rapide.pth"
    far_model: str = virage_loin.MODEL_PATH
    # Mêmes 10 s pour un petit choc, un gros choc ou une sortie : le temps vraiment perdu s'y ajoute tout seul.
    # Un choc qui finit en sortie n'est compté qu'une fois (SpeedEnv.step)
    shock_min_penalty: float = ACCIDENT_S
    shock_max_penalty: float = ACCIDENT_S
    exit_penalty: float = ACCIDENT_S


def limited(settings):
    """Réglages dans leurs limites, avec toujours : virage serré <= virage moyen <= ligne droite."""
    straight, middle, turn, anticipation = (min(max(float(v), a), b) for v, a, b in zip(settings, LOWEST, HIGHEST))
    middle = min(middle, straight)
    return straight, middle, min(turn, middle), anticipation


class SettingsRule(TargetSpeedRule):
    """La règle de vitesse_visee.py, avec une troisième vitesse pour les virages moyens et une anticipation réglable."""

    def __init__(self, settings=START):
        self.apply(settings)
        super().__init__(self.straight, self.turn)

    def apply(self, settings):
        self.straight, self.middle, self.turn, self.anticipation = limited(settings)

    def wanted(self, amount):
        if amount < 0.5:
            return self.straight + 2 * amount * (self.middle - self.straight)
        return self.middle + (2 * amount - 1) * (self.turn - self.middle)

    def pedals(self, steering, ahead, kmh, *args):
        extra = max(abs(ahead) - STEER_STRAIGHT, 0.0) * (self.anticipation - 1)
        return super().pedals(steering, ahead + (extra if ahead > 0 else -extra), kmh, *args)


class SettingsEnv(SpeedEnv):
    def __init__(self, world, config=None, settings=START):
        super().__init__(world, config or SettingsConfig())
        self.rule = SettingsRule(settings)

    def apply(self, settings):
        """Change les réglages sans arrêter la voiture."""
        self.rule.apply(settings)


def describe(settings):
    straight, middle, turn, anticipation = settings
    return f"droite {straight:.0f} | virage moyen {middle:.0f} | serré {turn:.0f} km/h | anticipation {anticipation:.2f}"


def measure(infos, seconds):
    """Bilan d'un essai : distance sur la route, chocs, points. seconds : temps écoulé, respawns compris."""
    metres = sum(i["progress"] for i in infos) * POINT_FRAMES * FRAME_TIME * 100 / 3.6
    lost = sum(i["penalty"] for i in infos)
    return {"seconds": seconds, "km": metres / 1000, "kmh": metres / seconds * 3.6,
            "shocks": sum(i["shocks"] for i in infos), "scrapes": max(0, sum(i["contacts"] - i["shocks"] for i in infos)),  # Jamais devenus un choc
            "loudest": max((i["loudest"] for i in infos), default=0.0), "exits": sum(i["exits"] for i in infos),
            "respawns": sum(bool(i["reason"]) for i in infos), "lost": lost,
            "points": metres / (REFERENCE_KMH / 3.6) - seconds - lost}
