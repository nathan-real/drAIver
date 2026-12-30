"""RL des réglages : l'IA choisit 8 nombres (vitesses, pédales, volant) et les garde pendant tout un essai de 3,3 km (~2 min 30).

Pourquoi (HISTORIQUE, étape 28) : le RL précédent changeait d'écart au hasard chaque seconde. En 1 s, la voiture n'a pas le
temps de changer de vitesse : l'IA voyait la distance gagnée, jamais les chocs causés. Ici, un réglage dure assez longtemps
pour que ses chocs se voient.

Les 8 réglages :
- vitesse visée en ligne droite, en virage moyen, en virage serré ;
- anticipation : 2 = un virage annoncé compte deux fois plus, donc la voiture ralentit plus tôt ; 0,5 = deux fois moins ;
- reprise : de combien la vitesse visée remonte après un virage, en km/h par seconde ;
- pédales : force du frein, et accélérateur maximal (idée de Nathan : aller jusqu'à 1) ;
- frein dès : km/h de trop à partir desquels on freine ;
- volant : multiplie le volant du modèle en virage serré (1,1 = 10 % plus fort), sans rien changer en ligne droite.
Les 4 derniers datent du 30/12/2026 : un fichier de réglages plus ancien prend leurs valeurs de départ, celles d'avant.

Points d'un essai, en SECONDES gagnées par rapport à une voiture qui roulerait à 78 km/h sans choc :
    points = distance / 78 km/h  -  temps écoulé  -  2 s par frottement, 10 par choc, 15 par gros choc, 10 par sortie
Les contacts sont ENTENDUS (son_jeu.py) ; sans le son (tests), un choc est deviné à la vitesse et coûte 10 s.
Un essai part à l'arrêt : même la règle de départ perd donc quelques secondes, les mêmes pour tous les essais.
Le temps passé hors route ou à repartir après la touche R compte, mais la distance hors route ne rapporte rien.
"""

from dataclasses import dataclass, replace

import virage_loin
from vitesse_visee import STEER_STRAIGHT, STEER_TURN, TargetSpeedRule

from .config import FRAME_TIME
from .speed_env import POINT_FRAMES, SpeedConfig, SpeedEnv

NAMES = ("straight", "middle", "turn", "anticipation", "rise", "pedals", "brake_over", "wheel")
START = (105.0, 87.5, 70.0, 1.0, 10.0, 0.8, 7.0, 1.0)  # Exactement la règle 105 / 70 (5 min 02, 0 choc)
SPREAD = (8.0, 8.0, 8.0, 0.3, 4.0, 0.1, 2.0, 0.1)  # Taille des essais autour du réglage actuel
LOWEST = (85.0, 65.0, 55.0, 0.4, 5.0, 0.5, 3.0, 0.85)
HIGHEST = (130.0, 115.0, 95.0, 2.0, 30.0, 1.0, 12.0, 1.3)
BRAKE_RELEASE = 2.0  # Le frein est relâché 2 km/h sous le seuil où il commence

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
    settings = tuple(settings) + START[len(settings) :]  # Réglages d'avant le 30/12/2026 : seulement les 4 premiers
    straight, middle, turn, *others = (min(max(float(v), a), b) for v, a, b in zip(settings, LOWEST, HIGHEST, strict=True))
    middle = min(middle, straight)
    return straight, middle, min(turn, middle), *others


class SettingsRule(TargetSpeedRule):
    """La règle de vitesse_visee.py, avec une troisième vitesse pour les virages moyens et une anticipation réglable."""

    def __init__(self, settings=START):
        self.apply(settings)
        super().__init__(self.straight, self.turn)

    def apply(self, settings):
        self.straight, self.middle, self.turn, self.anticipation, self.rise, self.gas_max, *_ = limited(settings)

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
        self.apply(settings)

    def apply(self, settings):
        """Change les réglages sans arrêter la voiture."""
        self.rule.apply(settings)
        *_, pedals, over, self.wheel = limited(settings)
        self.config = replace(self.config, strong_brake_force=pedals, strong_brake_over=over, strong_brake_until=over - BRAKE_RELEASE)

    def _steer(self, r):
        """Volant du modèle, de plus en plus multiplié entre « ligne droite » et « virage serré ». La règle, elle, voit
        toujours celui du modèle : la vitesse visée ne dépend pas de ce réglage."""
        if r.pedals is not None:  # Conducteur complet : ces réglages ne le concernent pas
            self.correction = 0.0
            return r.steering
        tight = min(max((abs(r.steering) - STEER_STRAIGHT) / (STEER_TURN - STEER_STRAIGHT), 0.0), 1.0)
        sent = min(max(r.steering * (1 + tight * (self.wheel - 1)), -1.0), 1.0)
        self.correction = sent - r.steering  # Notée dans le journal des images
        return sent


def describe(settings, separator=" | "):
    straight, middle, turn, anticipation, rise, pedals, over, wheel = limited(settings)
    return (f"droite {straight:.0f} | moyen {middle:.0f} | serré {turn:.0f} km/h | anticipation {anticipation:.2f}{separator}"
            f"reprise {rise:.0f} | pédales {pedals:.2f} | frein dès +{over:.0f} | volant x{wheel:.2f}")


def measure(infos, seconds):
    """Bilan d'un essai : distance sur la route, chocs, points. seconds : temps écoulé, respawns compris."""
    metres = sum(i["progress"] for i in infos) * POINT_FRAMES * FRAME_TIME * 100 / 3.6
    lost = sum(i["penalty"] for i in infos)
    return {"seconds": seconds, "km": metres / 1000, "kmh": metres / seconds * 3.6,
            "shocks": sum(i["shocks"] for i in infos), "scrapes": max(0, sum(i["contacts"] - i["shocks"] for i in infos)),  # Jamais devenus un choc
            "loudest": max((i["loudest"] for i in infos), default=0.0), "exits": sum(i["exits"] for i in infos),
            "respawns": sum(bool(i["reason"]) for i in infos), "lost": lost,
            "points": metres / (REFERENCE_KMH / 3.6) - seconds - lost}
