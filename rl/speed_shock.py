"""Repère les chocs contre une barrière : la vitesse chute d'un coup, bien plus que ce que le frein explique.

Idée du groupe (23/12/2026). Une barrière renvoie la voiture sur la route : la sortie est trop brève pour les seuils
de SpeedEnv. Dans l'herbe, au contraire, la voiture ne perd presque pas de vitesse, et on ne veut pas la punir.

Un choc = trois conditions :
  1. la vitesse perdue en ~0,5 s, moins ce que le frein a pu faire perdre, dépasse 12 % de la vitesse d'avant,
     sans descendre sous 7 km/h (bruit de l'estimation) ni dépasser 12 : à 65 km/h, un petit choc fait perdre moins ;
  2. la vitesse reste basse ensuite (une erreur d'estimation d'une image ne compte pas) ;
  3. un côté de la voiture était hors route juste avant ou pendant la chute (idée de Nathan).
"""

from collections import deque

from .config import FRAME_TIME

WINDOW = 8  # Images : durée d'une chute (~0,5 s)
CONFIRM = 3  # Images pendant lesquelles la vitesse doit rester basse
BRAKE_LAG = 4  # Le frein agit, et se voit dans l'estimation, avec un peu de retard
OFF_ROAD_MEMORY = 15  # ~1 s : la barrière a déjà pu renvoyer la voiture sur la route
REARM = 15  # ~1 s : un même choc n'est compté qu'une fois


def normal_loss(kmh, gas, brake):
    """Vitesse perdue en une image sans choc (formule mesurée dans les 26 min de conduite de Nathan)."""
    v = kmh / 100
    rate = 34.4 * gas - 17.8 * gas * v - 28.7 * brake - 26.4 * v + 14.7 * min(v, 0.9) ** 2 + 4.7
    return max(0.0, -rate) * FRAME_TIME


class ShockDetector:
    def __init__(self, share=0.12, lowest=7.0, highest=12.0):
        self.share, self.lowest, self.highest = share, lowest, highest
        self.reset()

    def reset(self):
        self.speeds = deque(maxlen=2 * WINDOW + CONFIRM)
        self.losses = deque(maxlen=WINDOW + CONFIRM + BRAKE_LAG)
        self.off = OFF_ROAD_MEMORY + 1
        self.wait = 0
        self.peak = 0.0

    def step(self, kmh, gas, brake, off_road):
        """À appeler à chaque image. Retourne la vitesse perdue dans le choc (km/h), ou 0."""
        self.off = 0 if off_road else self.off + 1
        self.wait = max(0, self.wait - 1)
        if kmh is None:
            self.speeds.clear()
            self.losses.clear()
            return 0.0
        self.speeds.append(kmh)
        self.losses.append(normal_loss(kmh, gas, brake))
        if len(self.speeds) < self.speeds.maxlen:
            return 0.0
        speeds = list(self.speeds)
        now = max(speeds[-CONFIRM:])
        # Plutôt basse que haute : l'herbe fait parfois croire à une accélération (90 -> 120 -> 90)
        before = min(sorted(speeds[:WINDOW])[WINDOW // 4], max(speeds[WINDOW - 2 : WINDOW + 2]))
        lost = before - now - sum(self.losses)
        if lost < min(max(self.share * before, self.lowest), self.highest) or self.off > OFF_ROAD_MEMORY or self.wait:
            return 0.0
        self.wait = REARM + WINDOW
        return lost
