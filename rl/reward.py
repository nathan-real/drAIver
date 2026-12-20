"""Récompenses, punitions et règles de fin d'épisode, calculées à partir de VisionResult.

Rien n'est lu dans le jeu : tout vient de l'image (voir vision.py).

À chaque image, mode « toujours à fond » (on passe le frein appliqué à step) :
  + bonus x position sur la route     (bien sur la route : récompense ; rien au bord)
  - coût du frein                     (freiner le moins possible = aller le plus vite possible)
Mode « vitesse » (ancien, sans frein passé à step) :
  + vitesse x position sur la route   (conduite rapide sur la route : récompense)
  - malus de lenteur                  (en dessous de `slow_speed`)
Dans les deux modes :
  - punition par image hors route     (route absente dans une zone de passage)
  - punition par image contre une barrière
À la fin d'un épisode, une punition ponctuelle s'ajoute selon la cause.
"""

from dataclasses import dataclass, field

from .config import RewardConfig
from .vision import VisionResult


@dataclass
class RewardResult:
    value: float
    terminated: bool
    reason: str  # "", "off_road", "barrier" ou "stuck"
    parts: dict = field(default_factory=dict)  # Détail de chaque terme, pour les journaux


class RewardTracker:
    """Calcule la récompense image par image et détecte la fin d'un épisode.

    Les événements (hors route, barrière, arrêt) doivent durer plusieurs images d'affilée
    avant de terminer l'épisode : cela évite qu'une erreur de détection isolée coûte cher.
    Hors route : ~1,5 s avec une roue dans l'herbe, ~0,7 s avec les deux côtés, et jamais pendant
    les 2 premières secondes après un respawn.
    """

    def __init__(self, config=None):
        self.config = config or RewardConfig()
        self.reset()

    def reset(self):
        self.frame = 0
        self.off_road_run = 0
        self.both_off_run = 0
        self.barrier_run = 0
        self.stopped_run = 0

    def step(self, vision: VisionResult, brake=None) -> RewardResult:
        """brake : frein appliqué (0 à 1) en mode « toujours à fond » ; None en mode « vitesse »."""
        c = self.config
        self.frame += 1
        in_grace = self.frame <= c.grace_frames

        self.off_road_run = self.off_road_run + 1 if vision.off_road else 0
        both_off = vision.off_road and max(vision.road_left, vision.road_right) < c.offroad_both_ratio
        self.both_off_run = self.both_off_run + 1 if both_off else 0
        self.barrier_run = self.barrier_run + 1 if vision.barrier_contact else 0
        self.stopped_run = self.stopped_run + 1 if (not in_grace and vision.speed < c.stuck_speed) else 0

        if brake is not None:
            parts = {"road": 0.0, "brake": -c.brake_weight * float(brake), "off_road": 0.0, "barrier": 0.0,
                     "terminal": 0.0}
        else:
            parts = {"speed": 0.0, "slow": 0.0, "off_road": 0.0, "barrier": 0.0, "terminal": 0.0}

        if vision.off_road:
            parts["off_road"] = -c.offroad_step
        elif brake is not None:
            # Bonus seulement si la voiture est bien placée (rien au bord de la route) ET roule : une
            # voiture arrêtée sur la route ne gagne rien (le 20/12/2026, voiture bloquée sur un pont,
            # jeu sans réaction : 0,94 point par image sans bouger). La mesure de vitesse distingue
            # bien « arrêtée » de « roule », même si elle n'est pas fiable pour les km/h.
            moving = vision.speed >= c.stuck_speed
            parts["road"] = c.road_weight * vision.road_factor if moving else 0.0
        else:
            # Vitesse récompensée seulement si la voiture est bien sur la route
            parts["speed"] = c.speed_weight * min(vision.speed, c.speed_cap) * vision.road_factor
            if not in_grace and vision.speed < c.slow_speed:
                parts["slow"] = -c.slow_weight * (c.slow_speed - vision.speed) / c.slow_speed

        if vision.barrier_contact:
            parts["barrier"] = -c.barrier_step

        reason = ""
        # Juste après un respawn, pas de fin d'épisode pour sortie de route (voiture posée sur la voie de gauche)
        may_end_off_road = self.frame > c.respawn_grace_frames
        if may_end_off_road and (self.off_road_run >= c.offroad_max_frames or self.both_off_run >= c.offroad_both_max_frames):
            reason, parts["terminal"] = "off_road", -c.offroad_end
        elif self.barrier_run >= c.barrier_max_frames:
            reason, parts["terminal"] = "barrier", -c.barrier_end
        elif self.stopped_run >= c.stuck_frames:
            reason, parts["terminal"] = "stuck", -c.stuck_end

        return RewardResult(value=sum(parts.values()), terminated=bool(reason), reason=reason, parts=parts)
