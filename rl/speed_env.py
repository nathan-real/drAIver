"""RL de vitesse : l'IA choisit à quelle vitesse rouler, le volant reste celui de model.pth.

Toutes les `decision_frames` images (~0,5 s), l'IA choisit un ÉCART à la vitesse visée par la règle de
vitesse_visee.py : +10 veut dire « 10 km/h de plus que la règle ». La règle choisit ensuite les pédales, 15 fois
par seconde. Avec un écart de 0, on retrouve exactement la règle : c'est le point de départ de l'IA, et la
référence à battre.

Récompense d'une décision = distance parcourue sur la route (1 = 100 km/h pendant toute la décision),
moins `exit_penalty` à chaque sortie de route ou voiture bloquée.

SpeedEnv ne connaît pas le jeu : il reçoit un « monde » (GameWorld dans rl/speed_game.py, ou ToyWorld dans
rl/speed_sim.py) qui offre read(), send(), neutral(), respawn(), clock() et sleep().
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from regle_vitesse import STOPPED_CHANGE
from vitesse_visee import TargetSpeedRule

from .config import FRAME_TIME
from .env import RespawnError

N_FEATURES = 100  # Description de la route : 50 valeurs internes de model.pth + 50 de model_virage.pth
HISTORY_LAGS = (0, 4, 8, 15)  # Images passées vues par l'IA : maintenant, ~0,25 s, ~0,5 s et 1 s avant
N_SCALARS = 4 * len(HISTORY_LAGS) + 3
OBS_SIZE = N_SCALARS + N_FEATURES


@dataclass
class SpeedConfig:
    # Règle de départ, figée ici : changer vitesse_visee.py ne doit pas changer un entraînement en cours.
    # 80 / 60 : aucune sortie en 5,6 min le 22/12/2026 (90 / 70 : une sortie)
    base_straight: float = 80.0
    base_turn: float = 60.0
    offset_scale: float = 30.0  # Une action de 1 = 30 km/h d'écart avec la règle
    min_offset: float = -30.0
    max_offset: float = 50.0  # Plafond : 30 jusqu'à la mise à jour 41 de la première longue session (HISTORIQUE, étape 20)
    min_target: float = 40.0
    max_target: float = 140.0
    decision_frames: int = 8  # ~0,53 s

    # Coût d'une sortie, en « décisions à 100 km/h ». À 30, rouler 10 km/h plus vite ne vaut le coup que si cela
    # provoque moins d'une sortie toutes les ~2,5 min
    exit_penalty: float = 30.0

    # Une sortie : les deux côtés hors route pendant ~1 s, ou un seul pendant ~2 s. Dans 53 min de conduite humaine,
    # ces seuils ne se déclenchent que 1 et 2 fois. La voiture a ensuite le droit de revenir seule.
    exit_both_frames: int = 15
    exit_one_frames: int = 30
    respawn_frames: int = 60  # ~4 s hors route : touche R (décision de Nathan du 22/12/2026)
    stuck_frames: int = 45  # ~3 s sans que l'image bouge
    grace_frames: int = 45  # Après R : 3 s pour démarrer et retrouver sa place, sans sortie comptée

    # Respawn et déblocage, mêmes valeurs que EnvConfig
    respawn_settle_s: float = 1.2
    respawn_retries: int = 3
    respawn_min_road: float = 0.8
    unstick_seconds: float = 15.0
    unstick_throttle: float = 1.0
    loop_short_steps: int = 15  # Décisions (~8 s) : épisode court, la voiture est peut-être coincée
    loop_episodes: int = 3


def load_speed_config(saved):
    """Réglages enregistrés avec un modèle. Les premiers n'avaient pas de plafond noté : il était de 30 km/h."""
    return SpeedConfig(**{"max_offset": 30.0, **saved})


@dataclass
class Reading:
    """Ce que le monde mesure à une image."""

    steering: float  # Direction de model.pth
    ahead: float  # Direction annoncée par model_virage.pth
    kmh: float | None  # Vitesse estimée à l'image
    road_left: float  # Part de route devant le côté gauche et le côté droit de la voiture
    road_right: float
    change: float | None = None  # Écart avec l'image précédente (voiture arrêtée ?)
    features: np.ndarray = field(default_factory=lambda: np.zeros(N_FEATURES, np.float32))


class SpeedEnv:
    def __init__(self, world, config=None):
        self.world = self.pad = world  # `pad` : nom attendu par les outils de rl/trainer.py (pause, déblocage)
        self.config = config or SpeedConfig()
        self.rule = TargetSpeedRule(self.config.base_straight, self.config.base_turn)
        self.offset = 0.0
        self.lag_count = 0
        self.on_frame = None  # Fonction appelée à chaque image : lecture du clavier, journal
        self.monitor = None  # Fenêtre de suivi en direct (rl/speed_dashboard.py)
        self._next_tick = 0.0
        self.history = deque(maxlen=max(HISTORY_LAGS) + 1)

    # ----- Jeu recouvert, pause -----

    def covered_by(self):
        return self.world.covered_by() if hasattr(self.world, "covered_by") else None

    def has_focus(self):
        return self.world.has_focus() if hasattr(self.world, "has_focus") else True

    def close(self):
        self.world.neutral()
        if hasattr(self.world, "close"):
            self.world.close()

    # ----- Une image -----

    def _wait_tick(self):
        self._next_tick += FRAME_TIME
        wait = self._next_tick - self.world.clock()
        if wait > 0:
            self.world.sleep(wait)
        else:
            self.lag_count += 1
            if wait < -FRAME_TIME:
                self._next_tick = self.world.clock()

    def _frame(self):
        """Attend l'image suivante, la mesure et choisit les pédales avec l'écart actuel."""
        self._wait_tick()
        r = self.world.read()
        gas, brake = self.rule.pedals(r.steering, r.ahead, r.kmh, self.offset,
                                      self.config.min_target, self.config.max_target)
        self.world.send(r.steering, gas, brake)
        speed = self.rule.speed if r.kmh is not None else 0.0  # Vitesse inconnue : pas de points
        self.history.append((speed / 100, r.steering, r.ahead, self.rule.target / 100))
        self.last = r
        if self.on_frame is not None:
            self.on_frame()
        return r, speed, gas, brake

    def observation(self):
        frames = [self.history[max(-1 - lag, -len(self.history))] for lag in HISTORY_LAGS]
        scalars = [v for frame in frames for v in frame]
        scalars += [self.offset / self.config.offset_scale, self.last.road_left, self.last.road_right]
        return np.concatenate([np.asarray(scalars, np.float32), self.last.features]).astype(np.float32)

    # ----- Interface -----

    def _is_on_road(self):
        good = 0
        for _ in range(4):
            self._wait_tick()
            r = self.world.read()
            good += min(r.road_left, r.road_right) >= self.config.respawn_min_road
        return good >= 3

    def reset(self):
        cfg = self.config
        self.world.neutral()
        for _ in range(cfg.respawn_retries):
            self.world.respawn()
            self.world.sleep(cfg.respawn_settle_s)
            self._next_tick = self.world.clock()
            if self._is_on_road():
                break
        else:
            self.world.neutral()
            raise RespawnError(f"La voiture n'est pas revenue sur la route après {cfg.respawn_retries} essais.")
        self.rule.reset()
        self.offset = 0.0
        self.history.clear()
        self.frames_since_respawn = 0
        self.one_off = self.both_off = self.still = 0
        self.exit_counted = False
        self._frame()
        return self.observation()

    def resume(self):
        """À appeler après un arrêt de quelques instants (apprentissage) : évite de compter un retard."""
        self._next_tick = self.world.clock()

    def unstick(self):
        """Déblocage : R, puis tout droit à fond, sans IA (même principe que DrivingEnv.unstick)."""
        self.world.neutral()
        self.world.respawn()
        self.world.sleep(self.config.respawn_settle_s)
        end = self.world.clock() + self.config.unstick_seconds
        while self.world.clock() < end:
            self.world.send(0.0, self.config.unstick_throttle, 0.0)
            self.world.sleep(FRAME_TIME)
        self.world.neutral()

    def step(self, action):
        """action : écart voulu (1 = offset_scale km/h). Retourne (observation, récompense, terminé, info)."""
        cfg = self.config
        self.offset = float(np.clip(action * cfg.offset_scale, cfg.min_offset, cfg.max_offset))
        progress, speeds, targets, brakes = 0.0, [], [], []
        exits, shown, reason = 0, 0, ""

        for _ in range(cfg.decision_frames):
            r, speed, gas, brake = self._frame()
            self.frames_since_respawn += 1
            speeds.append(speed)
            targets.append(self.rule.target)
            brakes.append(brake)

            left_off, right_off = r.road_left < 0.5, r.road_right < 0.5
            self.one_off = self.one_off + 1 if left_off or right_off else 0
            self.both_off = self.both_off + 1 if left_off and right_off else 0
            self.still = self.still + 1 if r.change is not None and r.change < STOPPED_CHANGE else 0
            if self.frames_since_respawn <= cfg.grace_frames:
                self.one_off = self.both_off = 0

            out = self.both_off >= cfg.exit_both_frames or self.one_off >= cfg.exit_one_frames
            if out and not self.exit_counted:
                exits += 1
                self.exit_counted = True  # Une seule punition par sortie, même si elle dure
            if self.one_off == 0:
                self.exit_counted = False
            # Pas de points hors route : l'herbe fausse aussi l'estimation de la vitesse
            points = speed / 100 if self.both_off == 0 and not self.exit_counted else 0.0
            progress += points

            if self.one_off >= cfg.respawn_frames:
                reason = "off_road"
            elif self.still >= cfg.stuck_frames:
                reason = "stuck"
                if not self.exit_counted:
                    exits += 1
            if self.monitor is not None:
                new = exits - shown
                self.monitor.frame(r, speed, self.rule.target, self.offset, gas, brake,
                                   points / cfg.decision_frames, cfg.exit_penalty * new, new, reason)
                shown = exits
            if reason:
                break

        reward = progress / cfg.decision_frames - cfg.exit_penalty * exits
        info = {"reason": reason, "exits": exits, "kmh": float(np.mean(speeds)), "target": float(np.mean(targets)),
                "brake": float(np.mean(brakes)), "offset": self.offset, "progress": progress / cfg.decision_frames,
                "frames": len(speeds), "steering": r.steering, "ahead": r.ahead, "road_left": r.road_left,
                "road_right": r.road_right}
        return self.observation(), reward, bool(reason), info
