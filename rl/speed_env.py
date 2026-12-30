"""RL de vitesse : l'IA choisit à quelle vitesse rouler, le volant reste celui de model.pth.

Toutes les `decision_frames` images (~1 s), l'IA choisit un ÉCART à la vitesse visée par la règle de
vitesse_visee.py : +10 veut dire « 10 km/h de plus que la règle ». La règle choisit ensuite les pédales, 15 fois
par seconde. Avec un écart de 0, on retrouve exactement la règle : c'est le point de départ de l'IA, et la
référence à battre.

Récompense d'une décision = distance parcourue sur la route (1 point = 100 km/h pendant ~0,5 s),
moins `exit_penalty` à chaque sortie de route longue ou voiture bloquée, moins 15 à 40 à chaque choc contre une
barrière, selon la vitesse perdue (rl/speed_shock.py). Mordre brièvement dans l'herbe ne coûte rien.

Avec `two_settings` (RL à deux réglages), une décision dure une PORTION de route : une ligne droite ou un virage entier.
L'IA garde un écart pour les lignes droites et un autre pour les virages. Un choc dans un virage se rattache ainsi à une
seule vitesse d'essai, au lieu d'un hasard retiré chaque seconde.

SpeedEnv ne connaît pas le jeu : il reçoit un « monde » (GameWorld dans rl/speed_game.py, ou ToyWorld dans
rl/speed_sim.py) qui offre read(), send(), neutral(), respawn(), clock() et sleep().
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from conducteur import split_pedals
from regle_vitesse import STOPPED_CHANGE
from vitesse_visee import MAX_SPEED_RISE, TargetSpeedRule

from .config import FRAME_TIME
from .env import RespawnError
from son_jeu import Contacts, SoundLost

from .speed_shock import RoadSpeed, ShockDetector

N_FEATURES = 100  # Description de la route : 50 valeurs internes de model.pth + 50 de model_virage.pth
HISTORY_LAGS = (0, 4, 8, 15)  # Images passées vues par l'IA : maintenant, ~0,25 s, ~0,5 s et 1 s avant
N_SCALARS = 4 * len(HISTORY_LAGS) + 3
OBS_SIZE = N_SCALARS + N_FEATURES
N_EXTRA = 3  # Deux réglages : est-on en virage (0 ou 1), écart en ligne droite, écart en virage
POINT_FRAMES = 8  # 1 point = 100 km/h pendant 8 images (~0,5 s), quelle que soit la durée des décisions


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
    decision_frames: int = 16  # ~1,07 s ; 8 lors de la première longue session : la voiture n'avait pas le temps de réagir

    # RL à deux réglages. La règle donne la force du virage, de 0 (vitesse de ligne droite) à 1 (vitesse de virage serré)
    two_settings: bool = False
    turn_enter: float = 0.5  # Force à partir de laquelle un virage commence, et sous laquelle il finit
    turn_leave: float = 0.25
    straight_frames: int = 30  # ~2 s au plus par décision en ligne droite, ~4 s en virage
    turn_frames: int = 60
    min_frames: int = 8  # Un virage dure au moins ~0,5 s : une annonce qui clignote ne coupe pas la décision

    # Modèles supervisés utilisés, enregistrés avec l'IA : elle doit conduire avec ceux de son entraînement
    steering_model: str = "model.pth"
    far_model: str = ""  # model_virage_loin.pth : annonce jusqu'à 1,5 s
    # Frein fort (Nathan freine à 1,0 ; la règle, le plus souvent vers 0,5). À 1,0, relâché à 2 km/h de trop, la voiture
    # descendait ~5 km/h sous la vitesse visée : le frein agit encore un peu après (HISTORIQUE, étape 25)
    strong_brake: bool = False
    strong_brake_force: float = 0.8
    strong_brake_over: float = 7.0  # km/h de trop pour commencer à freiner...
    strong_brake_until: float = 5.0  # ... et pour relâcher

    # Coût d'une sortie, en points (1 = 100 km/h pendant ~0,5 s). À 30, rouler 10 km/h plus vite ne vaut le coup que si cela
    # provoque moins d'une sortie toutes les ~2,5 min
    exit_penalty: float = 30.0

    # Choc contre une barrière : 15 points jusqu'à `shock_min_loss` km/h perdus, 40 à partir de `shock_max_loss`.
    # Compté dès `shock_share` de la vitesse perdue, entre `shock_floor` et `shock_min_loss` km/h.
    # Seuil vérifié dans le jeu le 23/12/2026 : 7 des 8 chocs signalés avec F9, une alerte en trop.
    shock_rules: int = 2  # Version de rl/speed_shock.py : une session ne reprend pas avec une autre version
    shock_share: float = 0.12
    shock_floor: float = 7.0
    shock_min_loss: float = 12.0
    shock_max_loss: float = 50.0
    shock_min_penalty: float = 15.0  # 0 : chocs non punis (première longue session)
    shock_max_penalty: float = 40.0

    # Une sortie : les deux côtés hors route pendant ~2 s, ou un seul pendant ~3 s. À 1 et 2 s, de
    # petits chocs et de simples passages dans l'herbe étaient punis comme des sorties (23/12/2026).
    # La voiture a ensuite le droit de revenir seule.
    exit_both_frames: int = 30
    exit_one_frames: int = 45
    respawn_frames: int = 60  # ~4 s hors route : touche R (décision de Nathan du 22/12/2026)
    stuck_frames: int = 45  # ~3 s sans que l'image bouge
    grace_frames: int = 45  # Après R : 3 s pour démarrer et retrouver sa place, sans sortie comptée

    # Contacts entendus (son_jeu.py), quand le son du jeu est écouté : ils remplacent alors les chocs devinés à la vitesse
    sound_scrape: float = 2.0
    sound_shock: float = 10.0
    sound_hard: float = 15.0

    # Respawn et déblocage, mêmes valeurs que EnvConfig
    respawn_settle_s: float = 1.2
    respawn_retries: int = 3
    respawn_min_road: float = 0.8
    unstick_seconds: float = 15.0
    unstick_throttle: float = 1.0
    loop_short_steps: int = 8  # Décisions (~8 s) : épisode court, la voiture est peut-être coincée
    loop_episodes: int = 3


def load_speed_config(saved):
    """Réglages enregistrés avec un modèle. Les premiers n'avaient ni plafond noté (30 km/h), ni punition des chocs."""
    return SpeedConfig(**{"max_offset": 30.0, "shock_min_penalty": 0.0, "shock_max_penalty": 0.0, **saved})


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
    position: float | None = 0.0  # Place sur la route : 0 = milieu, -1 / +1 = bords, None = route non vue
    pedals: float | None = None  # Conducteur complet (conducteur.py) : -1 = frein à fond, 1 = accélérateur à fond. None : la règle décide


class SpeedEnv:
    def __init__(self, world, config=None):
        self.world = self.pad = world  # `pad` : nom attendu par les outils de rl/trainer.py (pause, déblocage)
        self.config = config or SpeedConfig()
        self.rule = TargetSpeedRule(self.config.base_straight, self.config.base_turn)
        self.shocks = ShockDetector(self.config.shock_share, self.config.shock_floor, self.config.shock_min_loss)
        self.sound = None  # son_jeu.GameSound : les chocs sont alors entendus, et non plus devinés à la vitesse
        self.contacts = Contacts(self.config.sound_scrape, self.config.sound_shock, self.config.sound_hard)
        self.road_speed = RoadSpeed()
        self.raw_speed, self.pedals = None, (0.0, 0.0)
        self.correction = 0.0  # Ajoutée au volant par le RL du volant (rl/steer_env.py) ; toujours 0 ici
        self.offset = 0.0
        self.offsets, self.in_turn = [0.0, 0.0], False  # Écarts gardés : ligne droite, virage
        self.braking = False  # Frein fort en cours
        self.lag_count = 0
        self.on_frame = None  # Fonction appelée à chaque image : lecture du clavier, journal
        self.trace = None  # Fonction qui reçoit les mesures de chaque image (journal détaillé de play_rl_vitesse.py)
        self.monitor = None  # Fenêtre de suivi en direct (rl/speed_dashboard.py)
        self._next_tick = 0.0
        self.history = deque(maxlen=max(HISTORY_LAGS) + 1)

    # ----- Jeu recouvert, pause -----

    def covered_by(self):
        return self.world.covered_by() if hasattr(self.world, "covered_by") else None

    def has_focus(self):
        return self.world.has_focus() if hasattr(self.world, "has_focus") else True

    def take_focus(self):
        if hasattr(self.world, "take_focus"):
            self.world.take_focus()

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
        if self.config.two_settings:  # Passage progressif d'un écart à l'autre, comme la vitesse de la règle
            straight, turn = self.offsets
            self.offset = straight + self._turn_strength() * (turn - straight)
        # Vitesse brute, sans les hausses impossibles : pour les chocs et le journal. Vitesse fiable : pour conduire
        if r.kmh is None or self.raw_speed is None:
            self.raw_speed = r.kmh
        else:
            self.raw_speed = min(r.kmh, self.raw_speed + MAX_SPEED_RISE * FRAME_TIME)
        kmh = self.road_speed.step(self.raw_speed, *self.pedals, min(r.road_left, r.road_right) < 0.5)
        gas, brake = self.rule.pedals(r.steering, r.ahead, kmh, self.offset,
                                      self.config.min_target, self.config.max_target)
        if self.config.strong_brake and kmh is not None:
            limit = self.config.strong_brake_until if self.braking else self.config.strong_brake_over
            self.braking = self.rule.speed - self.rule.target > limit
            if self.braking:
                gas, brake = 0.0, self.config.strong_brake_force
            elif brake:  # Entre les deux seuils : on lève seulement le pied
                gas, brake = 0.0, 0.0
        if r.pedals is not None:
            self.braking = False
            gas, brake = split_pedals(r.pedals, kmh)
        self.pedals = (gas, brake)
        self.world.send(self._steer(r), gas, brake)
        speed = self.rule.speed if r.kmh is not None else 0.0  # Vitesse inconnue : pas de points
        self.history.append((speed / 100, r.steering, r.ahead, self.rule.target / 100))
        self.last = r
        if self.on_frame is not None:
            self.on_frame()
        return r, speed, gas, brake

    def _steer(self, r):
        return r.steering

    def _turn_strength(self):
        return (self.rule.straight - self.rule.base) / (self.rule.straight - self.rule.turn)

    @property
    def obs_size(self):
        return OBS_SIZE + N_EXTRA * self.config.two_settings

    def observation(self):
        frames = [self.history[max(-1 - lag, -len(self.history))] for lag in HISTORY_LAGS]
        scalars = [v for frame in frames for v in frame]
        scalars += [self.offset / self.config.offset_scale, self.last.road_left, self.last.road_right]
        extra = [self.in_turn, *(o / self.config.offset_scale for o in self.offsets)] if self.config.two_settings else []
        return np.concatenate([np.asarray(scalars, np.float32), self.last.features, extra]).astype(np.float32)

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
        self.shocks.reset()
        self.contacts.reset()
        if self.sound is not None:
            self.sound.take()  # Oublie les bruits d'avant
        self.road_speed.reset()
        self.raw_speed, self.pedals = None, (0.0, 0.0)
        self.offset = 0.0
        self.offsets, self.in_turn = [0.0, 0.0], False
        self.braking = False
        self.history.clear()
        self.frames_since_respawn = 0
        self.one_off = self.both_off = self.still = 0
        self.exit_counted = False
        self.since_shock, self.since_exit, self.last_shock_penalty = 10**6, 10**6, 0.0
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

    def shock_penalty(self, lost):
        cfg = self.config
        part = min(max((lost - cfg.shock_min_loss) / (cfg.shock_max_loss - cfg.shock_min_loss), 0.0), 1.0)
        return cfg.shock_min_penalty + part * (cfg.shock_max_penalty - cfg.shock_min_penalty)

    def step(self, action):
        """action : écart voulu (1 = offset_scale km/h). Retourne (observation, récompense, terminé, info)."""
        cfg = self.config
        self.offset = float(np.clip(action * cfg.offset_scale, cfg.min_offset, cfg.max_offset))
        chosen, turn, frames = self.offset, self.in_turn, cfg.decision_frames
        if cfg.two_settings:
            self.offsets[turn] = chosen
            frames = cfg.turn_frames if turn else cfg.straight_frames
        progress, speeds, targets, brakes = 0.0, [], [], []
        exits, shocks, shock_loss, penalty, reason = 0, 0, 0.0, 0.0, ""
        contacts, loudest = 0, 0.0

        for frame in range(1, frames + 1):
            r, speed, gas, brake = self._frame()
            self.frames_since_respawn += 1
            new_exits, lost_points = 0, 0.0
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
            lost = self.shocks.step(self.raw_speed, gas, brake, left_off or right_off)
            heard, alert = np.nan, lost
            if self.sound is not None:
                heard = self.sound.take()
                if np.isnan(heard):
                    raise SoundLost(f"Le son du jeu n'est plus écouté : {self.sound.error}")
                loudest = max(loudest, heard)
                extra, contact, shock = self.contacts.step(heard)
                contacts += contact
                shocks += shock
                alert = heard if shock else 0.0
                if extra:
                    paid = cfg.exit_penalty if self.since_exit <= cfg.respawn_frames else 0.0
                    total = self.contacts.price(self.contacts.peak)
                    lost_points += max(0.0, total - paid) - max(0.0, total - extra - paid)
                    self.since_shock = 0
            elif lost and self.frames_since_respawn > cfg.grace_frames:
                shocks += 1
                shock_loss = max(shock_loss, lost)
                # Sortie déjà payée pendant le même accident : seulement le complément
                paid = cfg.exit_penalty if self.since_exit <= cfg.respawn_frames else 0.0
                lost_points += max(0.0, self.shock_penalty(lost) - paid)
                self.since_shock = 0
            self.since_shock += 1
            self.since_exit += 1

            if out and not self.exit_counted:
                new_exits += 1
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
                    new_exits += 1
            exits += new_exits
            # Un choc qui finit en sortie ou en blocage : on ne paie que le complément, pas deux fois
            recent = self.last_shock_penalty if self.since_shock <= cfg.respawn_frames + cfg.stuck_frames else 0.0
            if lost_points:
                self.last_shock_penalty = lost_points if self.sound is None else self.contacts.price(self.contacts.peak)
            if new_exits:
                self.since_exit = 0
                lost_points += max(0.0, cfg.exit_penalty * new_exits - max(recent, lost_points))
                self.last_shock_penalty = 0.0
            penalty += lost_points
            if self.trace is not None:
                self.trace((self.raw_speed or 0.0, self.rule.target, gas, brake, r.steering, r.ahead, r.road_left, r.road_right, lost,
                            new_exits, self.correction, np.nan if r.position is None else r.position, heard))
            if self.monitor is not None:
                self.monitor.frame(r, speed, self.rule.target, self.offset, gas, brake,
                                   points / POINT_FRAMES, lost_points, new_exits, reason, alert)
            if reason:
                break
            if cfg.two_settings:
                strength = self._turn_strength()
                self.in_turn = bool(strength > cfg.turn_leave if turn else strength >= cfg.turn_enter)
                if self.in_turn != turn and (not turn or frame >= cfg.min_frames):
                    break  # Nouvelle portion de route : l'IA choisit de nouveau
                self.in_turn = turn

        reward = progress / POINT_FRAMES - penalty
        info = {"reason": reason, "exits": exits, "shocks": shocks, "contacts": contacts, "loudest": loudest, "shock_loss": shock_loss, "penalty": penalty,
                "kmh": float(np.mean(speeds)), "target": float(np.mean(targets)),
                "brake": float(np.mean(brakes)), "offset": chosen, "turn": int(turn), "progress": progress / POINT_FRAMES,
                "frames": len(speeds), "steering": r.steering, "ahead": r.ahead, "road_left": r.road_left,
                "road_right": r.road_right}
        return self.observation(), reward, bool(reason), info
