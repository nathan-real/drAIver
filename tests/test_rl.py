"""Tests du module RL. Lancer depuis la racine du projet :

    uv run python tests/test_rl.py        (ou : uv run pytest tests/test_rl.py)

Ils n'ont besoin ni du jeu ni de la manette : les tests de bout en bout utilisent le
simulateur rl/sim.py. Les tests qui dépendent de model.pth ou de la capture de référence
(settings/) sont ignorés si ces fichiers sont absents.
"""

import dataclasses
import glob
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rl.calibration import Calibration, fit_road_color  # noqa: E402
from rl.config import EnvConfig, PPOConfig, RewardConfig, VisionConfig  # noqa: E402
from rl.env import DrivingEnv, FrameStack, RespawnError, action_to_controls, resolve_pedals, to_model_frame  # noqa: E402
from rl.policy import ActorCritic, build_policy, load_policy, save_policy  # noqa: E402
from rl.ppo import PPO, RolloutBuffer  # noqa: E402
from rl.reward import RewardTracker  # noqa: E402
from rl.sim import SimGame, expert_action  # noqa: E402
from rl.trainer import train  # noqa: E402
from rl.vision import RoadAnalyzer, SpeedReading, VisionResult  # noqa: E402


class Skip(Exception):
    pass


def reference_screenshot():
    # Capture du jeu en caméra capot, dans la fenêtre fixe 1280 × 720 (19/12/2026)
    files = sorted(glob.glob(os.path.join(ROOT, "settings", "capture_capot_*.png")))
    if not files:
        raise Skip("capture de référence absente")
    image = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
    height, width = image.shape[:2]
    return cv2.cvtColor(image[height - int(width * 9 / 16) :, :], cv2.COLOR_BGRA2BGR)


def make_env(seed=0, calibration=None, env_config=None, game=None):
    game = game or SimGame(seed=seed)
    env = DrivingEnv(game, game, RoadAnalyzer(calibration), RewardTracker(), env_config or EnvConfig(),
                     clock=game.clock, sleep=game.sleep)
    return game, env


def fake_vision(**changes):
    base = dict(road_left=1.0, road_right=1.0, road_score=1.0, road_factor=1.0, off_road=False,
                speed_units=5.0, speed=0.6, flow_pixels=500)
    base.update(changes)
    return VisionResult(**base)


# ---------------------------------------------------------------- transfert du modèle supervisé

def test_actor_starts_identical_to_supervised_model():
    from model import SteeringNet
    from processing import process_frame

    if not os.path.exists("model.pth"):
        raise Skip("model.pth absent")
    supervised = SteeringNet()
    supervised.load_state_dict(torch.load("model.pth", map_location="cpu"))
    supervised.eval()
    policy = build_policy("model.pth", n_stack=4).eval()

    rng = np.random.default_rng(0)
    frame = reference_screenshot()
    current = to_model_frame(frame)
    # Trois images passées aléatoires : l'acteur ne doit PAS en tenir compte au départ
    stack = FrameStack(4)
    stack.reset(rng.integers(0, 256, current.shape, dtype=np.uint8))
    stack.push(rng.integers(0, 256, current.shape, dtype=np.uint8))
    stack.push(rng.integers(0, 256, current.shape, dtype=np.uint8))
    stack.push(current)

    with torch.no_grad():
        expected = supervised(torch.from_numpy(process_frame(cv2.resize(frame, (128, 72)))).permute(2, 0, 1)[None]).item()
        mean = policy.mean_action(torch.from_numpy(stack.get())[None])[0]
    assert abs(mean[0].item() - expected) < 1e-6, (mean[0].item(), expected)
    assert abs(mean[1].item() - 0.4) < 1e-5 and abs(mean[2].item() - 0.02) < 1e-5

    # Mode « toujours à fond » : même direction, une seule pédale (le frein), presque nulle
    full = build_policy("model.pth", n_stack=4, full_throttle=True).eval()
    with torch.no_grad():
        mean = full.mean_action(torch.from_numpy(stack.get())[None])[0]
    assert full.ACTION_DIM == 2 and mean.shape == (2,)
    assert abs(mean[0].item() - expected) < 1e-6 and abs(mean[1].item() - PPOConfig().brake_start_prob) < 1e-5


def test_uint8_round_trip_is_exact():
    from processing import process_frame

    frame = reference_screenshot()
    reference = process_frame(cv2.resize(frame, (128, 72), interpolation=cv2.INTER_LINEAR))
    restored = torch.from_numpy(to_model_frame(frame)).float() / 255.0
    assert np.array_equal(reference, restored.numpy())


def test_policy_save_and_load():
    policy = ActorCritic(n_stack=3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "p.pth")
        save_policy(policy, path)
        loaded = load_policy(path)
    x = torch.randint(0, 256, (2, 9, 27, 128), dtype=torch.uint8)
    assert torch.allclose(policy.eval().mean_action(x), loaded.mean_action(x))

    full = ActorCritic(n_stack=3, init_std=(0.1,), full_throttle=True)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "p.pth")
        save_policy(full, path)
        loaded = load_policy(path)
    assert loaded.full_throttle and loaded.ACTION_DIM == 2
    assert torch.allclose(full.eval().mean_action(x), loaded.mean_action(x))


# ---------------------------------------------------------------- piles d'images

def test_frame_stack_order_and_stride():
    stack = FrameStack(n_stack=3, stride=2)
    frames = [np.full((27, 128, 3), i, np.uint8) for i in range(6)]
    stack.reset(frames[0])
    for frame in frames[1:]:
        stack.push(frame)
    out = stack.get()
    assert out.shape == (9, 27, 128)
    # Du plus ancien au plus récent : images 1, 3, 5
    assert [int(out[i * 3, 0, 0]) for i in range(3)] == [1, 3, 5]


def test_resolve_pedals():
    assert resolve_pedals(0.6, 0.2) == (0.6, 0.0)
    assert resolve_pedals(0.1, 0.5) == (0.0, 0.5)


def test_full_throttle_pedals():
    config = dataclasses.replace(EnvConfig(), max_throttle=0.6, brake_force=0.9)
    assert action_to_controls((0.3, 0.0), config) == (0.3, 0.6, 0.0)  # Pas de frein : à fond
    assert action_to_controls((-0.2, 1.0), config) == (-0.2, 0.0, 0.9)  # Frein fort : accélérateur relâché
    assert action_to_controls((0.1, 0.6, 0.2), config) == (0.1, 0.6, 0.0)  # Ancien mode inchangé
    policy = ActorCritic(n_stack=2, init_std=(0.1,), full_throttle=True)
    assert policy.to_env_action(torch.tensor([[-1.5, 1.0, 0.0]])).tolist() == [[-1.0, 1.0]]
    old = ActorCritic(n_stack=2)
    assert old.to_env_action(torch.tensor([[-1.5, -0.25, 2.0]])).tolist() == [[-1.0, 0.0, 1.0]]


# ---------------------------------------------------------------- vision

def test_vision_on_reference_screenshot():
    result = RoadAnalyzer().analyze(cv2.resize(reference_screenshot(), (320, 180), interpolation=cv2.INTER_AREA), 0.0)
    assert not result.off_road and result.road_score > 0.9


def test_barriers_are_not_mistaken_for_road():
    # Glissière et muret sont gris comme la route (captures de Nathan, 22/12/2026). Avant la règle du plus
    # large morceau, la voiture contre la glissière était jugée « sur la route »
    calibration = Calibration(road_a=128.4, road_b=136.3, l_min=57.5, l_max=159.0)  # Celle du jeu, le 22/12
    for name in ("capture_contre_glissiere_2026-12-22.png", "capture_contre_muret_2026-12-22.png"):
        image = cv2.imread(os.path.join(ROOT, "settings", name))
        if image is None:
            raise Skip(f"{name} absente")
        frame = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        results = [RoadAnalyzer(calibration, keep_masks=keep).analyze(frame, 0.0) for keep in (False, True)]
        assert all(r.off_road and r.road_right < 0.1 for r in results), (name, results[0].road_right)


def test_keep_widest_run():
    from rl.vision import keep_widest_run

    mask = np.array([[1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0], [0] * 12], np.uint8)
    kept = keep_widest_run(mask, gap_max=1)  # Trou d'un pixel comblé, petit morceau isolé retiré
    assert kept[0].tolist() == [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] and not kept[1].any()


def test_vision_detects_leaving_the_road_in_sim():
    analyzer = RoadAnalyzer()
    scores = {}
    for offset in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        game = SimGame()
        game.place(s=20, offset=offset, speed=10)
        scores[offset] = analyzer.analyze(game.grab(), 0.0)
    assert not scores[0.0].off_road and not scores[1.0].off_road
    assert scores[3.0].off_road and scores[5.0].off_road


def test_speed_estimate_increases_with_real_speed():
    analyzer = RoadAnalyzer()
    estimates = []
    speeds = (0, 4, 8, 12, 16)
    for speed in speeds:
        game = SimGame()
        game.place(s=60, speed=speed)
        analyzer.reset()
        values = []
        for _ in range(8):
            game.v, game.x, game.psi = speed, 0.0, 0.0
            game.advance(1 / 15)
            values.append(analyzer.analyze(game.grab(), game.clock()).speed_units)
        estimates.append(np.median(values[2:]))
    assert all(b > a for a, b in zip(estimates, estimates[1:])), estimates
    assert np.corrcoef(speeds, estimates)[0, 1] > 0.99
    assert estimates[0] < 0.2  # À l'arrêt : bruit négligeable


def test_analyzer_uses_speed_from_background_meter():
    # Dans le vrai jeu, la vitesse vient du compteur en tâche de fond, pas de l'image analysée
    analyzer = RoadAnalyzer(Calibration(speed_floor=1.0, speed_ref=11.0))
    frame = SimGame().grab()
    result = analyzer.analyze(frame, 0.0, SpeedReading(units=6.0, flow_pixels=500))
    assert abs(result.speed - 0.5) < 1e-6 and result.speed_units == 6.0 and result.flow_pixels == 500


def test_speed_meter_measures_in_background():
    from rl.windows_io import SpeedMeter

    class MovingSim:
        """Source de capture : le simulateur avance au rythme du temps réel, à vitesse fixe."""

        def __init__(self, speed):
            self.game, self.speed, self.last = SimGame(), speed, None

        def grab(self):
            now = time.perf_counter()
            if self.last is not None:
                self.game.v, self.game.x, self.game.psi = self.speed, 0.0, 0.0
                self.game.advance(now - self.last)
            self.last = now
            time.sleep(0.005)  # ~150 captures/s au plus
            return self.game.grab()

    readings = {}
    for speed in (0.0, 10.0):
        meter = SpeedMeter(source_factory=lambda s=speed: MovingSim(s))
        time.sleep(0.8)
        readings[speed] = meter.reading()
        captures_per_s, measures_per_s = meter.rates()
        frame = meter.grab()
        meter.close()
        assert frame.shape == (180, 320, 3) and captures_per_s > 20 and measures_per_s > 20
    assert readings[0.0].units < 0.3 < readings[10.0].units, readings


# ---------------------------------------------------------------- récompenses

def test_reward_signs():
    tracker = RewardTracker()
    for _ in range(25):  # On sort de la période de grâce
        tracker.step(fake_vision())
    fast = tracker.step(fake_vision(speed=0.9)).value
    medium = tracker.step(fake_vision(speed=0.5)).value
    slow = tracker.step(fake_vision(speed=0.05)).value
    off = tracker.step(fake_vision(off_road=True, road_score=0.0, road_factor=0.0)).value
    assert fast > medium > 0 > slow
    assert off < 0 < medium


def test_reward_rewards_speed_only_on_the_road():
    tracker = RewardTracker()
    edge = tracker.step(fake_vision(speed=1.0, road_factor=0.0, road_score=0.5)).parts["speed"]
    good = tracker.step(fake_vision(speed=1.0, road_factor=1.0)).parts["speed"]
    assert edge == 0.0 and good > 0.9


def test_full_throttle_reward_pays_for_road_and_charges_for_brake():
    config = RewardConfig()
    tracker = RewardTracker(config)
    for _ in range(config.grace_frames):
        tracker.step(fake_vision(), brake=0.0)
    cruise = tracker.step(fake_vision(speed=0.2), brake=0.0)
    braking = tracker.step(fake_vision(speed=0.2), brake=0.5)
    edge = tracker.step(fake_vision(road_factor=0.0, road_score=0.6), brake=0.0)
    off = tracker.step(fake_vision(off_road=True, road_factor=0.0, road_score=0.0), brake=0.0)
    # La vitesse mesurée ne compte pas : ni récompense de vitesse, ni malus de lenteur
    assert cruise.value == config.road_weight and "speed" not in cruise.parts and "slow" not in cruise.parts
    assert abs(braking.value - (config.road_weight - 0.5 * config.brake_weight)) < 1e-9
    assert edge.value == 0.0 and off.value < 0 < braking.value + config.brake_weight


def test_stopped_car_earns_no_road_points():
    # Voiture bloquée (ex. sur un pont, ou jeu qui ne lit plus la manette) : pas de points gratuits
    config = RewardConfig()
    tracker = RewardTracker(config)
    stopped = tracker.step(fake_vision(speed=0.0), brake=0.0)
    assert stopped.parts["road"] == 0.0 and stopped.value <= 0.0


def test_reward_episode_endings():
    config = RewardConfig()
    tracker = RewardTracker(config)
    one_wheel = dict(off_road=True, road_left=1.0, road_right=0.2, road_score=0.2, road_factor=0.0)
    both = dict(off_road=True, road_left=0.1, road_right=0.0, road_score=0.0, road_factor=0.0)

    # Juste après un respawn : pas de fin d'épisode pour sortie de route, mais la punition reste
    results = [tracker.step(fake_vision(**both)) for _ in range(config.respawn_grace_frames)]
    assert not any(r.terminated for r in results) and all(r.value < 0 for r in results)

    def after_grace():
        tracker.reset()
        for _ in range(config.respawn_grace_frames):
            tracker.step(fake_vision())

    after_grace()  # Une roue dans l'herbe : fin seulement après offroad_max_frames images
    for _ in range(config.offroad_max_frames - 1):
        assert not tracker.step(fake_vision(**one_wheel)).terminated
    result = tracker.step(fake_vision(**one_wheel))
    assert result.terminated and result.reason == "off_road" and result.parts["terminal"] == -config.offroad_end

    after_grace()  # Les deux côtés dans l'herbe : fin après offroad_both_max_frames images
    for _ in range(config.offroad_both_max_frames - 1):
        assert not tracker.step(fake_vision(**both)).terminated
    assert tracker.step(fake_vision(**both)).reason == "off_road"
    # Au moins 3 s pour revenir : 9 clips de récupération sur 10 durent moins de 2,8 s
    assert min(config.offroad_both_max_frames, config.offroad_max_frames) >= 45

    after_grace()  # Un événement isolé ne termine pas l'épisode
    tracker.step(fake_vision(**both))
    assert not tracker.step(fake_vision()).terminated

    tracker.reset()
    results = [tracker.step(fake_vision(speed=0.0)) for _ in range(config.grace_frames + config.stuck_frames)]
    assert results[-1].reason == "stuck"
    assert not any(r.reason for r in results[: config.grace_frames])  # Pas de verdict pendant la grâce


# ---------------------------------------------------------------- environnement

def test_env_expert_drives_a_full_episode_without_termination():
    game, env = make_env(calibration=Calibration(speed_ref=8.0), env_config=EnvConfig(max_episode_steps=250))
    obs = env.reset()
    assert obs.shape == (12, 27, 128) and obs.dtype == np.uint8
    total, truncated, terminated = 0.0, False, False
    for _ in range(250):
        obs, reward, terminated, truncated, info = env.step(expert_action(game, 14.0))
        total += reward
        if terminated or truncated:
            break
    assert truncated and not terminated, info
    assert total / 250 > 0.3


def test_env_reset_recovers_after_leaving_the_road():
    game, env = make_env()
    env.reset()
    game.place(s=game.s, offset=6.0, heading=0.5, speed=8)  # Voiture dans l'herbe
    obs = env.reset()
    assert abs(game.x) < 0.1 and game.respawn_count >= 2
    assert obs.shape == (12, 27, 128)


def test_env_raises_when_respawn_never_works():
    class BrokenRespawn(SimGame):
        def respawn(self):
            self.respawn_count += 1  # Ne fait rien

    game = BrokenRespawn()
    game.place(s=10, offset=6.0)
    _, env = make_env(game=game)
    try:
        env.reset()
    except RespawnError:
        assert game.respawn_count == EnvConfig().respawn_retries
        return
    raise AssertionError("RespawnError attendue")


# ---------------------------------------------------------------- PPO

def test_gae_matches_reference_computation():
    buffer = RolloutBuffer(5, (1,), 1)
    rewards, values, dones = [1.0, 0.5, -1.0, 2.0, 0.3], [0.2, 0.4, 0.1, 0.6, 0.5], [0, 0, 1, 0, 0]
    for r, v, d in zip(rewards, values, dones):
        buffer.add(np.zeros(1, np.uint8), np.zeros(1), 0.0, v, r, d)
    gamma, lam, last_value = 0.9, 0.8, 0.7
    buffer.compute_advantages(last_value, gamma, lam)

    expected = np.zeros(5)
    for t in range(5):  # Définition directe : somme des deltas pondérés, coupée à la fin d'épisode
        total, weight = 0.0, 1.0
        for k in range(t, 5):
            next_value = last_value if k == 4 else values[k + 1]
            delta = rewards[k] + gamma * next_value * (1 - dones[k]) - values[k]
            total += weight * delta
            if dones[k]:
                break
            weight *= gamma * lam
        expected[t] = total
    assert np.allclose(buffer.advantages, expected, atol=1e-5)
    assert np.allclose(buffer.returns, expected + np.array(values), atol=1e-5)


class ToyPolicy(torch.nn.Module):
    """Politique minuscule pour tester PPO seul : trouver a = cible, où la cible est lue dans l'observation."""

    ACTION_DIM = 1

    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        self.critic = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        self.log_std = torch.nn.Parameter(torch.tensor([np.log(0.3)], dtype=torch.float32))

    def _x(self, obs):
        return obs.float() / 127.5 - 1.0

    def distribution(self, obs):
        return torch.distributions.Normal(self.actor(self._x(obs)), self.log_std.exp())

    def act(self, obs):
        with torch.no_grad():
            dist = self.distribution(obs)
            raw = dist.sample()
            return raw, dist.log_prob(raw).sum(-1), self.value(obs)

    def evaluate(self, obs, raw):
        dist = self.distribution(obs)
        return dist.log_prob(raw).sum(-1), dist.entropy().sum(-1), self.value(obs)

    def value(self, obs):
        return self.critic(self._x(obs)).squeeze(-1)

    def actor_parameters(self):
        return list(self.actor.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.critic.parameters())


def test_ppo_learns_a_simple_task():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    policy = ToyPolicy()
    config = dataclasses.replace(PPOConfig(), minibatch_size=128, epochs=6, actor_lr=3e-3, critic_lr=3e-3, gamma=0.0)
    ppo = PPO(policy, config)

    def collect_batch(n=512):
        buffer = RolloutBuffer(n, (1,), 1)
        errors = []
        for _ in range(n):
            obs = rng.integers(0, 256, (1,), dtype=np.uint8)
            raw, log_prob, value = policy.act(torch.from_numpy(obs)[None])
            target = obs[0] / 127.5 - 1.0
            reward = -float((raw.item() - target) ** 2)
            errors.append(-reward)
            buffer.add(obs, raw[0].numpy(), log_prob.item(), value.item(), reward, True)
        buffer.compute_advantages(0.0, config.gamma, config.gae_lambda)
        return buffer, float(np.mean(errors))

    first_error = None
    for _ in range(60):
        buffer, error = collect_batch()
        first_error = first_error if first_error is not None else error
        ppo.update(buffer)
    _, final_error = collect_batch(2048)
    assert first_error > 0.3 and final_error < 0.05, (first_error, final_error)


def test_critic_warmup_leaves_actor_untouched():
    torch.manual_seed(0)
    policy = ActorCritic(n_stack=2)
    config = dataclasses.replace(PPOConfig(), minibatch_size=16, epochs=1)
    ppo = PPO(policy, config)
    buffer = RolloutBuffer(32, (6, 27, 128), 3)
    rng = np.random.default_rng(0)
    for _ in range(32):
        obs = rng.integers(0, 256, (6, 27, 128), dtype=np.uint8)
        raw, log_prob, value = policy.act(torch.from_numpy(obs)[None])
        buffer.add(obs, raw[0].numpy(), log_prob.item(), value.item(), float(rng.normal()), False)
    buffer.compute_advantages(0.0, 0.99, 0.95)

    actor_before = [p.detach().clone() for p in policy.actor_parameters()]
    critic_before = [p.detach().clone() for p in policy.critic_parameters()]
    ppo.update(buffer, actor_enabled=False)
    assert all(torch.equal(a, b) for a, b in zip(actor_before, policy.actor_parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(critic_before, policy.critic_parameters()))
    ppo.update(buffer, actor_enabled=True)
    assert not all(torch.equal(a, b) for a, b in zip(actor_before, policy.actor_parameters()))


# ---------------------------------------------------------------- entraînement complet (simulateur)

def test_training_loop_runs_and_saves_in_simulator():
    torch.manual_seed(0)
    game, env = make_env(seed=2)
    config = dataclasses.replace(PPOConfig(), rollout_steps=96, minibatch_size=48, epochs=1, critic_warmup_updates=1)
    policy = build_policy("model.pth" if os.path.exists("model.pth") else None, config, n_stack=4)
    steering_head_before = policy.actor_head[5].weight.detach().clone()
    with tempfile.TemporaryDirectory() as folder:
        rows = train(env, policy, config, run_dir=folder, best_model_path=os.path.join(folder, "best.pth"),
                     n_updates=2, log=lambda *args: None)
        files = set(os.listdir(folder))
        assert {"log.csv", "latest.pt", "progress.png", "best.pth"} <= files, files
        assert len(rows) == 2 and rows[0]["actor_trained"] == 0 and rows[1]["actor_trained"] == 1
        assert all(np.isfinite(r["value_loss"]) and np.isfinite(r["policy_loss"]) for r in rows)
        reloaded = load_policy(os.path.join(folder, "best.pth"))
        assert reloaded.n_stack == 4
    assert not torch.equal(steering_head_before, policy.actor_head[5].weight)  # L'acteur a bien appris à la maj 2


def test_brake_hold_keeps_braking_for_the_chosen_time():
    from rl.policy import BrakeHold

    hold, braking, starts = BrakeHold(hold_frames=4), [], 0
    for frame in range(10):
        brake = hold.active or frame in (2, 6)  # Décisions de freiner aux images 2 et 6
        starts += hold.update(brake)
        braking.append(int(brake))
    assert braking == [0, 0, 1, 1, 1, 1, 1, 1, 1, 1] and starts == 2
    hold.reset()
    assert not hold.active


def test_held_brake_is_not_a_decision_for_ppo():
    torch.manual_seed(0)
    policy = ActorCritic(n_stack=2, init_std=(0.1,), full_throttle=True)
    x = torch.randint(0, 256, (1, 6, 27, 128), dtype=torch.uint8)
    raw, log_prob, _ = policy.act(x, held_brake=True)
    assert raw[0, 1:].tolist() == [1.0, 0.0]  # On freine, sans avoir décidé
    policy.evaluate(x, raw)[0].sum().backward()
    assert torch.allclose(policy.evaluate(x, raw)[0], log_prob, atol=1e-5)
    assert policy.brake_head[3].bias.grad.item() == 0  # Rien à apprendre pour le frein
    policy.zero_grad()
    raw, log_prob, _ = policy.act(x)
    new_log_prob, _, _ = policy.evaluate(x, raw)
    assert raw[0, 2] == 1.0 and torch.allclose(new_log_prob, log_prob, atol=1e-5)
    new_log_prob.sum().backward()
    assert policy.brake_head[3].bias.grad.item() != 0


def test_old_progressive_brake_models_are_refused():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "ancien.pth")
        torch.save({"n_stack": 4, "stack_stride": 1, "full_throttle": True, "state_dict": {}}, path)
        try:
            load_policy(path)
        except SystemExit as error:
            assert "plus compatible" in str(error)
            return
    raise AssertionError("SystemExit attendue")


def run_looping_collect(reason="off_road", can_unstick=False, episode_steps=2):
    """Épisodes qui finissent tous au bout de `episode_steps` images (voiture coincée)."""
    from rl.trainer import collect

    class Pad:
        def neutral(self):
            pass

    class LoopingEnv:
        config, pad, steps, unsticks = EnvConfig(), Pad(), 0, 0

        def reset(self):
            self.steps = 0
            return np.zeros((6, 27, 128), np.uint8)

        def step(self, action):
            self.steps += 1
            info = {"speed": 0.5, "pedals": (0.6, 0.0), "reason": reason}
            return np.zeros((6, 27, 128), np.uint8), -1.0, self.steps >= episode_steps, False, info

    if can_unstick:
        def unstick(self):
            self.unsticks += 1
        LoopingEnv.unstick = unstick

    class Control:
        waits = 0

        def poll(self):
            return None

        def wait_resume(self):
            self.waits += 1
            return "resume"

    class Monitor:  # Fenêtre de suivi factice : on compte ce qu'elle reçoit
        frames, ends = 0, []

        def update(self, steering, throttle, brake, reward, parts, road_left, road_right, off_road, done, status):
            self.frames += 1
            if done:
                self.ends.append(done)

    env, control, monitor = LoopingEnv(), Control(), Monitor()
    policy = ActorCritic(n_stack=2, init_std=(0.1,), full_throttle=True)
    buffer = RolloutBuffer(6 * episode_steps, (6, 27, 128), policy.RAW_DIM)  # 6 épisodes
    collect(env, policy, buffer, env.reset(), PPOConfig(), control, log=lambda *args: None, monitor=monitor)
    return env, control, monitor


def test_collect_pauses_when_respawn_loops_without_unstick():
    env, control, monitor = run_looping_collect()
    assert control.waits == 6 // EnvConfig().loop_episodes
    assert monitor.frames == 12 and monitor.ends == ["off_road"] * 6


def test_collect_unsticks_the_car_when_respawn_loops():
    env, control, monitor = run_looping_collect(can_unstick=True)
    assert env.unsticks == 6 // EnvConfig().loop_episodes and control.waits == 0


def test_loop_guard_sees_the_shortest_real_off_road_episode():
    # Voiture hors route dès le respawn : l'épisode finit au plus tôt après offroad_max_frames images
    tracker, frames = RewardTracker(), 0
    off = fake_vision(off_road=True, road_left=0.0, road_right=0.0, road_score=0.0, road_factor=0.0)
    while not tracker.step(off).terminated:
        frames += 1
    assert frames + 1 < EnvConfig().loop_short_steps
    env, control, _ = run_looping_collect(can_unstick=True, episode_steps=frames + 1)
    assert env.unsticks == 6 // EnvConfig().loop_episodes and control.waits == 0


def test_unstick_respawns_before_driving_straight():
    game, env = make_env(seed=1)
    events, respawn, send = [], game.respawn, game.send
    game.respawn = lambda: (events.append("R"), respawn())
    game.send = lambda *controls: (events.append(controls), send(*controls))
    start = game.clock()
    env.unstick()
    drive = [event for event in events[events.index("R") + 1 :] if event != (0.0, 0.0, 0.0)]
    assert all(event in ("R", (0.0, 0.0, 0.0)) for event in events[: events.index("R") + 1])  # Rien avant R
    assert drive and set(drive) == {(0.0, EnvConfig().unstick_throttle, 0.0)}
    assert game.clock() - start >= EnvConfig().unstick_seconds


def test_collect_unsticks_the_car_after_repeated_stuck_endings():
    # Épisodes longs (pas de boucle courte) qui finissent tous « voiture arrêtée » : ex. bloquée sur un pont
    env, control, monitor = run_looping_collect(reason="stuck", can_unstick=True,
                                                episode_steps=EnvConfig().loop_short_steps + 5)
    assert env.unsticks == 6 // EnvConfig().loop_episodes and control.waits == 0


class CoverableGame(SimGame):
    """Simulateur dont l'écran est recouvert par une fenêtre pendant certains appels à covered_by."""

    def __init__(self, covered_calls, **kwargs):
        super().__init__(**kwargs)
        self.covered_calls, self.calls = covered_calls, 0

    def covered_by(self):
        self.calls += 1
        return "VS Code" if self.calls in self.covered_calls else None

    def has_focus(self):
        return True


def test_covered_game_drops_the_rollout_then_resumes():
    torch.manual_seed(0)
    # Appel 1 : départ ; appels 20 à 24 : une fenêtre passe sur le jeu en pleine collecte
    game, env = make_env(game=CoverableGame(range(20, 25), seed=2))
    config = dataclasses.replace(PPOConfig(), rollout_steps=64, minibatch_size=32, epochs=1, critic_warmup_updates=1)
    messages = []
    with tempfile.TemporaryDirectory() as folder:
        rows = train(env, build_policy(None, config, n_stack=4), config, run_dir=folder, n_updates=1,
                     best_model_path=os.path.join(folder, "best.pth"), log=messages.append)
    assert len(rows) == 1 and rows[0]["total_steps"] == 64  # Seule la collecte complète et propre compte
    text = "\n".join(messages)
    assert "collecte en cours abandonnée" in text and "VS Code" in text and "reprise" in text


def test_wait_visible_takes_the_focus_back():
    from rl.trainer import FOCUS_WAIT, NoControl, wait_visible

    class Env:
        pad = type("Pad", (), {"neutral": lambda self: None})()
        polls = clicks = 0
        focus = False

        def covered_by(self):
            self.polls += 1
            return "Moonlight" if self.polls < 5 else None

        def has_focus(self):
            return self.focus

        def take_focus(self):
            self.clicks += 1
            if self.clicks == 1:
                raise RuntimeError("écran en train de changer")
            self.focus = True

    env = Env()
    assert wait_visible(env, NoControl(), lambda *a: None, sleep=lambda s: None) is None
    assert env.clicks == 2 and 2 * FOCUS_WAIT < env.polls < 2 * FOCUS_WAIT + 30


def test_wait_visible_needs_focus_and_can_be_stopped():
    from rl.trainer import wait_visible

    class Pad:
        def neutral(self):
            pass

    class Env:
        pad = Pad()
        polls = 0

        def covered_by(self):
            return "Terminal" if self.polls < 3 else None

        def has_focus(self):
            return self.polls >= 6  # Visible, mais le jeu n'a la main que plus tard

    class Control:
        def __init__(self, env, stop_at=None):
            self.env, self.stop_at = env, stop_at

        def poll(self):
            self.env.polls += 1
            return "stop" if self.env.polls == self.stop_at else None

    env = Env()
    assert wait_visible(env, Control(env), lambda *a: None, sleep=lambda s: None) is None and env.polls >= 10
    env = Env()
    assert wait_visible(env, Control(env, stop_at=2), lambda *a: None, sleep=lambda s: None) == "stop"


def test_logged_reward_excludes_the_estimated_future():
    # À la limite de durée, la valeur estimée de la suite sert à apprendre, mais ne compte pas dans la note
    from rl.trainer import NoControl, collect

    class Pad:
        def neutral(self):
            pass

    class Env:
        pad = Pad()

        def reset(self):
            return np.zeros((6, 27, 128), np.uint8)

        def step(self, action):
            info = {"speed": 0.5, "pedals": (0.6, 0.0), "reason": "", "off_road": True}
            return self.reset(), 1.0, False, True, info  # Chaque épisode est coupé par la limite de durée

    policy = ActorCritic(n_stack=2, init_std=(0.1,), full_throttle=True)
    policy.value = lambda x: torch.full((len(x),), 50.0)
    buffer = RolloutBuffer(4, (6, 27, 128), policy.RAW_DIM)
    env = Env()
    _, stats, _ = collect(env, policy, buffer, env.reset(), PPOConfig(), NoControl(), log=lambda *args: None)
    assert stats["rewards"] == 4.0 and stats["off_road_frames"] == 4
    assert np.allclose(buffer.rewards, 1.0 + 0.99 * 50.0)


def test_best_model_is_chosen_on_a_moving_average():
    from rl.trainer import BestModelTracker

    tracker = BestModelTracker(window=3)
    assert [tracker.update(r) for r in (0.6, 0.6, 0.6)] == ["provisoire", "provisoire", "meilleur"]
    # Un coup de chance isolé (0,9) dans une période moins bonne ne suffit plus
    assert [tracker.update(r) for r in (0.4, 0.3, 0.9)] == ["", "", ""] and abs(tracker.best - 0.6) < 1e-9
    assert tracker.update(0.7) == "meilleur"  # (0,3 + 0,9 + 0,7) / 3 = 0,633
    # Reprise d'une session : le record et les dernières récompenses sont retrouvés
    resumed = BestModelTracker(3, tracker.best, list(tracker.recent))
    assert abs(resumed.average - tracker.average) < 1e-9 and resumed.update(0.1) == ""


def test_training_loop_runs_in_full_throttle_mode():
    torch.manual_seed(0)
    env_config = dataclasses.replace(EnvConfig(), full_throttle=True, max_throttle=0.6)
    game, env = make_env(seed=3, env_config=env_config)
    config = dataclasses.replace(PPOConfig(), rollout_steps=96, minibatch_size=48, epochs=1, critic_warmup_updates=1)
    policy = build_policy("model.pth" if os.path.exists("model.pth") else None, config, n_stack=4, full_throttle=True)
    with tempfile.TemporaryDirectory() as folder:
        rows = train(env, policy, config, run_dir=folder, best_model_path=os.path.join(folder, "best.pth"),
                     n_updates=2, log=lambda *args: None)
        assert load_policy(os.path.join(folder, "best.pth")).full_throttle
        assert torch.load(os.path.join(folder, "latest.pt"))["full_throttle"]
        assert load_policy(os.path.join(folder, "policy_002.pth")).full_throttle  # une copie par mise à jour
    assert len(rows) == 2 and all(0.0 <= r["mean_brake"] <= 1.0 for r in rows)
    assert np.isnan(rows[0]["std_throttle"]) and rows[0]["brake_starts"] >= 0


# ---------------------------------------------------------------- calibration

def test_road_color_calibration_on_reference_screenshot():
    frame = cv2.resize(reference_screenshot(), (320, 180), interpolation=cv2.INTER_AREA)
    fitted = fit_road_color([frame], VisionConfig())
    assert abs(fitted["road_a"] - 129) < 3 and abs(fitted["road_b"] - 136) < 3, fitted


def test_speed_scale_from_speedometer_readings():
    from rl.calibration import fit_speed

    rest = np.array([0.1, 0.12, 0.08])
    phases = [(50.0, np.full(20, 0.1 + 50 * 0.04)), (100.0, np.full(20, 0.1 + 100 * 0.04))]
    fields, slopes = fit_speed(rest, phases, ref_kmh=130.0)
    assert abs(fields["units_per_kmh"] - 0.04) < 1e-9 and abs(fields["speed_floor"] - 0.1) < 1e-9
    assert abs(fields["speed_ref"] - (0.1 + 130 * 0.04)) < 1e-9
    assert np.allclose(slopes, [0.04, 0.04])


def test_old_calibration_file_needs_recalibration():
    import json

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "ancien.json")
        with open(path, "w") as file:  # Format d'avant le 20/12/2026 : échelle « à fond », fausse
            json.dump({"road_a": 128.4, "speed_ref": 2.79, "calibrated": True}, file)
        loaded = Calibration.load(path)
    assert loaded.road_a == 128.4 and not loaded.calibrated


def test_calibration_file_round_trip():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "c.json")
        Calibration(road_a=120.5, speed_ref=12.0, calibrated=True).save(path)
        loaded = Calibration.load(path)
        assert loaded.road_a == 120.5 and loaded.speed_ref == 12.0 and loaded.calibrated
        assert Calibration.load(os.path.join(folder, "absent.json")).calibrated is False


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK       {name}")
        except Skip as reason:
            print(f"IGNORÉ   {name} ({reason})")
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"ÉCHEC    {name}: {type(error).__name__}: {error}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passés" if not failed else f"\n{failed} test(s) en échec")
    sys.exit(1 if failed else 0)
