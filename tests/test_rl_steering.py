"""Tests du RL du volant, sans le jeu. Lancer : uv run python tests/test_rl_steering.py"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.speed_env import Reading, SpeedEnv  # noqa: E402
from rl.speed_sim import ToyWorld  # noqa: E402
from rl.steer_env import SteerConfig, SteerEnv, load_steer_config  # noqa: E402
from rl.steer_sim import ToySteerWorld  # noqa: E402
from rl.steer_trainer import compare, run, steer_policy, steer_ppo_config, verdict  # noqa: E402
from rl.vision import lane_position  # noqa: E402

QUIET = {"log": lambda *a: None}


class StillWorld(ToyWorld):
    """Vitesse constante, volant supervisé à 0,2 ; place(image) donne la place sur la route. Garde les volants envoyés."""

    def __init__(self, place=lambda i: 0.0):
        super().__init__()
        self.place, self.reads, self.sent = place, 0, []

    def send(self, steering, throttle, brake):
        self.sent.append(steering)

    def read(self):
        self.reads += 1
        place = self.place(self.reads)
        return Reading(0.2, 0.0, 80.0, 1.0, 1.0, 20.0, position=place)


def test_zero_is_the_supervised_wheel():
    """Sans correction : mêmes commandes que l'environnement de vitesse avec la même règle."""
    sent = []
    for kind in (SpeedEnv, SteerEnv):
        world = ToyWorld(5)
        real, log = world.send, []
        world.send = lambda s, g, b, real=real, log=log: (log.append((s, g, b)), real(s, g, b))
        env = kind(world, SteerConfig())
        env.reset()
        for _ in range(100):
            env.step(0.0)
        sent.append(log)
    assert sent[0] == sent[1]


def test_correction_is_limited_and_gradual():
    world = StillWorld()
    env = SteerEnv(world)
    env.reset()
    obs, reward, _, info = env.step(5.0)
    assert np.allclose(world.sent[-4:], [0.35, 0.5, 0.5, 0.5]) and info["correction"] == 0.3
    assert obs.shape == (env.obs_size,) and obs.dtype == np.float32 and -0.2 < reward < 0
    env.reset()
    assert env.correction == 0


def test_buttons():
    """5 choix, « rien » 7 fois sur 10 au départ, et l'apprentissage relit les mêmes probabilités."""
    torch.manual_seed(0)
    policy, x = steer_policy(), torch.randn(4000, SteerEnv(StillWorld()).obs_size)
    raw, log_prob, value = policy.act(x)
    assert set(raw.unique().tolist()) == {-1.0, -0.5, 0.0, 0.5, 1.0} and abs((raw == 0).float().mean() - 0.7) < 0.03
    again, entropy, value2 = policy.evaluate(x, raw)
    assert torch.allclose(again, log_prob) and torch.allclose(value, value2) and entropy.shape == (4000,)
    assert (policy.act(x, True)[0] == 0).all()  # Sans apprentissage ni hasard : le volant supervisé


def test_old_model_still_loads():
    saved = torch.load("archives/modeles/model_rl_steering_2h.pth", weights_only=False)
    config = load_steer_config(saved["steer_config"])
    assert not config.buttons
    steer_policy(config.buttons).load_state_dict(saved["policy"])


def test_edge_costs_points():
    def points(place):
        env = SteerEnv(StillWorld(lambda i: place))
        env.reset()
        return sum(env.step(0.0)[1] for _ in range(2))  # 8 images

    assert points(0.4) == 0 and abs(points(0.75) + 0.5) < 1e-6 and abs(points(-1.0) + 1) < 1e-6
    assert abs(points(-2.0) + 1.5) < 1e-6 and points(None) == 0  # Route non vue : dernière place connue


def test_lane_position():
    def road(left, right):
        mask = np.zeros((180, 320), np.uint8)
        mask[:, int(left * 320):int(right * 320)] = 1
        return lane_position(mask)

    assert abs(road(0.2, 0.8)) < 0.02 and road(0.5, 0.95) < -0.95 and road(0.1, 0.5) > 0.95
    assert -0.75 < road(0.4, 1.0) < -0.6  # Bord droit hors de l'image : déduit de la largeur habituelle
    assert lane_position(np.zeros((180, 320), np.uint8)) is None


def test_verdict():
    rng = np.random.default_rng(0)

    def blocks(factor):
        return [{"corrected": c, "minutes": 1.4, "edge_points": rng.gamma(3, 2 * (factor if c else 1)), "edge": 0.05 * rng.random(),
                 "shocks": int(rng.poisson(1.5 * (factor if c else 1)))} for _ in range(13) for c in (0, 1)]

    false_gains = sum(verdict(blocks(1.0))[1].startswith("GAIN") for _ in range(200))
    assert false_gains <= 12, false_gains  # Correction inutile : « gain » annoncé à tort dans moins de 6 % des cas
    assert sum(verdict(blocks(0.35))[1].startswith("GAIN") for _ in range(50)) >= 45
    assert sum(verdict(blocks(3.0))[1].startswith("PERTE") for _ in range(50)) >= 45


def test_session():
    """Entraînement, sauvegarde, reprise, comparaison, et le modèle se recharge avec ses réglages."""
    with tempfile.TemporaryDirectory() as folder:
        path, config = os.path.join(folder, "m.pth"), steer_ppo_config(rollout_steps=128, critic_warmup_updates=1)
        rows, text = run(SteerEnv(ToySteerWorld(1)), steer_policy(), config, 2, 3, run_dir=folder, best_path=path, **QUIET)
        assert len(rows) == 2 and text and os.path.exists(os.path.join(folder, "verdict.txt"))
        checkpoint = torch.load(os.path.join(folder, "latest.pt"), weights_only=False)
        rows, _ = run(SteerEnv(ToySteerWorld(1)), steer_policy(), config, 3, 0, run_dir=folder, checkpoint=checkpoint, **QUIET)
        assert [r["update"] for r in rows] == [1, 2, 3]
        saved = torch.load(path, weights_only=False)
        assert load_steer_config(saved["steer_config"]) == SteerConfig()
        steer_policy().load_state_dict(saved["policy"])


def test_drives_while_learning():
    """Monde en temps réel : la voiture reste conduite, sans correction, pendant l'apprentissage."""
    import time

    class RealTimeWorld(ToySteerWorld):
        realtime = True

        def sleep(self, seconds):
            super().sleep(seconds)
            time.sleep(0.002)

    from rl.ppo import PPO, RolloutBuffer
    from rl.steer_trainer import learn_while_driving

    env, policy, config = SteerEnv(RealTimeWorld(1)), steer_policy(), steer_ppo_config(rollout_steps=256)
    obs, buffer = env.reset(), RolloutBuffer(256, (env.obs_size,), 1, np.float32)
    for _ in range(256):
        raw, log_prob, value = policy.act(torch.from_numpy(obs).unsqueeze(0))
        buffer.add(obs, raw[0].numpy(), log_prob.item(), value.item(), -0.1, False)
    buffer.compute_advantages(0.0, 0.92, 0.95)
    start = env.world.time
    stats, obs = learn_while_driving(env, PPO(policy, config), buffer, True, obs, None, print)
    assert env.world.time > start and "kl" in stats and obs.shape == (env.obs_size,) and env.goal == 0


def test_comparison_alternates():
    with tempfile.TemporaryDirectory() as folder:
        blocks, _ = compare(SteerEnv(ToySteerWorld(2)), steer_policy(), 6, folder, **QUIET)
        assert [b["corrected"] for b in blocks] == [0, 1, 1, 0]
        assert all(abs(b["minutes"] - 85 / 60) < 0.05 for b in blocks)


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("OK", name)
