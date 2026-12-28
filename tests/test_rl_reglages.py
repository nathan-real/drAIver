"""Tests du RL des réglages, sans le jeu. Lancer : uv run python tests/test_rl_reglages.py"""

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

import rl.settings_trainer as st  # noqa: E402
from rl.speed_env import Reading, SpeedEnv  # noqa: E402
from rl.speed_settings import START, SettingsConfig, SettingsEnv, SettingsRule, limited, measure  # noqa: E402
from rl.speed_sim import ToyWorld  # noqa: E402
from rl.speed_trainer import NoControl  # noqa: E402

QUIET = {"log": lambda *a: None}


def test_start_is_the_validated_rule():
    """Avec les réglages de départ : mêmes commandes que la règle 105 / 70."""
    sent = []
    for kind in (SpeedEnv, SettingsEnv):
        world, log = ToyWorld(5), []
        real = world.send
        world.send = lambda s, g, b, real=real, log=log: (log.append((s, g, b)), real(s, g, b))
        env = kind(world, SettingsConfig())
        env.reset()
        for _ in range(100):
            env.step(0.0)
        sent.append(log)
    assert np.allclose(sent[0], sent[1])


def test_each_setting_has_its_effect():
    rule = SettingsRule((110, 90, 60, 1))
    assert [rule.wanted(a) for a in (0, 0.5, 1)] == [110, 90, 60]
    targets = []
    for anticipation in (0.5, 1, 2):
        rule = SettingsRule((110, 90, 60, anticipation))
        for _ in range(10):
            rule.pedals(0.0, -0.35, 90)
        targets.append(rule.target)
    assert targets[0] > targets[1] > targets[2]


def test_limits_keep_the_order():
    assert limited((200, 200, 200, 9)) == (130, 115, 95, 2)
    straight, middle, turn, _ = limited((85, 110, 95, 1))
    assert turn <= middle <= straight


class Track(ToyWorld):
    """Vitesse constante ; road(image) donne la part de route devant les roues, speed(image) la vitesse."""

    def __init__(self, road=lambda i: 1.0, speed=lambda i: 78.0):
        super().__init__()
        self.road, self.speed, self.reads = road, speed, 0

    def read(self):
        self.reads += 1
        road = self.road(self.reads)
        return Reading(0.0, 0.0, self.speed(self.reads), road, road, 20.0)


def points(world, decisions=30):
    env = SettingsEnv(world)
    env.reset()
    start, infos = world.clock(), []
    for _ in range(decisions):
        _, _, done, info = env.step(0.0)
        infos.append(info)
        if done:
            break
    return measure(infos, world.clock() - start)


def test_points_are_seconds():
    assert abs(points(Track())["points"]) < 0.1  # 78 km/h sans choc : 0
    fast = points(Track(speed=lambda i: 97.5))  # 25 % plus vite pendant 32 s : 8 s gagnées
    assert abs(fast["points"] - 8) < 0.2, fast


def test_shock_costs_ten_seconds():
    result = points(Track(road=lambda i: 0.0 if 200 <= i < 212 else 1.0, speed=lambda i: 78.0 if i < 203 else 45.0))
    assert result["shocks"] == 1 and result["lost"] == 10, result


def test_one_accident_is_paid_once():
    """Une sortie longue avec un choc : 10 s, pas 20. Une sortie jusqu'à la touche R : 10 s, plus le temps perdu."""
    both = points(Track(road=lambda i: 0.0 if 200 <= i < 235 else 1.0, speed=lambda i: 78.0 if i < 203 else 45.0))
    assert both["shocks"] == 1 and both["exits"] == 1 and both["lost"] == 10, both
    left = points(Track(road=lambda i: 1.0 if i < 200 else 0.0))
    assert left["exits"] == 1 and left["respawns"] == 1 and left["lost"] == 10 and left["points"] < -12, left


def test_improve_goes_the_right_way():
    """Points simulés : meilleur réglage à 95 / 80 / 80 / 1,3, avec le hasard mesuré en simulation."""
    rng, goal, center = np.random.default_rng(1), np.array((95, 80, 80, 1.3)), list(START)
    centers = [center]
    for update in range(40):
        by = {}
        for pair, sign, s in st.plan(center, st.explore(3, update)):
            by[pair, sign] = (s, -8 * (((np.array(s) - goal) / st.SPREAD) ** 2).sum() + rng.normal(0, 10))
        center = st.improve(center, [(*by[i, 1], *by[i, -1]) for i in range(st.PAIRS)])
        centers.append(center)
    assert (abs((np.array(st.learned(centers)) - goal) / st.SPREAD) < 0.75).all(), st.learned(centers)


def test_verdict():
    rng, wrong = np.random.default_rng(0), 0

    def blocks(gap, pairs=24):
        return [{"learned": c, "seconds": 150, "points": rng.normal(gap * c, 10)} for _ in range(pairs) for c in (0, 1)]

    for _ in range(100):
        wrong += st.verdict(blocks(0))[3].startswith("GAIN")
    assert wrong <= 8, wrong  # 2,5 % attendus
    assert st.verdict(blocks(15))[3].startswith("GAIN") and st.verdict(blocks(-15))[3].startswith("PERTE")
    assert st.verdict(blocks(50, pairs=3))[3].startswith("TROP PEU")


class StopAfter(NoControl):
    def __init__(self, polls):
        self.left = polls

    def poll(self):
        self.left -= 1
        return "stop" if self.left == 0 else None


def test_session_resumes_where_it_stopped():
    with tempfile.TemporaryDirectory() as folder:
        best = os.path.join(folder, "best.json")
        options = {"run_dir": folder, "trial_s": 20, "best_path": best, **QUIET}
        state, _ = st.run(SettingsEnv(ToyWorld(1)), 2, 0, control=StopAfter(1500), **options)
        done = len(state["done"])
        assert len(state["centers"]) == 1 and 0 < done < 8
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as file:
            saved = json.load(file)
        assert len(saved["done"]) == done
        state, text = st.run(SettingsEnv(ToyWorld(2)), 2, 3, state=saved, **options)
        assert len(state["centers"]) == 3 and text
        with open(os.path.join(folder, "trials.csv")) as file:
            assert sum(line.startswith("train") for line in file) == 16
        assert np.allclose(st.load_settings(best), st.learned(state["centers"]), atol=0.01)
        assert os.path.exists(os.path.join(folder, "progress.png"))


def test_pause_restarts_the_trial():
    class PauseOnce(StopAfter):
        def poll(self):
            return "pause" if super().poll() else None

    env = SettingsEnv(ToyWorld(1))
    result = st.Driver(env, PauseOnce(400), lambda *a: None, 30).trial(START, "")
    assert 30 <= result["seconds"] < 32


def test_dashboard():
    from rl.speed_dashboard import SpeedDashboard

    env = SettingsEnv(Track(speed=lambda i: 97.5))
    env.monitor = SpeedDashboard()
    st.Driver(env, NoControl(), lambda *a: None, 20).trial(START, "Essai")
    assert abs(env.monitor.gained - 5) < 0.5, env.monitor.gained
    env.monitor.close()


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("OK", name)
