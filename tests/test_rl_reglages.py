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
from rl.speed_settings import NAMES, START, SettingsConfig, SettingsEnv, SettingsRule, limited, measure  # noqa: E402
from rl.speed_sim import RouteWorld, ToyWorld  # noqa: E402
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
        rule = SettingsRule((110, 90, 60, anticipation))  # 4 réglages : les autres gardent leur valeur de départ
        for _ in range(10):
            rule.pedals(0.0, -0.35, 90)
        targets.append(rule.target)
    assert targets[0] > targets[1] > targets[2]


def test_new_settings_have_their_effect():
    """Reprise, pédales, moment du freinage et volant : lus dans les commandes vraiment envoyées."""
    def drive(steering=lambda i: 0.0, speed=lambda i: 78.0, **changed):
        world, sent = Track(speed=speed), []
        world.read_road = world.read

        def read():
            r = world.read_road()
            r.steering = steering(world.reads)
            return r

        world.read, world.send = read, lambda *command: sent.append(command)
        env = SettingsEnv(world, settings=[changed.get(n, v) for n, v in zip(NAMES, START)])
        env.reset()
        for _ in range(12):
            env.step(0.0)
        return np.array(sent), env

    # Volant : ligne droite inchangée, virage serré multiplié, jamais plus de 1
    for angle, expected in ((0.1, 0.1), (-0.6, -0.72), (0.375, 0.375 * 1.1), (0.9, 1.0)):
        sent, env = drive(lambda i: angle, wheel=1.2)
        assert np.allclose(sent[-1, 0], expected) and np.isclose(env.correction, expected - angle), (angle, sent[-1])
    # Pédales : accélérateur maximal à 40 km/h, frein à 120 km/h
    assert drive(speed=lambda i: 40.0, pedals=1.0)[0][-1, 1] == 1 and drive(speed=lambda i: 40.0)[0][-1, 1] == 0.8
    assert drive(speed=lambda i: 120.0, pedals=0.9)[0][-1, 2] == 0.9
    # Freiner dès : 5 km/h de trop
    assert drive(speed=lambda i: 110.0, brake_over=4)[0][-1, 2] > 0 and drive(speed=lambda i: 110.0)[0][-1, 2] == 0
    # Reprise : vitesse visée moins d'1 s après un virage serré
    slow, quick = (drive(lambda i: 0.8 if i < 180 else 0.0, rise=rise)[1].rule.target for rise in (10, 20))
    assert quick > slow + 5, (slow, quick)


def test_old_settings_drive_as_before():
    """Fichier d'avant le 30/12/2026 : 4 réglages, volant model_rapide.pth."""
    assert st.load_settings("model_rl_reglages.json") == (106.65, 93.21, 85.4, 1.06, *START[4:])
    assert st.load_wheel("model_rl_reglages.json") == "model_rapide.pth"
    config = SettingsEnv(ToyWorld(1), settings=st.load_settings("model_rl_reglages.json")).config
    assert config == SettingsConfig()


def test_limits_keep_the_order():
    assert limited((200, 200, 200, 9)) == (130, 115, 95, 2, *START[4:])
    assert limited((200,) * 8) == (130, 115, 95, 2, 30, 1, 12, 1.3)
    straight, middle, turn, *_ = limited((85, 110, 95, 1))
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


class Heard:
    """Son écrit d'avance : une force par image."""

    name, error = "test", None

    def __init__(self, strengths, always=0.0):
        self.strengths, self.always, self.frame = strengths, always, -1

    def take(self):
        self.frame += 1
        return self.strengths.get(self.frame, self.always)


def heard_points(world, strengths, always=0.0):
    env = SettingsEnv(world)
    env.sound = Heard(strengths, always)
    env.reset()
    infos = []
    while sum(i["frames"] for i in infos) < 600:
        infos.append(env.step(0.0)[3])
        if infos[-1]["reason"]:
            env.reset()
    return measure(infos, sum(i["frames"] for i in infos) / 15)


def test_heard_contacts():
    result = heard_points(Track(), {100: 0.03, 101: 0.04, 200: 0.1, 300: 0.15, 302: 0.3})
    assert result["lost"] == 2 + 10 + 15 and result["shocks"] == 2 and result["scrapes"] == 1, result
    # Le son décide seul : l'ancien détecteur aurait vu un choc ici
    quiet = heard_points(Track(road=lambda i: 0.0 if 200 <= i < 212 else 1.0, speed=lambda i: 78.0 if i < 203 else 45.0), {})
    assert quiet["lost"] == 0 and quiet["shocks"] == 0, quiet
    # Choc et sortie dans le même accident : le plus cher des deux
    for strength, price in ((0.03, 10), (0.1, 10), (0.3, 15)):
        both = heard_points(Track(road=lambda i: 0.0 if 200 <= i < 235 else 1.0), {195: strength})
        assert both["exits"] == 1 and both["lost"] == price, (strength, both)


def test_stops_when_the_game_is_no_longer_heard():
    messages = []
    with tempfile.TemporaryDirectory() as folder:
        for sound in (Heard({}), Heard({}, float("nan"))):  # Son coupé ; carte son débranchée
            env = SettingsEnv(RouteWorld(1))
            env.sound = sound
            state, _ = st.run(env, 5, 0, run_dir=folder, trial_km=0.2, log=messages.append)
            assert len(state["centers"]) <= 2
    assert sum("Arrêt :" in str(m) for m in messages) == 2, messages[-3:]


def test_improve_goes_the_right_way():
    """Points simulés : meilleur réglage différent du départ pour les 8, avec le hasard mesuré en simulation."""
    rng, goal, center = np.random.default_rng(1), np.array((95, 80, 80, 1.3, 15, 0.9, 5, 1.1)), list(START)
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
        options = {"run_dir": folder, "trial_km": 0.4, "best_path": best, **QUIET}
        state, _ = st.run(SettingsEnv(RouteWorld(1)), 2, 0, control=StopAfter(1500), **options)
        done = len(state["done"])
        assert len(state["centers"]) == 1 and 0 < done < 8
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as file:
            saved = json.load(file)
        assert len(saved["done"]) == done
        state, text = st.run(SettingsEnv(RouteWorld(2)), 2, 2, state=saved, **options)
        assert len(state["centers"]) == 3 and text
        with open(os.path.join(folder, "trials.csv")) as file:
            rows = [line.split(",") for line in file if line.startswith("train")]
        assert len(rows) == 16
        routes = [row[3] for row in rows]  # Même route dans une paire, même à la reprise ; jamais deux fois la même ensuite
        assert routes[::2] == routes[1::2] and len(set(routes)) == 8
        assert np.allclose(st.load_settings(best), st.learned(state["centers"]), atol=0.01)
        assert os.path.exists(os.path.join(folder, "progress.png"))
        # Réglages repris dans une nouvelle session, avec un autre volant, puis comparés à un ancien réglage
        config, before = SettingsConfig(steering_model="autre.pth"), (100, 85, 75, 1)
        env, tried = SettingsEnv(RouteWorld(4), config), []
        real = env.apply
        env.apply = lambda settings: (tried.append(tuple(settings)), real(settings))
        options["run_dir"] = os.path.join(folder, "suite")
        state, text = st.run(env, 1, 4, start=st.load_settings(best), against=limited(before), **options)
        assert st.load_wheel(best) == state["steering_model"] == "autre.pth" and text
        assert limited(before) in tried and START not in tried


def test_pause_restarts_the_trial():
    class PauseOnce(StopAfter):
        def poll(self):
            return "pause" if super().poll() else None

    env, routes = SettingsEnv(RouteWorld(1)), []
    real = env.world.start_route
    env.world.start_route = lambda seed=None: routes.append(real(seed)) or routes[-1]
    result = st.Driver(env, PauseOnce(200), lambda *a: None, 0.5).trial(START, None, "")
    assert 0.5 <= result["km"] < 0.55 and len(routes) == 2 and routes[0] == routes[1] == result["route"]


def test_false_start_is_not_counted():
    env = SettingsEnv(RouteWorld(1))
    starts, real_read = [], env.world.read
    real = env.world.start_route
    env.world.start_route = lambda seed=None: starts.append(1) or real(seed)

    def read():  # Premier départ : l'image ne bouge pas
        r = real_read()
        if len(starts) == 1:
            r.change, r.kmh = 0.0, 0.0
        return r

    env.world.read = read
    result = st.Driver(env, NoControl(), lambda *a: None, 0.3).trial(START, None, "")
    assert len(starts) == 2 and result["respawns"] == 0


def test_alone_at_night():
    """Personne devant l'écran : menus bloqués puis route sans issue, la session va quand même au bout."""
    from rl.env import RespawnError
    from rl.menus import MenuError

    class NobodyThere(NoControl):
        def wait_resume(self):
            raise AssertionError("le programme attend quelqu'un")

    env, routes = SettingsEnv(RouteWorld(1)), []
    real_start, real_reset, resets = env.world.start_route, env.reset, []

    def start(seed=None):
        routes.append(seed)
        if len(routes) in (2, 3):
            raise MenuError("bloqué")
        return real_start(seed)

    def reset():  # Deuxième essai : la voiture ne revient plus sur la route
        resets.append(1)
        if 2 <= len(resets) <= 6:
            raise RespawnError("refusé")
        return real_reset()

    env.world.start_route, env.reset = start, reset
    with tempfile.TemporaryDirectory() as folder:
        state, _ = st.run(env, 1, 0, run_dir=folder, trial_km=0.05, control=NobodyThere(), repeat=3, **QUIET)
        with open(os.path.join(folder, "trials.csv")) as file:
            rows = [line.split(",") for line in file][1:]
    kinds = [row[0] for row in rows]
    assert kinds.count("luck") == 7 and kinds.count("abandoned") == 1 and kinds.count("train") == 8, kinds
    assert len(state["centers"]) == 2


def test_same_seed_same_road():
    world = RouteWorld(1)
    seed = world.start_route()
    first = list(world.segments)
    assert world.start_route() != seed and world.segments != first
    assert world.start_route(seed) == seed and world.segments == first


def test_compare_wheels():
    with tempfile.TemporaryDirectory() as folder:
        env = SettingsEnv(RouteWorld(3))
        used, real = [], env.apply
        env.apply = lambda settings: (used.append((env.world.wheel, tuple(settings))), real(settings))
        _, text = st.run(env, 0, 20, run_dir=folder, trial_km=1.0, wheels=("a.pth", "b.pth"), start=(100, 90, 80, 1), **QUIET)
        with open(os.path.join(folder, "trials.csv")) as file:
            rows = [line.split(",") for line in file][1:]
    assert [u[0] for u in used[:4]] == ["a.pth", "b.pth", "b.pth", "a.pth"] and {u[1] for u in used} == {(100, 90, 80, 1)}, used[:4]
    assert [r[0] for r in rows[:5]] == ["pont"] * 4 + ["volant"] and {r[3] for r in rows[:4]} == {"c867a7b5"}
    assert [r[3] for r in rows[4::2]] == [r[3] for r in rows[5::2]] and text


def test_compare_several_wheels():
    """Deux nouveaux volants : deux comparaisons à la suite, chacune avec l'ancien. Échap arrête tout, pas seulement la première."""
    wheels = ("a.pth", "b.pth", "c.pth")
    with tempfile.TemporaryDirectory() as folder:
        st.run(SettingsEnv(RouteWorld(3)), 0, 10, run_dir=folder, trial_km=0.5, wheels=wheels, **QUIET)
        with open(os.path.join(folder, "trials.csv")) as file:
            phases = [line.split(",")[0] for line in file][1:]
        with open(os.path.join(folder, "verdict.txt"), encoding="utf-8") as file:
            verdicts = file.read()
    assert list(dict.fromkeys(phases)) == ["pont", "volant", "pont2", "volant2"], phases
    assert "a.pth contre b.pth" in verdicts and "a.pth contre c.pth" in verdicts
    with tempfile.TemporaryDirectory() as folder:
        st.run(SettingsEnv(RouteWorld(3)), 0, 10, run_dir=folder, trial_km=0.5, wheels=wheels, control=StopAfter(1500), **QUIET)
        with open(os.path.join(folder, "trials.csv")) as file:
            assert not any(line.startswith(("pont2", "volant2")) for line in file)


def test_luck():
    with tempfile.TemporaryDirectory() as folder:
        _, luck = st.run(SettingsEnv(RouteWorld(3)), 0, 0, run_dir=folder, trial_km=0.5, repeat=4, **QUIET)
        assert luck[0] > 0 and luck[1] >= 0 and os.path.exists(os.path.join(folder, "hasard.txt"))


def test_dashboard():
    from rl.speed_dashboard import SpeedDashboard

    world = Track(speed=lambda i: 97.5)
    world.start_route = lambda seed=None: "0000abcd"
    env = SettingsEnv(world)
    env.monitor = SpeedDashboard()
    result = st.Driver(env, NoControl(), lambda *a: None, 0.5).trial(START, None, "Essai")
    assert abs(env.monitor.gained - result["points"]) < 0.5 and result["points"] > 4, (env.monitor.gained, result)
    env.monitor.close()


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("OK", name)
