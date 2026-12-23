"""Tests du RL de vitesse, sans le jeu. Lancer : uv run python tests/test_rl_vitesse.py"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.speed_env import OBS_SIZE, Reading, SpeedConfig, SpeedEnv  # noqa: E402
from rl.speed_policy import SpeedPolicy  # noqa: E402
from rl.speed_sim import ToyWorld  # noqa: E402
from rl.speed_trainer import LoopGuard, NoControl, drive, speed_ppo_config, train  # noqa: E402
from vitesse_visee import TargetSpeedRule  # noqa: E402


class FixedWorld(ToyWorld):
    """Voiture à vitesse constante ; road(image) donne la part de route à gauche et à droite."""

    def __init__(self, road=lambda i: (1.0, 1.0), change=20.0, covered=()):
        super().__init__()
        self.road, self.change, self.covered, self.reads, self.checks = road, change, covered, 0, 0

    def read(self):
        self.reads += 1
        return Reading(0.0, 0.0, 80.0, *self.road(self.reads), self.change)

    def covered_by(self):
        self.checks += 1
        return "VS Code" if self.checks in self.covered else None


def run(world, decisions):
    env = SpeedEnv(world)
    env.reset()
    results = []
    for _ in range(decisions):
        results.append(env.step(0.0))
        if results[-1][2]:
            break
    return results


def test_reward_is_distance():
    results = run(FixedWorld(), 5)
    assert abs(results[-1][1] - 1.6) < 1e-6 and not results[-1][2]
    assert results[-1][0].shape == (OBS_SIZE,) and results[-1][0].dtype == np.float32


def test_one_penalty_per_exit_then_respawn():
    results = run(FixedWorld(lambda i: (1.0, 1.0) if i < 60 else (0.0, 0.0)), 40)
    assert sum(r[3]["exits"] for r in results) == 1
    assert results[-1][2] and results[-1][3]["reason"] == "off_road"
    assert sum(r[3]["frames"] for r in results) == 60 - 5 - 1 + 60  # ~4 s pour revenir


def test_short_bite_and_recovery():
    # Une roue dans l'herbe 1 s : pas une sortie. Dehors 3,3 s puis retour : une sortie, sans touche R
    short = run(FixedWorld(lambda i: (0.0, 1.0) if 60 <= i < 75 else (1.0, 1.0)), 20)
    assert sum(r[3]["exits"] for r in short) == 0 and not short[-1][2]
    longer = run(FixedWorld(lambda i: (0.0, 1.0) if 60 <= i < 110 else (1.0, 1.0)), 20)
    assert sum(r[3]["exits"] for r in longer) == 1 and not longer[-1][2]


def test_shock_detector():
    from rl.speed_shock import ShockDetector

    def shocks(speeds, off=(), gas=0.35, brake=0.0):
        detector = ShockDetector()
        found = [detector.step(v, gas, brake, i in off) for i, v in enumerate(speeds)]
        return [x for x in found if x]

    hit, edge = [90] * 40 + [80, 65] + [60] * 40, range(38, 43)
    assert len(shocks(hit, edge)) == 1 and 20 < shocks(hit, edge)[0] <= 31
    assert len(shocks([65] * 40 + [60] + [55] * 40, edge)) == 1  # Petit choc à basse vitesse
    assert not shocks(hit)  # Jamais hors route : pas une barrière
    assert not shocks([90] * 40 + [88] * 40, edge)  # Herbe, sans perte de vitesse
    # Vitesse mal estimée dans l'herbe : trop haute (53 -> 83 -> 57), puis trop basse (69 -> 57 -> 71)
    assert not shocks([53] * 40 + [63, 73, 83, 80, 80, 80, 75, 69, 58] + [57] * 40, range(39, 49))
    assert not shocks([69] * 40 + [65, 60, 57, 57, 57, 63, 67] + [71] * 40, range(40, 46))
    assert not shocks([90] * 40 + [90 - 1.9 * i for i in range(20)], range(38, 70), 0.0, 0.9)  # Gros coup de frein


class ShockWorld(FixedWorld):
    """Choc : 80 -> 50 km/h, un côté dans l'herbe pendant 5 images. `then_off` : la voiture sort ensuite."""

    def __init__(self, then_off=False):
        super().__init__(lambda i: (0.0, 1.0) if 80 <= i < 85 else (0.0, 0.0) if then_off and i >= 85 else (1.0, 1.0))

    def read(self):
        r = super().read()
        r.kmh = 80.0 if self.reads < 82 else 50.0
        return r


def test_shock_penalty():
    results = run(ShockWorld(), 12)
    assert sum(r[3]["shocks"] for r in results) == 1 and sum(r[3]["exits"] for r in results) == 0
    assert 15 < sum(r[3]["penalty"] for r in results) < 40
    assert min(r[1] for r in results) < -10
    env = SpeedEnv(FixedWorld())
    assert env.shock_penalty(12) == 15 and env.shock_penalty(50) == env.shock_penalty(90) == 40
    # Un choc qui finit en sortie ne coûte pas deux fois
    results = run(ShockWorld(True), 15)
    assert sum(r[3]["exits"] for r in results) == 1 and abs(sum(r[3]["penalty"] for r in results) - 30) < 1e-6


def test_exit_then_shock_is_paid_once():
    class LongExit(FixedWorld):
        def read(self):
            r = super().read()
            r.kmh = 80.0 if self.reads < 82 else 55.0
            return r

    results = run(LongExit(lambda i: (0.0, 0.0) if 80 <= i < 115 else (1.0, 1.0)), 12)
    assert sum(r[3]["exits"] for r in results) == 1 and sum(r[3]["shocks"] for r in results) == 1
    assert abs(sum(r[3]["penalty"] for r in results) - 30) < 1e-6


def test_old_models_keep_their_rules():
    from rl.speed_env import load_speed_config

    for ceiling in (30, 50):
        path = f"archives/modeles/model_rl_vitesse_plafond{ceiling}.pth"
        config = load_speed_config(torch.load(path, weights_only=False)["speed_config"])
        assert config.max_offset == ceiling and config.decision_frames == 8 and config.shock_max_penalty == 0


def test_no_points_off_road():
    results = run(FixedWorld(lambda i: (1.0, 1.0) if i < 61 else (0.0, 0.0)), 12)
    assert results[-1][3]["progress"] == 0


def test_stuck_car():
    results = run(FixedWorld(change=1.0), 20)
    assert results[-1][3]["reason"] == "stuck" and results[-1][3]["exits"] == 1


def test_zero_offset_is_the_rule():
    a, b = TargetSpeedRule(80, 60), TargetSpeedRule(80, 60)
    rng = np.random.default_rng(0)
    for _ in range(300):
        s, h, v = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 130)
        assert a.pedals(s, h, v) == b.pedals(s, h, v, 0.0, 40, 140)
    a.reset()
    a.pedals(0, 0, 80, 20, 40, 140)
    assert abs(a.target - 100) < 1e-9
    a.pedals(0, 0, 80, 90, 40, 140)
    assert a.target == 140


def test_offset_ceiling():
    from rl.speed_env import load_speed_config

    env = SpeedEnv(FixedWorld())
    env.reset()
    assert abs(env.step(1.4)[3]["offset"] - 42) < 1e-6 and env.step(3.0)[3]["offset"] == 50
    assert env.step(-3.0)[3]["offset"] == -30
    old = SpeedEnv(FixedWorld(), load_speed_config({"offset_scale": 30.0}))  # Modèle d'avant le changement
    old.reset()
    assert old.step(1.4)[3]["offset"] == 30


def test_untrained_policy_drives_like_the_rule():
    policy = SpeedPolicy()
    assert policy.act(torch.randn(8, OBS_SIZE), True)[0].abs().max() == 0


def test_loop_guard():
    guard = LoopGuard(SpeedConfig())
    ends = [guard.step(reason) for _ in range(3) for reason in ("", "", "off_road")]
    assert ends == [False] * 8 + [True]


def test_covered_game_breaks_the_drive():
    env = SpeedEnv(FixedWorld(covered=(4,)))
    items = list(drive(env, lambda obs: (0.0, None), 6, NoControl(), lambda *a: None))
    assert items.count(None) == 1 and len(items) == 7


def test_train_save_and_resume():
    with tempfile.TemporaryDirectory() as folder:
        config, quiet = speed_ppo_config(rollout_steps=64, critic_warmup_updates=1), lambda *a: None
        best, latest = os.path.join(folder, "best.pth"), os.path.join(folder, "latest.pt")
        policy = SpeedPolicy()
        rows = train(SpeedEnv(ToyWorld(1)), policy, config, folder, best, 3, log=quiet)
        assert [r["update"] for r in rows] == [1, 2, 3] and os.path.exists(best)
        assert policy.actor[-1].weight.abs().max() > 0
        checkpoint = torch.load(latest, weights_only=False)
        again = SpeedPolicy()
        rows = train(SpeedEnv(ToyWorld(2)), again, config, folder, best, 4, log=quiet, checkpoint=checkpoint)
        assert [r["update"] for r in rows] == [1, 2, 3, 4]
        assert os.path.exists(os.path.join(folder, "progress.png"))
        with open(os.path.join(folder, "log.csv")) as file:
            assert len(file.readlines()) == 5
        with open(os.path.join(folder, "images.csv")) as file:
            assert len(file.readlines()) == 1 + 64 * 16  # Une ligne par image de la dernière partie


def test_dashboard_follows_the_drive():
    import time

    from rl.speed_dashboard import SpeedDashboard
    from rl.trainer import unblock

    env = SpeedEnv(FixedWorld(lambda i: (1.0, 1.0) if i < 60 else (0.0, 0.4)))
    env.monitor = monitor = SpeedDashboard()
    monitor.status = "Mise à jour 1/160 (échauffement)"
    started = time.perf_counter()
    list(drive(env, lambda obs: (0.5, None), 7, NoControl(), lambda *a: None))
    duration = (time.perf_counter() - started) / (7 * 16)
    cv2_image = monitor.last_image.copy()
    unblock(env, monitor, lambda *a: None, "essai")
    monitor.close()
    print(f"  dessin : {1000 * duration:.0f} ms par image")
    assert monitor.exits == 1 and monitor.km > 0 and duration < 0.04
    assert monitor.lost == 30 and "sortie de route" in monitor.penalty_text
    assert 0 < monitor.gained <= 7 * 1.6  # Même échelle que la récompense : 1,6 par décision à 80 km/h
    if os.environ.get("SUIVI_PNG"):
        import cv2

        cv2.imwrite(os.environ["SUIVI_PNG"], cv2_image)


def test_resized_window_does_not_stop_the_session():
    from fenetre_jeu import ErreurFenetre
    from rl.speed_game import SteadyCapture

    class Source:
        good, tries = True, 0

        def grab(self):
            if not self.good:
                raise ErreurFenetre("essai : mauvaise taille")
            return "image"

    source, waits = Source(), []

    def replace():
        source.tries += 1
        if source.tries < 3:
            raise ErreurFenetre("pas encore")
        source.good = True

    capture = SteadyCapture(source, replace, waits.append)
    assert capture.grab() == "image" and capture.problem() is None
    source.good = False
    assert capture.grab() == "image" and len(waits) == 2
    assert capture.problem() and capture.problem() is None  # Signalé une fois : la collecte est abandonnée

    from mss.exception import ScreenShotError

    class LostScreen(Source):
        made = 0

        def __init__(self):
            LostScreen.made += 1
            self.number = LostScreen.made

        def grab(self):
            if self.number == 1:
                raise ScreenShotError("essai : écran disparu")
            return "nouvel écran"

    capture = SteadyCapture(LostScreen(), lambda: None, waits.append)
    assert capture.grab() == "nouvel écran" and LostScreen.made == 2 and capture.problem()


def test_game_world_matches_main():
    """Mêmes directions que main.py sur une vraie image, et lecture assez rapide."""
    import time

    import cv2

    from model import SteeringNet
    from processing import process_frame
    from rl.speed_game import GameWorld

    image = cv2.imread(IMAGE)
    assert image is not None and image.shape == (720, 1280, 3), IMAGE

    class Live:
        grab = staticmethod(lambda: image)
        speed = staticmethod(lambda: 70.0)
        close = staticmethod(lambda: None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    world = GameWorld(device, live=Live(), pad=ToyWorld())
    reading = world.read()
    model = SteeringNet().to(device)
    model.load_state_dict(torch.load("model.pth", map_location=device))
    x = torch.from_numpy(process_frame(cv2.resize(image, (128, 72), interpolation=cv2.INTER_LINEAR)))
    with torch.no_grad():
        expected = model.eval()(x.permute(2, 0, 1)[None].to(device)).item()
    assert abs(reading.steering - expected) < 1e-5 and reading.features.shape == (100,)
    assert reading.road_left > 0.5 and reading.road_right > 0.5
    started = time.perf_counter()
    for _ in range(30):
        change = world.read().change
    duration = (time.perf_counter() - started) / 30
    print(f"  lecture d'une image : {1000 * duration:.0f} ms")
    assert change == 0 and duration < 0.05


def test_grass_does_not_brake():
    """75 km/h sur la route, l'herbe fait croire à 113 : pas de coup de frein. Sur la route, la règle freine bien."""
    from rl.speed_shock import RoadSpeed

    def most_brake(off_road):
        speed, rule, pedals, brakes = RoadSpeed(), TargetSpeedRule(80, 60), (0.3, 0.0), []
        for i in range(40):
            grass = 15 <= i < 30
            kmh = speed.step(113.0 if grass else 75.0, *pedals, grass and off_road)
            pedals = rule.pedals(0.0, 0.0, kmh)
            brakes.append(pedals[1])
        return max(brakes)

    assert most_brake(off_road=True) == 0 and most_brake(off_road=False) > 0.3

    slowed = RoadSpeed()  # Une vraie baisse hors route est acceptée tout de suite
    slowed.step(90.0, 0.3, 0.0, False)
    assert slowed.step(50.0, 0.3, 0.0, True) == 50.0


def test_steering_gain():
    """Le gain change le volant envoyé au jeu, borné à 1, mais pas celui que mesure le programme."""
    from rl.speed_game import GameWorld

    sent = []

    class Pad:
        send = staticmethod(lambda *values: sent.append(values))
        neutral = respawn = staticmethod(lambda: None)

    world = GameWorld("cpu", live=object(), pad=Pad(), steering_gain=1.25)
    world.send(0.4, 0.5, 0.0)
    world.send(-0.9, 0.0, 0.3)
    assert abs(sent[0][0] - 0.5) < 1e-9 and sent[0][1:] == (0.5, 0.0) and sent[1] == (-1.0, 0.0, 0.3)


def test_far_turn():
    """Avec --loin, l'annonce vient du nouveau modèle : ligne droite -> vitesse haute, virage serré -> vitesse basse."""
    import cv2

    from rl.speed_game import GameWorld
    from virage_loin import MODEL_PATH, FarTurnNet

    net = FarTurnNet().eval()
    x = torch.rand(4, 3, 27, 128)
    with torch.no_grad():
        assert net(x).shape == (4, 3) and ((net.turn(x) >= 0) & (net.turn(x) <= 1)).all()

    class Live:
        grab = staticmethod(lambda: cv2.imread(IMAGE))
        speed = staticmethod(lambda: 70.0)

    world = GameWorld("cpu", live=Live(), pad=ToyWorld(), far_model=MODEL_PATH)
    for turn, target in ((0.0, 80.0), (1.0, 60.0)):
        world.far_model.turn = lambda image, turn=turn: torch.tensor([turn])
        reading, rule = world.read(), TargetSpeedRule(80, 60)
        for _ in range(5):
            rule.pedals(0.0, reading.ahead, 70.0)
        assert abs(rule.target - target) < 1e-6, (turn, rule.target)


def test_strong_brake():
    """Frein à fond dès 5 km/h de trop, relâché à 2 km/h ; sans l'option, le frein reste progressif."""

    class Car(FixedWorld):
        def read(self):
            return Reading(0.0, 0.0, self.shown, 1.0, 1.0, 20.0)  # `kmh` est modifié par le monde simulé

    def pedals(strong, speeds):
        world = Car()
        env = SpeedEnv(world, SpeedConfig(strong_brake=strong, base_straight=80, base_turn=60))
        world.shown = 90.0
        env.reset()
        out = []
        for world.shown in speeds:
            out.append(env._frame()[2:])
        return out

    speeds = (90.0, 86.0, 83.0, 81.0, 83.0, 86.0)
    assert [brake for _, brake in pedals(True, speeds)] == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert max(brake for _, brake in pedals(False, speeds)) < 0.5
    assert all(gas == 0 for gas, brake in pedals(True, speeds) if brake)


def test_two_settings_follow_the_road():
    """Une décision par portion de route : coupée dès qu'un virage est annoncé, et gardée jusqu'à sa fin."""

    class Road(FixedWorld):
        def read(self):
            self.reads += 1
            return Reading(0.0, 0.8 if 60 <= self.reads < 90 else 0.0, 70.0, 1.0, 1.0, 20.0)

    config = SpeedConfig(two_settings=True)
    env = SpeedEnv(Road(), config)
    obs = env.reset()
    assert len(obs) == env.obs_size == OBS_SIZE + 3
    targets, kinds, frames, read = [], [], [], 6
    env.trace = lambda values: targets.append(values[1])
    while len(targets) < 160:
        turn = env.in_turn
        assert obs[OBS_SIZE] == turn
        obs, _, _, info = env.step(-0.5 if turn else 0.5)  # Virage : 15 de moins que la règle ; ligne droite : 15 de plus
        assert info["turn"] == turn
        kinds.append(info["turn"])
        frames.append(info["frames"])
    first = kinds.index(1)
    assert kinds[first + 1] == 0 and sum(kinds) == 1  # Un seul choix pour tout le virage
    assert 30 <= frames[first] <= config.turn_frames
    assert max(targets) == 95 and min(targets) == 45  # 80 + 15 en ligne droite, 60 - 15 en virage
    starts = np.flatnonzero(np.array(targets) < 60)
    assert sum(frames[:first]) <= starts[0] + 2  # Le nouveau choix s'applique dès que le virage est annoncé


def test_two_settings_policy():
    """Chaque réglage a sa sortie : apprendre sur les virages ne change pas le hasard ni le choix en ligne droite."""
    policy = SpeedPolicy(two_settings=True)
    x = torch.randn(6, OBS_SIZE + 3)
    x[:, OBS_SIZE] = torch.tensor([0, 1, 0, 1, 1, 0.0])
    with torch.no_grad():
        policy.actor[-1].bias[:] = torch.tensor([0.5, -0.5])
        raw, log_prob, _ = policy.act(x)
        assert torch.allclose(policy.act(x, True)[0][:, 0], torch.where(x[:, OBS_SIZE] > 0, -0.5, 0.5))
    again, _, _ = policy.evaluate(x, raw)
    assert torch.allclose(again, log_prob, atol=1e-5)
    again[x[:, OBS_SIZE] > 0].sum().backward()
    assert policy.actor[-1].bias.grad[0] == 0 and policy.log_std.grad[0] == 0 and policy.log_std.grad[1] != 0


def test_replace_file_retries():
    from unittest import mock

    from rl import speed_trainer

    with mock.patch.object(speed_trainer.os, "replace", side_effect=[PermissionError, PermissionError, None]) as replace:
        speed_trainer.replace_file("a", "b")
    assert replace.call_count == 3


def test_gamma_per_decision():
    from rl.ppo import RolloutBuffer

    buffer = RolloutBuffer(3, (1,), 1, np.float32)
    for reward in (1.0, 1.0, 1.0):
        buffer.add(np.zeros(1), 0.0, 0.0, 0.0, reward, False)
    buffer.compute_advantages(0.0, np.array([0.5, 0.25, 1.0]), 1.0)
    assert np.allclose(buffer.returns, [1 + 0.5 * 1.25, 1.25, 1.0])


def test_two_settings_training():
    with tempfile.TemporaryDirectory() as folder:
        config, policy = SpeedConfig(two_settings=True), SpeedPolicy(two_settings=True)
        rows = train(SpeedEnv(ToyWorld(3), config), policy, speed_ppo_config(rollout_steps=64, critic_warmup_updates=1),
                     run_dir=folder, n_updates=3, log=lambda *a: None, best_path=os.path.join(folder, "m.pth"))
        assert len(rows) == 3 and rows[-1]["offset_turn"] != 0
        saved = torch.load(os.path.join(folder, "m.pth"), weights_only=False)
        from rl.speed_env import load_speed_config

        assert load_speed_config(saved["speed_config"]).two_settings
        SpeedPolicy(two_settings=True).load_state_dict(saved["policy"])


IMAGE = "settings/capture_capot_2026-12-19_1280x720.png"

if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("OK", name)
