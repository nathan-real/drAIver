"""Tests de la vitesse visée. Lancer : uv run python tests/test_vitesse_visee.py"""

import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

import vitesse_image as vi  # noqa: E402
import vitesse_visee as vv  # noqa: E402


def simulate(slope, steering, seconds, kmh):
    """Voiture simplifiée, réglée sur les enregistrements. slope : effet de la pente, en km/h par seconde."""
    rule, speeds, brakes = vv.TargetSpeedRule(), [], []
    for _ in range(int(seconds * 15)):
        gas, brake = rule.pedals(steering, steering, kmh)
        kmh = max(0.0, kmh + ((34 - 18 * kmh / 100) * gas - 29 * brake - 7 + slope) / 15)
        speeds.append(kmh)
        brakes.append(brake)
    return np.array(speeds), np.array(brakes)


def test_holds_speed_uphill_and_downhill():
    for steering, target in ((0.0, vv.SPEED_STRAIGHT), (0.9, vv.SPEED_TURN)):
        for slope in (-6, 0, 6, 12):
            speeds, _ = simulate(slope, steering, 40, target)
            assert abs(speeds[-15:].mean() - target) < 15, (steering, slope, speeds[-1])


def test_starts_from_standstill_even_in_an_uphill_turn():
    speeds, brakes = simulate(-8, 0.9, 20, 0.0)
    assert speeds[-1] > vv.SPEED_TURN - 15 and brakes.max() == 0


def test_brakes_only_when_much_too_fast():
    speeds, brakes = simulate(0, 0.9, 6, 110.0)
    assert brakes[5] == vv.BRAKE_MAX and speeds[45] < 80 and brakes[-1] == 0
    assert simulate(0, 0.9, 5, vv.SPEED_TURN + 5)[1].max() == 0


def test_announced_turn_lowers_the_target():
    rule = vv.TargetSpeedRule()
    [rule.pedals(0.0, 0.0, 100.0) for _ in range(5)]
    assert rule.target == vv.SPEED_STRAIGHT
    [rule.pedals(0.0, -0.9, 100.0) for _ in range(5)]
    assert rule.target == vv.SPEED_TURN


def test_target_rises_slowly_between_two_turns():
    rule = vv.TargetSpeedRule()
    [rule.pedals(0.9, 0.9, 65.0) for _ in range(5)]
    [rule.pedals(0.0, 0.0, 65.0) for _ in range(15)]  # Une seconde de ligne droite
    assert vv.SPEED_TURN < rule.target < vv.SPEED_TURN + 1.2 * vv.TARGET_RISE
    [rule.pedals(0.0, 0.0, 65.0) for _ in range(60)]
    assert rule.target == vv.SPEED_STRAIGHT


def test_impossible_speed_does_not_slam_the_brakes():
    rule = vv.TargetSpeedRule()
    [rule.pedals(0.0, 0.0, 80.0) for _ in range(20)]
    assert rule.pedals(0.0, 0.0, 194.0)[1] == 0 and rule.speed < 90
    rule.pedals(0.0, 0.0, 80.0)
    assert rule.speed == 80.0


def test_unknown_speed_falls_back_to_the_old_rule():
    rule, old = vv.TargetSpeedRule(), vv.SpeedRule()
    for steering in [0.0] * 5 + [0.9] * 20:
        assert rule.pedals(steering, steering, None) == old.pedals(steering, steering)


class FakeGame:
    """Rejoue de vraies bandes enregistrées, comme si le jeu les affichait."""

    def __init__(self, bands, times):
        self.bands, self.times, self.i, self.start = bands, times, 0, None

    def grab(self):
        now = time.perf_counter()
        self.start = self.start or now
        self.i = min(self.i + 1, len(self.bands) - 1)
        time.sleep(max(0.0, self.start + self.times[self.i] - self.times[0] - time.perf_counter()))
        frame = np.zeros((720, 1280, 3), np.uint8)
        top, bottom = vi.BAND[0] * 4, vi.BAND[1] * 4
        frame[top:bottom] = np.repeat(np.repeat(self.bands[self.i], 4, 0), 4, 1)[:, :, None]
        return frame


def test_live_speed_matches_the_counter():
    runs = glob.glob("dataset/vitesse/run_20261222_222745")
    if not runs or not os.path.exists(vi.MODEL_PATH):
        print("  (ignoré : enregistrement ou modèle absent)")
        return
    from enregistrer_vitesse import load_session

    bands, times, speeds, _ = load_session(runs[0])
    first = 6000
    game = FakeGame(bands[first : first + 500], times[first : first + 500])
    live = vi.LiveSpeed("cpu", source_factory=lambda: game)
    errors, costs = [], []
    try:
        time.sleep(0.4)
        while game.i < 450:
            begin = time.perf_counter()
            kmh = live.speed()
            costs.append(time.perf_counter() - begin)
            if kmh is not None:
                errors.append(abs(kmh - speeds[first + game.i]))
            time.sleep(1 / 15)
    finally:
        live.close()
    print(f"  erreur en direct {np.mean(errors):.1f} km/h, {len(errors)}/{len(costs)} réponses, {np.median(costs) * 1e3:.0f} ms")
    assert len(errors) > 0.8 * len(costs) and np.mean(errors) < 10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
