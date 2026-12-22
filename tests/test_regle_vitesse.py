"""Tests de la règle de vitesse. Lancer : uv run python tests/test_regle_vitesse.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import regle_vitesse as r  # noqa: E402


def drive(rule, steering, frames):
    return [rule.pedals(steering) for _ in range(frames)]


def test_throttle_drops_in_turns():
    straight = drive(r.SpeedRule(), 0.0, 10)[-1]
    medium = drive(r.SpeedRule(), 0.3, 10)[-1]
    sharp = drive(r.SpeedRule(), -0.6, 10)[-1]  # Même effet à gauche qu'à droite
    assert straight == (r.THROTTLE_STRAIGHT, 0.0)
    assert r.THROTTLE_TURN < medium[0] < r.THROTTLE_STRAIGHT and medium[1] == 0.0
    assert abs(sharp[0] - r.THROTTLE_TURN) < 1e-9 and sharp[1] == 0.0


def test_one_brake_per_turn():
    rule = r.SpeedRule()
    brakes = [b for _, b in drive(rule, 0.9, 100)]
    assert brakes.count(r.BRAKE_FORCE) == r.BRAKE_FRAMES  # Un seul coup de frein, même dans un long virage
    drive(rule, 0.0, 10)
    assert any(b > 0 for _, b in drive(rule, -0.9, 10))  # Nouveau virage : nouveau freinage


def test_single_odd_prediction_does_not_brake():
    rule = r.SpeedRule()
    drive(rule, 0.0, 10)
    assert all(b == 0 for _, b in drive(rule, 1.0, 1) + drive(rule, 0.0, 10))


def test_no_brake_option_keeps_the_same_throttle():
    with_brake, without = r.SpeedRule(), r.SpeedRule(use_brake=False)
    for steering in [0.0] * 5 + [0.3] * 5 + [0.9] * 20 + [0.0] * 10:
        a, b = with_brake.pedals(steering), without.pedals(steering)
        assert b[1] == 0.0
        assert a == b or a[1] > 0  # Seule différence : pendant le coup de frein


def test_announced_turn_slows_down_and_brakes_early():
    rule = r.SpeedRule()
    drive(rule, 0.0, 10)
    medium = [rule.pedals(0.0, 0.4) for _ in range(5)][-1]  # Virage moyen annoncé : on lève le pied, sans freiner
    assert medium[0] < r.THROTTLE_STRAIGHT and medium[1] == 0.0
    early = [rule.pedals(0.0, 0.9) for _ in range(10)]  # Virage serré annoncé, roues encore droites
    assert sum(b > 0 for _, b in early) == r.BRAKE_FRAMES
    assert all(b == 0 for _, b in drive(rule, 0.9, 20))  # Puis le même virage arrive : pas de second coup de frein


def test_each_turn_of_an_s_bend_gets_its_brake():
    rule = r.SpeedRule()
    first = [rule.pedals(-0.9, -0.9) for _ in range(10)]
    second = [rule.pedals(-0.8, 0.9) for _ in range(10)]  # Encore à gauche, virage à droite annoncé
    assert sum(b > 0 for _, b in first) == sum(b > 0 for _, b in second) == r.BRAKE_FRAMES


def test_stopped_car_restarts_without_braking():
    rule = r.SpeedRule()
    out = [rule.pedals(0.9, 0.9, 0.5) for _ in range(r.STOPPED_FRAMES + r.RESTART_FRAMES - 1)]
    assert out[-r.RESTART_FRAMES :] == [(r.RESTART_THROTTLE, 0.0)] * r.RESTART_FRAMES
    moving = r.SpeedRule()
    assert all(moving.pedals(0.0, 0.0, 9.0)[0] == r.THROTTLE_STRAIGHT for _ in range(100))  # Elle roule : rien


def test_image_change_scale():
    a = np.zeros((27, 128, 3), np.float32)
    assert r.image_change(a, a) == 0 and abs(r.image_change(a, a + 10 / 255) - 10) < 1e-3


def test_never_gas_and_brake_together():
    rule = r.SpeedRule()
    for i in range(300):
        gas, brake = rule.pedals(((i * 37) % 200 - 100) / 100 if i % 60 < 30 else 0.9, ((i * 53) % 200 - 100) / 100)
        assert 0 <= gas <= 1 and 0 <= brake <= 1 and not (gas > 0 and brake > 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
