"""Test de l'attente de la manette, sans jeu ni vraie manette. Lancer : uv run python tests/test_manette.py"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tester_manette import choose_pad, cycle  # noqa: E402


class FakePad:
    def __init__(self):
        self.sent = []

    def send(self, steering, gas, brake):
        self.sent.append(gas)

    def neutral(self):
        self.sent.append(0)


def test_pulses_until_enter():
    pad = FakePad()
    choose_pad(pad, ask=lambda text: time.sleep(1.8))
    count = len(pad.sent)
    assert pad.sent.count(0.6) == 2 and pad.sent[-1] == 0
    time.sleep(0.5)
    assert len(pad.sent) == count  # Plus aucun appui une fois Entrée pressée


def test_released_after_ctrl_c():
    def stop(_):
        raise KeyboardInterrupt

    for wait in (lambda pad: choose_pad(pad, ask=stop), lambda pad: cycle(pad, 10, sleep=stop)):
        pad = FakePad()
        try:
            wait(pad)
        except KeyboardInterrupt:
            assert pad.sent[-1] == 0
        else:
            raise AssertionError("Ctrl + C ignoré")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK", name)
