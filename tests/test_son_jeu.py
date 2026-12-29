"""Vérifie l'écoute du jeu, sans carte son ni jeu."""

import csv
import os
import sys
import tempfile
import time
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.speed_trainer import ImageLog, NoControl  # noqa: E402
from son_jeu import BLOCK, RATE, GameSound, Noises, level  # noqa: E402


class FakeStream:
    """Silence, avec un choc de force 0,5 au 20e morceau."""

    def __init__(self, broken=False):
        self.count, self.broken = 0, broken

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def record(self, frames):
        time.sleep(0.001)
        self.count += 1
        if self.broken:
            raise RuntimeError("carte son débranchée")
        return np.full((frames, 1), 0.5 if self.count == 20 else 0.0, dtype=np.float32)


def test_noises():
    noises, found = Noises(), []
    for i in range(300):
        strength = 0.1 if 50 <= i < 60 else 0.3 if i == 65 else 0.02 if i == 200 else 0.0
        noise = noises.step(i * BLOCK / RATE, strength)
        if noise:
            found.append(noise)
    assert len(found) == 2  # Deux coups à moins de 0,3 s : un seul bruit
    assert abs(found[0][0] - 0.5) < 1e-6 and abs(found[0][1] - 0.16) < 1e-6 and found[0][2] == 0.3
    assert level(np.full(480, 0.5)) == 0.5 and level(np.zeros(0)) == 0.0


def test_listening_and_log():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "son.wav")
        sound = GameSound(path, source=lambda: ("faux", FakeStream()))
        time.sleep(0.3)
        log = ImageLog(os.path.join(folder, "images.csv"), time.perf_counter, NoControl(), sound)
        log([0.0] * 12)
        time.sleep(0.05)
        log([0.0] * 12)
        log.close()
        sound.close()
        with open(os.path.join(folder, "images.csv"), encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert [float(r["sound"]) for r in rows] == [0.5, 0.0]  # Le choc n'est lu qu'une fois
        with wave.open(path) as file:
            samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
        assert file.getframerate() == RATE and samples.max() == 16383


def test_broken_sound_card():
    sound = GameSound(source=lambda: ("faux", FakeStream(broken=True)))
    time.sleep(0.1)
    assert np.isnan(sound.take()) and sound.error  # La conduite continue
    sound.close()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"OK {name}")
