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
from son_jeu import BLOCK, RATE, AllSounds, Contacts, GameSound, Noises, level  # noqa: E402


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
        log = ImageLog(os.path.join(folder, "images.csv"), time.perf_counter, NoControl())
        log([0.0] * 12 + [sound.take()])
        time.sleep(0.05)
        log([0.0] * 12 + [sound.take()])
        log.close()
        sound.close()
        with open(os.path.join(folder, "images.csv"), encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert [float(r["sound"]) for r in rows] == [0.5, 0.0]  # Le choc n'est lu qu'une fois
        with wave.open(path) as file:
            samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
        assert file.getframerate() == RATE and samples.max() == 16383


def test_contacts_are_paid_once():
    contacts = Contacts(2, 10, 15)
    strengths = [0.008, 0.03, 0.03, 0.12, 0.25, 0.1, 0, 0, 0.1, 0, 0, 0, 0, 0, 0.04, 0, 0, 0, 0, 0, 0.1]
    steps = [contacts.step(s) for s in strengths]
    assert [s[0] for s in steps if s[0]] == [2, 8, 5, 2, 10]  # Un gros choc (15 en tout), un frottement, un choc
    assert sum(s[1] for s in steps) == 3 and sum(s[2] for s in steps) == 2


class Shocks(FakeStream):
    """Un bruit continu de la force donnée."""

    def __init__(self, strength, broken=False):
        super().__init__(broken)
        self.strength = strength

    def record(self, frames):
        super().record(frames)
        return np.full((frames, 1), self.strength, dtype=np.float32)


def test_all_outputs():
    """Moonlight coupe une sortie et en ajoute une autre : on entend toujours le jeu, sans arrêt ni double compte."""
    present = {"casque": lambda: ("casque", Shocks(0.0)), "ecran": lambda: ("écran", Shocks(0.1))}
    sounds = AllSounds(lambda: dict(present), every=0.05, patience=0.6)
    time.sleep(0.1)
    assert abs(sounds.take() - 0.1) < 1e-6 and sounds.error is None and "casque" in sounds.name
    del present["ecran"]
    present["moonlight"] = lambda: ("moonlight", Shocks(0.3))
    time.sleep(0.4)
    sounds.take()
    time.sleep(0.05)
    assert abs(sounds.take() - 0.3) < 1e-6 and "écran" not in sounds.name
    present.clear()
    time.sleep(0.2)
    assert sounds.take() == 0.0  # Changement en cours : on patiente
    time.sleep(0.8)
    assert np.isnan(sounds.take()) and sounds.error
    present["casque"] = lambda: ("casque", Shocks(0.2))
    time.sleep(0.3)
    assert abs(sounds.take() - 0.2) < 1e-6 and sounds.error is None
    sounds.close()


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
