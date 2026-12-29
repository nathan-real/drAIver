"""Tests de recorder.py (catégories fast et fast_recovery) et de la lecture des clips par train.py, sans jeu ni manette.

  uv run python tests/test_recorder.py
"""

import contextlib
import csv
import glob
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import recorder
import train

N_LOOPS = 130


class FakePad:
    """Carré au tour 2 (départ), rond maintenu aux tours 60 à 62, Ctrl+C à la fin."""

    def __init__(self):
        self.loop = 0

    def get_button(self, button):
        if button == recorder.SQUARE_BUTTON:
            self.loop += 1
            if self.loop > N_LOOPS:
                raise KeyboardInterrupt
            return self.loop == 2
        return 60 <= self.loop <= 62

    def get_axis(self, axis):
        return 0.25 if axis == 0 else -1.0


class FakeCapture:
    hwnd = 0

    def __init__(self):
        self.calls = 0

    def grab(self):
        return np.full((720, 1280, 3), 90, np.uint8)

    def speed(self):
        self.calls += 1
        return None if self.calls < 5 else 100.0


def run_clip(category):
    recorder.fenetre_par_dessus = lambda hwnd: None
    recorder.beep_start = recorder.beep_stop = lambda: None
    recorder.pygame.event.pump = lambda: None
    recorder.FRAME_TIME = 0.0
    with contextlib.redirect_stdout(io.StringIO()):  # Sans pause entre les images, il annonce des retards
        assert recorder.record(FakePad(), FakeCapture(), category) == 1
    folder = glob.glob(os.path.join("dataset", category, "run_*"))[0]
    with open(os.path.join(folder, "driving_log.csv"), newline="") as file:
        return folder, list(csv.DictReader(file))


def test_fast_clip():
    folder, rows = run_clip("fast")
    assert len(rows) == N_LOOPS - 1 == len(os.listdir(os.path.join(folder, "img")))
    assert rows[0]["kmh"] == "" and float(rows[-1]["kmh"]) == 100.0  # Vitesse inconnue au début : case vide
    marked = [i for i, row in enumerate(rows) if row["erreur"] == "1"]
    assert marked == [58]  # Un seul signal, même si le bouton reste enfoncé

    images, steering = train.load_run(folder)
    assert len(images) == len(steering) == len(rows) - (train.MISTAKE_BEFORE + train.MISTAKE_AFTER + 1)


def test_normal_clip_unchanged():
    folder, rows = run_clip("forest")
    assert list(rows[0]) == ["image_path", "steering", "throttle", "brake"]
    images, steering = train.load_run(folder)
    assert len(images) == len(steering) == len(rows)


def test_return_clip():
    """Même format que les clips rapides, avec le côté du retour ; un retour raté (rond) sort des dossiers d'entraînement."""
    class NoMistake(FakePad):
        def get_button(self, button):
            return super().get_button(button) if button == recorder.SQUARE_BUTTON else False

    def run(pad):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            return recorder.record(pad, FakeCapture(), "fast_recovery"), out.getvalue()

    recorder.fenetre_par_dessus = lambda hwnd: None
    recorder.beep_start = recorder.beep_stop = lambda: None
    recorder.pygame.event.pump = lambda: None
    recorder.FRAME_TIME = 0.0
    count, _ = run(FakePad())
    assert count == 0 and glob.glob("dataset/fast_recovery/run_*") == [] and len(glob.glob("dataset/fast_recovery/failed/run_*")) == 1
    count, text = run(NoMistake())
    folders = glob.glob("dataset/fast_recovery/run_*")
    assert count == 1 == len(folders) and "retour depuis la gauche" in text  # Volant à +0,25 : on revient de la gauche
    images, _ = train.load_run(folders[0])
    assert len(images) == N_LOOPS - 1


def test_ignored_frames():
    rows = [{"steering": "0.1", "ignore": "0"} for _ in range(20)]
    for i in (9, 10):
        rows[i] = {"steering": "-0.9", "ignore": "1"}
    keep = train.keep_mask(rows)
    assert not keep[9:11].any() and keep.sum() == 18
    assert np.allclose(train.read_steering(rows), 0.1)  # L'à-coup ne déborde pas sur les voisines
    assert train.keep_mask([{"steering": "0"}] * 3).all()  # Anciens clips, sans la colonne


def test_lead():
    """Avance de 2 images : la réponse vient de plus tard, et une erreur signalée retire aussi les images qui y mènent."""
    keep = np.ones(8, bool)
    keep[5] = False
    later, kept = train.lead_labels(np.arange(8.0), keep, 2)
    assert later[kept].tolist() == [2, 3, 4, 6] and np.flatnonzero(kept).tolist() == [0, 1, 2, 4]


if __name__ == "__main__":
    start = os.getcwd()
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as folder:  # Jamais dans le vrai dataset
                os.chdir(folder)
                try:
                    test()
                finally:
                    os.chdir(start)
            print("OK", name)
