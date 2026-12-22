"""Tests de l'enregistrement de la vitesse. Lancer : uv run python tests/test_vitesse.py"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import enregistrer_vitesse as ev  # noqa: E402
from compteur_jeu import ZONE, counter_crop, read_speed  # noqa: E402

# Six vraies images du compteur, l'une sous l'autre, lues à l'œil : route, ligne blanche, herbe, arrêt
SPEEDS = [51.8, 93.0, 100.2, 79.1, 0.0, 100.4]
MAX_ERROR = 1.0  # Le chiffre des dixièmes peut être mal lu sur l'herbe : sans importance pour nous
CROPS = np.split(cv2.imread("settings/exemples_compteur.png", cv2.IMREAD_GRAYSCALE), len(SPEEDS))
PADS = (0.1, 0.5, 0.0)


def game_frame(crop, value=90):
    frame = np.full((720, 1280, 3), value, np.uint8)
    frame[ZONE[0] : ZONE[1], ZONE[2] : ZONE[3]] = crop[:, :, None]
    return frame


def test_reads_real_counters():
    read = [read_speed(crop) for crop in CROPS]
    assert None not in read and max(abs(a - b) for a, b in zip(read, SPEEDS)) < MAX_ERROR, read


def test_missing_counter_is_not_a_number():
    rng = np.random.default_rng(0)
    assert read_speed(np.full((70, 240), 90, np.uint8)) is None
    assert all(read_speed(rng.integers(60, 120, (70, 240)).astype(np.uint8)) is None for _ in range(50))


def test_road_band_never_contains_the_counter():
    a, b = ev.road_band(game_frame(CROPS[0])), ev.road_band(game_frame(CROPS[2]))
    assert a.shape == (ev.BAND[1] - ev.BAND[0], ev.FRAME_SIZE[0]) and (a == b).all()


def test_session_round_trip():
    with tempfile.TemporaryDirectory() as folder:
        session = ev.Session(folder)
        for i in range(12):  # Un compteur toutes les 4 images
            session.add(ev.road_band(game_frame(CROPS[0], 50 + i)), i / 80, PADS)
            if i % 4 == 3:
                session.commit(counter_crop(game_frame(CROPS[0])))
        session.add(ev.road_band(game_frame(CROPS[0], 200)), 1.0, PADS)  # Jamais validée : doit disparaître
        session.close()
        bands, t, speeds, pads = ev.load_session(session.dir)
        assert len(bands) == len(t) == 12 and [int(b[0, 0]) for b in bands] == list(range(50, 62))
        assert np.isnan(speeds[:3]).all() and np.allclose(speeds[3:], 51.8)
        assert np.allclose(pads[0], PADS)
        del bands  # Libère le fichier, sinon Windows refuse d'effacer le dossier


def test_misreadings_are_dropped():
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, "mesures.csv"), "w") as file:
            file.write(",".join(ev.FIELDS) + "\n")
            for i in range(40):
                kmh = 8 if i in (20, 21) else 100 + i / 10  # Deux lectures fausses de suite
                file.write(f"{i / 15},{i},{kmh},0,0,0\n")
        np.zeros((40, ev.BAND[1] - ev.BAND[0], ev.FRAME_SIZE[0]), np.uint8).tofile(os.path.join(folder, "route.bin"))
        bands, _, speeds, _ = ev.load_session(folder)
        assert abs(speeds[20] - 102) < 0.2 and np.nanmin(speeds) >= 100
        del bands


def test_real_sudden_stop_is_kept():
    readings = [(i / 15, 90.0 if i < 20 else 0.0) for i in range(40)]
    assert len(ev.drop_misreadings(readings)) == 40


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
