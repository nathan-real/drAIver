"""Enregistre la route et la vitesse du compteur, pour entraîner un modèle à estimer la vitesse à l'image.

  uv run python lancer_jeu.py            # puis afficher le compteur dans le jeu : touche U
  uv run python enregistrer_vitesse.py

Conduisez à la manette, caméra capot. Carré : démarrer / arrêter. Ctrl+C : quitter.
Bips : deux aigus = départ, un long grave = arrêt, trois aigus rapides = une fenêtre recouvre le jeu.

Différences avec recorder.py :
  - ~80 images par seconde au lieu de 15 : à 15, le sol défile trop entre deux images pour voir la vitesse ;
  - image en gris, réduite à 320 × 180, dont on garde la bande de route AU-DESSUS du compteur : le modèle
    ne peut donc pas tricher en lisant l'affichage ;
  - la vitesse est lue ~15 fois par seconde. Les images du compteur sont gardées, pour pouvoir les relire.

Chaque session va dans dataset/vitesse/run_... (environ 80 Mo par minute) :
  route.bin     bandes de route, les unes après les autres (octets)
  compteur.bin  images du compteur (octets)
  mesures.csv   une ligne par image de route : temps, numéro du compteur, vitesse, manette
"""

import csv
import glob
import os
import time
import winsound
from datetime import datetime

import cv2
import numpy as np
import pygame

from compteur_jeu import ZONE, counter_crop, read_speed
from fenetre_jeu import CaptureJeu, fenetre_par_dessus
from recorder import SQUARE_BUTTON, beep_covered, beep_start, beep_stop, read_pads

OUTPUT_DIR = os.path.join("dataset", "vitesse")
FRAME_SIZE = (320, 180)
BAND = (80, 132)  # Lignes gardées sur 180 : de l'horizon jusqu'au-dessus du compteur (qui commence à 132,5)
COUNTER_SHAPE = (ZONE[1] - ZONE[0], ZONE[3] - ZONE[2])
CHECK_PERIOD = 1 / 15  # Lecture du compteur et vérification des fenêtres
MEDIAN_READINGS = 9  # Lectures (~0,6 s) dont la médiane sert à repérer une erreur
MAX_GAP = 10.0  # km/h d'écart avec cette médiane : au-delà, la lecture est jugée fausse
FIELDS = ["t", "counter", "kmh", "steering", "throttle", "brake"]


def road_band(frame):
    """Bande de route en gris, à partir d'une image du jeu de 1280 × 720."""
    code = cv2.COLOR_BGRA2GRAY if frame.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    top, bottom = BAND[0] * 4, BAND[1] * 4  # 720 = 4 × 180 : on découpe avant de réduire, c'est plus rapide
    gray = cv2.cvtColor(frame[top:bottom], code)
    return cv2.resize(gray, (FRAME_SIZE[0], BAND[1] - BAND[0]), interpolation=cv2.INTER_AREA)


class Session:
    """Une session en cours. Rien n'est écrit avant commit() : on peut jeter les dernières images."""

    def __init__(self, output_dir=OUTPUT_DIR):
        self.dir = os.path.join(output_dir, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
        os.makedirs(self.dir)
        self.road_file = open(os.path.join(self.dir, "route.bin"), "wb")
        self.counter_file = open(os.path.join(self.dir, "compteur.bin"), "wb")
        self.csv_file = open(os.path.join(self.dir, "mesures.csv"), "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(FIELDS)
        self.pending = []
        self.frames = self.counters = 0
        self.speeds = []

    def add(self, band, t, pads):
        self.pending.append((band, t, pads))

    def commit(self, crop):
        """Écrit les images en attente. `crop` : compteur de la dernière. Retourne la vitesse lue (ou None)."""
        speed = read_speed(crop)
        last = len(self.pending) - 1
        for i, (band, t, pads) in enumerate(self.pending):
            self.road_file.write(band.tobytes())
            number, kmh = (self.counters, "" if speed is None else speed) if i == last else ("", "")
            self.writer.writerow([f"{t:.4f}", number, kmh, *pads])
        self.counter_file.write(crop.tobytes())
        self.frames += len(self.pending)
        self.counters += 1
        self.speeds.append(np.nan if speed is None else speed)
        self.pending = []
        return speed

    def close(self):
        """Ferme la session (les images non écrites sont jetées) et affiche un bilan."""
        for file in (self.road_file, self.counter_file, self.csv_file):
            file.close()
        speeds = np.array(self.speeds)
        print(f"Session enregistrée : {self.frames} images, {self.counters} lectures du compteur, dans {self.dir}")
        if len(speeds):
            print(f"  Compteur illisible : {np.isnan(speeds).mean():.1%} des lectures")


def drop_misreadings(readings):
    """Retire les lectures fausses du compteur (« 97 » lu « 7 », parfois deux ou trois fois de suite).

    La médiane résiste à ces erreurs, et garde les vrais arrêts brusques (choc contre une barrière)."""
    readings = np.array(readings, float).reshape(-1, 2)
    if len(readings) == 0:
        return readings
    half = MEDIAN_READINGS // 2
    padded = np.pad(readings[:, 1], half, mode="edge")
    median = np.median(np.lib.stride_tricks.sliding_window_view(padded, MEDIAN_READINGS), axis=1)
    return readings[np.abs(readings[:, 1] - median) <= MAX_GAP]


def load_session(run_dir):
    """Relit une session. Retourne (bandes, temps, vitesses, manette), une ligne par image.

    Vitesse : interpolée entre les lectures du compteur ; nan si elle est inconnue."""
    with open(os.path.join(run_dir, "mesures.csv"), newline="") as file:
        rows = list(csv.DictReader(file))
    bands = np.memmap(os.path.join(run_dir, "route.bin"), np.uint8, "r", shape=(len(rows), BAND[1] - BAND[0], FRAME_SIZE[0]))
    t = np.array([float(r["t"]) for r in rows])
    pads = np.array([[float(r[k]) for k in ("steering", "throttle", "brake")] for r in rows], np.float32)

    read = drop_misreadings([(float(r["t"]), float(r["kmh"])) for r in rows if r["kmh"]])
    speeds = np.full(len(t), np.nan)
    if len(read):
        rt, rv = read.T
        speeds = np.interp(t, rt, rv, left=np.nan, right=np.nan)
        after = np.clip(np.searchsorted(rt, t), 1, max(len(rt) - 1, 1)) if len(rt) > 1 else None
        if after is not None:
            speeds[rt[after] - rt[after - 1] > 0.5] = np.nan  # Trou de plus d'une demi-seconde : inconnue
    return bands, t, speeds, pads


def print_total():
    """Bilan de toutes les sessions, par tranche de vitesse : montre ce qui manque."""
    minutes = np.zeros(10)
    for run_dir in sorted(glob.glob(os.path.join(OUTPUT_DIR, "run_*"))):
        _, t, speeds, _ = load_session(run_dir)
        if len(t) > 1:
            known = ~np.isnan(speeds)
            bins = np.clip(speeds[known] // 20, 0, 9).astype(int)
            minutes += np.bincount(bins, minlength=10) * (t[-1] - t[0]) / len(t) / 60
    print(f"\nTotal enregistré : {minutes.sum():.1f} min")
    for i, value in enumerate(minutes):
        label = f"{i * 20:3d} à {i * 20 + 20:3d}" if i < 9 else "180 et plus"
        print(f"  {label:>11} km/h : {value:4.1f} min {'#' * round(value * 5)}")


def start_problem(capture):
    """Raison de ne pas démarrer, ou None."""
    covering = fenetre_par_dessus(capture.hwnd)
    if covering is not None:
        return f"la fenêtre « {covering} » recouvre le jeu"
    if read_speed(counter_crop(capture.grab())) is None:
        return "compteur illisible. Affichez-le dans le jeu avec la touche U, puis réessayez"
    return None


def main():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("Aucune manette détectée : branchez-la, puis relancez.")
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    capture = CaptureJeu()
    print("Affichez le compteur (touche U). Carré : démarrer / arrêter. Ctrl+C : quitter.")

    session = None
    square_was_pressed = False
    try:
        while True:
            pygame.event.pump()
            square_pressed = bool(joystick.get_button(SQUARE_BUTTON))
            if square_pressed and not square_was_pressed:
                if session is not None:
                    session.close()
                    session = None
                    beep_stop()
                else:
                    problem = start_problem(capture)
                    if problem:
                        print(f"Départ refusé : {problem}.")
                        winsound.Beep(400, 300)
                    else:
                        beep_start()
                        session = Session()
                        start = next_check = time.perf_counter()
                        next_print = start + 5
                        print("Enregistrement...")
            square_was_pressed = square_pressed

            if session is None:
                time.sleep(0.02)
                continue

            frame = capture.grab()
            now = time.perf_counter()
            session.add(road_band(frame), now - start, read_pads(joystick))
            if now < next_check:
                continue
            next_check = now + CHECK_PERIOD

            # Les images en attente ne sont écrites que si rien ne recouvre le jeu
            covering = fenetre_par_dessus(capture.hwnd)
            if covering is not None:
                print(f"Session arrêtée : la fenêtre « {covering} » recouvre le jeu.")
                session.close()
                session = None
                beep_covered()
                continue
            speed = session.commit(counter_crop(frame))
            if now >= next_print:
                next_print = now + 5
                shown = "illisible" if speed is None else f"{speed:.0f} km/h"
                rate = session.frames / max(now - start, 0.1)
                print(f"  {now - start:4.0f} s | compteur : {shown} | {rate:.0f} images/s")
    except KeyboardInterrupt:
        pass
    finally:
        if session is not None:
            session.close()
        pygame.quit()
    print_total()


if __name__ == "__main__":
    main()
