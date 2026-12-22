"""Calibration de la vision : couleur de la route et échelle de vitesse.

À faire une fois, puis à refaire si l'on change la météo, l'heure, la saison ou la caméra.
Lancer d'abord : uv run python lancer_jeu.py. Affichez le compteur du jeu (touche U).
Vous conduisez vous-même (clavier ou manette) : ce script ne fait que regarder l'écran.
La voiture doit rester SUR la route pendant les trois phases.

  1. immobile (4 s)                    -> bruit de la mesure de vitesse à l'arrêt
  2. vitesse stable ~50 km/h (8 s)     -> puis tapez la vitesse lue au compteur
  3. vitesse stable ~100 km/h (8 s)    -> puis tapez la vitesse lue au compteur

Le compteur du jeu ne sert qu'à ce réglage : pendant la conduite et l'entraînement, la vitesse
vient uniquement de l'image (flux optique, compteur par vision en tâche de fond à ~80 images/s).
La vitesse « 1 » de la récompense correspond à 130 km/h.

Résultat : rl_calibration.json, lu par l'entraînement.

  uv run python calibrate.py
"""

import time

import cv2
import numpy as np

from rl.calibration import Calibration, fit_road_color, fit_speed
from rl.config import CALIBRATION_PATH, FRAME_TIME, TARGET_FPS, VisionConfig
from rl.vision import RoadAnalyzer
from rl.windows_io import ScreenGrabber

REF_KMH = 130.0
PHASES = [
    ("immobile", 4, "Voiture ARRÊTÉE sur la route (frein).", False),
    ("~50 km/h", 8, "Roulez à vitesse STABLE autour de 50 km/h, sur une portion assez droite.", True),
    ("~100 km/h", 8, "Roulez à vitesse STABLE autour de 100 km/h, sur une portion assez droite.", True),
]
SKIP_SECONDS = 1.0  # On ignore le début de chaque phase (la vitesse se stabilise)


def countdown(seconds):
    for remaining in range(seconds, 0, -1):
        print(f"  {remaining}...", end="", flush=True)
        time.sleep(1)
    print(" go !")


def record(grabber, config, seconds):
    """Images d'analyse (pour la couleur) et vitesses du compteur par vision, 15 fois par seconde."""
    frames, speeds = [], []
    grabber.meter.rates()  # Remise à zéro de la mesure de cadence
    start = next_tick = time.perf_counter()
    while time.perf_counter() - start < seconds:
        next_tick += FRAME_TIME
        frames.append(cv2.resize(grabber.grab(), config.frame_size, interpolation=cv2.INTER_AREA))
        speeds.append(grabber.speed_reading().units)
        time.sleep(max(0.0, next_tick - time.perf_counter()))
    captures_per_s, measures_per_s = grabber.meter.rates()
    skip = int(SKIP_SECONDS * TARGET_FPS)
    return frames, np.array(speeds[skip:]), measures_per_s


def ask_kmh(name):
    while True:
        text = input(f"  Vitesse lue au compteur pendant la phase « {name} » (km/h) : ").replace(",", ".").strip()
        try:
            value = float(text)
            if value > 5:
                return value
        except ValueError:
            pass
        print("  Entrez un nombre, par exemple 52.")


def main():
    config = VisionConfig()
    grabber = ScreenGrabber(config)
    print(__doc__)

    all_frames, rest, phases, rates = [], None, [], []
    for name, seconds, instruction, moving in PHASES:
        input(f"\nPhase « {name} » : {instruction}\nAppuyez sur Entrée, puis cliquez sur la fenêtre du jeu.")
        countdown(5)
        frames, speeds, measures_per_s = record(grabber, config, seconds)
        rates.append(measures_per_s)
        all_frames += frames[::3]  # Une image sur trois suffit pour la couleur
        print(f"  mesure : médiane {np.median(speeds):.2f}, écart-type {np.std(speeds):.2f} "
              f"({measures_per_s:.0f} mesures/s)")
        if moving:
            phases.append((ask_kmh(name), speeds))
        else:
            rest = speeds
    grabber.close()

    road = fit_road_color(all_frames, config)
    speed, slopes = fit_speed(rest, phases, REF_KMH)
    calibration = Calibration(**road, **speed, calibrated=True)

    # ---- Vérifications : on prévient plutôt que de laisser un mauvais réglage fausser l'entraînement
    warnings = []
    if min(rates) < 60:
        warnings.append(f"Le compteur par vision n'a tourné qu'à {min(rates):.0f} mesures/s (il en faut ~80). "
                        "Fermez les autres applications.")
    if calibration.units_per_kmh <= 0:
        warnings.append("La vitesse mesurée n'augmente pas quand la voiture roule. Regardez debug_vision.py : "
                        "la zone bleue doit couvrir du sol texturé (herbe, bord de route).")
    elif max(slopes) > 1.25 * min(slopes):
        warnings.append(f"La mesure n'est pas proportionnelle à la vitesse (pentes {slopes[0]:.4f} et "
                        f"{slopes[1]:.4f} par km/h, écart de plus de 25 %). Refaites la calibration à vitesse "
                        "bien stable ; si l'écart persiste, la mesure de vitesse est peu fiable.")
    noise = float(np.std(rest))
    if calibration.units_per_kmh > 0 and noise > 10 * calibration.units_per_kmh:
        warnings.append(f"Le bruit à l'arrêt correspond à plus de 10 km/h ({noise / calibration.units_per_kmh:.0f}).")

    checker = RoadAnalyzer(calibration, config)
    scores = [checker.analyze(frame, 0.0).road_score for frame in all_frames]
    on_road = float(np.mean(np.array(scores) >= 0.9))
    if on_road < 0.8:
        warnings.append(f"La route n'est reconnue dans les zones de passage que dans {on_road:.0%} des images : "
                        "la voiture est-elle restée sur la route ? Vérifiez avec debug_vision.py.")

    calibration.save(CALIBRATION_PATH)
    print(f"\nCouleur de la route : a={calibration.road_a:.1f} b={calibration.road_b:.1f} tolérance {calibration.road_tol:.1f}")
    print(f"Vitesse : arrêt = {calibration.speed_floor:.2f}, {calibration.units_per_kmh:.4f} unités par km/h, "
          f"vitesse 1 = {REF_KMH:.0f} km/h = {calibration.speed_ref:.2f} unités")
    for (kmh, speeds), slope in zip(phases, slopes):
        estimate = (np.median(speeds) - calibration.speed_floor) / max(calibration.units_per_kmh, 1e-9)
        print(f"  compteur {kmh:.0f} km/h -> mesure par vision {estimate:.0f} km/h")
    print(f"Route reconnue dans les zones de passage : {on_road:.0%} des images")
    print(f"Sauvegardé dans {CALIBRATION_PATH}")
    for message in warnings:
        print(f"\nATTENTION : {message}")
    if not warnings:
        print("\nCalibration cohérente.")


if __name__ == "__main__":
    main()
