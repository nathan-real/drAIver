"""Montre ce que la vision "voit" : route, barrières, zones de mesure, vitesse.

C'est l'outil à utiliser AVANT tout entraînement pour vérifier que la détection marche
dans votre jeu, et pour régler les zones de rl/config.py si besoin.

  uv run python debug_vision.py                            # en direct sur l'écran (q : quitter ; F8 : garder l'image)
  uv run python debug_vision.py --image capture.png        # sur une capture d'écran (écrit debug_vision.png)
  uv run python debug_vision.py --sim                      # sur le simulateur (démonstration)

Lancer d'abord : uv run python lancer_jeu.py (fenêtre fixe 1280 × 720, caméra capot).
L'affichage se place à droite du jeu : rien ne doit recouvrir le jeu, car c'est l'écran qui est capturé.
Ce programme ne conduit pas : conduisez vous-même, ou lancez main.py dans un autre terminal.
F8 (même depuis le jeu) enregistre l'image brute et l'image annotée dans captures_vision/.

Légende : vert = route détectée, rouge = barrière détectée (détection désactivée pour l'instant).
Cadres : blanc = capot, vert/rouge = zones de passage, là où la voiture va passer (rouge = hors route),
orange = zones de contact avec une barrière, bleu = zone où la vitesse est mesurée,
jaune = bande de l'image donnée au réseau (processing.py) : l'IA ne voit rien en dehors.
"""

import argparse
import os
import time
from datetime import datetime

import cv2
import numpy as np

from rl.calibration import Calibration
from rl.config import CALIBRATION_PATH, FRAME_TIME, VisionConfig
from rl.vision import RoadAnalyzer, zone_bounds

SCALE = 3  # Agrandissement de l'affichage
LIVE_SCALE = 2  # En direct : 640 × 360, tient à droite du jeu sur un écran 1920 × 1080
LIVE_POSITION = (1280, 0)
WINDOW = "drAIver - vision"
CAPTURE_DIR = "captures_vision"
KEY_F8 = 0x77
# Bande gardée par processing.process_frame : lignes 26 à 53 sur 72, toute la largeur
NETWORK_BOX = (0.0, 26 / 72, 1.0, 53 / 72)


def draw_overlay(frame, result, config, calibration=None, scale=SCALE):
    height, width = frame.shape[:2]
    shown = frame.copy()
    if result.road_mask is not None:
        shown[result.road_mask > 0] = (0.65 * shown[result.road_mask > 0] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
    if result.barrier_mask is not None:
        shown[result.barrier_mask > 0] = (0.3 * shown[result.barrier_mask > 0] + 0.7 * np.array([0, 0, 255])).astype(np.uint8)
    shown = cv2.resize(shown, (width * scale, height * scale), interpolation=cv2.INTER_NEAREST)

    def rectangle(box, color):
        x0, y0, x1, y1 = zone_bounds(box, width, height)
        cv2.rectangle(shown, (x0 * scale, y0 * scale), (x1 * scale - 1, y1 * scale - 1), color, 2)

    rectangle(NETWORK_BOX, (0, 255, 255))
    rectangle(config.hood_box, (255, 255, 255))
    rectangle(config.flow_roi, (255, 120, 0))
    off_color = (0, 0, 255) if result.off_road else (0, 200, 0)
    rectangle(config.path_left, off_color)
    rectangle(config.path_right, off_color)
    rectangle(config.barrier_left, (0, 140, 255))
    rectangle(config.barrier_right, (0, 140, 255))

    lines = [
        f"route G {result.road_left:.2f}  D {result.road_right:.2f}  -> {'HORS ROUTE' if result.off_road else 'sur la route'}",
        f"barriere {result.barrier_ratio:.3f}  -> "
        + (("CONTACT" if result.barrier_contact else "rien") if config.barrier_enabled else "(detection desactivee)"),
        f"vitesse {result.speed:.2f}"
        + (f" = {result.speed * calibration.speed_ref_kmh:.0f} km/h" if calibration and calibration.calibrated else "")
        + f"  (flux {result.speed_units:.2f}, {result.flow_pixels} px)",
    ]
    for index, text in enumerate(lines):
        y = 20 + index * 22
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(shown, (3, y - text_height - 3), (9 + text_width, y + 5), (0, 0, 0), -1)  # Fond noir lisible
        cv2.putText(shown, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return shown


def to_16_9(image):
    # Même rognage que recorder.py / main.py : on retire le haut pour obtenir du 16:9
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    return image[max(0, height - int(width * 9 / 16)) :, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", help="Analyser une capture d'écran au lieu du direct")
    parser.add_argument("--out", default="debug_vision.png", help="Fichier de sortie pour --image")
    parser.add_argument("--sim", action="store_true", help="Utiliser le simulateur")
    parser.add_argument("--calibration", default=CALIBRATION_PATH)
    args = parser.parse_args()

    calibration = Calibration.load(args.calibration)
    config = VisionConfig()
    analyzer = RoadAnalyzer(calibration, config, keep_masks=True)
    if not calibration.calibrated:
        print(f"(Pas de calibration : {args.calibration} absent, valeurs par défaut de Slow Roads.)")

    if args.image:
        image = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise SystemExit(f"Image introuvable : {args.image}")
        frame = cv2.resize(to_16_9(image), config.frame_size, interpolation=cv2.INTER_AREA)
        result = analyzer.analyze(frame, 0.0)
        cv2.imwrite(args.out, draw_overlay(frame, result, config))
        print(f"Écrit : {args.out}")
        return

    if args.sim:
        from rl.sim import SimGame, expert_action

        game = SimGame()
        game.place(speed=10)
        grab, now = game.grab, game.clock
        step = lambda: (game.send(*expert_action(game, 12.0)), game.advance(FRAME_TIME))  # noqa: E731
    else:
        from rl.windows_io import ScreenGrabber, is_pressed

        grabber = ScreenGrabber(config)  # Compteur de vitesse en tâche de fond (~80 mesures/s)
        grab, now = grabber.grab, time.perf_counter
        step = lambda: None  # noqa: E731

    print("Fenêtre ouverte. q ou Échap dans cette fenêtre : quitter.")
    if not args.sim:
        print(f"F8 : enregistrer l'image dans {CAPTURE_DIR}/ (marche aussi depuis le jeu).")
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW, *LIVE_POSITION)
    rate_text, last_rate, f8_was_pressed = "", time.perf_counter(), False
    while True:
        started = time.perf_counter()
        step()
        full = grab()
        frame = cv2.resize(full, config.frame_size, interpolation=cv2.INTER_AREA)
        speed = None if args.sim else grabber.speed_reading()
        result = analyzer.analyze(frame, now(), speed)
        shown = draw_overlay(frame, result, config, calibration, LIVE_SCALE)
        if not args.sim:
            f8_pressed = is_pressed(KEY_F8)
            if f8_pressed and not f8_was_pressed:  # Une seule capture par appui
                os.makedirs(CAPTURE_DIR, exist_ok=True)
                base = os.path.join(CAPTURE_DIR, datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3])
                cv2.imwrite(f"{base}_brute.png", full)
                cv2.imwrite(f"{base}_zones.png", draw_overlay(frame, result, config, calibration))
                print(f"Capture enregistrée : {base}_brute.png")
            f8_was_pressed = f8_pressed
            if started - last_rate > 1.0:  # Cadence du compteur, mise à jour chaque seconde
                rate_text, last_rate = "compteur : {:.0f} captures/s, {:.0f} mesures/s".format(*grabber.meter.rates()), started
            cv2.putText(shown, rate_text, (6, shown.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WINDOW, shown)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
        time.sleep(max(0.0, FRAME_TIME - (time.perf_counter() - started)))
    cv2.destroyAllWindows()
    if not args.sim:
        grabber.close()


if __name__ == "__main__":
    main()
