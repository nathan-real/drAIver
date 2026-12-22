"""Fait conduire le modèle appris par renforcement dans le vrai jeu (équivalent de main.py).

  uv run python archives/premier_rl/play_rl.py                       # utilise model_rl.pth
  uv run python archives/premier_rl/play_rl.py --model autre.pth

Contrairement à main.py, le modèle commande aussi les pédales et utilise les images
précédentes pour percevoir la vitesse. En mode « toujours à fond », il commande le frein et
la voiture accélère à --max-throttle dès qu'il ne freine pas (mettez la même valeur qu'à la
fin de l'entraînement). La direction est sans hasard ; le frein reste tiré au sort selon la probabilité
donnée par le modèle, comme à l'entraînement, et chaque freinage est tenu ~0,5 s.

Flèches : conduite manuelle (comme main.py). Entrée : IA activée / désactivée. Ctrl+C : quitter.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # Archivé : le programme travaille toujours depuis la racine du projet

import argparse
import dataclasses
import time

import cv2
import torch

from rl.calibration import Calibration
from rl.config import CALIBRATION_PATH, FRAME_TIME, RL_MODEL_PATH, EnvConfig
from rl.dashboard import Dashboard
from rl.env import FrameStack, action_to_controls, to_model_frame
from rl.reward import RewardTracker
from rl.vision import RoadAnalyzer
from rl.policy import BrakeHold, load_policy
from rl.windows_io import (KEY_DOWN, KEY_ENTER, KEY_LEFT, KEY_RIGHT, KEY_UP, ScreenGrabber, VirtualGamepad,
                           is_pressed, keep_awake)


def manual_commands():
    # Les flèches pilotent la manette virtuelle, comme dans main.py
    steering = float(is_pressed(KEY_RIGHT)) - float(is_pressed(KEY_LEFT))
    return steering, float(is_pressed(KEY_UP)), float(is_pressed(KEY_DOWN))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=RL_MODEL_PATH)
    parser.add_argument("--max-throttle", type=float, default=EnvConfig.max_throttle,
                        help="Mode « toujours à fond » : accélérateur quand l'IA ne freine pas")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi en direct à droite du jeu")
    args = parser.parse_args()
    env_config = dataclasses.replace(EnvConfig(), max_throttle=args.max_throttle)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_policy(args.model, device=device)
    keep_awake()  # Écran allumé tant que le programme tourne
    # Fenêtre de suivi à droite du jeu, créée avant le clic sur le jeu (sa création peut prendre la main).
    # Les points sont calculés comme à l'entraînement, pour information seulement.
    monitor = None if args.sans_suivi else Dashboard()
    analyzer = RoadAnalyzer(Calibration.load(CALIBRATION_PATH))
    tracker = RewardTracker()
    screen, pad = ScreenGrabber(), VirtualGamepad()
    stack = FrameStack(policy.n_stack, policy.stack_stride)

    hold = BrakeHold(env_config.brake_hold_frames)
    ai_enabled, enter_was_pressed, first_frame = False, False, True
    print(f"Modèle : {args.model} ({policy.n_stack} images empilées)")
    print("Flèches : accélérateur, frein, direction. Entrée : IA on/off. Ctrl+C : quitter.")

    try:
        while True:
            start_time = time.perf_counter()

            # La pile d'images est tenue à jour en permanence, même en conduite manuelle
            full = screen.grab()
            frame = to_model_frame(full)
            if first_frame:
                stack.reset(frame)
                first_frame = False
            else:
                stack.push(frame)

            enter_pressed = is_pressed(KEY_ENTER)
            if enter_pressed and not enter_was_pressed:
                ai_enabled = not ai_enabled
                hold.reset()
                print("IA activée" if ai_enabled else "IA désactivée (flèches)")
            enter_was_pressed = enter_pressed

            if ai_enabled:
                observation = torch.from_numpy(stack.get()).unsqueeze(0).to(device)
                raw, _, _ = policy.act(observation, deterministic=True, held_brake=policy.full_throttle and hold.active)
                action = policy.to_env_action(raw)[0].tolist()
                if policy.full_throttle:
                    hold.update(action[1] > 0.5)
                controls = action_to_controls(action, env_config)
            else:
                controls = manual_commands()
            pad.send(*controls)

            if monitor is not None:
                small = cv2.resize(full, analyzer.config.frame_size, interpolation=cv2.INTER_AREA)
                vision = analyzer.analyze(small, time.perf_counter(), screen.speed_reading())
                outcome = tracker.step(vision, controls[2] if policy.full_throttle else None)
                monitor.update(*controls, outcome.value, outcome.parts, vision.road_left, vision.road_right,
                               vision.off_road, outcome.reason or None,
                               "IA aux commandes (Entrée : reprendre la main)" if ai_enabled
                               else "Conduite manuelle aux flèches (Entrée : IA)")
                if outcome.terminated:
                    tracker.reset()

            process_time = time.perf_counter() - start_time
            if FRAME_TIME - process_time > 0:
                time.sleep(FRAME_TIME - process_time)
            else:
                print(f"Retard : traitement de {process_time:.3f} s")
    except KeyboardInterrupt:
        print("\nArrêt. Manette virtuelle relâchée.")
        pad.neutral()
    finally:
        screen.close()
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    main()
