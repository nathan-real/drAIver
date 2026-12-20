"""Fait conduire le modèle appris par renforcement dans le vrai jeu (équivalent de main.py).

  uv run python play_rl.py                       # utilise model_rl.pth
  uv run python play_rl.py --model autre.pth

Contrairement à main.py, le modèle commande aussi les pédales et utilise les images
précédentes pour percevoir la vitesse. En mode « toujours à fond », il commande le frein et
la voiture accélère à --max-throttle dès qu'il ne freine pas (mettez la même valeur qu'à la
fin de l'entraînement). Il est toujours en mode déterministe (pas de bruit d'exploration).

Flèches : conduite manuelle (comme main.py). Entrée : IA activée / désactivée. Ctrl+C : quitter.
"""

import argparse
import dataclasses
import time

import torch

from rl.config import FRAME_TIME, RL_MODEL_PATH, EnvConfig
from rl.env import FrameStack, action_to_controls, to_model_frame
from rl.policy import ActorCritic, load_policy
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
    args = parser.parse_args()
    env_config = dataclasses.replace(EnvConfig(), max_throttle=args.max_throttle)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_policy(args.model, device=device)
    keep_awake()  # Écran allumé tant que le programme tourne
    screen, pad = ScreenGrabber(), VirtualGamepad()
    stack = FrameStack(policy.n_stack, policy.stack_stride)

    ai_enabled, enter_was_pressed, first_frame = False, False, True
    print(f"Modèle : {args.model} ({policy.n_stack} images empilées)")
    print("Flèches : accélérateur, frein, direction. Entrée : IA on/off. Ctrl+C : quitter.")

    try:
        while True:
            start_time = time.perf_counter()

            # La pile d'images est tenue à jour en permanence, même en conduite manuelle
            frame = to_model_frame(screen.grab())
            if first_frame:
                stack.reset(frame)
                first_frame = False
            else:
                stack.push(frame)

            enter_pressed = is_pressed(KEY_ENTER)
            if enter_pressed and not enter_was_pressed:
                ai_enabled = not ai_enabled
                print("IA activée" if ai_enabled else "IA désactivée (flèches)")
            enter_was_pressed = enter_pressed

            if ai_enabled:
                observation = torch.from_numpy(stack.get()).unsqueeze(0).to(device)
                raw, _, _ = policy.act(observation, deterministic=True)
                pad.send(*action_to_controls(ActorCritic.to_env_action(raw)[0].tolist(), env_config))
            else:
                pad.send(*manual_commands())

            process_time = time.perf_counter() - start_time
            if FRAME_TIME - process_time > 0:
                time.sleep(FRAME_TIME - process_time)
            else:
                print(f"Retard : traitement de {process_time:.3f} s")
    except KeyboardInterrupt:
        print("\nArrêt. Manette virtuelle relâchée.")
        pad.neutral()


if __name__ == "__main__":
    main()
