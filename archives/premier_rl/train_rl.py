"""Entraînement par renforcement (PPO) à partir du modèle supervisé.

L'agent conduit dans le vrai jeu, reçoit des récompenses calculées à partir de l'image seule
(route) et améliore sa politique. Le modèle supervisé model.pth sert de point de
départ : au début l'agent tourne exactement comme avant.

Mode par défaut « toujours à fond » (--mode frein) : la voiture accélère en permanence et l'IA
apprend où freiner ; elle gagne des points sur la route et en perd quand elle freine.
L'accélérateur maximum commence à 0,6 : montez-le (--max-throttle 0.8, puis 1) avec --resume
quand l'IA s'en sort. Ancien mode : --mode vitesse (récompense = vitesse mesurée par vision).

AVANT DE LANCER (voir archives/premier_rl/RECAP_RL.txt) :
  1. uv run python debug_vision.py     -> vérifier que route / vitesse sont bien détectées
  2. uv run python calibrate.py        -> écrit rl_calibration.json
  3. Respawn : touche R du clavier (réglage par défaut). Le jeu doit avoir la main.

  uv run python archives/premier_rl/train_rl.py                                  # nouvel entraînement
  uv run python archives/premier_rl/train_rl.py --resume rl_runs/<session>/latest.pt
  uv run python archives/premier_rl/train_rl.py --resume rl_runs/<session>/latest.pt --max-throttle 0.8
  uv run python archives/premier_rl/train_rl.py --sim --updates 3                # essai sans le jeu (simulateur)

Pendant l'entraînement : Entrée = pause / reprise, Échap ou Ctrl+C = arrêt propre.
Le meilleur modèle est sauvegardé dans model_rl.pth ; journaux et courbes dans rl_runs/.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # Archivé : le programme travaille toujours depuis la racine du projet

import argparse
import dataclasses
import time

import torch

from rl.calibration import Calibration
from rl.config import BC_MODEL_PATH, CALIBRATION_PATH, RL_MODEL_PATH, RUNS_DIR, EnvConfig, PPOConfig
from rl.env import DrivingEnv
from rl.policy import build_policy, check_brake_format, new_policy
from rl.reward import RewardTracker
from rl.trainer import NoControl, train
from rl.vision import RoadAnalyzer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=BC_MODEL_PATH, help="Modèle supervisé de départ")
    parser.add_argument("--resume", help="Reprendre depuis rl_runs/<session>/latest.pt")
    parser.add_argument("--reset-best", action="store_true",
                        help="Avec --resume : oublier le meilleur score enregistré (s'il était faux)")
    parser.add_argument("--updates", type=int, default=200, help="Nombre total de mises à jour")
    parser.add_argument("--rollout-steps", type=int, default=PPOConfig.rollout_steps, help="Images par mise à jour")
    parser.add_argument("--output", default=RL_MODEL_PATH, help="Où sauvegarder le meilleur modèle")
    parser.add_argument("--calibration", default=CALIBRATION_PATH)
    parser.add_argument("--no-calib", action="store_true", help="Passer outre l'absence de calibration (déconseillé)")
    parser.add_argument("--mode", choices=["frein", "vitesse"], default="frein" if EnvConfig.full_throttle else "vitesse",
                        help="frein : toujours à fond, l'IA apprend à freiner (défaut) ; vitesse : ancien mode")
    parser.add_argument("--max-throttle", type=float, default=EnvConfig.max_throttle,
                        help="Accélérateur quand l'IA ne freine pas (mode frein) : 0.6 au début, puis 0.8, puis 1")
    parser.add_argument("--respawn-mode", choices=["gamepad", "keyboard"], default=EnvConfig.respawn_mode)
    parser.add_argument("--respawn-button", default=EnvConfig.respawn_button, help="Bouton de la manette (Y, A, B, X...)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sim", action="store_true", help="Simulateur à la place du jeu (test de la chaîne)")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi en direct à droite du jeu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    ppo_config = dataclasses.replace(PPOConfig(), rollout_steps=args.rollout_steps)
    if not 0.0 < args.max_throttle <= 1.0:
        raise SystemExit("--max-throttle doit être entre 0 et 1.")
    env_config = dataclasses.replace(EnvConfig(), respawn_mode=args.respawn_mode, respawn_button=args.respawn_button,
                                     full_throttle=args.mode == "frein", max_throttle=args.max_throttle)

    calibration = Calibration.load(args.calibration)
    if not calibration.calibrated and not args.sim and not args.no_calib:
        raise SystemExit(
            f"Pas de calibration ({args.calibration}). Lancez d'abord :  uv run python calibrate.py\n"
            "(Sans elle, la couleur de la route et l'échelle de vitesse ne sont pas réglées : la détection\n"
            "des sorties de route et de l'arrêt, donc la récompense, n'ont pas de sens.)"
        )

    # ---- Politique : reprise d'une session ou départ du modèle supervisé
    start_update, optimizer_state, best_reward, recent_rewards = 0, None, -float("inf"), ()
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        check_brake_format(checkpoint, args.resume)
        full_throttle = checkpoint.get("full_throttle", False)
        if full_throttle != env_config.full_throttle:
            raise SystemExit(f"La session reprise est en mode {'frein' if full_throttle else 'vitesse'} : "
                             f"relancez avec --mode {'frein' if full_throttle else 'vitesse'}.")
        policy = new_policy(ppo_config, checkpoint["n_stack"], checkpoint.get("stack_stride", 1), full_throttle).to(device)
        policy.load_state_dict(checkpoint["policy"])
        start_update, optimizer_state = checkpoint["update"], checkpoint["optimizer"]
        recent_rewards = checkpoint.get("recent_rewards", ())
        if not args.reset_best:
            best_reward = checkpoint.get("best_reward", best_reward)
        print(f"Reprise à la mise à jour {start_update} ({args.resume})")
    else:
        policy = build_policy(args.model, ppo_config, env_config.n_stack, device, env_config.stack_stride,
                              env_config.full_throttle)
        print(f"Départ du modèle supervisé : {args.model}")
    if env_config.full_throttle:
        print(f"Mode « toujours à fond » : accélérateur {env_config.max_throttle:.1f} quand l'IA ne freine pas.")
    else:
        print("Mode « vitesse » : l'IA commande l'accélérateur, récompense = vitesse mesurée.")
    env_config = dataclasses.replace(env_config, n_stack=policy.n_stack, stack_stride=policy.stack_stride)

    # ---- Monde : vrai jeu ou simulateur
    analyzer = RoadAnalyzer(calibration)
    monitor = None
    if not args.sim and not args.sans_suivi:
        from rl.dashboard import Dashboard

        monitor = Dashboard()  # Créée avant le clic sur le jeu : sa création peut prendre la main
    if args.sim:
        from rl.sim import SimGame

        game = SimGame(seed=args.seed)
        env = DrivingEnv(game, game, analyzer, RewardTracker(), env_config, clock=game.clock, sleep=game.sleep)
        control = NoControl()
    else:
        from rl.windows_io import KeyboardControl, ScreenGrabber, VirtualGamepad, keep_awake

        keep_awake()  # Écran allumé pendant tout l'entraînement (sinon la capture échoue)
        pad = VirtualGamepad(env_config.respawn_mode, env_config.respawn_button, env_config.respawn_key)
        env = DrivingEnv(ScreenGrabber(), pad, analyzer, RewardTracker(), env_config)
        control = KeyboardControl()
        print("Mettez le jeu au premier plan (cliquez dessus), voiture sur la route.")
        print("Pendant l'entraînement, Entrée = pause et Échap = arrêt, même depuis le jeu : évitez-les.")
        for remaining in range(5, 0, -1):
            print(f"  démarrage dans {remaining}...", end="\r", flush=True)
            time.sleep(1)
        print(" " * 40)

    print(f"Appareil : {device} | {ppo_config.rollout_steps} images par mise à jour | "
          f"{ppo_config.critic_warmup_updates} mises à jour d'échauffement du critique")
    train(env, policy, ppo_config, run_dir=None, best_model_path=args.output, n_updates=args.updates,
          control=control, start_update=start_update, optimizer_state=optimizer_state, best_reward=best_reward,
          recent_rewards=recent_rewards,
          monitor=monitor)


if __name__ == "__main__":
    main()
