"""RL du volant : model_rapide.pth conduit, l'IA apprend une petite correction. La règle 105 / 85 choisit la vitesse.

Session d'essai : ~1 h 15 d'entraînement, puis ~40 min de comparaison, avec et sans correction tour à tour.
Le terminal donne la conclusion à la fin. Détails dans rl/steer_env.py.

  uv run python lancer_jeu.py
  uv run python train_rl_steering.py                                                    # essai complet, ~2 h
  uv run python train_rl_steering.py --resume rl_runs/<session>/latest.pt --updates 60  # continuer
  uv run python train_rl_steering.py --resume rl_runs/<session>/latest.pt --updates 0   # comparaison seule
  uv run python train_rl_steering.py --sim --updates 4 --compare 6                      # essai sans le jeu

Entrée = pause / reprise, Échap = arrêt propre. Modèle : model_rl_steering.pth, à essayer avec
play_rl_vitesse.py --correction model_rl_steering.pth. Journaux : rl_runs/steering_<date>/.
"""

import argparse

import torch

from rl.steer_env import SteerConfig, SteerEnv, load_steer_config
from rl.steer_trainer import KIND, run, steer_policy, steer_ppo_config
from train_rl_vitesse import countdown

MODEL = "model_rl_steering.pth"


def main():
    parser = argparse.ArgumentParser(description="RL du volant : correction ajoutée au modèle supervisé")
    parser.add_argument("--resume", help="latest.pt d'une session à continuer")
    parser.add_argument("--updates", type=int, default=16, help="Nombre total de mises à jour (~4 min 30 chacune)")
    parser.add_argument("--compare", type=float, default=40, help="Durée de la comparaison finale, en minutes (0 : aucune)")
    parser.add_argument("--output", help=f"Modèle enregistré (défaut : {MODEL}, rien avec --sim)")
    parser.add_argument("--sim", action="store_true", help="Petit monde simulé à la place du jeu")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi à droite du jeu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    checkpoint, config = None, SteerConfig()
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("kind") != KIND:
            raise SystemExit("Cette session n'est pas un RL du volant.")
        config = load_steer_config(checkpoint["steer_config"])
        print(f"Reprise à la mise à jour {checkpoint['update']}")

    monitor = control = None
    if args.sim:
        from rl.steer_sim import ToySteerWorld

        world, output = ToySteerWorld(args.seed), args.output
    else:
        from rl.speed_game import GameWorld
        from rl.windows_io import F9Control, keep_awake

        keep_awake()
        if not args.sans_suivi:
            from rl.speed_dashboard import SpeedDashboard

            monitor = SpeedDashboard()
        world = GameWorld("cuda" if torch.cuda.is_available() else "cpu", steering_model=config.steering_model,
                          far_model=config.far_model)
        control, output = F9Control(), args.output or MODEL
        countdown()
    env = SteerEnv(world, config)
    env.monitor = monitor
    run(env, steer_policy(config.buttons), steer_ppo_config(), args.updates, args.compare, control=control, checkpoint=checkpoint, best_path=output)
    if monitor is not None:
        monitor.close()


if __name__ == "__main__":
    main()
