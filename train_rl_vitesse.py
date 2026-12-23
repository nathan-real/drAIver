"""RL de vitesse : l'IA apprend à quelle vitesse prendre chaque portion de route. model.pth garde le volant.

Départ : la règle à 105 / 70 km/h avec le frein fort (0 ou 1 choc sur 6,5 km, étape 25). L'IA apprend à s'en écarter pour rouler plus vite
sans sortir. Option --deux-reglages : un écart pour les lignes droites, un pour les virages, gardé pendant toute la
portion (moins bon en simulation : HISTORIQUE, étape 25).
Détails dans rl/speed_env.py.

  uv run python lancer_jeu.py
  uv run python train_rl_vitesse.py                                          # nouvelle session
  uv run python train_rl_vitesse.py --resume rl_runs/<session>/latest.pt     # continuer
  uv run python train_rl_vitesse.py --sim --updates 5                        # essai sans le jeu

Entrée = pause / reprise, Échap = arrêt propre. Meilleur modèle : model_rl_vitesse.pth, à essayer avec
play_rl_vitesse.py. Journaux et courbes : rl_runs/vitesse_<date>/.
"""

import argparse
import time

import torch

import virage_loin
from rl.speed_env import SpeedConfig, SpeedEnv, load_speed_config
from rl.speed_policy import SpeedPolicy
from rl.speed_trainer import speed_ppo_config, train

BEST_MODEL = "model_rl_vitesse.pth"
STEERING = "model_rapide.pth"  # Volant entraîné avec les clips rapides (HISTORIQUE, étape 24)

BASE_STRAIGHT, BASE_TURN = 105.0, 70.0  # Vitesses visées par la règle de départ


def countdown():
    print("Cliquez sur le jeu, voiture sur la route, compteur caché (U).")
    for remaining in range(5, 0, -1):
        print(f"  démarrage dans {remaining}...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 40)


def main():
    parser = argparse.ArgumentParser(description="RL de vitesse, volant bloqué")
    parser.add_argument("--resume", help="latest.pt d'une session à continuer")
    parser.add_argument("--updates", type=int, default=80, help="Nombre total de mises à jour (~4 min 30 chacune)")
    parser.add_argument("--max-offset", type=float, help="Écart maximal avec la règle, en km/h (défaut : 30, ou celui "
                        "de la session reprise)")
    parser.add_argument("--output", default=None, help=f"Meilleur modèle (défaut : {BEST_MODEL}, rien avec --sim)")
    parser.add_argument("--deux-reglages", action="store_true",
                        help="Un écart par portion de route (moins bon en simulation)")
    parser.add_argument("--sim", action="store_true", help="Petit monde simulé à la place du jeu")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi à droite du jeu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    checkpoint = None
    config = SpeedConfig(two_settings=args.deux_reglages, steering_model=STEERING, far_model=virage_loin.MODEL_PATH,
                         base_straight=BASE_STRAIGHT, base_turn=BASE_TURN, max_offset=30.0, strong_brake=True)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("kind") != "vitesse":
            raise SystemExit("Cette session n'est pas un RL de vitesse (ancien RL : archives/premier_rl/train_rl.py).")
        if checkpoint["speed_config"].get("shock_rules") != SpeedConfig().shock_rules:
            raise SystemExit("Cette session date d'avant les réglages actuels des chocs : ses règles sont différentes, "
                             "il faut repartir de zéro (sans --resume).")
        config = load_speed_config(checkpoint["speed_config"])  # Les règles de la session ne changent pas en route
        print(f"Reprise à la mise à jour {checkpoint['update']}")

    if args.max_offset is not None:
        config.max_offset = args.max_offset
    print(f"Écart avec la règle : de {config.min_offset:.0f} à +{config.max_offset:.0f} km/h")

    monitor = None
    if args.sim:
        from rl.speed_sim import ToyWorld

        world, control, output = ToyWorld(args.seed), None, args.output
    else:
        from rl.speed_game import GameWorld
        from rl.windows_io import F9Control, keep_awake

        keep_awake()
        if not args.sans_suivi:
            from rl.speed_dashboard import SpeedDashboard

            monitor = SpeedDashboard()  # Avant le clic sur le jeu : sa création peut prendre la main
        world = GameWorld("cuda" if torch.cuda.is_available() else "cpu", steering_model=config.steering_model,
                          far_model=config.far_model)
        control, output = F9Control(), args.output or BEST_MODEL
        countdown()
    env = SpeedEnv(world, config)
    env.monitor = monitor
    train(env, SpeedPolicy(two_settings=config.two_settings), speed_ppo_config(), best_path=output, n_updates=args.updates,
          control=control, checkpoint=checkpoint)
    if monitor is not None:
        monitor.close()


if __name__ == "__main__":
    main()
