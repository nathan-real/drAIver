"""RL des réglages de vitesse : l'IA apprend 4 nombres (3 vitesses visées et l'anticipation des virages).

Elle garde chaque essai 2 min 30, pour que ses chocs se voient, puis se déplace vers ce qui rapporte le plus.
Points, réglages et raisons : rl/speed_settings.py. Méthode : rl/settings_trainer.py.

  uv run python lancer_jeu.py
  uv run python train_rl_reglages.py --updates 2 --compare 0                               # essai court, ~45 min
  uv run python train_rl_reglages.py --resume rl_runs/<session>/state.json                 # la nuit : jusqu'à 14, ~5 h
  uv run python train_rl_reglages.py --resume rl_runs/<session>/state.json --compare 120   # comparaison avec la règle, 2 h
  uv run python train_rl_reglages.py --sim --updates 4 --compare 10                        # sans le jeu, quelques secondes

Entrée = pause / reprise, Échap = arrêt propre. Réglage appris : model_rl_reglages.json, à chronométrer avec
play_rl_vitesse.py --reglages model_rl_reglages.json --km 6.5. Journaux : rl_runs/reglages_<date>/.
"""

import argparse
import json
import os

import torch

from rl.settings_trainer import KIND, run
from rl.speed_settings import SettingsConfig, SettingsEnv
from train_rl_vitesse import countdown

MODEL = "model_rl_reglages.json"


def main():
    parser = argparse.ArgumentParser(description="RL des réglages de vitesse, volant bloqué")
    parser.add_argument("--resume", help="state.json d'une session à continuer")
    parser.add_argument("--updates", type=int, default=14, help="Nombre total de mises à jour (~21 min chacune)")
    parser.add_argument("--compare", type=float, default=0, help="Comparaison finale avec la règle, en minutes (défaut : aucune)")
    parser.add_argument("--output", help=f"Réglage enregistré (défaut : {MODEL}, rien avec --sim)")
    parser.add_argument("--sim", action="store_true", help="Petit monde simulé à la place du jeu")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi à droite du jeu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    state = run_dir = None
    if args.resume:
        with open(args.resume, encoding="utf-8") as file:
            state = json.load(file)
        if state.get("kind") != KIND:
            raise SystemExit("Cette session n'est pas un RL des réglages.")
        run_dir = os.path.dirname(os.path.abspath(args.resume))
        print(f"Reprise après {len(state['centers']) - 1} mises à jour et {len(state['done'])} essais")

    config, monitor, control = SettingsConfig(), None, None
    if args.sim:
        from rl.speed_sim import ToyWorld

        world, output = ToyWorld(args.seed), args.output
    else:
        from rl.speed_game import GameWorld
        from rl.windows_io import F9Control, keep_awake

        keep_awake()
        if not args.sans_suivi:
            from rl.speed_dashboard import SpeedDashboard

            monitor = SpeedDashboard()  # Avant le clic sur le jeu : sa création peut prendre la main
        world = GameWorld("cuda" if torch.cuda.is_available() else "cpu", steering_model=config.steering_model,
                          far_model=config.far_model)
        control, output = F9Control(), args.output or MODEL
        countdown()
    env = SettingsEnv(world, config)
    env.monitor = monitor
    run(env, args.updates, args.compare, seed=args.seed, run_dir=run_dir, control=control, state=state, best_path=output)
    if monitor is not None:
        monitor.close()


if __name__ == "__main__":
    main()
