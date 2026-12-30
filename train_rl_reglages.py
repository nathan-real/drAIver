"""RL des réglages : l'IA apprend 8 nombres (vitesses visées, anticipation, pédales, force du volant en virage serré).

Elle garde chaque essai 3,3 km, pour que ses chocs se voient, puis se déplace vers ce qui rapporte le plus.
Le programme relance lui-même les routes par les menus du jeu (rl/menus.py) : ne pas toucher à la souris.
Points, réglages et raisons : rl/speed_settings.py. Méthode : rl/settings_trainer.py.

  uv run python lancer_jeu.py
  uv run python train_rl_reglages.py --test-relance 5                                      # 5 routes, 2 fois chacune, sans conduire
  uv run python train_rl_reglages.py --test-hasard 6                                       # la règle deux fois sur 6 routes, ~35 min
  uv run python train_rl_reglages.py --test-hasard 6 --updates 14                           # les deux à la suite : une nuit, ~6 h
  uv run python train_rl_reglages.py --updates 2                                           # essai court, ~45 min
  uv run python train_rl_reglages.py --resume rl_runs/<session>/state.json                 # la nuit : jusqu'à 14, ~5 h
  uv run python train_rl_reglages.py --resume rl_runs/<session>/state.json --compare 120   # comparaison avec la règle, 2 h
  uv run python train_rl_reglages.py --volants model_rapide.pth model_ponts.pth --compare 90   # deux volants, mêmes routes
  uv run python train_rl_reglages.py --depart model_rl_reglages.json --volant model_ponts.pth   # repart de réglages déjà appris, avec un autre volant
  uv run python train_rl_reglages.py --sim --updates 4 --compare 10                        # sans le jeu, quelques secondes

Dans le jeu : couper tous les sons sauf les collisions, volume à 50 (son_jeu.py). Une notification compterait comme un choc.
Entrée = pause / reprise, Échap = arrêt propre. Réglage appris : model_rl_conduite.json, à chronométrer avec
play_rl_vitesse.py --reglages model_rl_conduite.json --km 6.5. Journaux : rl_runs/reglages_<date>/.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from rl.menus import MenuError
from rl.settings_trainer import KIND, POINTS, load_settings, load_wheel, run
from rl.speed_settings import NAMES, START, SettingsConfig, SettingsEnv
from rl.speed_trainer import Stopped
from son_jeu import AllSounds
from tester_manette import choose_pad
from train_rl_vitesse import countdown

MODEL = "model_rl_conduite.json"  # model_rl_reglages.json : les 4 réglages appris le 29/12/2026, gardés pour comparer


def test_restart(world, routes):
    """Relance chaque route deux fois et compare les images de départ, pour vérifier les menus avant une longue session."""
    folder = os.path.join("captures_vision", time.strftime("relance_%Y%m%d_%H%M%S"))
    os.makedirs(folder)
    previous = None
    try:
        for number in range(1, routes + 1):
            seed, images = None, []
            for turn in (1, 2):
                started = time.perf_counter()
                seed = world.start_route(seed)
                took = time.perf_counter() - started
                world.sleep(1.0)
                image = world.live.grab()
                cv2.imwrite(os.path.join(folder, f"{number}_{turn}_{seed}.png"), image)
                images.append(cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA).astype(float).ravel())
                print(f"  {number}/{routes} passage {turn} | seed {seed} | {took:.0f} s")
            same = np.corrcoef(images)[0, 1]
            other = "" if previous is None else f" | avec la route précédente : {np.corrcoef(images[0], previous)[0, 1]:.2f}"
            print(f"      ressemblance des deux départs : {same:.2f}{other}")
            previous = images[0]
        print(f"Relances réussies. Images à comparer à l'œil : {folder}")
    except (MenuError, Stopped) as error:
        print(f"Arrêt : {error or 'Échap'}")
        cv2.imwrite(os.path.join(folder, "blocage.png"), world.live.grab())
        print(f"Capture de l'écran bloqué : {folder}")
    finally:
        world.neutral()
        world.close()


def main():
    parser = argparse.ArgumentParser(description="RL des réglages de conduite")
    parser.add_argument("--resume", help="state.json d'une session à continuer")
    parser.add_argument("--depart", help="Nouvelle session à partir de réglages déjà appris (model_rl_reglages.json)")
    parser.add_argument("--updates", type=int, help="Nombre total de mises à jour, ~23 min chacune (défaut : 14, ou 0 avec --test-hasard seul)")
    parser.add_argument("--volant", help="Modèle de direction de la nouvelle session (défaut : celui de --depart, ou model_rapide.pth)")
    parser.add_argument("--contre", help="Comparaison finale avec ces réglages (.json) au lieu de la règle 105 / 70, avec le même volant")
    parser.add_argument("--compare", type=float, default=0, help="Comparaison finale avec la règle, en minutes (défaut : aucune)")
    parser.add_argument("--test-relance", type=int, default=0, metavar="N", help="Relance N routes deux fois, sans conduire")
    parser.add_argument("--test-hasard", type=int, default=0, metavar="N", help="Conduit la règle deux fois sur N routes")
    parser.add_argument("--volants", nargs="+", metavar="MODÈLE",
                        help="L'ancien volant, puis un ou plusieurs nouveaux : chacun est comparé à l'ancien sur les mêmes routes, "
                             "pendant --compare minutes, sans apprentissage")
    parser.add_argument("--output", help=f"Réglage enregistré (défaut : {MODEL}, rien avec --sim)")
    parser.add_argument("--sim", action="store_true", help="Petit monde simulé à la place du jeu")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi à droite du jeu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.updates is None:
        args.updates = 0 if args.test_hasard else 14

    if args.volants:
        if len(args.volants) < 2:
            parser.error("--volants : donner l'ancien, puis au moins un nouveau")
        if args.resume or not args.compare:
            parser.error("--volants va avec --compare, sans --resume")
        for path in args.volants:
            if not os.path.exists(path):
                parser.error(f"{path} n'existe pas")
    if args.resume and (args.depart or args.volant):
        parser.error("--resume garde déjà ses réglages et son volant : ne pas ajouter --depart ni --volant")
    if args.volant and args.volants:
        parser.error("--volants donne déjà les volants : ne pas ajouter --volant")
    for path in (args.depart, args.volant, args.contre):
        if path and not os.path.exists(path):
            parser.error(f"{path} n'existe pas")
    if args.contre and not args.compare:
        parser.error("--contre va avec --compare")
    start = load_settings(args.depart) if args.depart else START
    state = run_dir = None
    if args.resume:
        with open(args.resume, encoding="utf-8") as file:
            state = json.load(file)
        if state.get("kind") != KIND:
            raise SystemExit("Cette session n'est pas un RL des réglages.")
        if state.get("points") != POINTS:
            raise SystemExit("Cette session date d'avant l'écoute des chocs : ses points ne se comparent plus. "
                             "Nouvelle session à partir de ses réglages : --depart model_rl_reglages.json")
        if len(state["centers"][0]) != len(NAMES):
            raise SystemExit("Cette session apprenait moins de réglages. Nouvelle session à partir des siens : --depart <réglages>.json")
        run_dir = os.path.dirname(os.path.abspath(args.resume))
        print(f"Reprise après {len(state['centers']) - 1} mises à jour et {len(state['done'])} essais")

    if args.sim and args.test_relance:
        parser.error("--test-relance a besoin du jeu")
    wheel = state["steering_model"] if state else args.volant or (load_wheel(args.depart) if args.depart else SettingsConfig.steering_model)
    config, monitor, control = SettingsConfig(steering_model=wheel), None, None
    if not args.volants:
        print(f"Volant : {wheel}")
    if args.sim:
        from rl.speed_sim import RouteWorld

        world, output = RouteWorld(args.seed), args.output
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
        choose_pad(world.pad)
        countdown()
    if args.test_relance:
        return test_restart(world, args.test_relance)
    env = SettingsEnv(world, config)
    env.monitor = monitor
    env.sound = world.sound if args.sim else AllSounds()
    if env.sound.error:
        env.close()
        raise SystemExit(f"Impossible d'écouter le son du jeu : {env.sound.error}")
    print(f"Son écouté : {env.sound.name}. Seulement les collisions, volume du jeu à 50, PC silencieux.")
    run(env, args.updates, args.compare, seed=args.seed, run_dir=run_dir, control=control, state=state, best_path=output,
        repeat=args.test_hasard, start=start, wheels=args.volants,
        against=load_settings(args.contre) if args.contre else START)
    env.sound.close()
    if monitor is not None:
        monitor.close()


if __name__ == "__main__":
    main()
