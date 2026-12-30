"""Fait conduire le RL de vitesse, sans apprentissage ni hasard, et mesure le résultat.

  uv run python play_rl_vitesse.py              # le RL
  uv run python play_rl_vitesse.py --rule       # la règle seule (écart 0) : la référence à battre
  uv run python play_rl_vitesse.py --rule --plus 25                      # la règle, 25 km/h plus vite partout
  uv run python play_rl_vitesse.py --rule --droite 105 --virage 70       # deux vitesses visées séparées
  uv run python play_rl_vitesse.py --rule --volant model_rapide.pth      # un autre modèle de direction
  uv run python play_rl_vitesse.py --correction model_rl_steering.pth    # le volant corrigé par le RL du volant, règle 105 / 85
  uv run python play_rl_vitesse.py --reglages model_rl_reglages.json    # les réglages appris par train_rl_reglages.py
  uv run python play_rl_vitesse.py --km 6.5     # s'arrête après 6,5 km et donne le temps

Entrée = pause, Échap = arrêt, F9 = signaler un choc vu à l'œil (pour vérifier la détection automatique).
Un appui sur R est fait au départ. Journal : journaux/rl_vitesse_<date>.csv
Le son du jeu est gardé à côté (.wav), pour régler la détection des chocs : ne laisser que le son des collisions (son_jeu.py).
"""

import argparse
import csv
import os
import time

import torch

import virage_loin
from rl.config import FRAME_TIME
from rl.speed_env import SpeedConfig, SpeedEnv, load_speed_config
from rl.speed_game import STEERING_MODEL
from rl.settings_trainer import load_settings, load_wheel
from rl.speed_settings import SettingsConfig, SettingsEnv, describe
from rl.speed_policy import SpeedPolicy
from rl.steer_env import SteerEnv, load_steer_config
from rl.steer_trainer import steer_policy
from rl.speed_trainer import ImageLog, NoControl, Stopped, drive, summarize
from son_jeu import GameSound, SoundLost
from tester_manette import choose_pad
from train_rl_vitesse import BEST_MODEL, countdown

ROUTE = "6a461b66"  # Graine (seed) de la route des mesures sur 6,5 km : la même pour Nathan, la règle et le RL


def main():
    parser = argparse.ArgumentParser(description="Conduit avec le RL de vitesse et mesure le résultat")
    parser.add_argument("--model", default=BEST_MODEL)
    parser.add_argument("--rule", action="store_true", help="La règle seule, pour comparer")
    parser.add_argument("--plus", type=float, default=0, help="Avec --rule : km/h ajoutés partout à la vitesse visée")
    parser.add_argument("--droite", type=float, help="Avec --rule : vitesse visée en ligne droite, en km/h")
    parser.add_argument("--virage", type=float, help="Avec --rule : vitesse visée en virage serré, en km/h")
    parser.add_argument("--frein-fort", action="store_true", help="Avec --rule : freiner à 0,8 dès 7 km/h de trop")
    parser.add_argument("--volant", help=f"Modèle de direction (défaut : {STEERING_MODEL}, ou celui avec lequel l'IA a appris)")
    parser.add_argument("--gain", type=float, default=1, help="Multiplie le volant : 1.25 = tourne 25 %% plus fort")
    parser.add_argument("--loin", action="store_true",
                        help="Avec --rule : ralentir jusqu'à 1,5 s avant un virage serré (model_virage_loin.pth)")
    parser.add_argument("--correction", help="Modèle du RL du volant : corrige le volant, avec la règle et les vitesses de son entraînement")
    parser.add_argument("--reglages", help="Réglages appris par train_rl_reglages.py (model_rl_reglages.json)")
    parser.add_argument("--km", type=float, default=0, help="S'arrêter après cette distance (0 : ne pas s'arrêter)")
    parser.add_argument("--route", default=ROUTE, help=f"Graine de la route choisie dans le jeu, notée dans le journal ({ROUTE})")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi à droite du jeu")
    parser.add_argument("--sim", action="store_true", help="Petit monde simulé à la place du jeu")
    args = parser.parse_args()
    if args.correction and (args.rule or args.volant or args.gain != 1):
        parser.error("--correction va sans --rule, --volant ni --gain")
    if args.correction and not os.path.exists(args.correction):
        parser.error(f"{args.correction} n'existe pas")
    if args.reglages and (args.rule or args.correction or args.gain != 1):
        parser.error("--reglages va sans --rule, --correction ni --gain")
    if args.reglages and not os.path.exists(args.reglages):
        parser.error(f"{args.reglages} n'existe pas")
    if args.plus and not args.rule:
        parser.error("--plus va avec --rule")
    if (args.droite or args.virage or args.frein_fort) and not args.rule and not args.correction:
        parser.error("--droite, --virage et --frein-fort vont avec --rule ou --correction")
    if args.loin and not args.rule:
        parser.error("--loin va avec --rule : le RL n'a pas appris avec cette annonce")
    if args.volant and not os.path.exists(args.volant):
        parser.error(f"{args.volant} n'existe pas")

    policy, config = None, SpeedConfig(steering_model=args.volant or STEERING_MODEL,
                                       far_model=virage_loin.MODEL_PATH if args.loin else "",
                                       strong_brake=args.frein_fort)
    config.base_straight = args.droite or config.base_straight
    config.base_turn = args.virage or config.base_turn
    if args.correction:
        saved = torch.load(args.correction, map_location="cpu", weights_only=False)
        config = load_steer_config(saved["steer_config"])
        config.base_straight = args.droite or config.base_straight
        config.base_turn = args.virage or config.base_turn
        policy = steer_policy(config.buttons)
        policy.load_state_dict(saved["policy"])
    if args.reglages:
        config, settings = SettingsConfig(steering_model=args.volant or load_wheel(args.reglages)), load_settings(args.reglages)
    if config.base_turn >= config.base_straight:
        parser.error("La vitesse en virage doit être plus basse que celle en ligne droite")
    if not args.rule and not args.correction and not args.reglages:
        if not os.path.exists(args.model):
            raise SystemExit(f"{args.model} n'existe pas encore : lancez d'abord train_rl_vitesse.py.")
        saved = torch.load(args.model, map_location="cpu", weights_only=False)
        config = load_speed_config(saved["speed_config"])
        config.steering_model = args.volant or config.steering_model  # Par défaut, le volant de son entraînement
        policy = SpeedPolicy(two_settings=config.two_settings)
        policy.load_state_dict(saved["policy"])

    def choose(obs):
        if args.reglages:
            return 0.0, None
        return (args.plus / config.offset_scale if args.rule else policy.act(torch.from_numpy(obs).unsqueeze(0), True)[0].item()), None

    name = "règle seule" + (f" {args.plus:+.0f} km/h" if args.plus else "") if args.rule else args.model
    if args.correction:
        name = f"{args.correction}, règle {config.base_straight:g}/{config.base_turn:g} km/h"
    if args.reglages:
        name = f"{args.reglages} : {describe(settings)}, volant {config.steering_model}"
    if args.rule and (args.droite or args.virage):
        name += f" {config.base_straight:g}/{config.base_turn:g} km/h"
    if args.frein_fort:
        name += ", frein fort"
    if config.steering_model != STEERING_MODEL and not args.reglages:
        name += f", volant {config.steering_model}"
    if args.gain != 1:
        name += f", gain {args.gain:g}"
    if args.loin:
        name += ", annonce à 1,5 s"
    monitor = None
    if args.sim:
        from rl.speed_sim import ToyWorld
        from rl.steer_sim import ToySteerWorld

        world, control = (ToySteerWorld if args.correction else ToyWorld)(1), NoControl()
        args.km = args.km or 3
    else:
        from rl.speed_game import GameWorld
        from rl.windows_io import F9Control, keep_awake

        keep_awake()
        if not args.sans_suivi:
            from rl.speed_dashboard import SpeedDashboard

            monitor = SpeedDashboard()
            monitor.status = f"Conduite : {name}"
        world, control = GameWorld("cuda" if torch.cuda.is_available() else "cpu", steering_model=config.steering_model,
                                   steering_gain=args.gain,
                                   far_model=config.far_model), F9Control()
        choose_pad(world.pad)
        countdown()

    print(f"Route attendue : graine {args.route} (autre route : --route <graine>)")
    env = SettingsEnv(world, config, settings) if args.reglages else (SteerEnv if args.correction else SpeedEnv)(world, config)
    env.monitor = monitor
    os.makedirs("journaux", exist_ok=True)
    path = os.path.join("journaux", time.strftime("rl_vitesse_%Y%m%d_%H%M%S.csv"))
    infos, km, started = [], 0.0, world.clock()
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "km", "kmh", "target", "offset", "steering", "ahead", "brake", "exits", "shocks", "shock_loss",
                         "reason", "f9", "route", "conducteur"])
        sound = None if args.sim else GameSound(path.replace(".csv", ".wav"))
        if sound:
            print(f"Son : {sound.error or sound.name}")
            if sound.error is None:
                env.sound = sound
            else:
                print("Sans le son, les chocs sont devinés à la vitesse, comme avant.")
        images = env.trace = ImageLog(path.replace(".csv", "_images.csv"), world.clock, control)
        try:
            for item in drive(env, choose, 10**9, control, print):
                if item is None:
                    continue
                info = item[3]
                infos.append(info)
                km += info["kmh"] / 3600 * info["frames"] * FRAME_TIME
                writer.writerow([round(world.clock() - started, 2), round(km, 3), round(info["kmh"], 1),
                                 round(info["target"], 1), round(info["offset"], 1), round(info["steering"], 3),
                                 round(info["ahead"], 3), round(info["brake"], 2), info["exits"],
                                 info["shocks"], round(info["shock_loss"], 1), info["reason"],
                                 getattr(control, "seen", 0), args.route, name])
                if info["shocks"]:
                    print(f"Choc entendu à {km:.2f} km (force {info['loudest']:.2f})" if env.sound else
                          f"Choc détecté à {km:.2f} km ({info['shock_loss']:.0f} km/h perdus)")
                elif info["contacts"]:
                    print(f"Frottement à {km:.2f} km (force {info['loudest']:.2f})")
                if info["exits"]:
                    print(f"Sortie détectée à {km:.2f} km ({info['kmh']:.0f} km/h)")
                if len(infos) % (40 if args.correction else 10) == 0:
                    print(f"{km:5.2f} km | {info['kmh']:3.0f} km/h | visé {info['target']:3.0f} "
                          f"(écart {info['offset']:+3.0f})")
                if args.km and km >= args.km:
                    break
        except (Stopped, KeyboardInterrupt):
            pass
        except SoundLost as error:
            print(f"\nArrêt : {error}")
        finally:
            images.close()
            if sound:
                sound.close()
            env.close()
            if monitor is not None:
                monitor.close()
    if infos:
        total = summarize(infos)
        clock = world.clock() - started
        print(f"\n{name}, route {args.route} : {km:.2f} km en {int(clock // 60)} min {clock % 60:02.0f} s (respawns compris) | "
              f"{total['kmh']:.0f} km/h de moyenne | {total['shocks']} chocs et {total['exits']} sorties détectés, "
              f"{getattr(control, 'seen', 0)} signalés avec F9 | {total['respawns']} respawns")
        print(f"Journal : {path}")


if __name__ == "__main__":
    main()
