"""Fait conduire le RL de vitesse, sans apprentissage ni hasard, et mesure le résultat.

  uv run python play_rl_vitesse.py              # le RL
  uv run python play_rl_vitesse.py --rule       # la règle seule (écart 0) : la référence à battre
  uv run python play_rl_vitesse.py --km 6.5     # s'arrête après 6,5 km et donne le temps

Entrée = pause, Échap = arrêt, F9 = signaler une sortie vue à l'œil (pour vérifier la détection automatique).
Un appui sur R est fait au départ. Journal : journaux/rl_vitesse_<date>.csv
"""

import argparse
import csv
import os
import time

import torch

from rl.config import FRAME_TIME
from rl.speed_env import SpeedConfig, SpeedEnv, load_speed_config
from rl.speed_policy import SpeedPolicy
from rl.speed_trainer import NoControl, Stopped, drive, summarize
from train_rl_vitesse import BEST_MODEL, countdown

KEY_F9 = 0x78
ROUTE = "6a461b66"  # Graine (seed) de la route des mesures sur 6,5 km : la même pour Nathan, la règle et le RL


class PlayControl:
    """Clavier de l'entraînement, plus F9."""

    def __init__(self):
        from rl.windows_io import KeyboardControl, is_pressed

        self.keys, self.is_pressed = KeyboardControl(), is_pressed
        self.wait_resume = self.keys.wait_resume
        self.seen, self.f9 = 0, False

    def poll(self):
        pressed = self.is_pressed(KEY_F9)
        if pressed and not self.f9:
            self.seen += 1
            print(f"Sortie {self.seen} signalée (F9)")
        self.f9 = pressed
        return self.keys.poll()


def main():
    parser = argparse.ArgumentParser(description="Conduit avec le RL de vitesse et mesure le résultat")
    parser.add_argument("--model", default=BEST_MODEL)
    parser.add_argument("--rule", action="store_true", help="La règle seule, pour comparer")
    parser.add_argument("--km", type=float, default=0, help="S'arrêter après cette distance (0 : ne pas s'arrêter)")
    parser.add_argument("--route", default=ROUTE, help=f"Graine de la route choisie dans le jeu, notée dans le journal ({ROUTE})")
    parser.add_argument("--sans-suivi", action="store_true", help="Pas de fenêtre de suivi à droite du jeu")
    parser.add_argument("--sim", action="store_true", help="Petit monde simulé à la place du jeu")
    args = parser.parse_args()

    policy, config = SpeedPolicy(), SpeedConfig()
    if not args.rule:
        if not os.path.exists(args.model):
            raise SystemExit(f"{args.model} n'existe pas encore : lancez d'abord train_rl_vitesse.py.")
        saved = torch.load(args.model, map_location="cpu", weights_only=False)
        policy.load_state_dict(saved["policy"])
        config = load_speed_config(saved["speed_config"])

    def choose(obs):
        return (0.0 if args.rule else policy.act(torch.from_numpy(obs).unsqueeze(0), True)[0].item()), None

    name = "règle seule" if args.rule else args.model
    monitor = None
    if args.sim:
        from rl.speed_sim import ToyWorld

        world, control = ToyWorld(1), NoControl()
        args.km = args.km or 3
    else:
        from rl.speed_game import GameWorld
        from rl.windows_io import keep_awake

        keep_awake()
        if not args.sans_suivi:
            from rl.speed_dashboard import SpeedDashboard

            monitor = SpeedDashboard()
            monitor.status = f"Conduite : {name}"
        world, control = GameWorld("cuda" if torch.cuda.is_available() else "cpu"), PlayControl()
        countdown()

    print(f"Route attendue : graine {args.route} (autre route : --route <graine>)")
    env = SpeedEnv(world, config)
    env.monitor = monitor
    os.makedirs("journaux", exist_ok=True)
    path = os.path.join("journaux", time.strftime("rl_vitesse_%Y%m%d_%H%M%S.csv"))
    infos, km, started = [], 0.0, world.clock()
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["t", "km", "kmh", "target", "offset", "steering", "ahead", "brake", "exits", "shocks", "shock_loss",
                         "reason", "f9", "route"])
        images = open(path.replace(".csv", "_images.csv"), "w", newline="")  # Une ligne par image : réglage des chocs
        details = csv.writer(images)
        details.writerow(["t", "kmh", "target", "gas", "brake", "steering", "ahead", "road_left", "road_right", "shock",
                          "exits", "f9"])
        env.trace = lambda values: details.writerow([round(world.clock() - started, 3), *(round(float(v), 3) for v in values),
                                                     getattr(control, "seen", 0)])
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
                                 getattr(control, "seen", 0), args.route])
                if info["shocks"]:
                    print(f"Choc détecté à {km:.2f} km ({info['shock_loss']:.0f} km/h perdus)")
                if info["exits"]:
                    print(f"Sortie détectée à {km:.2f} km ({info['kmh']:.0f} km/h)")
                if len(infos) % 10 == 0:
                    print(f"{km:5.2f} km | {info['kmh']:3.0f} km/h | visé {info['target']:3.0f} "
                          f"(écart {info['offset']:+3.0f})")
                if args.km and km >= args.km:
                    break
        except (Stopped, KeyboardInterrupt):
            pass
        finally:
            images.close()
            env.close()
            if monitor is not None:
                monitor.close()
    if infos:
        total = summarize(infos)
        clock = world.clock() - started
        print(f"\n{name}, route {args.route} : {km:.2f} km en {int(clock // 60)} min {clock % 60:02.0f} s (respawns compris) | "
              f"{total['kmh']:.0f} km/h de moyenne | {total['shocks']} chocs et {total['exits']} sorties détectés, "
              f"{getattr(control, 'seen', 0)} signalées avec F9 | {total['respawns']} respawns")
        print(f"Journal : {path}")


if __name__ == "__main__":
    main()
