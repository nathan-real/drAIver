"""Boucle d'entraînement du RL de vitesse (PPO). Fonctionne avec le jeu ou avec le petit monde simulé.

Différences avec rl/trainer.py (direction + frein) :
- pas de touche R après chaque mise à jour : l'apprentissage prend moins de 0,1 s, la voiture continue de rouler ;
- pas de durée maximale d'épisode, et un respawn n'est pas la fin du monde : pour l'IA, la route continue après.
  Une sortie coûte donc sa pénalité et le temps perdu à redémarrer, rien de plus.
"""

import csv
import os
import threading
import time
from dataclasses import replace
from datetime import datetime

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .config import FRAME_TIME, RUNS_DIR, PPOConfig
from .env import RespawnError
from .ppo import PPO, RolloutBuffer
from .speed_env import POINT_FRAMES, SpeedConfig
from .trainer import BestModelTracker, NoControl, covered_by, safe_reset, unblock

REWARD_SCALE = 0.1  # Le critique apprend mieux des valeurs proches de 1

LOG_FIELDS = ["update", "minutes", "score", "score_average", "kmh", "exits", "exits_per_10min", "shocks", "shocks_per_10min",
              "penalty", "respawns", "target",
              "offset_mean", "offset_std", "offset_straight", "offset_turn", "brake", "std", "lag", "kl", "value_loss", "explained_variance",
              "actor_trained"]
DECISION_FIELDS = ["update", "kmh", "target", "offset", "mean_offset", "steering", "ahead", "road_left", "road_right",
                   "brake", "exits", "shocks", "shock_loss", "penalty", "reason", "turn", "frames"]


def speed_ppo_config(**changes):
    # gamma 0.81 : une décision (~1 s) est jugée surtout sur les ~5 s qui suivent. Un choc 5 s plus tard compte encore
    # pour un tiers : 0.81 puissance 5. Sur ~18 s, le hasard des sorties suivantes brouillait tout : en simulation, un
    # essai sur trois faisait alors moins bien que la règle.
    config = replace(PPOConfig(), rollout_steps=256, minibatch_size=64, epochs=8, gamma=0.81, gae_lambda=0.95,
                     actor_lr=3e-4, critic_lr=1e-3, entropy_coef=0.0, target_kl=0.02, critic_warmup_updates=4,
                     best_window=5)
    return replace(config, **changes)


class Stopped(Exception):
    """Échap : arrêt propre."""


class KeyLatch:
    """Lit le clavier à chaque image : une décision dure 0,5 s, un appui bref passerait inaperçu."""

    def __init__(self, control):
        self.control, self.command = control, None

    def __call__(self):
        self.command = self.command or self.control.poll()

    def take(self):
        command, self.command = self.command, None
        return command


def restart(env, control, log):
    """Respawn. Si le jeu le refuse, essaie trois déblocages avant d'appeler à l'aide."""
    failures = 0
    while True:
        try:
            obs = safe_reset(env, control, log, env.monitor)
            if obs is None:
                raise Stopped
            return obs
        except RespawnError as error:
            log(f"\n{error}")
            failures += 1
            if failures % 4:
                unblock(env, env.monitor, log, "Respawn refusé.")
            else:
                env.world.neutral()
                log("Remettez la voiture sur la route à la main, puis appuyez sur Entrée.")
                if control.wait_resume() == "stop":
                    raise Stopped from None


class ImageLog:
    """Journal détaillé, une ligne par image : permet de régler la détection des chocs avec les appuis sur F9."""

    FIELDS = ["t", "kmh", "target", "gas", "brake", "steering", "ahead", "road_left", "road_right", "shock", "exits", "correction",
              "position", "f9", "sound"]

    def __init__(self, path, clock, control, sound=None):
        """sound : écoute du jeu (son_jeu.GameSound), ou None."""
        self.sound = sound
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.FIELDS)
        self.clock, self.control, self.started = clock, control, clock()

    def __call__(self, values):
        self.writer.writerow([round(self.clock() - self.started, 3), *(round(float(v), 3) for v in values),
                              getattr(self.control, "seen", 0), round(self.sound.take(), 4) if self.sound else ""])

    def close(self):
        self.file.close()


class LoopGuard:
    """Voiture reposée toujours au même mauvais endroit : le reconnaître pour la débloquer."""

    def __init__(self, config):
        self.config, self.length, self.short, self.stuck = config, 0, 0, 0

    def step(self, reason, frames=None):
        """À appeler à chaque décision. Retourne True s'il faut débloquer la voiture."""
        self.length += (frames or self.config.decision_frames) / self.config.decision_frames
        if not reason:
            return False
        self.short = self.short + 1 if self.length < self.config.loop_short_steps else 0
        self.stuck = self.stuck + 1 if reason == "stuck" else 0
        self.length = 0
        if max(self.short, self.stuck) < self.config.loop_episodes:
            return False
        self.short = self.stuck = 0
        return True


def drive(env, choose, decisions, control, log, obs=None, guard=None):
    """Conduit pendant `decisions` décisions et les rend une par une : (obs, choix, récompense, info, obs suivante).

    choose(obs) -> (action, extra). Une pause ou une fenêtre sur le jeu rend un élément None, puis la conduite
    reprend après un respawn. Lève Stopped si Échap est pressé."""
    keys = env.on_frame = KeyLatch(control)
    guard = guard or LoopGuard(env.config)
    obs = restart(env, control, log) if obs is None else obs
    env.resume()
    done = 0
    while done < decisions:
        action, extra = choose(obs)
        next_obs, reward, terminated, info = env.step(action)
        command = keys.take()
        covered = covered_by(env) is not None
        if command or covered:
            env.world.neutral()
            if command == "stop":
                raise Stopped
            if command == "pause":
                log("\nPause. Entrée pour reprendre, Échap pour arrêter.")
                if env.monitor is not None:
                    env.monitor.update(status="Pause : Entrée pour reprendre, Échap pour arrêter")
                if control.wait_resume() == "stop":
                    raise Stopped
            obs = restart(env, control, log)
            keys.take()
            guard.length = 0
            yield None
            continue
        done += 1
        if guard.step(info["reason"], info["frames"]):
            unblock(env, env.monitor, log, "La voiture semble coincée.")
        if terminated:
            next_obs = restart(env, control, log)
        yield obs, extra, reward, info, next_obs
        obs = next_obs


def replace_file(source, target, attempts=20):
    """os.replace, en réessayant 2 s : Windows (antivirus, indexation) bloque parfois le fichier un court instant."""
    for attempt in range(attempts):
        try:
            return os.replace(source, target)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.1)


def summarize(infos):
    """Bilan d'une liste d'infos de décisions : vitesse moyenne, sorties..."""
    minutes = sum(i["frames"] for i in infos) * FRAME_TIME / 60
    exits, shocks = sum(i["exits"] for i in infos), sum(i["shocks"] for i in infos)
    offsets = np.array([i["offset"] for i in infos])
    turns, frames = np.array([i["turn"] for i in infos], bool), [i["frames"] for i in infos]

    def mean(name):  # Une décision longue compte plus qu'une courte
        return float(np.average([i[name] for i in infos], weights=frames))

    return {"minutes": minutes, "kmh": mean("kmh"), "exits": exits,
            "exits_per_10min": 10 * exits / minutes, "shocks": shocks, "shocks_per_10min": 10 * shocks / minutes,
            "penalty": sum(i["penalty"] for i in infos), "respawns": sum(bool(i["reason"]) for i in infos),
            "target": mean("target"), "offset_mean": mean("offset"),
            "offset_straight": float(offsets[~turns].mean()) if (~turns).any() else 0.0,
            "offset_turn": float(offsets[turns].mean()) if turns.any() else 0.0,
            "offset_std": float(offsets.std()), "brake": mean("brake")}


def save_plot(rows, path):
    figure = Figure(figsize=(20, 4))
    FigureCanvasAgg(figure)
    x = [r["update"] for r in rows]

    def smooth(name):
        y = np.array([r.get(name, np.nan) for r in rows], float)  # Anciennes sessions : chocs non mesurés
        return np.array([y[max(0, i - 9) : i + 1].mean() for i in range(len(y))]), y

    titles = (("score", "Score (vitesse moins punitions)"), ("kmh", "Vitesse moyenne (km/h)"),
              ("shocks_per_10min", "Chocs par 10 min"), ("exits_per_10min", "Sorties longues par 10 min"))
    for axis, (name, title) in zip(figure.subplots(1, 4), titles):
        mean, raw = smooth(name)
        axis.plot(x, raw, alpha=0.3)
        axis.plot(x, mean, label="moyenne sur 10")
        axis.set_title(title)
        axis.set_xlabel("Mise à jour")
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=100)


def save_model(policy, path, speed_config):
    torch.save({"kind": "vitesse", "policy": policy.state_dict(), "speed_config": vars(speed_config)}, path)


def _append(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def train(env, policy, config, run_dir=None, best_path=None, n_updates=100, control=None, log=print, checkpoint=None):
    """Entraîne `policy` (sur le processeur). Retourne les lignes du journal."""
    control = control or NoControl()
    run_dir = run_dir or os.path.join(RUNS_DIR, datetime.now().strftime("vitesse_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    ppo = PPO(policy, config)
    update, tracker, rows = 0, BestModelTracker(config.best_window), []
    if checkpoint:
        policy.load_state_dict(checkpoint["policy"])
        ppo.actor_optimizer.load_state_dict(checkpoint["optimizer"]["actor"])
        ppo.critic_optimizer.load_state_dict(checkpoint["optimizer"]["critic"])
        update, rows = checkpoint["update"], list(checkpoint["rows"])
        tracker = BestModelTracker(config.best_window, checkpoint["best"], checkpoint["recent"])

    def choose(obs):
        x = torch.from_numpy(obs).unsqueeze(0)
        raw, log_prob, value = policy.act(x)
        return raw.item(), (raw[0].numpy(), log_prob.item(), value.item(), policy.act(x, True)[0].item())

    log(f"Dossier de la session : {run_dir}")
    log("Entrée : pause / reprise. Échap ou Ctrl+C : arrêt propre.")
    obs, guard, plot = None, LoopGuard(env.config), None
    images = env.trace = ImageLog(os.path.join(run_dir, "images.csv"), env.world.clock, control)
    try:
        while update < n_updates:
            if env.monitor is not None:
                phase = "l'IA apprend" if update >= config.critic_warmup_updates else "échauffement"
                env.monitor.start_update()
                env.monitor.status = f"Mise à jour {update + 1}/{n_updates} ({phase})"
            buffer, infos, decisions = RolloutBuffer(config.rollout_steps, (env.obs_size,), 1, np.float32), [], []
            lag = env.lag_count
            while not buffer.is_full():
                for item in drive(env, choose, buffer.capacity - buffer.size, control, log, obs, guard):
                    if item is None:  # Pause ou jeu recouvert : la collecte recommence, il y aurait un trou dedans
                        log("Collecte en cours abandonnée.")
                        buffer.size, infos, decisions = 0, [], []
                        if env.monitor is not None:
                            env.monitor.start_update()
                        continue
                    seen, (raw, log_prob, value, mean), reward, info, obs = item
                    if buffer.is_full():
                        break
                    buffer.add(seen, raw, log_prob, value, reward * REWARD_SCALE, False)
                    infos.append(info)
                    decisions.append({"update": update + 1, "mean_offset": round(mean * env.config.offset_scale, 1),
                                      "reason": info["reason"], "turn": info["turn"], "frames": info["frames"], "exits": info["exits"], "shocks": info["shocks"],
                                      **{k: round(info[k], 2) for k in ("kmh", "target", "offset", "brake", "steering", "shock_loss",
                                                                        "penalty", "ahead", "road_left", "road_right")}})

            update += 1
            with torch.no_grad():
                last_value = policy.value(torch.from_numpy(obs).unsqueeze(0)).item()
            # gamma vaut pour une décision de `decision_frames` images : une portion plus longue compte pour plus de temps
            frames = np.array([i["frames"] for i in infos])
            buffer.compute_advantages(last_value, config.gamma ** (frames / SpeedConfig.decision_frames)
                                      if env.config.two_settings else config.gamma, config.gae_lambda)
            trained = update > config.critic_warmup_updates
            stats = ppo.update(buffer, trained)

            score = float(buffer.rewards.sum()) / REWARD_SCALE * POINT_FRAMES / frames.sum()
            verdict = tracker.update(score) if trained else ""
            row = {"update": update, "score": score, "score_average": tracker.average, **summarize(infos),
                   "std": policy.std.mean().item() * env.config.offset_scale, "lag": env.lag_count - lag, "kl": stats["kl"],
                   "value_loss": stats["value_loss"], "explained_variance": stats["explained_variance"],
                   "actor_trained": int(trained)}
            rows.append(row)
            if env.monitor is not None:
                env.monitor.summary = (f"Mise à jour {update} : {row['kmh']:.0f} km/h, {row['shocks']} choc(s), {row['exits']} sortie(s), "
                                       f"écart moyen {row['offset_mean']:+.1f} km/h")
            _append(os.path.join(run_dir, "log.csv"), LOG_FIELDS, [row])
            _append(os.path.join(run_dir, "decisions.csv"), DECISION_FIELDS, decisions)
            if verdict and best_path:
                save_model(policy, best_path, env.config)
            images.file.flush()
            latest = os.path.join(run_dir, "latest.pt")
            torch.save({"kind": "vitesse", "policy": policy.state_dict(), "speed_config": vars(env.config),
                        "update": update, "best": tracker.best, "recent": list(tracker.recent), "rows": rows,
                        "optimizer": {"actor": ppo.actor_optimizer.state_dict(),
                                      "critic": ppo.critic_optimizer.state_dict()}}, latest + ".tmp")
            replace_file(latest + ".tmp", latest)  # Jamais de sauvegarde à moitié écrite
            if update % 10 == 0:
                save_model(policy, os.path.join(run_dir, f"policy_{update:04d}.pth"), env.config)
                if plot is None or not plot.is_alive():  # Dans un fil séparé : la voiture roule pendant ce temps
                    plot = threading.Thread(target=save_plot, args=(list(rows), os.path.join(run_dir, "progress.png")))
                    plot.start()
            setting = f"{row['offset_mean']:+5.1f}"
            if env.config.two_settings:
                setting = f"droite {row['offset_straight']:+5.1f}, virage {row['offset_turn']:+5.1f}"
            log(f"Maj {update:4d}/{n_updates} | score {score:6.3f} (moyenne {tracker.average:.3f}) | "
                f"{row['kmh']:3.0f} km/h | chocs {row['shocks']} | sorties {row['exits']} | respawns {row['respawns']} | "
                f"écart {setting} km/h | retards {row['lag']}"
                f"{'' if trained else ' | échauffement du critique'}{' | ' + verdict if verdict else ''}")
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé.")
    finally:
        env.trace = None
        images.close()
        env.close()
        if plot is not None:
            plot.join()
        if rows:
            save_plot(rows, os.path.join(run_dir, "progress.png"))
        log(f"Terminé : {update} mises à jour. Pour reprendre : --resume {os.path.join(run_dir, 'latest.pt')}")
    return rows
