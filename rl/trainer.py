"""Boucle d'entraînement RL : collecte -> mise à jour de PPO -> sauvegarde -> journal.

`train` ne dépend pas de Windows : il reçoit un environnement quelconque offrant
reset() / step() (le vrai jeu via DrivingEnv, ou le simulateur).
"""

import csv
import os
import time
from collections import Counter, deque
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # Sauvegarde les courbes sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import RUNS_DIR
from .env import RespawnError
from .policy import BrakeHold, save_policy
from .ppo import PPO, RolloutBuffer

LOG_FIELDS = [
    "update", "total_steps", "reward_per_step", "reward_average", "mean_speed", "mean_brake", "episodes", "mean_episode_length",
    "off_road_share", "off_road", "stuck", "timeout", "lag", "policy_loss", "value_loss", "kl",
    "clip_fraction", "explained_variance", "std_steer", "std_throttle", "std_brake", "brake_starts", "actor_trained",
]


class NoControl:
    """Pas de clavier (simulateur, tests) : jamais de pause."""

    def poll(self):
        return None

    def wait_resume(self):
        return "resume"


def _to_tensor(obs, device):
    return torch.from_numpy(obs).unsqueeze(0).to(device)


def show(monitor, info, reward, done_reason=None, status=""):
    """Envoie une image à la fenêtre de suivi (rl/dashboard.py), s'il y en a une."""
    if monitor is None:
        return
    throttle, brake = info["pedals"]
    monitor.update(info.get("steering", 0.0), throttle, brake, reward, info.get("reward_parts"),
                   info.get("road_left"), info.get("road_right"), info.get("off_road", False), done_reason, status)


def covered_by(env):
    """Nom de la fenêtre qui recouvre le jeu, ou None."""
    return env.covered_by() if hasattr(env, "covered_by") else None


FOCUS_WAIT = 600  # Contrôles, un toutes les 0,2 s : 2 min


def wait_visible(env, control, log, monitor=None, sleep=time.sleep):
    """Si une fenêtre recouvre le jeu, attend que le jeu soit visible ET au premier plan depuis ~1 s.

    Le premier plan est exigé car la touche R part vers la fenêtre active. Retourne "stop" si Échap
    est pressé, sinon None (tout de suite si rien ne recouvre le jeu).
    Jeu visible mais sans la main pendant 2 min (Moonlight déconnecté la nuit) : le programme clique dessus."""
    name = covered_by(env)
    if name is None:
        return None
    env.pad.neutral()
    log(f"\nPause : la fenêtre « {name} » recouvre le jeu. Cliquez sur le jeu pour reprendre (Échap : arrêter).")
    if monitor is not None:
        monitor.update(status="Pause : le jeu est recouvert. Cliquez dessus pour reprendre.")
    clear = idle = 0
    while clear < 5:
        if control.poll() == "stop":
            return "stop"
        visible, focus = covered_by(env) is None, env.has_focus()
        clear = clear + 1 if visible and focus else 0
        idle = idle + 1 if visible and not focus else 0
        if idle >= FOCUS_WAIT and hasattr(env, "take_focus"):
            idle = 0
            log("Personne n'a cliqué sur le jeu depuis 2 min : je lui redonne la main.")
            try:
                env.take_focus()
            except Exception as error:  # Fenêtre arrivée entre-temps, écran qui change : nouvel essai dans 2 min
                log(f"Impossible pour l'instant : {error}")
        sleep(0.2)
    log("Le jeu est de nouveau visible : reprise.")
    return None


def safe_reset(env, control, log, monitor=None):
    """env.reset(), en attendant d'abord que le jeu soit visible. Retourne None si Échap est pressé.

    Un respawn refusé parce qu'une fenêtre est arrivée pendant la vérification est refait."""
    while True:
        if wait_visible(env, control, log, monitor) == "stop":
            return None
        try:
            return env.reset()
        except RespawnError:
            if covered_by(env) is None:
                raise


def collect(env, policy, buffer, obs, config, control, log, monitor=None, status=""):
    """Remplit le tampon. Retourne (obs suivante, statistiques, interruption).

    interruption : None, "pause", "covered" (une fenêtre recouvre le jeu) ou "stop". Après une pause ou
    une fenêtre sur le jeu, la collecte en cours est abandonnée.
    monitor : fenêtre de suivi en direct (rl/dashboard.py), ou None."""
    device = next(policy.parameters()).device
    stats = {"rewards": 0.0, "speed": 0.0, "brake": 0.0, "brake_starts": 0, "off_road_frames": 0, "episodes": 0, "length": 0, "reasons": Counter()}
    episode_length = 0
    env_config = getattr(env, "config", None)
    loop_short = getattr(env_config, "loop_short_steps", 0)
    loop_limit = getattr(env_config, "loop_episodes", 0)
    short_in_a_row = stuck_in_a_row = 0
    hold = BrakeHold(getattr(env_config, "brake_hold_frames", 1))

    while not buffer.is_full():
        command = control.poll()
        if command in ("pause", "stop"):
            env.pad.neutral()
            return obs, stats, command

        raw, log_prob, value = policy.act(_to_tensor(obs, device), held_brake=policy.full_throttle and hold.active)
        env_action = policy.to_env_action(raw)[0].cpu().numpy()
        if policy.full_throttle:
            stats["brake_starts"] += hold.update(env_action[1] > 0.5)
        next_obs, reward, terminated, truncated, info = env.step(env_action)
        if covered_by(env) is not None:
            # L'IA ne voit plus la route : cette image, et la collecte en cours, ne valent rien
            env.pad.neutral()
            return obs, stats, "covered"
        episode_length += 1
        done_reason = (info["reason"] if terminated else "timeout") if (terminated or truncated) else None
        show(monitor, info, reward, done_reason, f"{status} | image {buffer.size + 1}/{buffer.capacity}")

        stats["rewards"] += reward  # Points réellement gagnés, avant l'ajout ci-dessous (qui ne sert qu'à apprendre)
        stats["off_road_frames"] += bool(info.get("off_road", False))
        if truncated:
            # Coupure par la limite de durée (pas une vraie fin) : on ajoute la valeur estimée de la suite
            reward += config.gamma * policy.value(_to_tensor(next_obs, device)).item()

        buffer.add(obs, raw[0].cpu().numpy(), log_prob.item(), value.item(), reward, terminated or truncated)
        stats["speed"] += info["speed"]
        stats["brake"] += info["pedals"][1]

        obs = next_obs
        if terminated or truncated:
            stats["episodes"] += 1
            stats["length"] += episode_length
            stats["reasons"][info["reason"] if terminated else "timeout"] += 1
            short_in_a_row = short_in_a_row + 1 if terminated and episode_length < loop_short else 0
            stuck_in_a_row = stuck_in_a_row + 1 if terminated and info["reason"] == "stuck" else 0
            episode_length = 0
            hold.reset()
            blocked = None
            if loop_limit and short_in_a_row >= loop_limit:
                blocked = f"{short_in_a_row} épisodes de suite de moins de {loop_short / 15:.0f} s"
            elif loop_limit and stuck_in_a_row >= loop_limit:
                blocked = f"{stuck_in_a_row} fins « voiture arrêtée » de suite"
            if blocked:
                # La voiture repart toujours du même mauvais endroit (ex. un pont)
                short_in_a_row = stuck_in_a_row = 0
                if not unblock(env, monitor, log, f"{blocked} : la voiture semble coincée."):
                    log("Avancez-la plus loin avec les flèches du clavier (jeu au premier plan), "
                        "puis appuyez sur Entrée.")
                    if control.wait_resume() == "stop":
                        return obs, stats, "stop"
            try:
                obs = safe_reset(env, control, log, monitor)
            except RespawnError as error:
                log(f"\n{error}")
                if unblock(env, monitor, log, "Respawn refusé."):
                    try:
                        obs = safe_reset(env, control, log, monitor)
                        if obs is None:
                            return obs, stats, "stop"
                        continue
                    except RespawnError as again:
                        log(f"\n{again}")
                log("Remettez la voiture sur la route à la main, puis appuyez sur Entrée.")
                if control.wait_resume() == "stop":
                    return obs, stats, "stop"
                obs = safe_reset(env, control, log, monitor)
            if obs is None:
                return obs, stats, "stop"
    return obs, stats, None


def unblock(env, monitor, log, why):
    """Déblocage automatique : IA coupée, tout droit à fond pendant quelques secondes.

    Retourne False si l'environnement ne sait pas le faire (il faut alors une pause humaine)."""
    if not hasattr(env, "unstick"):
        env.pad.neutral()
        log(f"\n{why}")
        return False
    seconds = getattr(env.config, "unstick_seconds", 0)
    log(f"\n{why} Déblocage : R, puis tout droit à fond pendant {seconds:.0f} s, IA coupée.")
    if monitor is not None and getattr(monitor, "last_image", None) is not None:
        monitor.update(0.0, getattr(env.config, "unstick_throttle", 1.0), 0.0, 0.0, None, None, None, False,
                       None, f"Déblocage : tout droit {seconds:.0f} s (IA coupée)")
    env.unstick()
    return True


def save_progress_plot(rows, path):
    if not rows:
        return
    updates = [row["update"] for row in rows]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(updates, [row["reward_per_step"] for row in rows], alpha=0.4, label="Chaque mise à jour")
    axes[0].plot(updates, [row["reward_average"] for row in rows], label="Moyenne glissante (choix du meilleur)")
    axes[0].legend()
    axes[0].set_title("Récompense moyenne par image")
    axes[1].plot(updates, [row["mean_speed"] for row in rows])
    axes[1].set_title("Vitesse moyenne estimée (1 = vitesse de référence)")
    axes[2].plot(updates, [row["mean_brake"] for row in rows])
    axes[2].set_title("Frein moyen (0 = jamais, 1 = toujours à fond)")
    axes[3].plot(updates, [row["mean_episode_length"] for row in rows])
    axes[3].set_title("Durée moyenne d'un épisode (images)")
    for axis in axes:
        axis.set_xlabel("Mise à jour")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


class BestModelTracker:
    """Décide quand garder l'IA actuelle comme « meilleur modèle » (model_rl.pth).

    Le score est la récompense moyenne des `window` dernières mises à jour où l'acteur apprend. Tant qu'il y en a
    moins, l'IA actuelle est gardée à titre provisoire, sans fixer de record."""

    def __init__(self, window, best=-float("inf"), recent=()):
        self.best = best
        self.recent = deque(recent, maxlen=max(1, window))

    @property
    def average(self):
        return sum(self.recent) / len(self.recent) if self.recent else float("nan")

    def update(self, reward):
        """Ajoute la récompense d'une mise à jour. Retourne "" (ne rien garder), "provisoire" ou "meilleur"."""
        self.recent.append(reward)
        if len(self.recent) < self.recent.maxlen:
            return "provisoire"
        if self.average > self.best:
            self.best = self.average
            return "meilleur"
        return ""


def train(env, policy, config, run_dir=None, best_model_path="model_rl.pth", n_updates=100,
          control=None, log=print, start_update=0, optimizer_state=None, best_reward=-float("inf"), recent_rewards=(),
          monitor=None):
    """Entraîne `policy` par PPO. Retourne la liste des lignes du journal.

    monitor : fenêtre de suivi en direct (rl/dashboard.py), ou None."""
    control = control or NoControl()
    device = next(policy.parameters()).device
    run_dir = run_dir or os.path.join(RUNS_DIR, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, "log.csv")

    ppo = PPO(policy, config)
    if optimizer_state:
        ppo.actor_optimizer.load_state_dict(optimizer_state["actor"])
        ppo.critic_optimizer.load_state_dict(optimizer_state["critic"])
        # La sauvegarde contient aussi les anciens taux d'apprentissage : on applique ceux du réglage actuel
        actor_lrs = [config.actor_lr, config.brake_lr]  # Direction, puis tête du frein s'il y en a une
        for optimizer, lrs in ((ppo.actor_optimizer, actor_lrs), (ppo.critic_optimizer, [config.critic_lr])):
            for group, lr in zip(optimizer.param_groups, lrs):
                group["lr"] = lr

    log(f"Dossier de la session : {run_dir}")
    log("Entrée : pause / reprise. Échap ou Ctrl+C : arrêt propre.")
    obs = safe_reset(env, control, log, monitor)
    if obs is None:  # Échap pendant que le jeu était recouvert
        env.close()
        if monitor is not None:
            monitor.close()
        return []
    obs_shape = obs.shape
    rows, total_steps = [], 0
    tracker = BestModelTracker(config.best_window, best_reward, recent_rewards)
    update = start_update

    try:
        while update < n_updates:
            buffer = RolloutBuffer(config.rollout_steps, obs_shape, policy.RAW_DIM)
            lag_before = env.lag_count
            started = time.perf_counter()
            phase = "l'IA apprend" if update + 1 > config.critic_warmup_updates else "échauffement du critique"
            status = f"Mise à jour {update + 1}/{n_updates} ({phase})"
            obs, stats, interruption = collect(env, policy, buffer, obs, config, control, log, monitor, status)

            if interruption == "stop":
                break
            if interruption in ("pause", "covered"):
                if interruption == "pause":
                    log("Pause (collecte en cours abandonnée). Entrée pour reprendre, Échap pour arrêter.")
                    if control.wait_resume() == "stop":
                        break
                else:
                    log("\nJeu recouvert par une autre fenêtre : collecte en cours abandonnée.")
                obs = safe_reset(env, control, log, monitor)  # Attend que le jeu soit visible
                if obs is None:
                    break
                continue

            update += 1
            total_steps += buffer.size
            with torch.no_grad():
                last_value = policy.value(_to_tensor(obs, device)).item()
            buffer.compute_advantages(last_value, config.gamma, config.gae_lambda)

            env.pad.neutral()  # La voiture ne reçoit plus d'ordres pendant l'apprentissage
            if monitor is not None:
                monitor.update(status=f"Mise à jour {update}/{n_updates} : apprentissage en cours...")
            actor_enabled = update > config.critic_warmup_updates
            ppo_stats = ppo.update(buffer, actor_enabled)

            std = torch.clamp(policy.log_std, min=policy.min_log_std).exp().detach().cpu().numpy()
            reasons, episodes = stats["reasons"], stats["episodes"]
            # Pendant l'échauffement, l'IA ne change pas : ces mises à jour ne comptent pas
            verdict = tracker.update(stats["rewards"] / buffer.size) if actor_enabled else ""
            row = {
                "update": update,
                "total_steps": total_steps,
                "reward_per_step": stats["rewards"] / buffer.size,
                "reward_average": tracker.average,
                "mean_speed": stats["speed"] / buffer.size,
                "mean_brake": stats["brake"] / buffer.size,
                "episodes": episodes,
                "mean_episode_length": stats["length"] / episodes if episodes else float("nan"),
                "off_road_share": stats["off_road_frames"] / buffer.size, "off_road": reasons["off_road"],
                "stuck": reasons["stuck"], "timeout": reasons["timeout"],
                "lag": env.lag_count - lag_before,
                "policy_loss": ppo_stats["policy_loss"], "value_loss": ppo_stats["value_loss"],
                "kl": ppo_stats["kl"], "clip_fraction": ppo_stats["clip_fraction"],
                "explained_variance": ppo_stats["explained_variance"],
                # Mode « toujours à fond » : seule la direction a un écart-type, et on compte les freinages
                "std_steer": std[0], "std_throttle": std[1] if len(std) == 3 else float("nan"),
                "std_brake": std[2] if len(std) == 3 else float("nan"), "brake_starts": stats["brake_starts"],
                "actor_trained": int(actor_enabled),
            }
            rows.append(row)

            new_file = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=LOG_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            save_progress_plot(rows, os.path.join(run_dir, "progress.png"))

            # Meilleur modèle : plus forte récompense moyenne sur les dernières mises à jour (BestModelTracker)
            saved = ""
            if verdict:
                save_policy(policy, best_model_path)
                saved = " | meilleur modèle sauvegardé" if verdict == "meilleur" else " | modèle provisoire sauvegardé"
            # Une copie de l'IA à chaque mise à jour : on peut revenir à n'importe quel moment de la session
            save_policy(policy, os.path.join(run_dir, f"policy_{update:03d}.pth"))

            torch.save(
                {"policy": policy.state_dict(), "update": update, "n_stack": policy.n_stack,
                 "stack_stride": policy.stack_stride, "full_throttle": policy.full_throttle,
                 "brake_on_off": policy.full_throttle, "best_reward": tracker.best,
                 "recent_rewards": list(tracker.recent),
                 "optimizer": {"actor": ppo.actor_optimizer.state_dict(), "critic": ppo.critic_optimizer.state_dict()}},
                os.path.join(run_dir, "latest.pt"),
            )

            log(
                f"Maj {update:3d}/{n_updates} | {time.perf_counter() - started:5.1f}s | "
                f"récomp/image {row['reward_per_step']:6.3f} (moyenne {row['reward_average']:.3f}) | vitesse {row['mean_speed']:.2f} | "
                f"frein {row['mean_brake']:.2f} ({row['brake_starts']} freinages) | hors route {row['off_road_share']:.0%} | "
                f"épisodes {episodes:2d} (route {reasons['off_road']}, "
                f"arrêt {reasons['stuck']}) | KL {row['kl']:.4f} | VarExp {row['explained_variance']:.2f}"
                f"{'' if actor_enabled else ' | échauffement du critique'}{saved}"
            )
            obs = safe_reset(env, control, log, monitor)  # Repart d'une voiture bien placée après l'apprentissage
            if obs is None:
                break
    except KeyboardInterrupt:
        log("\nArrêt demandé (Ctrl+C).")
    finally:
        env.close()
        if monitor is not None:
            monitor.close()
        log(f"Terminé : {update} mises à jour, {total_steps} images. Journal : {csv_path}")
    return rows
