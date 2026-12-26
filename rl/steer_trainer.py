"""Entraînement du RL du volant, puis comparaison honnête : la même IA conduit tour à tour avec et sans sa correction.

La comparaison est la leçon de la nuit du 24/12/2026 : les chiffres d'un entraînement ne disent pas si l'IA aide, car la
route change tout le temps. Ici, les deux conduites se relaient toutes les 90 s, sans hasard, sur la même portion du jeu.
"""

import os
import threading
import time
from datetime import datetime

import numpy as np
import torch

from .config import FRAME_TIME, RUNS_DIR
from .ppo import PPO, RolloutBuffer
from .speed_policy import ButtonPolicy, SpeedPolicy
from .speed_trainer import REWARD_SCALE, ImageLog, LoopGuard, NoControl, Stopped, _append, drive, replace_file, restart, speed_ppo_config
from .steer_env import N_STEER_SCALARS

KIND = "volant"
ROLLOUT = 1024  # Décisions par mise à jour : ~4 min 30 de conduite
SETTLE_S = 5.0  # Après un relais, le temps que l'ancienne conduite n'influence plus la mesure
LOG_FIELDS = ["update", "minutes", "score", "kmh", "edge", "shocks_per_10min", "exits_per_10min", "respawns", "correction",
              "active", "lag", "kl", "value_loss", "explained_variance", "actor_trained"]
BLOCK_FIELDS = ["block", "corrected", "minutes", "kmh", "edge", "edge_points", "shocks", "exits", "respawns"]
DECISION_FIELDS = ["phase", "kmh", "correction", "place", "edge_points", "steering", "ahead", "shocks", "shock_loss", "exits",
                   "reason"]


def steer_policy(buttons=True):
    if buttons:
        return ButtonPolicy(N_STEER_SCALARS)
    # 0,3 : un hasard d'environ ±0,09 sur le volant
    return SpeedPolicy(init_std=0.3, scalars=N_STEER_SCALARS)


def steer_ppo_config(**changes):
    # gamma 0,92 par décision de 0,27 s : un coup de volant est jugé surtout sur les ~3 s qui suivent
    return speed_ppo_config(**{"rollout_steps": ROLLOUT, "minibatch_size": 128, "gamma": 0.92, "critic_warmup_updates": 2, **changes})


def summary(infos):
    """Bilan d'une liste de décisions. edge : part du temps avec un côté hors de la route."""
    frames = np.array([i["frames"] for i in infos])
    minutes = frames.sum() * FRAME_TIME / 60
    total = {k: sum(i[k] for i in infos) for k in ("shocks", "exits", "edge_points", "edge_frames")}
    return {"minutes": minutes, "kmh": float(np.average([i["kmh"] for i in infos], weights=frames)),
            "edge": total["edge_frames"] / frames.sum(), "edge_points": total["edge_points"] / minutes,
            "shocks": total["shocks"], "exits": total["exits"], "shocks_per_10min": 10 * total["shocks"] / minutes,
            "exits_per_10min": 10 * total["exits"] / minutes, "respawns": sum(bool(i["reason"]) for i in infos),
            "correction": float(np.mean([abs(i["correction"]) for i in infos])),
            "active": float(np.mean([abs(i["correction"]) > 0.01 for i in infos]))}


def save_policy(policy, path, config):
    torch.save({"kind": KIND, "policy": policy.state_dict(), "steer_config": vars(config)}, path)


def _row(info, phase):
    return {"phase": phase, "reason": info["reason"], "shocks": info["shocks"], "exits": info["exits"],
            **{k: round(info[k], 3) for k in ("kmh", "correction", "place", "edge_points", "steering", "ahead", "shock_loss")}}


def new_run_dir():
    return os.path.join(RUNS_DIR, datetime.now().strftime("steering_%Y%m%d_%H%M%S"))


def learn_while_driving(env, ppo, buffer, trained, obs, control, log):
    """Apprend dans un fil séparé (~1 s). Pendant ce temps, le volant supervisé conduit seul : ces images ne comptent pas."""
    if not getattr(env.world, "realtime", False):
        return ppo.update(buffer, trained), obs
    stats = {}
    worker = threading.Thread(target=lambda: stats.update(ppo.update(buffer, trained)))
    worker.start()
    while worker.is_alive():
        obs, _, terminated, _ = env.step(0.0)
        if terminated:
            obs = restart(env, control, log)
    worker.join()
    if not stats:
        raise RuntimeError("L'apprentissage a échoué : voir l'erreur au-dessus.")
    return stats, obs


def train(env, policy, config, n_updates, run_dir, control=None, log=print, checkpoint=None, best_path=None):
    """Retourne (lignes du journal, fini) ; fini = False si l'arrêt a été demandé. Ne ferme pas le monde."""
    control = control or NoControl()
    ppo, rows, update = PPO(policy, config), [], 0
    if checkpoint:
        policy.load_state_dict(checkpoint["policy"])
        ppo.actor_optimizer.load_state_dict(checkpoint["optimizer"]["actor"])
        ppo.critic_optimizer.load_state_dict(checkpoint["optimizer"]["critic"])
        update, rows = checkpoint["update"], list(checkpoint["rows"])

    def choose(obs):
        raw, log_prob, value = policy.act(torch.from_numpy(obs).unsqueeze(0))
        return raw.item(), (raw[0].numpy(), log_prob.item(), value.item())

    obs, guard = None, LoopGuard(env.config)
    try:
        while update < n_updates:
            trained = update >= config.critic_warmup_updates
            if env.monitor is not None:
                env.monitor.start_update()
                env.monitor.status = f"Mise à jour {update + 1}/{n_updates} ({'l’IA apprend' if trained else 'échauffement'})"
            buffer, infos = RolloutBuffer(config.rollout_steps, (env.obs_size,), 1, np.float32), []
            lag = env.lag_count
            for item in drive(env, choose, 10**9, control, log, obs, guard):
                if item is None:  # Pause ou jeu recouvert : il y aurait un trou dans la collecte
                    log("Collecte en cours abandonnée.")
                    buffer.size, infos = 0, []
                    continue
                seen, (raw, log_prob, value), reward, info, obs = item
                buffer.add(seen, raw, log_prob, value, reward * REWARD_SCALE, False)
                infos.append(info)
                if buffer.is_full():
                    break

            update += 1
            with torch.no_grad():
                last_value = policy.value(torch.from_numpy(obs).unsqueeze(0)).item()
            buffer.compute_advantages(last_value, config.gamma, config.gae_lambda)
            stats, obs = learn_while_driving(env, ppo, buffer, trained, obs, control, log)
            row = {"update": update, **summary(infos), "score": float(buffer.rewards.mean()) / REWARD_SCALE,
                   "lag": env.lag_count - lag, "actor_trained": int(trained),
                   **{k: stats[k] for k in ("kl", "value_loss", "explained_variance")}}
            row = {k: row[k] for k in LOG_FIELDS}
            rows.append(row)
            _append(os.path.join(run_dir, "log.csv"), LOG_FIELDS, [row])
            _append(os.path.join(run_dir, "decisions.csv"), DECISION_FIELDS, [_row(i, f"train {update}") for i in infos])
            latest = os.path.join(run_dir, "latest.pt")
            torch.save({"kind": KIND, "policy": policy.state_dict(), "steer_config": vars(env.config), "update": update, "rows": rows,
                        "optimizer": {"actor": ppo.actor_optimizer.state_dict(), "critic": ppo.critic_optimizer.state_dict()}},
                       latest + ".tmp")
            replace_file(latest + ".tmp", latest)
            if best_path:
                save_policy(policy, best_path, env.config)
            log(f"Maj {update:3d}/{n_updates} | points {row['score']:6.3f} | hors route {row['edge']:.1%} du temps | "
                f"chocs {row['shocks_per_10min']:.1f} par 10 min | {row['kmh']:.0f} km/h | corrige {row['active']:.0%} du temps | "
                f"retards {row['lag']}{'' if trained else ' | échauffement'}")
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé.")
        return rows, False
    finally:
        env.world.neutral()
    return rows, True


def verdict(blocks, rng_seed=0):
    """Compare les blocs avec et sans correction, avec leur incertitude (tirages au hasard des blocs, 95 %).

    Retourne {mesure: (sans, avec, baisse relative basse, haute)} et une conclusion."""
    rng, result = np.random.default_rng(rng_seed), {}
    minutes = {c: np.array([b["minutes"] for b in blocks if b["corrected"] == c]) for c in (0, 1)}
    for name in ("edge_points", "edge", "shocks"):
        rate = {}
        for c in (0, 1):
            values = np.array([float(b[name]) for b in blocks if b["corrected"] == c])
            amounts = values if name == "shocks" else values * minutes[c]
            picks = rng.integers(len(values), size=(4000, len(values)))
            rate[c] = (amounts.sum() / minutes[c].sum(), amounts[picks].sum(1) / minutes[c][picks].sum(1))
        change = rate[1][1] / np.maximum(rate[0][1], 1e-9) - 1
        result[name] = (rate[0][0], rate[1][0], *np.percentile(change, [2.5, 97.5]))
    low, high = result["edge_points"][2:]
    if high < 0 and result["shocks"][1] <= result["shocks"][0]:
        text = "GAIN : la correction garde mieux la voiture sur la route."
    elif low > 0:
        text = "PERTE : la correction conduit moins bien que le volant seul."
    else:
        text = "PAS DE DIFFÉRENCE SÛRE avec cette durée."
    return result, text


def compare(env, policy, minutes, run_dir, control=None, log=print, block_s=90.0):
    """Relais avec / sans correction, sans hasard. L'ordre s'inverse à chaque paire : sans, avec, avec, sans..."""
    control = control or NoControl()
    decision_s = env.config.decision_frames * FRAME_TIME
    per_block, settle = round(block_s / decision_s), round(SETTLE_S / decision_s)
    pairs = max(2, round(minutes * 60 / (2 * block_s)))
    order = [c for i in range(pairs) for c in ((0, 1) if i % 2 == 0 else (1, 0))]
    obs, guard, blocks = None, LoopGuard(env.config), []
    log(f"\nComparaison : {len(order)} relais de {block_s:.0f} s, avec et sans correction.")
    try:
        for number, corrected in enumerate(order, start=1):
            if env.monitor is not None:
                env.monitor.start_update()
                env.monitor.status = f"Comparaison {number}/{len(order)} : {'AVEC' if corrected else 'SANS'} correction"

            def choose(obs, corrected=corrected):
                return (policy.act(torch.from_numpy(obs).unsqueeze(0), True)[0].item() if corrected else 0.0), None

            infos, skip = [], settle
            for item in drive(env, choose, 10**9, control, log, obs, guard):
                if item is None:  # Pause : on garde ce qui est mesuré, et on laisse de nouveau 5 s
                    skip = settle
                    continue
                _, _, _, info, obs = item
                if skip:
                    skip -= 1
                    continue
                infos.append(info)
                if len(infos) >= per_block - settle:
                    break
            blocks.append({"block": number, "corrected": corrected, **{k: v for k, v in summary(infos).items() if k in BLOCK_FIELDS}})
            _append(os.path.join(run_dir, "comparison.csv"), BLOCK_FIELDS, blocks[-1:])
            _append(os.path.join(run_dir, "decisions.csv"), DECISION_FIELDS,
                    [_row(i, f"{'with' if corrected else 'without'} {number}") for i in infos])
            b = blocks[-1]
            log(f"  {number:2d}/{len(order)} {'AVEC' if corrected else 'SANS'} | hors route {b['edge']:.1%} | chocs {b['shocks']} | "
                f"{b['kmh']:.0f} km/h{' | corrige ' + format(summary(infos)['active'], '.0%') + ' du temps' if corrected else ''}")
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé : bilan des relais terminés.")
    finally:
        env.world.neutral()
    if min(sum(b["corrected"] == c for b in blocks) for c in (0, 1)) < 2:
        log("Pas assez de relais pour comparer.")
        return blocks, None
    result, text = verdict(blocks)
    lines = ["", f"{'':34s}{'sans':>8s}{'avec':>8s}   écart (95 %)"]
    for name, label, scale in (("edge_points", "Points perdus au bord, par min", 1), ("edge", "Temps hors route, en %", 100),
                               ("shocks", "Chocs détectés, par 10 min", 10)):
        without, with_, low, high = result[name]
        lines.append(f"{label:34s}{without * scale:8.1f}{with_ * scale:8.1f}   {low:+.0%} à {high:+.0%}")
    lines.append(text)
    log("\n".join(lines))
    with open(os.path.join(run_dir, "verdict.txt"), "a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return blocks, text


def run(env, policy, config, updates, minutes, run_dir=None, control=None, log=print, checkpoint=None, best_path=None):
    """Entraînement puis comparaison, dans la même session. Ferme le monde à la fin."""
    control = control or NoControl()
    run_dir = run_dir or new_run_dir()
    os.makedirs(run_dir, exist_ok=True)
    log(f"Dossier de la session : {run_dir}")
    log("Entrée : pause / reprise. Échap : arrêt propre.")
    images = env.trace = ImageLog(os.path.join(run_dir, time.strftime("images_%H%M%S.csv")), env.world.clock, control)
    try:
        rows, finished = train(env, policy, config, updates, run_dir, control, log, checkpoint, best_path)
        text = compare(env, policy, minutes, run_dir, control, log)[1] if finished and minutes else None
    finally:
        env.trace = None
        images.close()
        env.close()
    log(f"Terminé. Pour reprendre : --resume {os.path.join(run_dir, 'latest.pt')}")
    return rows, text
