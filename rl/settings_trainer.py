"""Apprentissage des réglages de vitesse (PGPE : gradient de politique avec exploration dans les réglages).

Une mise à jour = 4 paires d'essais. Dans une paire, l'IA essaie « réglage actuel + un écart », puis « réglage actuel - le même
écart ». Si le premier rapporte plus, elle se déplace un peu dans ce sens. L'écart est tiré au hasard, sur les 4 réglages.
Après l'apprentissage, la règle de départ et le réglage appris se relaient sur la même route, pour une comparaison honnête.
"""

import json
import os
import time
from datetime import datetime

import numpy as np

from .config import RUNS_DIR
from .settings_plot import save_plot
from .speed_settings import NAMES, SPREAD, START, describe, limited, measure
from .speed_trainer import ImageLog, LoopGuard, NoControl, Stopped, _append, drive, replace_file

KIND = "reglages"
PAIRS = 4  # Paires d'essais par mise à jour : 8 essais, ~20 min
TRIAL_S = 150.0
MIN_PAIRS = 8  # En dessous, les paires de relais sont trop peu nombreuses pour conclure
SETTLE_S = 5.0  # Après un changement de réglage : le temps que l'ancien n'influence plus la mesure
STEP = 0.5  # Taille des pas : un gain net (1 écart-type des points) déplace d'un demi-écart d'essai
MAX_STEP = 0.6  # Pas maximal par mise à jour et par réglage, en écarts d'essai

MEASURES = ["seconds", "km", "kmh", "shocks", "exits", "respawns", "lost", "points"]
TRIAL_FIELDS = ["phase", "number", "side", *NAMES, *MEASURES]


def explore(seed, update):
    """Les écarts d'une mise à jour. Toujours les mêmes pour une graine : une session reprise continue à l'identique."""
    return np.random.default_rng([seed, update]).normal(size=(PAIRS, len(NAMES)))


def plan(center, noise):
    """Les essais d'une mise à jour : (paire, signe, réglages). L'ordre s'inverse à chaque paire : + -, - +, + -..."""
    return [(i, sign, limited(np.array(center) + sign * noise[i] * SPREAD))
            for i in range(len(noise)) for sign in ((1, -1) if i % 2 == 0 else (-1, 1))]


def improve(center, trials):
    """Nouveau réglage actuel. trials : [(réglages essayés +, points +, réglages essayés -, points -)], une par paire.

    On part des réglages vraiment conduits, après les limites : sinon l'IA croirait avoir essayé 140 km/h quand la voiture
    en visait 130."""
    points = np.array([(a, b) for _, a, _, b in trials])
    half = (np.array([t[0] for t in trials]) - np.array([t[2] for t in trials])) / 2 / SPREAD
    gain = (points[:, 0] - points[:, 1]) / 2
    scale = max(points.std(), 1.0)  # Le hasard de la route change d'une session à l'autre : pas toujours à la même échelle
    step = STEP * (half * gain[:, None]).mean(0) / scale
    moved = np.array(center) + np.clip(step, -MAX_STEP, MAX_STEP) * SPREAD
    return [float(v) for v in limited(moved)]


def learned(centers):
    """Réglage retenu : moyenne de la deuxième moitié de la session. Le dernier seul dépendrait trop du hasard."""
    return [float(v) for v in limited(np.mean(centers[len(centers) // 2 :], axis=0))]


class Driver:
    """Conduit des essais à la suite, sans arrêter la voiture entre deux."""

    def __init__(self, env, control, log, trial_s=TRIAL_S):
        self.env, self.control, self.log, self.trial_s = env, control, log, trial_s
        self.obs, self.guard = None, LoopGuard(env.config)

    def trial(self, settings, status):
        """Un essai. Après une pause ou une fenêtre sur le jeu, il recommence : il y aurait un trou dedans."""
        env, clock = self.env, self.env.world.clock
        env.apply(settings)
        if env.monitor is not None:
            env.monitor.start_update()
            env.monitor.status, env.monitor.settings = status, describe(settings)
        infos, begin, started = [], None, None
        for item in drive(env, lambda obs: (0.0, None), 10**9, self.control, self.log, self.obs, self.guard):
            if item is None:
                self.log("Essai recommencé.")
                infos, begin, started = [], None, None
                if env.monitor is not None:
                    env.monitor.start_update()
                continue
            self.obs = item[4]
            now = clock()
            if started is None:  # Mise en route : 5 s non comptées
                begin = now if begin is None else begin
                if now - begin >= SETTLE_S:
                    started = now
                    if env.monitor is not None:
                        env.monitor.start_update()
                continue
            infos.append(item[3])
            if now - started >= self.trial_s:
                return measure(infos, now - started)


def write_json(data, path):
    with open(path + ".tmp", "w", encoding="utf-8") as file:
        json.dump(data, file, indent=1, ensure_ascii=False)
    replace_file(path + ".tmp", path)


def save_settings(settings, path, updates):
    write_json({"kind": KIND, "settings": dict(zip(NAMES, (round(v, 2) for v in settings))), "updates": updates}, path)


def load_settings(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if data.get("kind") != KIND or "settings" not in data:
        raise SystemExit(f"{path} ne contient pas des réglages appris par train_rl_reglages.py.")
    return tuple(data["settings"][name] for name in NAMES)


def _record(run_dir, phase, number, side, settings, result):
    _append(os.path.join(run_dir, "trials.csv"), TRIAL_FIELDS,
            [{"phase": phase, "number": number, "side": side, **{n: round(v, 3) for n, v in zip(NAMES, settings)},
              **{k: round(result[k], 3) for k in MEASURES}}])


def train(driver, state, updates, run_dir, best_path=None):
    """Continue `state` jusqu'à `updates` mises à jour. `state` est enregistré après chaque essai."""
    log = driver.log
    while len(state["centers"]) - 1 < updates:
        update, center = len(state["centers"]), state["centers"][-1]
        trials = plan(center, explore(state["seed"], update))
        for number, (pair, sign, settings) in enumerate(trials):
            if number < len(state["done"]):  # Déjà conduit avant une reprise
                continue
            result = driver.trial(settings, f"Mise à jour {update}/{updates}, essai {number + 1}/{len(trials)}")
            state["done"].append({"pair": pair, "sign": sign, "settings": settings, **result})
            _record(run_dir, "train", update, sign, settings, result)
            write_json(state, os.path.join(run_dir, "state.json"))
            log(f"  {number + 1}/{len(trials)} | {describe(settings)} | {result['kmh']:3.0f} km/h | chocs {result['shocks']} | "
                f"sorties {result['exits']} | {result['points']:+6.1f} points")
        by_side = {(t["pair"], t["sign"]): t for t in state["done"]}
        pairs = [(by_side[i, 1]["settings"], by_side[i, 1]["points"], by_side[i, -1]["settings"], by_side[i, -1]["points"])
                 for i in range(PAIRS)]
        state["centers"].append(improve(center, pairs))
        done, state["done"] = state["done"], []
        seconds = sum(t["seconds"] for t in done)
        state["rows"].append({"update": update, "points": sum(t["points"] for t in done) / seconds * 60,
                              "kmh": sum(t["km"] for t in done) / seconds * 3600,
                              "accidents": sum(t["lost"] for t in done) / 10 / seconds * 600})
        write_json(state, os.path.join(run_dir, "state.json"))
        save_plot(state, os.path.join(run_dir, "progress.png"))
        if best_path:
            save_settings(learned(state["centers"]), best_path, update)
        row = state["rows"][-1]
        log(f"Maj {update:3d}/{updates} | {row['points']:+5.1f} points par min | {row['kmh']:3.0f} km/h | "
            f"{row['accidents']:.1f} chocs et sorties par 10 min\n   nouveau réglage : {describe(state['centers'][-1])}")


def verdict(blocks, seed=0):
    """Écart de points par minute (appris - règle) et son incertitude à 95 %, par tirages au hasard des paires de relais."""
    rates = np.array([[b["points"] / b["seconds"] * 60 for b in blocks if b["learned"] == c] for c in (0, 1)])
    gaps = rates[1] - rates[0]
    picks = np.random.default_rng(seed).integers(len(gaps), size=(4000, len(gaps)))
    low, high = np.percentile(gaps[picks].mean(1), [2.5, 97.5])
    text = (f"TROP PEU DE RELAIS pour conclure : il faut au moins {MIN_PAIRS} paires." if len(gaps) < MIN_PAIRS else
            "GAIN : le réglage appris fait mieux que la règle 105 / 70." if low > 0 else
            "PERTE : le réglage appris fait moins bien que la règle 105 / 70." if high < 0 else
            "PAS DE DIFFÉRENCE SÛRE avec cette durée.")
    return float(gaps.mean()), float(low), float(high), text


def compare(driver, settings, minutes, run_dir):
    """Relais règle / réglage appris, dans l'ordre 0 1, 1 0, 0 1... Retourne (relais, conclusion)."""
    pairs, blocks, log = max(2, round(minutes * 60 / (2 * driver.trial_s))), [], driver.log
    order = [c for i in range(pairs) for c in ((0, 1) if i % 2 == 0 else (1, 0))]
    log(f"\nComparaison : {len(order)} relais. Règle 105 / 70 contre {describe(settings)}")
    try:
        for number, use in enumerate(order, start=1):
            name, chosen = ("APPRIS", tuple(settings)) if use else ("RÈGLE", START)
            result = driver.trial(chosen, f"Comparaison {number}/{len(order)} : {name}")
            blocks.append({"learned": use, **result})
            _record(run_dir, "compare", number, use, chosen, result)
            log(f"  {number:2d}/{len(order)} {name:6s} | {result['kmh']:3.0f} km/h | chocs {result['shocks']} | "
                f"sorties {result['exits']} | {result['points']:+6.1f} points")
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé : bilan des paires de relais terminées.")
    blocks = blocks[: len(blocks) // 2 * 2]
    if len(blocks) < 4:
        log("Pas assez de relais pour comparer.")
        return blocks, None
    gap, low, high, text = verdict(blocks)
    lines = ["", f"{'':8s}{'km/h':>8s}{'chocs':>8s}{'sorties':>9s}{'points par min':>16s}"]
    for use, name in ((0, "Règle"), (1, "Appris")):
        own = [b for b in blocks if b["learned"] == use]
        seconds = sum(b["seconds"] for b in own)
        lines.append(f"{name:8s}{sum(b['km'] for b in own) / seconds * 3600:8.1f}{sum(b['shocks'] for b in own):8d}"
                     f"{sum(b['exits'] for b in own):9d}{np.mean([b['points'] / b['seconds'] * 60 for b in own]):+16.1f}")
    lines += [f"Écart : {gap:+.1f} points par min (95 % : {low:+.1f} à {high:+.1f})", text]
    log("\n".join(lines))
    with open(os.path.join(run_dir, "verdict.txt"), "a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return blocks, text


def run(env, updates, minutes, seed=0, run_dir=None, control=None, log=print, state=None, best_path=None, trial_s=TRIAL_S):
    """Apprentissage puis comparaison, dans la même session. Ferme le monde à la fin. Retourne (state, conclusion)."""
    control = control or NoControl()
    run_dir = run_dir or os.path.join(RUNS_DIR, datetime.now().strftime("reglages_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    state = state or {"kind": KIND, "seed": seed, "centers": [list(START)], "done": [], "rows": []}
    log(f"Dossier de la session : {run_dir}\nEntrée : pause / reprise. Échap : arrêt propre.")
    images = env.trace = ImageLog(os.path.join(run_dir, time.strftime("images_%Y%m%d_%H%M%S.csv")), env.world.clock, control)
    driver, text = Driver(env, control, log, trial_s), None
    try:
        train(driver, state, updates, run_dir, best_path)
        if minutes and len(state["centers"]) > 1:
            text = compare(driver, learned(state["centers"]), minutes, run_dir)[1]
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé.")
    finally:
        env.trace = None
        images.close()
        env.close()
    log(f"Réglage appris : {describe(learned(state['centers']))}")
    log(f"Pour reprendre : --resume {os.path.join(run_dir, 'state.json')}")
    return state, text
