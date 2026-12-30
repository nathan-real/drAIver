"""Apprentissage des réglages de conduite (PGPE : gradient de politique avec exploration dans les réglages).

Une mise à jour = 4 paires d'essais. Dans une paire, l'IA essaie « réglage actuel + un écart », puis « réglage actuel - le même
écart ». Si le premier rapporte plus, elle se déplace un peu dans ce sens. L'écart est tiré au hasard, sur les 8 réglages.
Les deux essais d'une paire roulent sur la MÊME route, relancée à 0 km ; chaque paire a une nouvelle route (idée de Nathan).
Après l'apprentissage, la règle de départ et le réglage appris sont comparés de la même façon.
"""

import json
import os
import time
from datetime import datetime

import numpy as np

from son_jeu import QUIET, SoundLost

from .config import RUNS_DIR
from .menus import MenuError
from .settings_plot import save_plot
from .speed_settings import NAMES, REFERENCE_KMH, SPREAD, START, SettingsConfig, describe, limited, measure
from .speed_trainer import ImageLog, LoopGuard, NoControl, Stopped, _append, drive, replace_file, restart

KIND = "reglages"
POINTS = "son"  # Les points d'avant le 29/12/2026 (chocs devinés à la vitesse) ne se mélangent pas avec ceux-ci
PAIRS = 4  # Paires d'essais par mise à jour : 8 essais, ~20 min
TRIAL_KM = 3.3  # Même distance pour tous : à durée égale, la voiture la plus rapide verrait d'autres virages
MAX_TRIAL_S = 360.0  # Voiture bloquée quelque part : l'essai s'arrête, avec tous les points perdus
MIN_PAIRS = 8  # En dessous, les paires de relais sont trop peu nombreuses pour conclure
STEP = 0.5  # Taille des pas : un gain net (1 écart-type des points) déplace d'un demi-écart d'essai
MAX_STEP = 0.6  # Pas maximal par mise à jour et par réglage, en écarts d'essai

BRIDGE_ROUTES = ("c867a7b5",) * 2  # Pont jamais vu par le volant (aucun clip) : conduit 2 fois par chaque modèle
SILENT_TRIALS = 8  # Essais de suite sans le moindre bruit, même le vent hors de la route : le son est sans doute coupé

MENU_RETRIES, MENU_WAIT_S = 10, 60.0  # Menus bloqués : 10 nouveaux essais, un par minute, avant d'attendre quelqu'un

MEASURES = ["seconds", "km", "kmh", "shocks", "scrapes", "loudest", "exits", "respawns", "lost", "points"]
TRIAL_FIELDS = ["phase", "number", "side", "route", *NAMES, *MEASURES]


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
    scale = max(np.sqrt(2 * (gain**2).mean()), 1.0)  # Le hasard change d'une session à l'autre : pas à la même échelle
    step = STEP * (half * gain[:, None]).mean(0) / scale
    moved = np.array(center) + np.clip(step, -MAX_STEP, MAX_STEP) * SPREAD
    return [float(v) for v in limited(moved)]


def learned(centers):
    """Réglage retenu : moyenne de la deuxième moitié de la session. Le dernier seul dépendrait trop du hasard."""
    return [float(v) for v in limited(np.mean(centers[len(centers) // 2 :], axis=0))]


class BadRoute(Exception):
    """La voiture ne peut plus repartir sur cette route (bug du jeu) : la paire d'essais recommence sur une autre."""


class AloneControl:
    """Le clavier, mais personne devant l'écran : si le programme demande de l'aide, on change de route au lieu d'attendre.
    Une pause demandée avec Entrée attend normalement."""

    def __init__(self, control):
        self.control, self.paused = control, False

    def __getattr__(self, name):  # Compteur F9...
        return getattr(self.control, name)

    def poll(self):
        command = self.control.poll()
        self.paused = command == "pause"
        return command

    def wait_resume(self):
        if not self.paused:
            raise BadRoute
        self.paused = False
        return self.control.wait_resume()


class Driver:
    """Conduit un essai : relance la route par les menus, attend la voiture, puis roule `trial_km`."""

    def __init__(self, env, control, log, trial_km=TRIAL_KM):
        self.env, self.log, self.trial_km = env, log, trial_km
        self.person, self.control = control, AloneControl(control)
        self.silent = 0

    def _start(self, route, status):
        """Route relancée et voiture prête. Si le jeu résiste, attend de l'aide plutôt que de fausser l'essai."""
        env, failures = self.env, 0
        while True:
            try:
                if env.monitor is not None:
                    env.monitor.update(status="Relance de la route par les menus...")
                route = env.world.start_route(route)
                return route, restart(env, self.control, self.log)
            except MenuError as error:
                env.world.neutral()
                failures += 1
                if failures <= MENU_RETRIES:
                    self.log(f"{error} Nouvel essai dans une minute ({failures}/{MENU_RETRIES}).")
                    for _ in range(round(MENU_WAIT_S / 0.1)):
                        if self.person.poll() == "stop":
                            raise Stopped from None
                        env.world.sleep(0.1)
                    continue
                self.log(f"\n{error}\nMettez le jeu sur la route ou au menu principal, puis appuyez sur Entrée (Échap : arrêt).")
                if env.monitor is not None:
                    env.monitor.update(status="Bloqué dans les menus : voir le terminal")
                if self.person.wait_resume() == "stop":
                    raise Stopped from None

    def trial(self, settings, route, status):
        """route : seed, ou None pour une nouvelle. Après une pause ou un faux départ, l'essai recommence sur la même route."""
        env, clock, false_starts = self.env, self.env.world.clock, 0
        env.apply(settings)
        while True:
            route, obs = self._start(route, status)
            if env.monitor is not None:
                env.monitor.start_update()
                env.monitor.status, env.monitor.settings = f"{status} | {route}", describe(settings, "\n")
            infos, started = [], clock()
            for item in drive(env, lambda obs: (0.0, None), 10**9, self.control, self.log, obs, LoopGuard(env.config)):
                if item is None:
                    break
                infos.append(item[3])
                result = measure(infos, clock() - started)
                if item[3]["reason"] == "stuck" and result["km"] < 0.05 and false_starts < 3:
                    false_starts += 1  # La voiture n'a jamais démarré : menu resté ouvert ? Ce n'est pas la faute du réglage
                    break
                if result["km"] >= self.trial_km or result["seconds"] >= MAX_TRIAL_S:
                    self._check_sound(result)
                    return {**result, "route": route}
            self.log("Essai recommencé sur la même route.")

    def _check_sound(self, result):
        if self.env.sound is None:
            return
        self.silent = 0 if result["loudest"] >= QUIET else self.silent + 1
        if self.silent >= SILENT_TRIALS:
            raise SoundLost(f"Aucun bruit pendant {SILENT_TRIALS} essais : le son du jeu est coupé, ou sort ailleurs.")

    def pairs(self, plans, done, record, abandon):
        """Conduit `plans` [(réglages, texte)], deux par deux sur la même route, et ajoute les bilans à `done`.
        Un plan peut aussi donner le volant et la route : (réglages, texte, modèle, seed ou None).

        Route impossible : le premier essai de la paire est abandonné aussi, et les deux recommencent ailleurs."""
        blocked = set()
        while len(done) < len(plans):
            settings, status, wheel, route = (*plans[len(done)], None, None)[:4]
            second = len(done) % 2
            if wheel:
                self.env.world.use_steering(wheel)
            try:
                result = self.trial(settings, done[-1]["route"] if second else None if route in blocked else route, status)
            except BadRoute:
                self.env.world.neutral()
                self.log("Route abandonnée : la voiture ne peut plus repartir. La paire recommence sur une autre route.")
                blocked.add(route)
                if second:
                    abandon(done.pop())
                continue
            done.append(result)
            record(result)


def write_json(data, path):
    with open(path + ".tmp", "w", encoding="utf-8") as file:
        json.dump(data, file, indent=1, ensure_ascii=False)
    replace_file(path + ".tmp", path)


def save_settings(settings, path, updates, wheel=SettingsConfig.steering_model):
    write_json({"kind": KIND, "settings": dict(zip(NAMES, (round(v, 3) for v in settings))), "updates": updates,
                "steering_model": wheel}, path)


def load_settings(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if data.get("kind") != KIND or "settings" not in data:
        raise SystemExit(f"{path} ne contient pas des réglages appris par train_rl_reglages.py.")
    return tuple(data["settings"].get(name, usual) for name, usual in zip(NAMES, START))


def load_wheel(path):
    """Modèle de direction avec lequel ces réglages ont été appris."""
    with open(path, encoding="utf-8") as file:
        return json.load(file).get("steering_model", SettingsConfig.steering_model)


def _record(run_dir, phase, number, side, settings, result):  # result["route"] : seed de la route
    _append(os.path.join(run_dir, "trials.csv"), TRIAL_FIELDS,
            [{"phase": phase, "number": number, "side": side, "route": result["route"], **{n: round(v, 3) for n, v in zip(NAMES, settings)},
              **{k: round(result[k], 3) for k in MEASURES}}])


def train(driver, state, updates, run_dir, best_path=None):
    """Continue `state` jusqu'à `updates` mises à jour. `state` est enregistré après chaque essai."""
    log = driver.log
    while len(state["centers"]) - 1 < updates:
        update, center = len(state["centers"]), state["centers"][-1]
        trials = plan(center, explore(state["seed"], update))
        done = state["done"]

        def save(result):
            number = len(done)
            pair, sign, settings = trials[number - 1]
            result.update(pair=pair, sign=sign, settings=settings)
            _record(run_dir, "train", update, sign, settings, result)
            write_json(state, os.path.join(run_dir, "state.json"))
            log(f"  {number}/{len(trials)} | {result['route']} | {describe(settings)} | {result['kmh']:3.0f} km/h | "
                f"chocs {result['shocks']} | frott. {result['scrapes']} | sorties {result['exits']} | {result['points']:+6.1f} points")

        def abandon(result):
            _record(run_dir, "abandoned", update, result["sign"], result["settings"], result)
            write_json(state, os.path.join(run_dir, "state.json"))

        driver.pairs([(t[2], f"Mise à jour {update}/{updates}, essai {n}/{len(trials)}") for n, t in enumerate(trials, start=1)],
                     done, save, abandon)
        by_side = {(t["pair"], t["sign"]): t for t in state["done"]}
        pairs = [(by_side[i, 1]["settings"], by_side[i, 1]["points"], by_side[i, -1]["settings"], by_side[i, -1]["points"])
                 for i in range(PAIRS)]
        state["centers"].append(improve(center, pairs))
        done, state["done"] = state["done"], []
        seconds = sum(t["seconds"] for t in done)
        state["rows"].append({"update": update, "points": sum(t["points"] for t in done) / len(done),
                              "kmh": sum(t["km"] for t in done) / seconds * 3600,
                              "accidents": sum(t["lost"] for t in done) / 10 / seconds * 600})
        write_json(state, os.path.join(run_dir, "state.json"))
        save_plot(state, os.path.join(run_dir, "progress.png"))
        if best_path:
            save_settings(learned(state["centers"]), best_path, update, state["steering_model"])
        row = state["rows"][-1]
        log(f"Maj {update:3d}/{updates} | {row['points']:+5.1f} points par essai | {row['kmh']:3.0f} km/h | "
            f"{row['accidents']:.1f} chocs et sorties par 10 min\n   nouveau réglage : {describe(state['centers'][-1])}")


def verdict(blocks, seed=0, labels=("le réglage appris", "la règle 105 / 70")):
    """Écart de points par essai (appris - règle) et son incertitude à 95 %, par tirages au hasard des paires de relais."""
    rates = np.array([[b["points"] for b in blocks if b["learned"] == c] for c in (0, 1)])
    gaps = rates[1] - rates[0]
    picks = np.random.default_rng(seed).integers(len(gaps), size=(4000, len(gaps)))
    low, high = np.percentile(gaps[picks].mean(1), [2.5, 97.5])
    text = (f"TROP PEU DE RELAIS pour conclure : il faut au moins {MIN_PAIRS} paires." if len(gaps) < MIN_PAIRS else
            f"GAIN : {labels[0]} fait mieux que {labels[1]}." if low > 0 else
            f"PERTE : {labels[0]} fait moins bien que {labels[1]}." if high < 0 else
            "PAS DE DIFFÉRENCE SÛRE avec cette durée.")
    return float(gaps.mean()), float(low), float(high), text


def compare(driver, settings, minutes, run_dir, against=START):
    """Relais référence / réglage appris, dans l'ordre 0 1, 1 0, 0 1... Retourne (relais, conclusion).
    against : la référence, par défaut la règle 105 / 70."""
    name, label = ("RÈGLE", "la règle 105 / 70") if tuple(against) == START else ("AVANT", "l'ancien réglage")
    pairs, blocks, log = max(2, round(minutes * 60 / (2 * driver.trial_km / REFERENCE_KMH * 3600))), [], driver.log
    order = [c for i in range(pairs) for c in ((0, 1) if i % 2 == 0 else (1, 0))]
    log(f"\nComparaison : {len(order)} relais sur les mêmes routes.\n  {name} : {describe(against)}\n  APPRIS : {describe(settings)}")
    try:
        def save(result):
            number = len(blocks)
            use = result["learned"] = order[number - 1]
            _record(run_dir, "compare", number, use, settings if use else against, result)
            log(f"  {number:2d}/{len(order)} {'APPRIS' if use else name:6s} | {result['route']} | {result['kmh']:3.0f} km/h | "
                f"chocs {result['shocks']} | frott. {result['scrapes']} | sorties {result['exits']} | {result['points']:+6.1f} points")

        def abandon(result):
            _record(run_dir, "abandoned", 0, result["learned"], settings if result["learned"] else against, result)

        driver.pairs([(tuple(settings) if use else tuple(against), f"Comparaison {n}/{len(order)} : {'APPRIS' if use else name}")
                      for n, use in enumerate(order, start=1)], blocks, save, abandon)
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé : bilan des paires de relais terminées.")
    blocks = blocks[: len(blocks) // 2 * 2]
    if len(blocks) < 4:
        log("Pas assez de relais pour comparer.")
        return blocks, None
    gap, low, high, text = verdict(blocks, labels=("le réglage appris", label))
    lines = ["", f"{'':8s}{'km/h':>8s}{'chocs':>8s}{'sorties':>9s}{'points par essai':>18s}"]
    for use, title in ((0, name.capitalize()), (1, "Appris")):
        own = [b for b in blocks if b["learned"] == use]
        seconds = sum(b["seconds"] for b in own)
        lines.append(f"{title:8s}{sum(b['km'] for b in own) / seconds * 3600:8.1f}{sum(b['shocks'] for b in own):8d}"
                     f"{sum(b['exits'] for b in own):9d}{np.mean([b['points'] for b in own]):+18.1f}")
    lines += [f"Écart : {gap:+.1f} points par essai (95 % : {low:+.1f} à {high:+.1f})", text]
    log("\n".join(lines))
    with open(os.path.join(run_dir, "verdict.txt"), "a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return blocks, text


def compare_wheels(driver, settings, wheels, minutes, run_dir, bridges=BRIDGE_ROUTES, tag=""):
    """Deux volants (ancien, nouveau), mêmes réglages de vitesse, mêmes routes, ordre alterné.

    D'abord un pont jamais vu, compté à part ; le verdict ne porte que sur les routes tirées au hasard.
    tag : ajouté au nom des essais dans trials.csv, quand la session compare plusieurs volants."""
    log, blocks, stopped = driver.log, [], False
    pairs = max(2, round(minutes * 60 / (2 * driver.trial_km / REFERENCE_KMH * 3600)))
    routes = [*bridges, *[None] * pairs]
    order = [(c, route) for i, route in enumerate(routes) for c in ((0, 1) if i % 2 == 0 else (1, 0))]
    n_bridge, names = 2 * len(bridges), ("ANCIEN", "NOUVEAU")
    log(f"\nVolants : ancien {wheels[0]}, nouveau {wheels[1]}. {len(order)} essais, dont {n_bridge} sur un pont.\n{describe(settings)}")

    def save(result):
        number = len(blocks)
        use = result["learned"] = order[number - 1][0]
        phase = ("pont" if number <= n_bridge else "volant") + tag
        _record(run_dir, phase, number, use, settings, result)
        log(f"  {number:2d}/{len(order)} {phase:6s} {names[use]:7s} | {result['route']} | {result['kmh']:3.0f} km/h | chocs {result['shocks']} | "
            f"frott. {result['scrapes']} | sorties {result['exits']} | {result['points']:+6.1f} points")

    try:
        driver.pairs([(tuple(settings), f"Volant {names[c]} {n}/{len(order)}", wheels[c], route)
                      for n, (c, route) in enumerate(order, start=1)],
                     blocks, save, lambda result: _record(run_dir, "abandoned", 0, result["learned"], settings, result))
    except (Stopped, KeyboardInterrupt):
        stopped = True
        log("\nArrêt demandé : bilan des paires terminées.")
    blocks, lines, text = blocks[: len(blocks) // 2 * 2], ["", f"{wheels[0]} contre {wheels[1]}"], None
    for title, part in (("Pont jamais vu", blocks[:n_bridge]), ("Routes au hasard", blocks[n_bridge:])):
        if not part:
            continue
        lines += ["", f"{title:18s}{'km/h':>8s}{'chocs':>8s}{'frott.':>8s}{'sorties':>9s}{'points par essai':>18s}"]
        for use, name in enumerate(names):
            own = [b for b in part if b["learned"] == use]
            lines.append(f"{name:18s}{sum(b['km'] for b in own) / sum(b['seconds'] for b in own) * 3600:8.1f}"
                         f"{sum(b['shocks'] for b in own):8d}{sum(b['scrapes'] for b in own):8d}{sum(b['exits'] for b in own):9d}"
                         f"{np.mean([b['points'] for b in own]):+18.1f}")
    if len(blocks) - n_bridge >= 4:
        gap, low, high, text = verdict(blocks[n_bridge:], labels=("le nouveau volant", "l'ancien"))
        lines += [f"Écart : {gap:+.1f} points par essai (95 % : {low:+.1f} à {high:+.1f})", text]
    log("\n".join(lines))
    with open(os.path.join(run_dir, "verdict.txt"), "a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    if stopped:
        raise Stopped
    return blocks, text


def measure_luck(driver, routes, run_dir):
    """La même règle deux fois sur chaque route. Retourne (hasard entre routes, hasard sur la même route), en points."""
    log, done, stopped = driver.log, [], False
    log(f"\nMesure du hasard : la règle 105 / 70, deux fois sur {routes} routes.")
    try:
        def save(result):
            number, turn = (len(done) + 1) // 2, 2 - len(done) % 2
            _record(run_dir, "luck", number, turn, START, result)
            log(f"  {number:2d}/{routes} passage {turn} | {result['route']} | {result['kmh']:3.0f} km/h | chocs {result['shocks']} | frott. {result['scrapes']} | "
                f"sorties {result['exits']} | {result['points']:+6.1f} points")

        driver.pairs([(START, f"Hasard : route {n}/{routes}, passage {turn}/2") for n in range(1, routes + 1) for turn in (1, 2)],
                     done, save, lambda result: _record(run_dir, "abandoned", 0, 1, START, result))
    except (Stopped, KeyboardInterrupt):
        stopped = True
    points = [d["points"] for d in done[: len(done) // 2 * 2]]
    if len(points) < 6:
        log("Il faut au moins 3 routes pour conclure.")
        if stopped:
            raise Stopped
        return None
    p = np.array(points).reshape(-1, 2)
    same = float(np.sqrt(np.mean((p[:, 0] - p[:, 1]) ** 2) / 2))
    everywhere = float(p.std(ddof=1))
    text = (f"Hasard d'un essai : ±{everywhere:.0f} points toutes routes confondues, ±{same:.0f} sur la même route.\n"
            f"(Mesure grossière avec {len(p)} routes. Plus le deuxième nombre est petit, plus relancer la même route aide.)")
    log(text)
    with open(os.path.join(run_dir, "hasard.txt"), "w", encoding="utf-8") as file:
        file.write(text + "\n")
    if stopped:
        raise Stopped
    return everywhere, same


def run(env, updates, minutes, seed=0, run_dir=None, control=None, log=print, state=None, best_path=None, trial_km=TRIAL_KM,
        repeat=0, start=START, wheels=None, against=START):
    """Apprentissage puis comparaison, dans la même session. Ferme le monde à la fin. Retourne (state, conclusion).
    wheels : (ancien volant, nouveau, ...) : compare seulement chaque nouveau à l'ancien, sans apprentissage. `minutes` pour chacun.
    start : réglages de départ d'une nouvelle session. against : référence de la comparaison finale.
    repeat : d'abord, conduit deux fois la règle de départ sur `repeat` routes, pour mesurer le hasard."""
    control = control or NoControl()
    run_dir = run_dir or os.path.join(RUNS_DIR, datetime.now().strftime("reglages_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    state = state or {"kind": KIND, "points": POINTS, "seed": seed, "centers": [list(limited(start))], "done": [], "rows": [],
                      "steering_model": env.config.steering_model}
    log(f"Dossier de la session : {run_dir}\nEntrée : pause / reprise. Échap : arrêt propre.")
    images = env.trace = ImageLog(os.path.join(run_dir, time.strftime("images_%Y%m%d_%H%M%S.csv")), env.world.clock, control)
    driver, text = Driver(env, control, log, trial_km), None
    try:
        if repeat:
            text = measure_luck(driver, repeat, run_dir)
        if wheels:
            for n, new in enumerate(wheels[1:], start=1):
                text = compare_wheels(driver, tuple(start), (wheels[0], new), minutes, run_dir, tag=str(n) if n > 1 else "")[1]
            return state, text
        train(driver, state, updates, run_dir, best_path)
        if minutes and tuple(learned(state["centers"])) != tuple(against):
            text = compare(driver, learned(state["centers"]), minutes, run_dir, against)[1]
    except (Stopped, KeyboardInterrupt):
        log("\nArrêt demandé.")
    except SoundLost as error:
        log(f"\nArrêt : {error}")
    finally:
        env.trace = None
        images.close()
        env.close()
    log(f"Réglage appris : {describe(learned(state['centers']))}")
    log(f"Pour reprendre : --resume {os.path.join(run_dir, 'state.json')}")
    return state, text
