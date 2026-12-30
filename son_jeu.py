"""Écoute le son du jeu, pour repérer les chocs contre les barrières (idée de Nathan, 29/12/2026).

Dans les menus de Slow Roads, on peut couper tous les sons sauf les collisions, et un choc est d'autant plus fort que
l'impact l'est. Dès qu'on entend quelque chose, c'est donc que la voiture touche.

  uv run python son_jeu.py      # affiche chaque bruit entendu : sa force et sa durée. Ctrl+C : quitter

On écoute la sortie son par défaut de Windows, donc TOUT ce que joue le PC : couper la musique, Discord et les notifications.
Les nuits de RL écoutent toutes les sorties à la fois (AllSounds) : Moonlight en change quand on se connecte ou se déconnecte.
Le volume du jeu change la force mesurée : ne plus y toucher entre deux sessions.
"""

import threading
import time
import warnings
import wave

import numpy as np

RATE = 48000
BLOCK = 480  # 10 ms : un choc est très bref
QUIET = 0.002  # En dessous, silence (1 = son le plus fort possible)
END_S = 0.3  # Silence qui termine un bruit

# Mesuré par Nathan le 29/12/2026, volume du jeu à 50 : vent 0,002 à 0,008, frottements 0,033 à 0,047, chocs modérés 0,057 à
# 0,188, gros chocs 0,226 à 0,312. Sur un chrono de l'IA, les 5 chocs signalés avec F9 vont de 0,134 à 0,259.
SCRAPE, SHOCK, HARD = 0.02, 0.05, 0.2


def level(block):
    """Force d'un morceau de son, de 0 à 1 (moyenne quadratique)."""
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64)))) if len(block) else 0.0


class Noises:
    """Regroupe les morceaux de 10 ms en bruits : (début, durée, force maximale), en secondes."""

    def __init__(self, quiet=QUIET, end=END_S):
        self.quiet, self.end, self.current = quiet, end, None

    def step(self, t, strength):
        """À appeler à chaque morceau. Retourne un bruit quand il vient de se terminer, sinon None."""
        if strength >= self.quiet:
            if self.current is None:
                self.current = [t, t, 0.0]
            self.current[1], self.current[2] = t, max(self.current[2], strength)
        elif self.current and t - self.current[1] >= self.end:
            start, last, peak = self.current
            self.current = None
            return start, last - start + BLOCK / RATE, peak
        return None


class SoundLost(Exception):
    """On n'entend plus le jeu : continuer ferait croire à l'IA qu'il n'y a jamais de choc."""


class Contacts:
    """Prix des contacts avec une barrière, d'après la force du son. Un contact est payé une seule fois, au prix de son
    moment le plus fort : un frottement qui devient un gros choc coûte le prix du gros choc, pas la somme."""

    def __init__(self, scrape, shock, hard, end_frames=5):
        self.prices, self.end_frames = ((HARD, hard), (SHOCK, shock), (SCRAPE, scrape)), end_frames
        self.reset()

    def reset(self):
        self.peak, self.silent = 0.0, 0

    def price(self, strength):
        return next((price for limit, price in self.prices if strength >= limit), 0.0)

    def step(self, strength):
        """À appeler à chaque image. Retourne (points perdus en plus, nouveau frottement ?, nouveau choc ?)."""
        if strength < SCRAPE:
            self.silent += 1
            if self.silent >= self.end_frames:
                self.peak = 0.0
            return 0.0, False, False
        before, self.peak, self.silent = self.peak, max(self.peak, strength), 0
        return self.price(self.peak) - self.price(before), before < SCRAPE, before < SHOCK <= self.peak


def loopback():
    """(nom de la sortie, enregistreur) : ce que joue la sortie son par défaut."""
    import soundcard

    warnings.filterwarnings("ignore", category=soundcard.SoundcardRuntimeWarning)
    speaker = soundcard.default_speaker()
    source = soundcard.get_microphone(speaker.id, include_loopback=True)
    return speaker.name, source.recorder(RATE, channels=1, blocksize=BLOCK)


class GameSound:
    """Écoute en tâche de fond. `take()` : force maximale depuis l'appel précédent, ou nan si l'écoute ne marche pas."""

    def __init__(self, path=None, source=loopback):
        """path : fichier .wav où garder tout le son (~6 Mo par minute). source : remplacée par une fausse dans les tests."""
        self.path, self.source = path, source
        self.name, self.error, self.peak = None, None, 0.0
        self.lock, self.ready, self.stopping = threading.Lock(), threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()
        self.ready.wait(5)

    def _listen(self):
        file = None
        try:
            self.name, recorder = self.source()
            if self.path:
                file = wave.open(self.path, "wb")
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(RATE)
            with recorder as stream:
                self.ready.set()
                while not self.stopping.is_set():
                    block = np.asarray(stream.record(BLOCK)).reshape(-1)
                    with self.lock:
                        self.peak = max(self.peak, level(block))
                    if file:
                        file.writeframes((np.clip(block, -1, 1) * 32767).astype("<i2").tobytes())
        except Exception as error:  # Carte son absente, débranchée... : la conduite doit continuer
            self.error = error
        finally:
            if file:
                file.close()
            self.ready.set()

    def take(self):
        if self.error is not None or not self.thread.is_alive():
            return float("nan")
        with self.lock:
            peak, self.peak = self.peak, 0.0
        return peak

    def close(self):
        self.stopping.set()
        self.thread.join(2)


def all_loopbacks():
    """{identifiant: source pour GameSound} de toutes les sorties son présentes en ce moment."""
    import soundcard

    warnings.filterwarnings("ignore", category=soundcard.SoundcardRuntimeWarning)

    def source(speaker):
        return lambda: (speaker.name, soundcard.get_microphone(speaker.id, include_loopback=True)
                        .recorder(RATE, channels=1, blocksize=BLOCK))

    return {speaker.id: source(speaker) for speaker in soundcard.all_speakers()}


class AllSounds:
    """Comme GameSound, mais sur toutes les sorties son à la fois : le bruit le plus fort compte. Une sortie qui apparaît est
    ajoutée, une sortie qui disparaît est oubliée. `take()` ne rend nan que si plus aucune n'est écoutée depuis `patience` s."""

    def __init__(self, sources=all_loopbacks, every=2.0, patience=20.0):
        self.sources, self.every, self.patience = sources, every, patience
        self.sounds, self.error, self.lock = {}, None, threading.Lock()
        self.heard_at, self.stopping = time.monotonic(), threading.Event()
        self._refresh()
        if not self.sounds:
            self.error = self.error or RuntimeError("aucune sortie son")
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    @property
    def name(self):
        with self.lock:
            return ", ".join(sound.name for sound in self.sounds.values())

    def _refresh(self):
        try:
            present = self.sources()
        except Exception as error:  # Windows change de sortie en ce moment même
            self.error = error
            return
        with self.lock:
            old = dict(self.sounds)
        alive = {key: sound for key, sound in old.items() if key in present and sound.error is None and sound.thread.is_alive()}
        for key in present.keys() - alive.keys():
            sound = GameSound(source=present[key])
            if sound.error is None:
                alive[key] = sound
            else:
                self.error = sound.error
        with self.lock:
            self.sounds = alive
        for key, sound in old.items():
            if alive.get(key) is not sound:
                sound.close()
        if alive:
            self.error, self.heard_at = None, time.monotonic()

    def _watch(self):
        while not self.stopping.wait(self.every):
            self._refresh()

    def take(self):
        with self.lock:
            peaks = [sound.take() for sound in self.sounds.values()]
        peaks = [peak for peak in peaks if not np.isnan(peak)]
        if peaks:
            self.heard_at = time.monotonic()
            return max(peaks)
        if time.monotonic() - self.heard_at < self.patience:
            return 0.0
        self.error = self.error or RuntimeError("aucune sortie son")
        return float("nan")

    def close(self):
        self.stopping.set()
        self.thread.join(5)
        for sound in self.sounds.values():
            sound.close()


def main():
    name, recorder = loopback()
    noises, count = Noises(), 0
    print(f"J'écoute : {name}. Ctrl+C pour quitter.\nRoulez normalement (rien ne doit s'afficher), puis touchez des barrières.")
    started = time.perf_counter()
    try:
        with recorder as stream:
            while True:
                noise = noises.step(time.perf_counter() - started, level(stream.record(BLOCK)))
                if noise:
                    count += 1
                    start, duration, peak = noise
                    print(f"{count:3d} | à {start:6.1f} s | force {peak:.3f} | durée {duration:4.2f} s | {'#' * round(min(peak, 0.5) * 80)}")
    except KeyboardInterrupt:
        print(f"\n{count} bruits entendus.")


if __name__ == "__main__":
    main()
