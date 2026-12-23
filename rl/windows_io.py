"""Entrées/sorties avec le vrai jeu : capture d'écran, manette virtuelle, clavier.

Windows uniquement, comme main.py et recorder.py (ViGEmBus, ctypes.windll).
Les imports de la capture (fenetre_jeu, mss) et de vgamepad sont faits à la création des objets, pour que le reste
du code RL (et le simulateur) fonctionne sans eux.

Interface attendue par DrivingEnv (le simulateur SimGame offre la même) :
  screen.grab()  -> image BGR 16:9
  screen.speed_reading() -> vitesse du compteur en tâche de fond (vrai jeu seulement)
  screen.covered_by(), screen.has_focus() -> jeu recouvert ? au premier plan ? (vrai jeu seulement)
  pad.send(steering, throttle, brake), pad.respawn(), pad.neutral()
"""

import ctypes
import queue
import threading
import time

import cv2

from .config import VisionConfig
from .vision import SpeedEstimator, SpeedReading

# Codes Windows des touches du clavier
KEY_ENTER = 0x0D
KEY_ESCAPE = 0x1B
KEY_LEFT = 0x25
KEY_UP = 0x26
KEY_RIGHT = 0x27
KEY_DOWN = 0x28


def is_pressed(key):
    # Lit le clavier même quand la fenêtre active est celle du jeu (comme main.py)
    return bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000)


def keep_awake(enabled=True):
    """Empêche Windows d'éteindre ou de verrouiller l'écran (et de mettre le PC en veille).

    Sans cela, pendant une longue pause de l'entraînement, l'écran s'éteint et la capture échoue
    (« BitBlt » : constaté le 20/12/2026 après 28 mises à jour). enabled=False rend la main à Windows.
    """
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if enabled else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def press_key(key, hold=0.15):
    """Appuie puis relâche une touche du clavier, pour la fenêtre qui a la main.

    On envoie aussi le code « physique » de la touche (scancode) : Slow Roads est un jeu web
    (Electron), et les navigateurs identifient la touche par ce code (event.code = "KeyR").
    Sans lui, la touche simulée est invisible pour le jeu (constaté le 19/12/2026).
    """
    user32 = ctypes.windll.user32
    scan = user32.MapVirtualKeyW(key, 0)  # 0 = code virtuel -> scancode
    user32.keybd_event(key, scan, 0, 0)
    time.sleep(hold)
    user32.keybd_event(key, scan, 2, 0)  # 2 = relâchement


class SpeedMeter:
    """Compteur de vitesse par vision, en tâche de fond.

    À 15 images/s, le sol bouge trop entre deux images pour mesurer la vitesse (HISTORIQUE.md,
    étape 13). Ce compteur capture donc le jeu aussi vite que possible (~80 images/s) et mesure
    la vitesse sur chaque image, pendant que l'IA continue de décider 15 fois par seconde.
    Deux fils d'exécution travaillent en parallèle (OpenCV et la capture libèrent Python) :
      - fil « capture » : capture la fenêtre du jeu et garde la dernière image ;
      - fil « vitesse » : calcule le flux optique sur chaque image capturée.
    Une seule capture sert à tout : grab() rend la dernière image, reading() la dernière vitesse.

    `source_factory` : fabrique l'objet de capture (par défaut fenetre_jeu.CaptureJeu). Il est
    créé DANS le fil de capture, car mss doit être utilisé par le fil qui l'a créé.
    """

    def __init__(self, config=None, source_factory=None, start_timeout=5.0):
        self.config = config or VisionConfig()
        if source_factory is None:
            from fenetre_jeu import CaptureJeu

            source_factory = CaptureJeu
        self._source_factory = source_factory
        self._estimator = SpeedEstimator(self.config)
        self._lock = threading.Lock()
        self._frame = None
        self._reading = SpeedReading(0.0, 0)
        self._queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error = None
        self.captures = 0  # Compteurs pour mesurer la cadence réelle (rates())
        self.measures = 0
        self._rates_mark = (time.perf_counter(), 0, 0)

        self._threads = [
            threading.Thread(target=self._capture_loop, name="capture", daemon=True),
            threading.Thread(target=self._speed_loop, name="vitesse", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        if not self._ready.wait(start_timeout):
            self.close()
            raise RuntimeError("Le compteur de vitesse n'a reçu aucune image du jeu.")
        self._raise_if_failed()

    # ----- Fils d'exécution -----

    def _capture_loop(self):
        try:
            source = self._source_factory()
            grab = getattr(source, "grab_bgra", None) or source.grab  # Capture brute si disponible (plus rapide)
            while not self._stop.is_set():
                image = grab()
                timestamp = time.perf_counter()
                with self._lock:
                    self._frame = image
                self._ready.set()
                try:
                    self._queue.put_nowait((image, timestamp))
                except queue.Full:  # Le calcul a pris du retard : on jette la plus ancienne image
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                    self._queue.put_nowait((image, timestamp))
                self.captures += 1
        except Exception as error:  # noqa: BLE001  (transmise au programme principal)
            self._error = error
            self._ready.set()

    def _speed_loop(self):
        size = self.config.frame_size
        try:
            while not self._stop.is_set():
                try:
                    image, timestamp = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
                small = cv2.resize(cv2.cvtColor(image, code), size, interpolation=cv2.INTER_AREA)
                self._estimator.update(small, timestamp)
                with self._lock:
                    self._reading = SpeedReading(self._estimator.speed_units, self._estimator.flow_pixels)
                self.measures += 1
        except Exception as error:  # noqa: BLE001
            self._error = error

    # ----- Interface -----

    def _raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError(f"Compteur de vitesse arrêté : {self._error}") from self._error

    def grab(self):
        """Dernière image capturée, en BGR."""
        self._raise_if_failed()
        with self._lock:
            image = self._frame
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image.copy()

    def reading(self):
        """Dernière vitesse mesurée (SpeedReading)."""
        self._raise_if_failed()
        with self._lock:
            return self._reading

    def rates(self):
        """(captures/s, mesures/s) depuis le dernier appel : la mesure n'est fiable que vers 80/s."""
        now, captures, measures = time.perf_counter(), self.captures, self.measures
        start, captures0, measures0 = self._rates_mark
        self._rates_mark = (now, captures, measures)
        elapsed = max(now - start, 1e-6)
        return (captures - captures0) / elapsed, (measures - measures0) / elapsed

    def close(self):
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=1.0)


class ScreenGrabber:
    """Capture de la fenêtre du jeu (1280 × 720, 16:9) et vitesse mesurée en tâche de fond.

    S'appuie sur SpeedMeter, qui utilise la capture commune fenetre_jeu.CaptureJeu (même image
    que recorder.py et main.py). Lancer d'abord : uv run python lancer_jeu.py
    """

    def __init__(self, config=None):
        import fenetre_jeu

        self._fenetre = fenetre_jeu
        self.meter = SpeedMeter(config)
        self.hwnd = fenetre_jeu.trouver_fenetre()

    def grab(self):
        return self.meter.grab()

    def speed_reading(self):
        return self.meter.reading()

    def covered_by(self):
        """Nom de la fenêtre qui recouvre le jeu, ou None."""
        return self._fenetre.fenetre_par_dessus(self.hwnd)

    def has_focus(self):
        return self._fenetre.jeu_au_premier_plan(self.hwnd)

    def close(self):
        self.meter.close()


class VirtualGamepad:
    """Manette Xbox virtuelle (vgamepad) : direction, accélérateur, frein et respawn."""

    def __init__(self, respawn_mode="gamepad", respawn_button="Y", respawn_key=0x52):
        import vgamepad as vg

        self.vg = vg
        self.pad = vg.VX360Gamepad()
        self.respawn_mode = respawn_mode
        self.respawn_key = respawn_key
        self.respawn_button = getattr(vg.XUSB_BUTTON, f"XUSB_GAMEPAD_{respawn_button}")

    def send(self, steering, throttle, brake):
        self.pad.left_joystick_float(x_value_float=steering, y_value_float=0.0)
        self.pad.right_trigger_float(value_float=throttle)
        self.pad.left_trigger_float(value_float=brake)
        self.pad.update()

    def neutral(self):
        self.pad.reset()
        self.pad.update()

    def respawn(self):
        """Replace la voiture sur la route avec le bouton (ou la touche) de respawn du jeu."""
        self.neutral()
        if self.respawn_mode == "keyboard":
            press_key(self.respawn_key)
        else:
            self.pad.press_button(self.respawn_button)
            self.pad.update()
            time.sleep(0.15)
            self.pad.release_button(self.respawn_button)
            self.pad.update()


KEY_F9 = 0x78


class KeyboardControl:
    """Commandes de l'entraînement au clavier : Entrée = pause / reprise, Échap = arrêt propre."""

    def __init__(self):
        self._enter_was_pressed = False

    def poll(self):
        """Retourne "pause", "stop" ou None. Réagit à l'appui, pas au maintien."""
        if is_pressed(KEY_ESCAPE):
            return "stop"
        enter = is_pressed(KEY_ENTER)
        command = "pause" if (enter and not self._enter_was_pressed) else None
        self._enter_was_pressed = enter
        return command

    def wait_resume(self):
        """Bloque jusqu'à un nouvel appui sur Entrée. Retourne "stop" si Échap est pressé."""
        while is_pressed(KEY_ENTER):  # Attend le relâchement de l'appui qui a mis en pause
            time.sleep(0.02)
        while True:
            if is_pressed(KEY_ESCAPE):
                return "stop"
            if is_pressed(KEY_ENTER):
                while is_pressed(KEY_ENTER):
                    time.sleep(0.02)
                self._enter_was_pressed = False
                return "resume"
            time.sleep(0.05)


class F9Control(KeyboardControl):
    """Les mêmes touches, plus F9 pour signaler un choc vu à l'œil : sert à vérifier la détection automatique."""

    def __init__(self):
        super().__init__()
        self.seen, self._f9_was_pressed = 0, False

    def poll(self):
        pressed = is_pressed(KEY_F9)
        if pressed and not self._f9_was_pressed:
            self.seen += 1
            print(f"Choc {self.seen} signalé (F9)")
        self._f9_was_pressed = pressed
        return super().poll()
