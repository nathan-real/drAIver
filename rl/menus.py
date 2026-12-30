"""Relancer une route dans Slow Roads, comme on le ferait à la souris (déroulé et captures de Nathan, 28/12/2026).

    Échap -> « Menu principal » -> « nouvelle route » -> dé (nouvelle seed) ou rien (même seed) -> remise à 0 km -> « générer »

Les boutons sont cherchés dans l'image (petits modèles dans settings/menus/), à plusieurs tailles : leur place peut changer
entre le plein écran et la fenêtre de 1280 × 720. Avant « générer », la seed et les km sont recopiés pour être vérifiés.
Aucun clic ni touche n'est envoyé si une autre fenêtre se trouve à cet endroit ou a la main.
"""

import ctypes
import os
import re
import time
from ctypes import wintypes

import cv2
import numpy as np

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "settings", "menus")
SCALES = np.arange(0.55, 1.08, 0.04)  # 1 = capture en plein écran 1920 × 1080 ; 0,67 = même mise en page en 1280 × 720
FOUND = 0.72  # Ressemblance minimale (1 = identique)
DICE_ABOVE = 64  # Du bouton de remise à zéro au dé, juste au-dessus, en pixels de plein écran
FIELD_LEFT = 172  # Du bouton rond au milieu de la zone de texte, à sa gauche, en pixels de plein écran
MEASURE_ROUTES = {"6a461b66", "fcd12842"}  # Routes des chronos : jamais d'essai dessus
SEED = re.compile(r"[0-9a-f]{8}")
# Un texte par écran. « Menu principal » n'y est pas : il est aussi sur l'écran de génération
SCREENS = {"en_pause": "pause", "generer": "generation", "nouvelle_route": "accueil", "chargement": "chargement"}
KEY_ESCAPE, KEY_CTRL = 0x1B, 0x11


class MenuError(RuntimeError):
    """La route n'a pas pu être relancée."""


class WindowsHands:
    """Souris, clavier et presse-papiers. Refuse d'agir ailleurs que dans la fenêtre du jeu."""

    def __init__(self, hwnd):
        import fenetre_jeu

        fenetre_jeu.rendre_dpi_aware()
        self.fj, self.hwnd, self.user32 = fenetre_jeu, hwnd, fenetre_jeu.user32
        self.kernel32 = fenetre_jeu.kernel32
        self.kernel32.GlobalLock.argtypes = self.kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        self.kernel32.GlobalLock.restype = ctypes.c_void_p
        self.kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        self.kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        self.user32.OpenClipboard.argtypes = [wintypes.HWND]
        self.user32.GetClipboardData.argtypes = [wintypes.UINT]
        self.user32.GetClipboardData.restype = wintypes.HANDLE
        self.user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        self.user32.SetClipboardData.restype = wintypes.HANDLE

    def click(self, x, y, times=1):
        left, top, width, height = self.fj.zone_jeu(self.hwnd)
        point = wintypes.POINT(round(left + x), round(top + y))
        under = self.user32.WindowFromPoint(point)
        if not (0 <= x < width and 0 <= y < height) or self.user32.GetAncestor(under, self.fj.GA_ROOT) != self.hwnd:
            raise MenuError("Une fenêtre recouvre le jeu : je ne clique pas.")
        self.user32.SetCursorPos(point.x, point.y)
        time.sleep(0.12)
        for _ in range(times):
            self.user32.mouse_event(0x0002, 0, 0, 0, 0)
            time.sleep(0.04)
            self.user32.mouse_event(0x0004, 0, 0, 0, 0)
            time.sleep(0.06)

    def park(self):
        """Souris hors du jeu : un bouton survolé change d'aspect."""
        left, top, width, _ = self.fj.zone_jeu(self.hwnd)
        self.user32.SetCursorPos(left + width + 30, top + 30)

    def take_focus(self):
        """Redonne la main au jeu (une notification l'a prise) en cliquant sur le ciel. Seulement sur la route, sans menu."""
        if self.user32.GetForegroundWindow() != self.hwnd:
            _, _, width, height = self.fj.zone_jeu(self.hwnd)
            self.click(width / 2, height * 0.12)
            self.park()
            time.sleep(0.3)

    def key(self, key, ctrl=False):
        from .windows_io import press_key

        if self.user32.GetForegroundWindow() != self.hwnd:
            raise MenuError("Le jeu n'a pas la main : je n'envoie pas de touche.")
        if ctrl:
            self.user32.keybd_event(KEY_CTRL, self.user32.MapVirtualKeyW(KEY_CTRL, 0), 0, 0)
        try:
            press_key(key, 0.08)
        finally:
            if ctrl:
                self.user32.keybd_event(KEY_CTRL, self.user32.MapVirtualKeyW(KEY_CTRL, 0), 2, 0)

    def _clipboard(self, action):
        for _ in range(20):  # Un autre programme peut l'occuper un instant
            if self.user32.OpenClipboard(None):
                try:
                    return action()
                finally:
                    self.user32.CloseClipboard()
            time.sleep(0.05)
        raise MenuError("Presse-papiers occupé.")

    def copied(self):
        def read():
            handle = self.user32.GetClipboardData(13)  # 13 = texte Unicode
            pointer = self.kernel32.GlobalLock(handle) if handle else None
            if not pointer:
                return ""
            try:
                return ctypes.wstring_at(pointer)
            finally:
                self.kernel32.GlobalUnlock(handle)

        return self._clipboard(read)

    def set_copied(self, text):
        def write():
            self.user32.EmptyClipboard()
            data = ctypes.create_unicode_buffer(text)
            handle = self.kernel32.GlobalAlloc(0x0002, ctypes.sizeof(data))
            pointer = self.kernel32.GlobalLock(handle)
            ctypes.memmove(pointer, data, ctypes.sizeof(data))
            self.kernel32.GlobalUnlock(handle)
            if not self.user32.SetClipboardData(13, handle):
                raise MenuError("Presse-papiers refusé.")

        self._clipboard(write)

    def stop_pressed(self):
        from .windows_io import is_pressed

        return is_pressed(KEY_ESCAPE)


def load_templates():
    names = [*SCREENS, "menu_principal", "remise_a_zero", "retour_au_jeu"]
    # np.fromfile : cv2.imread refuse les chemins avec accents sous Windows
    return {n: cv2.imdecode(np.fromfile(os.path.join(FOLDER, n + ".png"), np.uint8), cv2.IMREAD_GRAYSCALE) for n in names}


class GameMenus:
    def __init__(self, grab, hands, log=print, sleep=time.sleep, clock=time.perf_counter):
        """grab() -> image BGR du jeu. hands : WindowsHands, ou un faux dans les tests."""
        self.grab, self.hands, self.log, self.sleep, self.clock = grab, hands, log, sleep, clock
        self.templates = load_templates()
        self.scale = None  # Taille des menus, retenue après le premier écran reconnu

    # ----- Voir -----

    def find(self, name, image=None):
        """(ressemblance, x, y, taille) du meilleur endroit. Un bouton surligné a ses couleurs inversées : on prend les deux."""
        gray = cv2.cvtColor(self.grab() if image is None else image, cv2.COLOR_BGR2GRAY)
        best = (0.0, 0, 0, 1.0)
        for scale in SCALES if self.scale is None else (self.scale - 0.03, self.scale, self.scale + 0.03):
            template = cv2.resize(self.templates[name], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            low, high, low_at, high_at = cv2.minMaxLoc(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED))
            score, at = (high, high_at) if high >= -low else (-low, low_at)
            if score > best[0]:
                best = (score, at[0] + template.shape[1] / 2, at[1] + template.shape[0] / 2, scale)
        return best

    def screen(self):
        """« pause », « generation », « accueil », « chargement », ou « route » si aucun menu n'est reconnu."""
        image = self.grab()
        (score, _, _, scale), name = max((self.find(n, image), SCREENS[n]) for n in SCREENS)
        if score < FOUND:
            return "route"
        if name != "chargement":
            self.scale = scale
        return name

    def steady_screen(self):
        """L'écran, une fois les fondus terminés : deux réponses identiques de suite."""
        previous = None
        for _ in range(12):
            current = self.screen()
            if current == previous:
                return current
            previous = current
            self._wait(0.3)
        return current

    # ----- Agir -----

    def _wait(self, seconds):
        self.sleep(seconds)
        if self.hands.stop_pressed():
            from .speed_trainer import Stopped

            raise Stopped

    def _click(self, name, dx=0.0, times=1):
        # Le dé n'est pas cherché par son image : selon la taille de l'interface, son dessin change et la remise à zéro lui
        # ressemble plus que lui-même (30/12 : seed collée dans les km). On le situe à partir de la remise à zéro.
        score, x, y, scale = self.find("remise_a_zero" if name == "hasard" else name)
        if name == "hasard":
            y -= DICE_ABOVE * scale
        if score < FOUND:
            raise MenuError(f"Bouton « {name} » introuvable (ressemblance {score:.2f}).")
        self.hands.click(x + dx * scale, y, times)
        self.hands.park()
        self._wait(0.35)

    def _read_field(self, button):
        """Double-clic dans la zone de texte à gauche du bouton, puis Ctrl + C."""
        self.hands.set_copied("")
        self._click(button, dx=-FIELD_LEFT, times=2)
        self.hands.key(ord("C"), ctrl=True)
        self._wait(0.2)
        return self.hands.copied().strip().lower()

    def _choose_seed(self, seed):
        if seed is None:
            for _ in range(5):
                self._click("hasard")
                seed = self._read_field("hasard")
                if SEED.fullmatch(seed) and seed not in MEASURE_ROUTES:
                    return seed
            raise MenuError(f"Seed illisible : « {seed} ».")
        shown = self._read_field("hasard")
        if shown != seed:  # Le jeu a gardé une autre route (reprise d'une session) : on colle la bonne
            self.hands.set_copied(seed)
            self.hands.key(ord("V"), ctrl=True)
            self._wait(0.3)
            shown = self._read_field("hasard")
        if shown != seed:
            raise MenuError(f"Le jeu affiche la seed « {shown} » au lieu de « {seed} ».")
        return seed

    def _to_generation(self):
        for _ in range(8):
            screen = self.steady_screen()
            if screen == "generation":
                return
            if screen == "route":
                self.hands.take_focus()
                self.hands.key(KEY_ESCAPE)
                self.sleep(0.6)  # Sans regarder Échap : c'est notre propre appui
            elif screen == "pause":
                self._click("menu_principal")
            elif screen == "accueil":
                self._click("nouvelle_route")
            else:
                self._wait(1.0)
        raise MenuError("L'écran de génération n'apparaît pas.")

    def _wait_road(self, timeout=60.0):
        """Attend la fin du chargement : ni menu ni « CHARGEMENT » pendant environ 1,5 s."""
        end, clear = self.clock() + timeout, 0
        self._wait(1.5)
        while self.clock() < end:
            clear = clear + 1 if self.screen() == "route" else 0
            if clear >= 4:
                return
            self._wait(0.4)
        raise MenuError("Le chargement ne se termine pas.")

    def _generate(self):
        """« générer ». Le bouton est grisé si la seed et les km n'ont pas changé : la voiture est alors déjà au départ."""
        for _ in range(2):
            self._click("generer")
            self._wait(0.7)
            if self.steady_screen() != "generation":
                return
        self._click("retour_au_jeu")
        if self.steady_screen() == "pause":
            self.hands.key(KEY_ESCAPE)
            self.sleep(0.6)

    def start_route(self, seed=None):
        """Lance la route `seed` à 0 km, ou une nouvelle si None. Retourne sa seed. Lève MenuError après 3 échecs."""
        for attempt in range(1, 4):
            try:
                self.hands.park()
                self._to_generation()
                chosen = self._choose_seed(seed)
                self._click("remise_a_zero")
                km = self._read_field("remise_a_zero")
                if not re.fullmatch(r"0([.,]0+)?", km):
                    raise MenuError(f"Le départ est à « {km} » km au lieu de 0.")
                self._generate()
                self._wait_road()
                return chosen
            except MenuError as error:
                self.log(f"Relance de la route, essai {attempt}/3 : {error}")
                self.scale = None
                self._wait(1.0)
        raise MenuError("La route n'a pas pu être relancée après 3 essais.")
