"""Tests de la relance des routes, sur un faux jeu fait avec les captures des menus. Lancer : uv run python tests/test_menus.py"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rl.menus import FOLDER, KEY_ESCAPE, GameMenus, MenuError  # noqa: E402
from rl.speed_trainer import Stopped  # noqa: E402

SHOTS = {"accueil": "homepage", "generation": "map_generation", "chargement": "loading_screen", "pause": "pause_menu"}
# Boutons en 1280 × 720 (captures réduites de 1/3) : demi-largeur, demi-hauteur
BUTTONS = {"accueil": {"nouvelle_route": (640, 461, 80, 20)}, "pause": {"menu_principal": (640, 426, 80, 14)},
           "generation": {"generer": (640, 629, 70, 25), "hasard": (1232, 629, 16, 16), "remise_a_zero": (1232, 672, 16, 16),
                          "retour_au_jeu": (75, 693, 60, 15), "seed": (1117, 629, 60, 11), "km": (1117, 672, 60, 11)}}


class FakeGame:
    """Joue le rôle du jeu (grab) et de la souris / du clavier (hands)."""

    def __init__(self, state="route", images=None):
        self.images = images or {k: cv2.imread(os.path.join(FOLDER, f"ecran_{v}.jpg")) for k, v in SHOTS.items()}
        self.images["route"] = cv2.resize(cv2.imread("settings/capture_capot_2026-12-19_1280x720.png"), (1280, 720))
        self.buttons = BUTTONS
        self.state, self.seed, self.km, self.focus, self.clip = state, "b03efa64", "3.3", None, "mes notes"
        self.time, self.loading, self.random, self.started, self.stop, self.deaf = 0.0, 0.0, iter(range(1, 99)), [], False, 0
        self.current = None  # (seed, km) de la partie en cours : « générer » est grisé si rien ne change

    def grab(self):
        if self.state == "chargement" and self.time > self.loading:
            self.state = "route"
        return self.images[self.state]

    def sleep(self, seconds):
        self.time += seconds

    def click(self, x, y, times=1):
        self.focus = None
        if self.deaf:  # Clic ignoré par le jeu
            self.deaf -= 1
            return
        for name, (cx, cy, w, h) in self.buttons.get(self.state, {}).items():
            if abs(x - cx) <= w and abs(y - cy) <= h:
                break
        else:
            raise AssertionError(f"clic à côté : {self.state} {x:.0f} {y:.0f}")
        if name == "nouvelle_route":
            self.state = "generation"
        elif name == "menu_principal":
            self.state = "accueil"
        elif name == "hasard":
            self.seed = f"{next(self.random):08x}"
        elif name == "remise_a_zero":
            self.km = "0"
        elif name in ("seed", "km"):
            assert times == 2
            self.focus = name
        elif name == "retour_au_jeu":
            self.state = "pause"
        elif (self.seed, self.km) != self.current:
            self.state, self.loading = "chargement", self.time + 6
            self.started.append((self.seed, self.km))
            self.km = "3.3"
            self.current = None

    def key(self, key, ctrl=False):
        if key == KEY_ESCAPE:
            self.state = {"route": "pause", "pause": "route"}[self.state]
        elif key == ord("C") and self.focus:
            self.clip = getattr(self, self.focus)
        elif key == ord("V") and self.focus:
            setattr(self, self.focus, self.clip)

    def take_focus(self):
        pass

    def park(self):
        pass

    def copied(self):
        return self.clip

    def set_copied(self, text):
        self.clip = text

    def stop_pressed(self):
        return self.stop


def menus(game):
    return GameMenus(game.grab, game, log=lambda *a: None, sleep=game.sleep, clock=lambda: game.time)


def test_screens_are_recognized():
    for state in ("route", "pause", "accueil", "generation", "chargement"):
        game = FakeGame(state)
        game.loading = 99
        assert menus(game).screen() == state, state


def test_no_menu_seen_on_the_road():
    """Aucune image de conduite ne doit passer pour un menu."""
    import glob

    paths = [p for p in glob.glob("settings/*.png") if "exemples" not in p and "142801" not in p] + glob.glob("captures_vision/*brute.png")
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        game = FakeGame()
        game.images["route"] = cv2.resize(image, (1280, 720))
        assert menus(game).screen() == "route", path


def test_old_capture_of_the_generation_screen():
    """Autre PC, écran 16:10, bouton « générer » grisé."""
    game = FakeGame()
    game.images["route"] = cv2.resize(cv2.imread("settings/capture_2026-10-07_142801.png"), (1280, 800))
    assert menus(game).screen() == "generation"


def test_greyed_button():
    game = FakeGame("generation")
    game.seed, game.km, game.current = "0000abcd", "0", ("0000abcd", "0")
    assert menus(game).start_route("0000abcd") == "0000abcd" and game.state == "route" and not game.started


def test_other_layout():
    """Si le jeu garde la taille des boutons du plein écran, ils sont trouvés quand même."""
    small = cv2.imread(os.path.join(FOLDER, "ecran_homepage.jpg"))
    big = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_CUBIC)[300:1020, 320:1600]
    game = FakeGame("accueil")
    game.images["accueil"] = big
    score, x, y, scale = menus(game).find("nouvelle_route")
    assert score > 0.8 and abs(x - 640) < 4 and abs(y - 391) < 4 and scale > 0.95


def test_bigger_interface():
    """Vraie capture du 30/12, interface du jeu agrandie : la seed ne doit pas être collée dans les km."""
    for seed in ("c867a7b5", None):
        game = FakeGame("generation")
        game.images["generation"] = cv2.imread(os.path.join(FOLDER, "ecran_generation_interface_agrandie.png"))
        game.buttons = {"generation": {"generer": (640, 630, 84, 30), "hasard": (1226, 618, 15, 15), "remise_a_zero": (1226, 666, 15, 15),
                                       "seed": (1075, 618, 90, 10), "km": (1075, 666, 90, 10)}}
        chosen = menus(game).start_route(seed)
        assert chosen == (seed or "00000001") and game.started == [(chosen, "0")]


def test_new_route_then_same_route():
    game = FakeGame()
    m = menus(game)
    first = m.start_route()
    again = m.start_route(first)
    other = m.start_route()
    assert first == again != other and game.started == [(first, "0"), (first, "0"), (other, "0")] and game.state == "route"


def test_resumed_route_is_pasted():
    game = FakeGame("accueil")
    assert menus(game).start_route("12ab34cd") == "12ab34cd" and game.started == [("12ab34cd", "0")]


def test_measure_routes_are_never_used():
    game = FakeGame()
    game.random = iter([0x6A461B66, 0xFCD12842, 7])
    assert menus(game).start_route() == "00000007"


def test_ignored_clicks_are_retried():
    game = FakeGame()
    game.deaf = 2
    seed = menus(game).start_route()
    assert game.started == [(seed, "0")]


def test_gives_up_instead_of_driving_the_wrong_road():
    game = FakeGame("generation")
    game.key = lambda *a, **k: None  # La copie ne marche pas : seed impossible à vérifier
    try:
        menus(game).start_route()
    except MenuError:
        assert not game.started
    else:
        raise AssertionError("aurait dû abandonner")


def test_escape_stops():
    game = FakeGame("accueil")
    game.stop = True
    try:
        menus(game).start_route()
    except Stopped:
        return
    raise AssertionError("Échap ignoré")


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("OK", name)
