"""Le jeu reçoit-il la manette virtuelle de l'IA ? À lancer quand la voiture ne bouge pas (avec Moonlight, par exemple).

    uv run python tester_manette.py

Pendant 2 min, la manette reste branchée et accélère 2 s toutes les 5 s, sans tourner. Voiture sur la route et jeu au premier
plan : elle doit avancer par à-coups. Sinon, choisir la manette dans les réglages du jeu pendant que ce test tourne : la
manette de l'IA n'existe que quand un programme de l'IA est lancé. Ctrl + C pour arrêter.
"""

import ctypes
import threading
import time

DURATION, GAS = 120, 0.6


def slots():
    """Places XInput occupées, de 0 à 3."""
    state = (ctypes.c_ubyte * 16)()
    return [i for i in range(4) if ctypes.windll.xinput1_4.XInputGetState(i, ctypes.byref(state)) == 0]


def cycle(pad, duration=DURATION, sleep=time.sleep):
    """Accélère 2 s, relâche 3 s, et recommence. Relâche toujours tout à la fin."""
    try:
        for _ in range(int(duration // 5)):
            pad.send(0.0, GAS, 0.0)
            sleep(2)
            pad.neutral()
            sleep(3)
    finally:
        pad.neutral()


def choose_pad(pad, ask=input):
    """Attend que Nathan ait choisi la manette de l'IA dans les réglages du jeu, qui la change parfois de numéro (Moonlight,
    30/12). Le jeu ne montre une manette que si elle bouge : petits appuis sur l'accélérateur jusqu'à Entrée."""
    ready = threading.Event()

    def pulse():
        while not ready.is_set():
            pad.send(0.0, GAS, 0.0)
            ready.wait(0.3)
            pad.neutral()
            ready.wait(1.2)

    thread = threading.Thread(target=pulse, daemon=True)
    thread.start()
    try:
        ask("Manette de l'IA branchée. Choisis-la dans les réglages du jeu, vérifie que la voiture avance un peu sur la route, "
            "puis reviens ici et appuie sur Entrée : ")
    finally:
        ready.set()
        thread.join()
        pad.neutral()


def main():
    from rl.windows_io import VirtualGamepad

    before = slots()
    pad = VirtualGamepad()
    time.sleep(1)
    after = slots()
    if before:
        print(f"ATTENTION : une autre manette est déjà branchée (place {before}). Débranche-la, y compris côté Moonlight.")
    if after == before:
        print("ERREUR : Windows ne voit pas la manette virtuelle. Redémarre le PC.")
        return
    print(f"Manette de l'IA branchée (place {[i for i in after if i not in before]}). Clique sur le jeu : début dans 5 s.")
    time.sleep(5)
    print("La voiture doit avancer 2 s toutes les 5 s, pendant 2 min. Ctrl + C pour arrêter.")
    try:
        cycle(pad)
    except KeyboardInterrupt:
        pass
    print("Test terminé, manette débranchée.")


if __name__ == "__main__":
    main()
