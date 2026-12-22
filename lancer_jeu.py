"""Lance Slow Roads (Steam) et place sa fenêtre : zone de jeu de 1280 × 720, toujours au même endroit.

À lancer avant recorder.py, main.py, debug_vision.py, calibrate.py ou train_rl_vitesse.py :
    uv run python lancer_jeu.py

- Si le jeu n'est pas ouvert, il est lancé par Steam (comme le bouton « Jouer ») ;
  s'il est déjà ouvert, la fenêtre est seulement replacée.
- Le jeu démarre en plein écran : le script appuie sur F11 pour le passer en fenêtré
  (seulement si le jeu a la main ; sinon il demande de le faire).
- Le script s'arrête avec une erreur si la zone de jeu ne fait pas exactement 1280 × 720 :
  sinon les images ne seraient pas cadrées comme les autres.
"""

import os
import sys
import time

import fenetre_jeu as fj


def main():
    fj.rendre_dpi_aware()

    hwnd = fj.trouver_fenetre()
    if hwnd is None:
        print("Lancement de Slow Roads par Steam...")
        os.startfile(f"steam://rungameid/{fj.STEAM_APP_ID}")
        hwnd = fj.attendre_fenetre(delai_max=90)
        if hwnd is None:
            sys.exit("ERREUR : la fenêtre du jeu n'est pas apparue après 90 s. Steam est-il ouvert ?")
        # Au démarrage, le jeu peut encore changer de taille (fenêtre de chargement, taille mémorisée)
        time.sleep(5)
        hwnd = fj.trouver_fenetre() or hwnd
    else:
        print("Slow Roads est déjà ouvert : je replace seulement la fenêtre.")

    # Le jeu démarre en plein écran : F11 le repasse en fenêtré (seulement s'il a la main)
    if fj.est_plein_ecran(hwnd):
        if fj.quitter_plein_ecran(hwnd):
            print("Plein écran quitté (F11).")
        else:
            sys.exit("ERREUR : le jeu est en plein écran. Clique dessus, appuie sur F11, puis relance ce script.")

    try:
        fj.placer_fenetre(hwnd)
    except fj.ErreurFenetre as erreur:
        sys.exit(f"ERREUR : {erreur}")

    x, y, largeur, hauteur = fj.zone_jeu(hwnd)
    print(f"OK : zone de jeu de {largeur} × {hauteur}, coin haut-gauche en ({x}, {y}).")
    print("Ne déplace pas et ne redimensionne pas la fenêtre, et ne la cache pas derrière une autre.")

    if not fj.mettre_au_premier_plan(hwnd):
        print("Clique sur la fenêtre du jeu pour lui donner la main (clavier, touche R de respawn).")


if __name__ == "__main__":
    main()
