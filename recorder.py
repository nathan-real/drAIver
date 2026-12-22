"""Enregistre des clips de conduite dans le dataset : une image et les valeurs de la manette, 15 fois par seconde.

Lancer d'abord : uv run python lancer_jeu.py

  uv run python recorder.py               # demande la catégorie des clips
  uv run python recorder.py foret         # ou : recuperation, pont

Chaque catégorie a son dossier et son poids dans l'entraînement (voir CATEGORIES dans train.py) :
  - recuperation : seulement le RETOUR sur la route, voiture placée au bord ou dans l'herbe ;
  - foret, pont  : conduite normale dans ces endroits.

Carré : démarrer / arrêter un clip. Ctrl+C : quitter.
Bips : deux aigus = départ, un long grave = arrêt, trois aigus rapides = une fenêtre recouvre le jeu
(la capture copie l'écran : le clip est arrêté, et ce qui a déjà été enregistré est gardé).
"""

import argparse
import csv
import os
import time
import winsound
from datetime import datetime

import cv2
import pygame

from fenetre_jeu import CaptureJeu, fenetre_par_dessus

TARGET_FPS = 15
FRAME_TIME = 1.0 / TARGET_FPS
TARGET_SIZE = (128, 72)
SQUARE_BUTTON = 2  # Carré sur une manette PS4

# Catégorie -> dossier du dataset (les mêmes que dans train.py)
CATEGORY_DIRS = {"recuperation": "recovery", "foret": "foret", "pont": "pont"}


def choose_category():
    # Demande la catégorie au clavier, par son numéro ou son nom
    names = list(CATEGORY_DIRS)
    print("Catégorie des clips :")
    for number, name in enumerate(names, start=1):
        print(f"  {number}. {name}")
    while True:
        answer = input("Numéro ou nom : ").strip().lower()
        if answer in names:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        print("Réponse non reconnue.")


class Clip:
    """Un clip en cours : son dossier, son fichier CSV et son nombre d'images."""

    def __init__(self, category):
        # Chaque clip a son propre dossier, au même format que les autres runs
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_dir = os.path.join("dataset", CATEGORY_DIRS[category], f"run_{session_id}")
        self.img_dir = os.path.join(self.base_dir, "img")
        os.makedirs(self.img_dir, exist_ok=True)

        self.csv_path = os.path.join(self.base_dir, "driving_log.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["image_path", "steering", "throttle", "brake"])
        self.frame_count = 0

    def add(self, img_bgr, steering, throttle, brake):
        img_final = cv2.resize(img_bgr, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
        img_filename = f"{self.frame_count:05d}.jpg"
        cv2.imwrite(os.path.join(self.img_dir, img_filename), img_final)
        self.writer.writerow([os.path.join("img", img_filename), steering, throttle, brake])
        self.frame_count += 1

    def close(self):
        """Ferme le clip. Retourne False s'il était vide (son dossier est alors retiré)."""
        self.csv_file.close()
        if self.frame_count == 0:
            os.remove(self.csv_path)
            os.rmdir(self.img_dir)
            os.rmdir(self.base_dir)
            print("Clip vide : rien n'est gardé.")
            return False
        print(f"Clip enregistré : {self.frame_count} images dans {self.base_dir}.")
        return True


def beep_start():
    winsound.Beep(1500, 100)
    winsound.Beep(1500, 100)


def beep_stop():
    winsound.Beep(400, 600)


def beep_covered():
    for _ in range(3):
        winsound.Beep(2200, 120)


def read_pads(joystick):
    steering = round(joystick.get_axis(0), 3)
    throttle = round((joystick.get_axis(5) + 1.0) / 2.0, 3)
    brake = round((joystick.get_axis(4) + 1.0) / 2.0, 3)
    return steering, throttle, brake


def record(joystick, capture, category):
    """Boucle d'enregistrement, jusqu'à Ctrl+C. Retourne le nombre de clips enregistrés."""
    clip = None
    clip_count = 0
    square_was_pressed = False

    try:
        while True:
            start_time = time.perf_counter()
            pygame.event.pump()

            # On réagit uniquement au moment de l'appui, pas tant que le bouton est maintenu
            square_pressed = bool(joystick.get_button(SQUARE_BUTTON))
            if square_pressed and not square_was_pressed:
                if clip is not None:
                    clip_count += clip.close()
                    clip = None
                    beep_stop()
                else:
                    covering = fenetre_par_dessus(capture.hwnd)
                    if covering is not None:
                        print(f"Clip refusé : la fenêtre « {covering} » recouvre le jeu.")
                        beep_covered()
                    else:
                        clip = Clip(category)
                        print(f"Enregistrement du clip {clip_count + 1} ({category})...")
                        beep_start()
            square_was_pressed = square_pressed

            if clip is not None:
                controls = read_pads(joystick)
                img_bgr = capture.grab()  # Fenêtre du jeu, déjà en 16:9 et en BGR

                # Vérifié après la capture et avant l'écriture : une image recouverte n'est jamais gardée
                covering = fenetre_par_dessus(capture.hwnd)
                if covering is not None:
                    print(f"Clip arrêté : la fenêtre « {covering} » recouvre le jeu.")
                    clip_count += clip.close()
                    clip = None
                    beep_covered()
                else:
                    clip.add(img_bgr, *controls)

            process_time = time.perf_counter() - start_time
            if process_time < FRAME_TIME:
                time.sleep(FRAME_TIME - process_time)
            elif clip is not None and clip.frame_count > 1:  # La 1re image attend la fin des bips
                print(f"Retard : traitement trop long ({process_time:.3f} s)")

    except KeyboardInterrupt:
        pass
    finally:
        if clip is not None:
            clip_count += clip.close()
    return clip_count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("categorie", nargs="?", choices=list(CATEGORY_DIRS), help="Catégorie des clips")
    args = parser.parse_args()
    category = args.categorie or choose_category()

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("Aucune manette détectée : branchez-la, puis relancez.")
    joystick = pygame.joystick.Joystick(0)
    joystick.init()

    # Capture de la fenêtre du jeu en 1280 × 720 (lancer d'abord lancer_jeu.py)
    capture = CaptureJeu()

    print(f"Catégorie : {category} (dossier dataset/{CATEGORY_DIRS[category]}).")
    print("Carré : démarrer / arrêter un clip. Ctrl+C : quitter.")
    clip_count = record(joystick, capture, category)
    print(f"Fin de l'enregistrement : {clip_count} clips.")
    pygame.quit()


if __name__ == "__main__":
    main()
