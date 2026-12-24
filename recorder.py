"""Enregistre des clips de conduite dans le dataset : une image et les valeurs de la manette, 15 fois par seconde.

Lancer d'abord : uv run python lancer_jeu.py

  uv run python recorder.py               # demande la catégorie des clips
  uv run python recorder.py forest        # ou : recovery, fast_recovery, bridge, fast

Chaque catégorie a son dossier, et son poids dans l'entraînement (voir CATEGORIES dans train.py ; « fast_recovery » n'y est pas encore) :
  - recovery      : seulement le RETOUR sur la route, voiture placée au bord ou dans l'herbe ;
  - forest, bridge : conduite normale dans ces endroits ;
  - fast          : conduite rapide et propre. La vitesse estimée à l'image (model_vitesse.pth) est aussi enregistrée,
                   colonne « kmh », donc le compteur du jeu doit rester CACHÉ (touche U) ;
  - fast_recovery : comme recovery, mais vers 80 à 100 km/h, avec la vitesse. Clips de 3 à 5 s. Compteur CACHÉ aussi.

Carré : démarrer / arrêter un clip. Ctrl+C : quitter.
Rond (fast) : signaler un choc ou une erreur. train.py ignore les images autour de ce moment.
Rond (fast_recovery) : retour raté. Le clip s'arrête et va dans dataset/fast_recovery/failed, que l'entraînement ne lit pas.
Bips : deux aigus = départ, un long grave = arrêt, trois aigus rapides = une fenêtre recouvre le jeu
(la capture copie l'écran : le clip est arrêté, et ce qui a déjà été enregistré est gardé).
"""

import argparse
import csv
import os
import threading
import time
import winsound
from datetime import datetime

import cv2
import pygame

from fenetre_jeu import CaptureJeu, fenetre_par_dessus, trouver_fenetre

TARGET_FPS = 15
FRAME_TIME = 1.0 / TARGET_FPS
TARGET_SIZE = (128, 72)
SQUARE_BUTTON = 2  # Carré sur une manette PS4
CIRCLE_BUTTON = 1  # Rond
FAST = "fast"
FAST_RECOVERY = "fast_recovery"
WITH_SPEED = (FAST, FAST_RECOVERY)  # Catégories où la vitesse estimée est enregistrée
FAILED_DIR = "failed"  # Retours ratés, dans dataset/fast_recovery

# Catégories : chacune a son dossier du même nom dans dataset/
CATEGORIES = ["recovery", FAST_RECOVERY, "forest", "bridge", FAST]


def choose_category():
    # Demande la catégorie au clavier, par son numéro ou son nom
    names = CATEGORIES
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
        self.base_dir = os.path.join("dataset", category, f"run_{session_id}")
        self.img_dir = os.path.join(self.base_dir, "img")
        os.makedirs(self.img_dir, exist_ok=True)

        self.csv_path = os.path.join(self.base_dir, "driving_log.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.fast, self.returning = category in WITH_SPEED, category == FAST_RECOVERY
        self.writer.writerow(["image_path", "steering", "throttle", "brake"] + ["t", "kmh", "erreur"] * self.fast)
        self.frame_count = 0
        self.start = time.perf_counter()
        self.speeds, self.mistakes = [], 0
        self.first_steering = []  # Volant pendant la 1re seconde : le côté d'où l'on revient

    def add(self, img_bgr, steering, throttle, brake, kmh=None, mistake=False):
        img_final = cv2.resize(img_bgr, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
        img_filename = f"{self.frame_count:05d}.jpg"
        cv2.imwrite(os.path.join(self.img_dir, img_filename), img_final)
        if len(self.first_steering) < TARGET_FPS:
            self.first_steering.append(steering)
        row = [os.path.join("img", img_filename), steering, throttle, brake]
        if self.fast:
            row += [f"{time.perf_counter() - self.start:.3f}", "" if kmh is None else f"{kmh:.1f}", int(mistake)]
            self.mistakes += mistake
            if kmh is not None:
                self.speeds.append(kmh)
        self.writer.writerow(row)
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
        if self.returning:
            speed = f"{self.speeds[0]:.0f} km/h" if self.speeds else "vitesse inconnue"
            print(f"  {self.frame_count / TARGET_FPS:.1f} s, départ à {speed}, retour depuis la {self.side()}.")
        elif self.fast:
            known = len(self.speeds) / self.frame_count
            mean = sum(self.speeds) / max(len(self.speeds), 1)
            print(f"  Vitesse : {mean:.0f} km/h en moyenne, connue sur {known:.0%} des images. Erreurs signalées : {self.mistakes}")
        return True

    def side(self):
        # On braque à droite (positif) pour revenir de la gauche
        return "gauche" if sum(self.first_steering) > 0 else "droite"

    def reject(self):
        """Retour raté : le clip est gardé à part, hors des dossiers lus par l'entraînement."""
        folder = os.path.join(os.path.dirname(self.base_dir), FAILED_DIR)
        os.makedirs(folder, exist_ok=True)
        os.rename(self.base_dir, os.path.join(folder, os.path.basename(self.base_dir)))
        print("  Retour raté (rond) : clip mis à part, il ne compte pas.")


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


def open_fast_capture():
    """Capture en continu (~80 images/s), nécessaire pour estimer la vitesse. S'utilise comme CaptureJeu."""
    import torch

    from vitesse_image import LiveSpeed

    capture = LiveSpeed("cuda" if torch.cuda.is_available() else "cpu")
    capture.hwnd = trouver_fenetre()
    return capture


def record(joystick, capture, category):
    """Boucle d'enregistrement, jusqu'à Ctrl+C. Retourne le nombre de clips enregistrés."""
    clip = None
    clip_count = 0
    sides = {"gauche": 0, "droite": 0}
    square_was_pressed = circle_was_pressed = False

    try:
        while True:
            start_time = time.perf_counter()
            pygame.event.pump()

            # On réagit uniquement au moment de l'appui, pas tant que le bouton est maintenu
            square_pressed = bool(joystick.get_button(SQUARE_BUTTON))
            if square_pressed and not square_was_pressed:
                if clip is not None:
                    if clip.close():
                        clip_count += 1
                        if category == FAST_RECOVERY:
                            sides[clip.side()] += 1
                            print(f"  Total : {sides['gauche']} depuis la gauche, {sides['droite']} depuis la droite.")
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
                        if category == FAST_RECOVERY:  # Sans attendre les bips : le retour commence tout de suite
                            threading.Thread(target=beep_start, daemon=True).start()
                        else:
                            beep_start()
            square_was_pressed = square_pressed

            # À chaque tour, même hors clip : la vitesse est une médiane sur les derniers appels
            kmh = capture.speed() if category in WITH_SPEED else None
            circle_pressed = category in WITH_SPEED and bool(joystick.get_button(CIRCLE_BUTTON))
            mistake = circle_pressed and not circle_was_pressed
            circle_was_pressed = circle_pressed

            if category == FAST_RECOVERY and mistake and clip is not None:
                if clip.close():
                    clip.reject()
                clip = None
                beep_stop()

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
                    clip.add(img_bgr, *controls, kmh, mistake)
                    if mistake:
                        print("Erreur signalée (rond).")
                    if category == FAST and clip.frame_count % (5 * TARGET_FPS) == 0:
                        print(f"  {clip.frame_count / TARGET_FPS:4.0f} s | {'?' if kmh is None else round(kmh)} km/h")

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
    parser.add_argument("categorie", nargs="?", choices=CATEGORIES, help="Catégorie des clips")
    args = parser.parse_args()
    category = args.categorie or choose_category()

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("Aucune manette détectée : branchez-la, puis relancez.")
    joystick = pygame.joystick.Joystick(0)
    joystick.init()

    # Capture de la fenêtre du jeu en 1280 × 720 (lancer d'abord lancer_jeu.py)
    capture = open_fast_capture() if category in WITH_SPEED else CaptureJeu()

    print(f"Catégorie : {category} (dossier dataset/{category}).")
    print("Carré : démarrer / arrêter un clip. Ctrl+C : quitter.")
    if category == FAST:
        print("Rond : signaler un choc ou une erreur. Cachez le compteur du jeu (touche U).")
    if category == FAST_RECOVERY:
        print("Rond : retour raté, le clip en cours ne compte pas. Cachez le compteur du jeu (touche U).")
    clip_count = record(joystick, capture, category)
    print(f"Fin de l'enregistrement : {clip_count} clips.")
    pygame.quit()


if __name__ == "__main__":
    main()
