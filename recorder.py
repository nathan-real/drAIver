import pygame
import time
import cv2
import csv
import os
import winsound
from datetime import datetime

from fenetre_jeu import CaptureJeu

pygame.init()
pygame.joystick.init()
joystick = pygame.joystick.Joystick(0)
joystick.init()

# Capture de la fenêtre du jeu en 1280 × 720 (lancer d'abord lancer_jeu.py)
capture = CaptureJeu()

TARGET_FPS = 15
FRAME_TIME = 1.0 / TARGET_FPS
TARGET_SIZE = (128, 72)
SQUARE_BUTTON = 2  # Carré sur une manette PS4


def start_clip():
    # Chaque clip a son propre dossier, au même format que les autres runs
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.join("dataset", "recovery", f"run_{session_id}")
    img_dir = os.path.join(base_dir, "img")
    os.makedirs(img_dir, exist_ok=True)

    csv_file = open(os.path.join(base_dir, "driving_log.csv"), "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["image_path", "steering", "throttle", "brake"])
    return base_dir, img_dir, csv_file, writer


recording = False
square_was_pressed = False
csv_file = None
frame_count = 0
clip_count = 0

print("Square: start/stop a clip. Ctrl+C: quit.")

try:
    while True:
        start_time = time.perf_counter()

        pygame.event.pump()

        # On réagit uniquement au moment de l'appui, pas tant que le bouton est maintenu
        square_pressed = joystick.get_button(SQUARE_BUTTON)
        if square_pressed and not square_was_pressed:
            if recording:
                csv_file.close()
                recording = False
                print(f"Clip saved: {frame_count} frames in {base_dir}.")
                winsound.Beep(400, 600)  # Un long bip grave : arrêt
            else:
                base_dir, img_dir, csv_file, writer = start_clip()
                frame_count = 0
                clip_count += 1
                recording = True
                print(f"Recording clip {clip_count}...")
                winsound.Beep(1500, 100)  # Deux bips aigus : départ
                winsound.Beep(1500, 100)
        square_was_pressed = square_pressed

        if recording:
            steering = round(joystick.get_axis(0), 3)
            throttle = round((joystick.get_axis(5) + 1.0) / 2.0, 3)
            brake = round((joystick.get_axis(4) + 1.0) / 2.0, 3)

            img_bgr = capture.grab()  # Fenêtre du jeu, déjà en 16:9 et en BGR

            img_final = cv2.resize(img_bgr, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)

            img_filename = f"{frame_count:05d}.jpg"
            relative_img_path = os.path.join("img", img_filename)
            absolute_img_path = os.path.join(img_dir, img_filename)

            cv2.imwrite(absolute_img_path, img_final)
            writer.writerow([relative_img_path, steering, throttle, brake])

            frame_count += 1

        process_time = time.perf_counter() - start_time
        sleep_time = FRAME_TIME - process_time

        if sleep_time > 0:
            time.sleep(sleep_time)
        elif recording:
            print(f"FPS drop: processing too long ({process_time:.3f}s)")

except KeyboardInterrupt:
    if recording:
        csv_file.close()
        print(f"Clip saved: {frame_count} frames in {base_dir}.")
    print(f"End of recording: {clip_count} clips.")
    pygame.quit()
