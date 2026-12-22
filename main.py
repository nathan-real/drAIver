import argparse
import csv
import ctypes
import cv2
import os
import time
import torch
import vgamepad as vg

from fenetre_jeu import CaptureJeu
from model import SteeringNet
from processing import process_frame
from regle_vitesse import SpeedRule, image_change
from vitesse_image import LiveSpeed
from vitesse_visee import TargetSpeedRule

MODEL_PATH = "model.pth"
AHEAD_MODEL_PATH = "model_virage.pth"  # Annonce les virages (train_virage.py)
THROTTLE = 0.4  # Accélérateur fixe : à baisser si la voiture rate les virages

# Autre modèle à essayer : uv run python main.py --model model_foret.pth
parser = argparse.ArgumentParser(description="Fait conduire le modèle supervisé dans le jeu.")
parser.add_argument("--model", default=MODEL_PATH, help="Fichier du modèle (défaut : model.pth)")
parser.add_argument("--speed-rule", action="store_true",
                    help="Vitesse variable : ralentit et freine en virage (regle_vitesse.py)")
parser.add_argument("--no-brake", action="store_true",
                    help="Avec --speed-rule : même accélérateur, mais sans les coups de frein (pour comparer)")
parser.add_argument("--anticipate", action="store_true",
                    help="Avec --speed-rule : ralentit aussi pour les virages annoncés ~0,5 s à l'avance")
parser.add_argument("--target-speed", action="store_true",
                    help="Vise une vitesse selon le virage, avec la vitesse estimée à l'image (vitesse_visee.py)")
args = parser.parse_args()
if args.target_speed and args.speed_rule:
    parser.error("--target-speed et --speed-rule ne s'utilisent pas ensemble")
if args.anticipate and not args.speed_rule:
    parser.error("--anticipate s'utilise avec --speed-rule")
if args.no_brake and not args.speed_rule:
    parser.error("--no-brake s'utilise avec --speed-rule")
speed_rule = SpeedRule(use_brake=not args.no_brake) if args.speed_rule else None
target_rule = TargetSpeedRule() if args.target_speed else None

# Chargement du modèle entraîné
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SteeringNet().to(device)
model.load_state_dict(torch.load(args.model, map_location=device))
model.eval()

# Second modèle : le braquage dans ~0,5 s. Il ne sert qu'aux pédales, jamais à la direction
ahead_model = None
if args.anticipate or args.target_speed:
    ahead_model = SteeringNet().to(device)
    ahead_model.load_state_dict(torch.load(AHEAD_MODEL_PATH, map_location=device))
    ahead_model.eval()

gamepad = vg.VX360Gamepad()

# Même capture que recorder.py : la fenêtre du jeu en 1280 × 720 (lancer d'abord lancer_jeu.py)
# Avec --target-speed, la capture tourne en continu (~80 images/s) pour pouvoir estimer la vitesse
capture = LiveSpeed(device) if args.target_speed else CaptureJeu()

TARGET_FPS = 15
FRAME_TIME = 1.0 / TARGET_FPS
TARGET_SIZE = (128, 72)

# Codes Windows des touches du clavier
KEY_ENTER = 0x0D
KEY_F9 = 0x78  # Avec --target-speed : signaler une sortie de route dans le journal
KEY_LEFT = 0x25
KEY_UP = 0x26
KEY_RIGHT = 0x27
KEY_DOWN = 0x28


def is_pressed(key):
    # Lit le clavier même quand la fenêtre active est celle du jeu
    return bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000)


def send_commands(steering, throttle, brake):
    # Simule le volant
    gamepad.left_joystick_float(x_value_float=steering, y_value_float=0.0)

    # Simule l'accélérateur
    gamepad.right_trigger_float(value_float=throttle)

    # Simule le frein
    gamepad.left_trigger_float(value_float=brake)

    # Envoie les commandes à Windows
    gamepad.update()


def manual_commands():
    # Les flèches pilotent la manette virtuelle, pour refaire le mappage dans le jeu
    steering = float(is_pressed(KEY_RIGHT)) - float(is_pressed(KEY_LEFT))
    throttle = float(is_pressed(KEY_UP))
    brake = float(is_pressed(KEY_DOWN))
    return steering, throttle, brake


previous_image = None  # Image précédente, pour reconnaître une voiture arrêtée (--speed-rule)


# Journal de --target-speed : une ligne par image, pour comprendre les sorties après coup
log_file = log_writer = None
exits = 0
if target_rule:
    os.makedirs("journaux", exist_ok=True)
    log_path = os.path.join("journaux", time.strftime("conduite_%Y%m%d_%H%M%S.csv"))
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["t", "steering", "ahead", "kmh", "speed_used", "target", "gas", "brake", "exits"])

last_shown = (0.0, 0)  # Heure et nombre d'images capturées au dernier affichage


def show_speed(kmh, throttle, brake):
    # Une ligne par seconde, pour suivre ce que fait --target-speed
    global last_shown
    now = time.perf_counter()
    if now - last_shown[0] < 1.0:
        return
    rate = (capture.count - last_shown[1]) / (now - last_shown[0])
    last_shown = (now, capture.count)
    speed = "unknown" if kmh is None else f"{kmh:3.0f} km/h"
    print(f"speed {speed} | target {target_rule.target:3.0f} | gas {throttle:.2f} | brake {brake:.2f} | {rate:.0f} img/s")


def ai_commands():
    global previous_image

    # Capture de la fenêtre du jeu (déjà en 16:9 et en BGR)
    img_bgr = capture.grab()

    # Redimensionnement de l'image
    img_final = cv2.resize(img_bgr, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)

    # Application du processing (crop, YUV, normalisation)
    img_processed = process_frame(img_final)

    # Passage au format attendu par le modèle : (lot, C, H, L)
    image_tensor = torch.from_numpy(img_processed).permute(2, 0, 1).unsqueeze(0)

    # Le modèle prédit la direction ; l'accélérateur reste fixe, sauf avec --speed-rule
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        steering = model(image_tensor).item()
        ahead = ahead_model(image_tensor).item() if ahead_model else 0.0

    if target_rule is not None:
        kmh = capture.speed()
        throttle, brake = target_rule.pedals(steering, ahead, kmh)
        show_speed(kmh, throttle, brake)
        values = (steering, ahead, kmh, target_rule.speed, target_rule.target, throttle, brake)
        log_writer.writerow([f"{time.perf_counter():.3f}", *("" if v is None else f"{v:.3f}" for v in values), exits])
        return steering, throttle, brake

    if speed_rule is None:
        return steering, THROTTLE, 0.0
    change = image_change(previous_image, img_processed) if previous_image is not None else None
    previous_image = img_processed
    throttle, brake = speed_rule.pedals(steering, ahead, change)
    if speed_rule.event == "restart":
        print(f"Car stopped: restarting (image change {change:.1f})")
    elif speed_rule.event:
        label = "Brake" if speed_rule.use_brake else "Sharp turn, no brake"
        if speed_rule.event == "ahead":
            print(f"{label} AHEAD (steering {steering:+.2f}, coming {ahead:+.2f})")
        else:
            print(f"{label} (steering {steering:+.2f})")
    return steering, throttle, brake


ai_enabled = False
enter_was_pressed = False
f9_was_pressed = False

print(f"Model: {args.model}")
if target_rule:
    print("Speed: target (vitesse_visee.py)")
elif speed_rule:
    print(f"Speed: rule (regle_vitesse.py), brake {'on' if speed_rule.use_brake else 'off'}, "
          f"anticipation {'on' if ahead_model else 'off'}")
else:
    print(f"Speed: fixed throttle {THROTTLE}")
print("Arrows: gas, brake, steering. Enter: AI on/off. Ctrl+C: quit.")
if target_rule:
    print(f"F9: note a road exit. Log: {log_path}")

try:
    while True:
        start_time = time.perf_counter()

        # On réagit uniquement au moment de l'appui, pas tant que la touche est maintenue
        enter_pressed = is_pressed(KEY_ENTER)
        if enter_pressed and not enter_was_pressed:
            ai_enabled = not ai_enabled
            if target_rule:
                target_rule.reset()
            if speed_rule:
                speed_rule.reset()
                previous_image = None
            print("AI on" if ai_enabled else "AI off (arrows)")
        enter_was_pressed = enter_pressed

        f9_pressed = is_pressed(KEY_F9)
        if target_rule and f9_pressed and not f9_was_pressed:
            exits += 1
            print(f"Exit {exits} noted")
        f9_was_pressed = f9_pressed

        commands = ai_commands() if ai_enabled else manual_commands()
        send_commands(*commands)

        # Maintain 15 FPS
        process_time = time.perf_counter() - start_time
        sleep_time = FRAME_TIME - process_time

        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            print(f"Lag detected: processing took {process_time:.3f}s")

except KeyboardInterrupt:
    print("\nStopping simulation. Releasing virtual gamepad.")
    gamepad.reset()
    gamepad.update()
    if target_rule:
        capture.close()
        log_file.close()
        print(f"{exits} exits noted. Log: {log_path}")
