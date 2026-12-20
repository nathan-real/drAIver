"""Fenêtre de suivi en direct, à droite du jeu : ce que fait l'IA et les points qu'elle reçoit.

Affiche à chaque image (15 par seconde) :
  - les commandes envoyées à la manette : direction, accélérateur, frein ;
  - les points de l'image, détaillés (route, frein, hors route, fin d'épisode), et le total de l'épisode ;
  - ce que voit la vision : part de route dans les zones de passage gauche et droite ;
  - une courbe des points des 10 dernières secondes.

Le texte est dessiné avec Pillow (les polices d'OpenCV n'ont pas d'accents), puis affiché avec OpenCV.
La fenêtre est créée AVANT que l'on clique sur le jeu : sa création peut prendre la main.
"""

from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WINDOW = "drAIver - suivi en direct"
WIDTH, HEIGHT = 620, 740
POSITION = (1295, 0)  # Juste à droite de la fenêtre du jeu (zone de jeu de 1280 px à partir de x = 0)

BACKGROUND = (24, 26, 30)
TEXT = (230, 230, 230)
MUTED = (140, 145, 150)
GREEN = (90, 200, 120)
RED = (235, 90, 80)
BLUE = (90, 160, 235)
ORANGE = (240, 170, 60)

PART_NAMES = {
    "road": "Bien sur la route",
    "brake": "Frein",
    "speed": "Vitesse",
    "slow": "Lenteur",
    "off_road": "Hors route",
    "barrier": "Barrière",
    "terminal": "Fin d'épisode",
}
REASONS = {"off_road": "sortie de route", "barrier": "barrière", "stuck": "voiture arrêtée", "timeout": "durée maximale"}


def _font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Dashboard:
    def __init__(self, position=POSITION, history_s=10, fps=15):
        self.fonts = {"title": _font(22, True), "big": _font(30, True), "text": _font(17), "small": _font(14),
                      "bold": _font(17, True)}
        self.history = deque(maxlen=history_s * fps)
        self.episode_reward = 0.0
        self.episode_frames = 0
        self.last_end = ""
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW, *position)
        self.update(status="En attente du démarrage...")

    # ----- Dessin -----

    def _bar(self, draw, x, y, w, h, value, low, high, color, centered=False):
        draw.rectangle([x, y, x + w, y + h], fill=(45, 48, 54))
        value = float(np.clip(value, low, high))
        if centered:  # Barre partant du milieu (direction : gauche < 0 < droite)
            mid = x + w / 2
            end = mid + value / max(abs(low), high) * w / 2
            draw.rectangle([min(mid, end), y, max(mid, end), y + h], fill=color)
            draw.line([mid, y - 3, mid, y + h + 3], fill=MUTED, width=1)
        else:
            draw.rectangle([x, y, x + (value - low) / (high - low) * w, y + h], fill=color)

    def _command(self, draw, y, label, value, low, high, color, centered=False, note=""):
        f = self.fonts
        draw.text((20, y), label, font=f["bold"], fill=TEXT)
        draw.text((470, y), f"{value:+.2f}" if centered else f"{value:.2f}", font=f["bold"], fill=color)
        self._bar(draw, 20, y + 26, 520, 18, value, low, high, color, centered)
        if note:
            draw.text((20, y + 48), note, font=f["small"], fill=MUTED)

    def update(self, steering=0.0, throttle=0.0, brake=0.0, reward=None, parts=None, road_left=None,
               road_right=None, off_road=False, done_reason=None, status=""):
        """Redessine la fenêtre. reward / parts : points de l'image (None si on n'en calcule pas)."""
        if reward is not None:
            self.history.append(reward)
            self.episode_reward += reward
            self.episode_frames += 1

        image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(image)
        f = self.fonts
        draw.text((20, 14), "Ce que fait l'IA", font=f["title"], fill=TEXT)
        if status:
            draw.text((20, 44), status, font=f["text"], fill=MUTED)

        # --- Commandes envoyées à la manette
        y = 80
        side = "gauche" if steering < -0.05 else "droite" if steering > 0.05 else "tout droit"
        self._command(draw, y, f"Direction ({side})", steering, -1.0, 1.0, BLUE, centered=True)
        self._command(draw, y + 62, "Accélérateur", throttle, 0.0, 1.0, GREEN)
        self._command(draw, y + 124, "Frein", brake, 0.0, 1.0, RED)

        # --- Points de cette image
        y = 290
        draw.line([20, y - 10, WIDTH - 20, y - 10], fill=(60, 64, 70))
        if reward is not None:
            draw.text((20, y), "Points de cette image", font=f["bold"], fill=TEXT)
            draw.text((440, y - 6), f"{reward:+.2f}", font=f["big"], fill=GREEN if reward >= 0 else RED)
            row = y + 34
            for key, value in (parts or {}).items():
                if abs(value) < 1e-9 and key not in ("road", "brake"):
                    continue  # On n'affiche que ce qui compte (route et frein toujours)
                draw.text((40, row), PART_NAMES.get(key, key), font=f["text"], fill=TEXT)
                draw.text((470, row), f"{value:+.2f}", font=f["text"], fill=GREEN if value >= 0 else RED)
                row += 24
            y = max(row, y + 110) + 6
            seconds = self.episode_frames / 15
            draw.text((20, y), f"Épisode : {self.episode_reward:+.1f} points en {seconds:.0f} s", font=f["bold"],
                      fill=TEXT)
            if self.last_end:
                draw.text((20, y + 24), f"Épisode précédent terminé : {self.last_end}", font=f["small"], fill=MUTED)
        else:
            draw.text((20, y), "Pas de points calculés ici", font=f["text"], fill=MUTED)
            y += 40

        # --- Vision : route dans les zones de passage
        y = 500
        draw.line([20, y - 10, WIDTH - 20, y - 10], fill=(60, 64, 70))
        draw.text((20, y), "Route vue devant les roues", font=f["bold"], fill=TEXT)
        if off_road:
            draw.text((400, y), "HORS ROUTE", font=f["bold"], fill=RED)
        for i, (label, value) in enumerate((("gauche", road_left), ("droite", road_right))):
            x = 20 + i * 290
            draw.text((x, y + 28), label, font=f["text"], fill=TEXT)
            if value is not None:
                draw.text((x + 200, y + 28), f"{value * 100:.0f} %", font=f["text"], fill=TEXT)
                self._bar(draw, x, y + 54, 250, 14, value, 0.0, 1.0, GREEN if value >= 0.5 else RED)
                draw.line([x + 125, y + 50, x + 125, y + 72], fill=TEXT, width=1)  # Seuil de 50 %

        # --- Courbe des points des 10 dernières secondes
        y = 600
        draw.line([20, y - 10, WIDTH - 20, y - 10], fill=(60, 64, 70))
        draw.text((20, y), "Points des 10 dernières secondes", font=f["small"], fill=MUTED)
        top, bottom, left, right = y + 24, HEIGHT - 16, 20, WIDTH - 20
        draw.rectangle([left, top, right, bottom], outline=(60, 64, 70))
        if len(self.history) > 1:
            values = np.array(self.history)
            low, high = min(values.min(), -1.0), max(values.max(), 1.0)
            zero = bottom - (0 - low) / (high - low) * (bottom - top)
            draw.line([left, zero, right, zero], fill=(70, 74, 80))
            xs = left + np.arange(len(values)) / (self.history.maxlen - 1) * (right - left)
            ys = bottom - (values - low) / (high - low) * (bottom - top)
            draw.line(list(zip(xs.tolist(), ys.tolist())), fill=ORANGE, width=2)

        if done_reason:  # Fin d'épisode : on garde la raison et on remet le total à zéro
            self.last_end = f"{REASONS.get(done_reason, done_reason)}, {self.episode_reward:+.1f} points"
            self.episode_reward, self.episode_frames = 0.0, 0

        self.last_image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)  # Gardée pour les tests
        cv2.imshow(WINDOW, self.last_image)
        cv2.waitKey(1)

    def close(self):
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass
