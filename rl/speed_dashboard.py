"""Fenêtre de suivi en direct du RL de vitesse, à droite du jeu (même style que rl/dashboard.py)."""

from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .config import FRAME_TIME
from .dashboard import (BACKGROUND, BLUE, GREEN, HEIGHT, MUTED, ORANGE, POSITION, REASONS, RED, TEXT, WIDTH, WINDOW,
                        Dashboard)
from .speed_env import POINT_FRAMES
from .speed_settings import REFERENCE_KMH

LINE = (60, 64, 70)
MAX_KMH = 140


class SpeedDashboard(Dashboard):
    def __init__(self, position=POSITION, history_s=20):
        self.speeds = deque(maxlen=round(history_s / FRAME_TIME))  # (vitesse, vitesse visée)
        self.status = self.summary = self.event = ""
        self.km = self.seconds = 0.0
        self.exits = self.respawns = self.shocks = 0
        self.values = None
        self.steer = None  # RL du volant : (correction, correction maximale, place sur la route, points perdus au bord)
        self.settings = None  # RL des réglages : texte des 8 réglages, sur 2 lignes essayés. Les points sont alors des secondes
        self.points = deque(maxlen=self.speeds.maxlen)
        self.penalty_text, self.penalty_time = "", 0.0
        self.start_update()
        super().__init__(position)

    def start_update(self):
        """Remet à zéro les points de la mise à jour en cours."""
        self.gained = self.lost = 0.0

    def update(self, *args, status=""):
        """Message seul (pause, déblocage...), avec les mêmes arguments que Dashboard.update."""
        self._draw(status or (args[9] if len(args) > 9 else "") or self.status)

    def frame(self, reading, speed, target, offset, gas, brake, gained, penalty, exits, reason, shock=0.0):
        """Appelée par SpeedEnv à chaque image. gained : points de vitesse ; penalty : points perdus ; shock : vitesse perdue
        dans un choc (km/h), ou 0."""
        self.values = (reading, speed, target, offset, gas, brake)
        if self.steer is not None:  # Le RL du volant ne gagne rien avec la vitesse : il perd des points près du bord
            gained = -self.steer[3]
        if self.settings is not None:  # Secondes gagnées sur une voiture à 78 km/h (rl/speed_settings.py)
            gained = (gained * POINT_FRAMES * 100 / REFERENCE_KMH - 1) * FRAME_TIME
        self.gained += gained
        self.lost += penalty
        self.points.append(gained / FRAME_TIME)
        if penalty:
            why = ("voiture arrêtée" if reason == "stuck" else "sortie de route" if exits
                   else f"choc, {shock:.0f} km/h perdus" if shock >= 1 else f"choc entendu, force {shock:.2f}" if shock else "frottement")
            self.penalty_text, self.penalty_time = f"−{penalty:.0f} : {why}", self.seconds
        self.speeds.append((speed, target))
        self.km += speed / 3600 * FRAME_TIME
        self.seconds += FRAME_TIME
        if exits:
            self.exits += exits
            self.event = f"Dernière sortie : à {self.km:.1f} km, {speed:.0f} km/h quand elle a été comptée"
        self.shocks += bool(shock)
        self.respawns += bool(reason)
        self._draw(self.status + (f" | touche R : {REASONS.get(reason, reason)}" if reason else ""))

    def _chart(self, draw, left, title, curves, high, marks):
        top, right, bottom = 602, left + 280, HEIGHT - 12
        draw.text((left, 580), title, font=self.fonts["small"], fill=MUTED)
        draw.rectangle([left, top, right, bottom], outline=LINE)
        for mark in marks:
            y = bottom - mark / high * (bottom - top)
            draw.line([left, y, right, y], fill=LINE)
            draw.text((left + 4, y - 18), f"{mark}", font=self.fonts["small"], fill=MUTED)
        for values, color in curves:
            if len(values) > 1:
                xs = left + np.arange(len(values)) / (self.speeds.maxlen - 1) * (right - left)
                ys = bottom - np.clip(values, 0, high) / high * (bottom - top)
                draw.line(list(zip(xs.tolist(), ys.tolist())), fill=color, width=2)

    def _draw(self, status):
        image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw, f = ImageDraw.Draw(image), self.fonts
        draw.text((20, 14), f"RL {'de vitesse' if self.steer is None else 'du volant'} : ce que fait l'IA", font=f["title"], fill=TEXT)
        draw.text((20, 44), status, font=f["text"], fill=MUTED)

        if self.values is not None:
            r, speed, target, offset, gas, brake = self.values
            # --- Le choix de l'IA
            if self.settings is not None:
                draw.text((20, 66), "Réglages essayés (gardés 3,3 km)", font=f["bold"], fill=TEXT)
                draw.text((20, 90), self.settings, font=f["text"], fill=ORANGE)
            elif self.steer is None:
                word = "comme la règle" if abs(offset) < 2 else "plus vite que la règle" if offset > 0 else "moins vite"
                draw.text((20, 76), f"Choix de l'IA : {word}", font=f["bold"], fill=TEXT)
                draw.text((440, 70), f"{offset:+.0f} km/h", font=f["big"], fill=ORANGE)
                self._bar(draw, 20, 106, 520, 18, offset, -50, 50, ORANGE, centered=True)
            else:
                correction, most, position, _ = self.steer
                word = "aucune" if abs(correction) < 0.02 else "vers la droite" if correction > 0 else "vers la gauche"
                draw.text((20, 76), f"Correction du volant : {word}", font=f["bold"], fill=TEXT)
                draw.text((440, 70), f"{correction:+.2f}", font=f["big"], fill=ORANGE)
                self._bar(draw, 20, 106, 520, 18, correction, -most, most, ORANGE, centered=True)
            draw.text((20, 134), f"Vitesse {speed:.0f} km/h", font=f["bold"], fill=BLUE)
            draw.text((290, 134), f"Visée {target:.0f} km/h", font=f["bold"], fill=GREEN)
            self._bar(draw, 20, 160, 520, 18, speed, 0, MAX_KMH, BLUE)
            mark = 20 + min(target, MAX_KMH) / MAX_KMH * 520
            draw.line([mark, 154, mark, 184], fill=GREEN, width=3)

            # --- Commandes : volant (model.pth) et pédales (règle)
            draw.line([20, 196, WIDTH - 20, 196], fill=LINE)
            rows = (("Volant (model.pth)", r.steering, -1, BLUE), ("Virage annoncé", r.ahead, -1, MUTED),
                    ("Accélérateur", gas, 0, GREEN), ("Frein", brake, 0, RED))
            for i, (label, value, low, color) in enumerate(rows):
                y = 206 + 30 * i
                draw.text((20, y), label, font=f["text"], fill=TEXT)
                self._bar(draw, 200, y + 4, 300, 14, value, low, 1, color, centered=low < 0)
                draw.text((515, y), f"{value:+.2f}" if low < 0 else f"{value:.2f}", font=f["text"], fill=color)

            # --- Route
            draw.line([20, 334, WIDTH - 20, 334], fill=LINE)
            draw.text((20, 342), "Route vue devant les roues", font=f["bold"], fill=TEXT)
            if self.steer is not None:
                draw.text((275, 342), f"place {self.steer[2]:+.1f}", font=f["text"], fill=MUTED)
            if min(r.road_left, r.road_right) < 0.5:
                draw.text((400, 342), "HORS ROUTE", font=f["bold"], fill=RED)
            for i, (label, value) in enumerate((("gauche", r.road_left), ("droite", r.road_right))):
                x = 20 + i * 290
                draw.text((x, 368), f"{label} : {value * 100:.0f} %", font=f["text"], fill=TEXT)
                self._bar(draw, x, 394, 250, 14, value, 0, 1, GREEN if value >= 0.5 else RED)

        # --- Points : bonus de vitesse et punitions
        draw.line([20, 420, WIDTH - 20, 420], fill=LINE)
        draw.text((20, 426), "Points de cette mise à jour" if self.settings is None else "Points de cet essai (en secondes)", font=f["bold"], fill=TEXT)
        total = self.gained - self.lost
        draw.text((440, 422), f"{total:+.0f}", font=f["big"], fill=GREEN if total >= 0 else RED)
        if self.steer is None:
            draw.text((20, 450), f"Vitesse : {self.gained:+.0f}", font=f["text"], fill=GREEN if self.gained >= 0 else ORANGE)
        else:
            draw.text((20, 450), f"Près du bord : −{-self.gained:.0f}", font=f["text"], fill=ORANGE)
        draw.text((200, 450), f"Chocs et sorties : −{self.lost:.0f}", font=f["text"], fill=RED if self.lost else MUTED)
        if self.penalty_text:
            ago = self.seconds - self.penalty_time
            recent = ago < 10  # Bien visible pendant 10 s, puis discrète
            when = f"il y a {ago:.0f} s" if ago < 120 else f"il y a {ago / 60:.0f} min"
            draw.text((20, 474), f"Dernière punition : {self.penalty_text}, {when}", font=f["bold" if recent else "text"],
                      fill=RED if recent else MUTED)

        # --- Bilan depuis l'ouverture de la fenêtre
        draw.line([20, 504, WIDTH - 20, 504], fill=LINE)
        mean = self.km / self.seconds * 3600 if self.seconds else 0
        draw.text((20, 510), f"{self.km:.1f} km en {self.seconds / 60:.0f} min | {mean:.0f} km/h | "
                  f"{self.shocks} chocs, {self.exits} sorties, {self.respawns} R", font=f["bold"], fill=TEXT)
        draw.text((20, 536), self.event, font=f["small"], fill=MUTED)
        draw.text((20, 556), self.summary, font=f["small"], fill=MUTED)

        # --- Courbes des 20 dernières secondes
        speeds = np.array(self.speeds).reshape(-1, 2)
        self._chart(draw, 20, "Vitesse (bleu), visée (vert)", [(speeds[:, 1], GREEN), (speeds[:, 0], BLUE)], MAX_KMH,
                    (50, 100))
        title = "Points gagnés par seconde" if self.steer is None else "Points perdus près du bord, par s"
        points = abs(np.array(self.points))
        if self.settings is not None:
            title, points = "Vitesse / 78 km/h (au-dessus de 1 : gain)", np.array(self.points) + 1
        self._chart(draw, 320, title, [(points, ORANGE)], 2.6, (1, 2))

        self.last_image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        cv2.imshow(WINDOW, self.last_image)
        cv2.waitKey(1)
