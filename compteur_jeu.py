"""Lit la vitesse affichée par le jeu (touche U). Sert SEULEMENT à enregistrer des réponses pour l'entraînement.

Pendant la conduite, la vitesse doit venir de l'image de la route, jamais de cet affichage (décision de Nathan,
HISTORIQUE.md, étape 13).

Le compteur est toujours au même endroit dans la fenêtre de 1280 × 720. Chaque chiffre est comparé à dix modèles
(settings/chiffres_compteur.npz), faits de chiffres découpés dans nos captures du 20/12/2026.
"""

import os

import cv2
import numpy as np

ZONE = (530, 600, 880, 1120)  # Haut, bas, gauche, droite du compteur dans l'image du jeu
CELL_X = (97, 115, 133, 169)  # Bord gauche des cases dans la zone : centaines, dizaines, unités, dixièmes
CELL_Y, CELL_W, CELL_H = 14, 16, 30
MARGIN = 3  # Décalage accepté, en pixels
MIN_SCORE = 0.5  # Ressemblance minimale : en dessous, la case est vide ou illisible
MIN_GAP = 0.02  # Écart minimal avec le deuxième chiffre le plus ressemblant (dizaines et unités)

TEMPLATES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings", "chiffres_compteur.npz")
_templates = None


def counter_crop(frame):
    """Découpe le compteur (en gris) dans une image du jeu de 1280 × 720 (BGR ou BGRA)."""
    top, bottom, left, right = ZONE
    crop = frame[top:bottom, left:right]
    return cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY if crop.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def digit_cells(crop, margin=0):
    # On retire le fond (route, herbe, capot) en ne gardant que les détails fins
    gray = crop.astype(np.float32)
    gray -= cv2.GaussianBlur(gray, (0, 0), 5)
    return [gray[CELL_Y - margin : CELL_Y + CELL_H + margin, x - margin : x + CELL_W + margin] for x in CELL_X]


def read_speed(crop):
    """Vitesse en km/h, ou None si le compteur est absent ou illisible."""
    global _templates
    if _templates is None:
        with np.load(TEMPLATES_PATH) as data:
            _templates = data["digits"]

    text = ""
    for position, cell in enumerate(digit_cells(crop, MARGIN)):
        scores = [cv2.matchTemplate(cell, t, cv2.TM_CCOEFF_NORMED).max() for t in _templates]
        order = np.argsort(scores)[::-1]
        if scores[order[0]] < MIN_SCORE:
            # Une case vide n'est normale qu'à gauche du nombre : « 87.2 » n'a pas de centaines
            if position >= 2 or text.strip():
                return None
            text += " "
            continue
        if position < 3 and scores[order[0]] - scores[order[1]] < MIN_GAP:
            return None  # Hésitation : mieux vaut pas de réponse qu'une réponse fausse
        text += str(order[0])
    return int(text) / 10
