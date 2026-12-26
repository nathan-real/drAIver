"""Vision par ordinateur : tout ce que l'agent "sait" du jeu vient de cette image.

Aucune donnée interne du jeu n'est lue. À partir de l'image d'analyse (BGR, 320 x 180)
on déduit :
- si la voiture est sur la route (couleur de l'asphalte dans les zones de passage, là où
  la voiture va passer juste devant le capot) ;
- sa vitesse (défilement du sol entre deux images, par flux optique). Dans le vrai jeu, elle
  est mesurée à part, à ~80 images/s (windows_io.SpeedMeter), car à 15 images/s le sol
  bouge trop entre deux images.

Tout est fait avec OpenCV classique, sans réseau de neurones : quelques millisecondes
par image.
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration
from .config import VisionConfig


@dataclass
class VisionResult:
    road_left: float  # Part de route dans la zone de passage gauche (0 à 1)
    road_right: float  # Idem à droite
    road_score: float  # min(gauche, droite) : le côté le plus proche du bord
    road_factor: float  # 0 = au bord/hors route, 1 = bien sur la route (sert à la récompense)
    off_road: bool
    speed_units: float  # Vitesse lissée, en unités du flux optique (sert à la calibration)
    speed: float  # Vitesse normalisée : 0 = arrêt, 1 = vitesse max calibrée
    flow_pixels: int  # Nombre de pixels utilisés pour la vitesse (0 = pas de mesure)
    position: float = 0.0  # Place de la voiture : 0 = milieu de la route, -1 = bord gauche, +1 = bord droit, au-delà = dehors
    road_mask: object = None  # Masque de la route pour l'affichage de debug (None si non demandé)


def zone_bounds(box, width, height):
    """Convertit une zone en fractions vers des indices de pixels (au moins 1 pixel)."""
    x0, y0, x1, y1 = box
    px0, py0 = int(x0 * width), int(y0 * height)
    px1, py1 = max(int(x1 * width), px0 + 1), max(int(y1 * height), py0 + 1)
    return px0, py0, px1, py1


def zone_ratio(mask, box):
    px0, py0, px1, py1 = zone_bounds(box, mask.shape[1], mask.shape[0])
    return float(mask[py0:py1, px0:px1].mean())


def keep_widest_run(mask, gap_max):
    """Sur chaque ligne du masque, ne garde que le plus large morceau continu (la chaussée).

    Une glissière ou un muret, gris comme la route mais séparés d'elle par de l'herbe, sont écartés.
    Les trous de `gap_max` pixels ou moins ne coupent pas un morceau."""
    kept = np.zeros_like(mask)
    for y, row in enumerate(mask):
        columns = np.flatnonzero(row)
        if len(columns):
            runs = np.split(columns, np.flatnonzero(np.diff(columns) > gap_max + 1) + 1)
            widest = max(runs, key=len)
            kept[y, widest[0] : widest[-1] + 1] = 1
    return kept


@dataclass
class SpeedReading:
    """Vitesse mesurée par le compteur en tâche de fond (windows_io.SpeedMeter)."""

    units: float  # Vitesse lissée, en unités du flux optique (non normalisée)
    flow_pixels: int  # Pixels utilisés pour la dernière mesure (0 = pas de mesure)


class SpeedEstimator:
    """Vitesse par flux optique : de combien le sol a défilé entre deux images.

    Utilisé à ~80 images/s par windows_io.SpeedMeter dans le vrai jeu, et directement par
    RoadAnalyzer dans le simulateur. Le flux n'est calculé que sur la bande de sol utile
    (flow_roi) plus une marge, pour rester rapide.
    """

    def __init__(self, config=None):
        self.config = config or VisionConfig()
        self._cache = None
        self.reset()

    def reset(self):
        self._prev_gray = None
        self._prev_time = None
        self._history = deque()  # (heure, mesure brute) des dernières `speed_window_s` secondes
        self.speed_units = 0.0
        self.flow_pixels = 0

    def _geometry(self, height, width):
        # Lignes à extraire, masque des pixels utilisables et facteur de perspective par ligne.
        # Calculés une fois par taille d'image.
        key = (height, width)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]

        cfg = self.config
        px0, py0, px1, py1 = zone_bounds(cfg.flow_roi, width, height)
        top, bottom = max(0, py0 - cfg.flow_margin), min(height, py1 + cfg.flow_margin)
        roi = np.zeros((bottom - top, width), bool)
        roi[py0 - top : py1 - top, px0:px1] = True
        hx0, hy0, hx1, hy1 = zone_bounds(cfg.hood_box, width, height)
        hy0, hy1 = max(hy0, top), min(hy1, bottom)
        if hy1 > hy0:
            roi[hy0 - top : hy1 - top, hx0:hx1] = False  # Le capot ne bouge pas par rapport à la caméra

        # Sur un sol plat, le déplacement vertical d'un point est proportionnel au carré de sa
        # distance sous l'horizon. En divisant par ce carré, toutes les lignes donnent la même
        # vitesse, quelle que soit leur hauteur dans l'image.
        rows = (np.arange(top, bottom, dtype=np.float32) / height) - cfg.horizon_y
        row_factor = np.repeat((np.maximum(rows, 0.05) ** 2)[:, None], width, axis=1)

        geometry = (top, bottom, roi, row_factor)
        self._cache = (key, geometry)
        return geometry

    def update(self, frame, timestamp):
        """Ajoute une image (BGR ou niveaux de gris). Met à jour speed_units et flow_pixels."""
        cfg = self.config
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if cfg.flow_scale != 1.0:
            gray = cv2.resize(gray, None, fx=cfg.flow_scale, fy=cfg.flow_scale, interpolation=cv2.INTER_AREA)
        height, width = gray.shape
        top, bottom, roi, row_factor = self._geometry(height, width)
        band = np.ascontiguousarray(gray[top:bottom])

        used = 0
        if self._prev_gray is not None and self._prev_gray.shape == band.shape:
            dt = float(np.clip(timestamp - self._prev_time, cfg.dt_min, cfg.dt_max))
            flow = cv2.calcOpticalFlowFarneback(self._prev_gray, band, None, 0.5, 3, 15, 3, 5, 1.2, 0)

            # Le flux n'est fiable que là où il y a du contraste (pas sur l'asphalte uni)
            grad = np.abs(cv2.Sobel(self._prev_gray, cv2.CV_16S, 1, 0)) + np.abs(
                cv2.Sobel(self._prev_gray, cv2.CV_16S, 0, 1)
            )
            valid = roi & (grad > cfg.texture_min_grad)
            used = int(valid.sum())

            if used >= cfg.min_flow_pixels:
                # Déplacement vertical (en fractions de la hauteur), corrigé de la perspective, par seconde
                moving_down = flow[..., 1][valid] / height
                raw = float(np.median(moving_down / row_factor[valid])) / dt
            else:
                raw = 0.9 * self.speed_units  # Pas de mesure : la vitesse retombe doucement
            self._history.append((timestamp, raw))
            while self._history and timestamp - self._history[0][0] > cfg.speed_window_s:
                self._history.popleft()
            # Médiane : une mesure aberrante isolée ne change pas la vitesse
            self.speed_units = float(np.median([value for _, value in self._history]))

        self._prev_gray, self._prev_time = band, timestamp
        self.flow_pixels = used
        return used


POSITION_ROWS = (0.71, 0.73, 0.75)  # Hauteurs de l'image, dans la bande des zones de passage
ROAD_WIDTH = 0.71  # Largeur habituelle de la route à cette hauteur, en part de l'image (médiane des clips rapides)
MAX_POSITION = 2.0


def lane_position(road):
    """Place de la voiture sur la route : 0 = milieu, -1 / +1 = bord gauche / droit, au-delà = dehors.

    Si un côté de la route sort de l'image, on le déduit de l'autre bord et de la largeur habituelle.
    Retourne None si la route n'est pas visible."""
    height, width = road.shape
    found = []
    for row in POSITION_ROWS:
        pixels = np.flatnonzero(road[int(height * row)])
        if len(pixels) < 0.05 * width:
            continue
        left, right = pixels[0] / width, (pixels[-1] + 1) / width
        if left <= 0.01 and right < 0.99:
            left = min(left, right - ROAD_WIDTH)
        elif right >= 0.99 and left > 0.01:
            right = max(right, left + ROAD_WIDTH)
        found.append((left + right - 1.0) / (left - right))
    return float(np.clip(np.median(found), -MAX_POSITION, MAX_POSITION)) if found else None


class RoadAnalyzer:
    def __init__(self, calibration=None, config=None, keep_masks=False):
        self.calibration = calibration or Calibration()
        self.config = config or VisionConfig()
        self.keep_masks = keep_masks
        self._close_kernel = np.ones((3, 3), np.uint8)
        self.speed_estimator = SpeedEstimator(self.config)
        self.reset()

    def reset(self):
        # À appeler au début de chaque épisode : plus d'image précédente
        self.speed_estimator.reset()

    # ----- Route -----

    def _road_mask(self, frame):
        cal, cfg = self.calibration, self.config
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness = lab[..., 0]
        a = lab[..., 1].astype(np.float32)
        b = lab[..., 2].astype(np.float32)

        # Route : chrominance proche de l'asphalte, luminosité tolérante
        distance_sq = (a - cal.road_a) ** 2 + (b - cal.road_b) ** 2
        road = (distance_sq <= cal.road_tol**2) & (lightness >= cal.l_min) & (lightness <= cal.l_max)
        # Lignes blanches : claires et neutres, elles font partie de la chaussée
        white = (lightness >= cfg.line_l_min) & (np.hypot(a - 128.0, b - 128.0) <= cfg.line_chroma_max)
        hx0, hy0, hx1, hy1 = zone_bounds(cfg.hood_box, frame.shape[1], frame.shape[0])
        road = road | white
        road[hy0:hy1, hx0:hx1] = False  # Le capot n'est pas de la route (blanc, il passerait pour une ligne)
        road = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_CLOSE, self._close_kernel)

        # Seules les lignes des zones de passage servent ; pour l'affichage, on traite toute l'image
        top, bottom = 0, frame.shape[0]
        if not self.keep_masks:
            zones = [zone_bounds(box, frame.shape[1], frame.shape[0]) for box in (cfg.path_left, cfg.path_right)]
            top, bottom = min(zone[1] for zone in zones), max(zone[3] for zone in zones)
        road[top:bottom] = keep_widest_run(road[top:bottom], cfg.road_gap_max)
        return road

    # ----- Analyse complète d'une image -----

    def analyze(self, frame, timestamp, speed=None):
        """`speed` : SpeedReading du compteur en tâche de fond (vrai jeu). Si None, la vitesse est
        mesurée ici, image par image (simulateur, tests)."""
        cfg, cal = self.config, self.calibration
        road = self._road_mask(frame)

        road_left = zone_ratio(road, cfg.path_left)
        road_right = zone_ratio(road, cfg.path_right)
        road_score = min(road_left, road_right)
        road_factor = float(np.clip((road_score - cfg.offroad_ratio) / (cfg.good_ratio - cfg.offroad_ratio), 0.0, 1.0))

        if speed is None:
            self.speed_estimator.update(frame, timestamp)
            speed = SpeedReading(self.speed_estimator.speed_units, self.speed_estimator.flow_pixels)
        speed_units, flow_pixels = speed.units, speed.flow_pixels
        scale = max(cal.speed_ref - cal.speed_floor, 1e-6)
        normalized = max(0.0, (speed_units - cal.speed_floor) / scale)

        return VisionResult(
            road_left=road_left,
            road_right=road_right,
            road_score=road_score,
            road_factor=road_factor,
            off_road=road_score < cfg.offroad_ratio,
            speed_units=speed_units,
            speed=normalized,
            flow_pixels=flow_pixels,
            position=lane_position(road),
            road_mask=road if self.keep_masks else None,
        )
