"""Tous les réglages du module RL au même endroit.

- Les zones de l'image sont des fractions (x0, y0, x1, y1) comprises entre 0 et 1.
  Elles ne dépendent donc pas de la résolution. Elles sont calées pour la CAMÉRA CAPOT
  (celle du dataset), dans la fenêtre fixe 16:9 de lancer_jeu.py, sur des images du jeu
  du 19/12/2026 (référence : settings/capture_capot_2026-12-19_1280x720.png).
  À revérifier avec `debug_vision.py` si la caméra ou la fenêtre du jeu change.
- Les récompenses sont décrites dans RewardConfig. C'est là qu'on règle l'équilibre
  entre "aller vite" et "ne pas sortir".
"""

from dataclasses import dataclass

TARGET_FPS = 15  # Même cadence que recorder.py et main.py
FRAME_TIME = 1.0 / TARGET_FPS
MODEL_FRAME_SIZE = (128, 72)  # (largeur, hauteur) : image donnée au réseau, comme au dataset


@dataclass
class VisionConfig:
    """Détection de la route, des barrières et de la vitesse à partir de l'image seule."""

    # Image d'analyse (plus grande que celle du réseau, pour mieux voir le mouvement)
    frame_size: tuple = (320, 180)

    # Caméra capot : le capot blanc est fixe en bas de l'image. On l'ignore pour la route (sinon il
    # compte comme une ligne blanche) et pour le mouvement. Mesuré : il commence à y = 0,767 au
    # centre et descend vers les côtés (0,85 à 10 % des bords).
    hood_box: tuple = (0.0, 0.765, 1.0, 1.0)

    # Zones de passage : le morceau de chaussée, quelques mètres devant le capot, où passeront le côté
    # gauche et le côté droit de la voiture si elle continue tout droit. La caméra étant fixée à la
    # voiture, ces endroits tombent toujours aux mêmes colonnes de l'image. Question posée : « y a-t-il
    # encore de la route là où la voiture va passer ? » ; si non, elle est en train de sortir.
    # Avec l'horizon à 0,50, une route d'environ 7 m et une caméra à environ 1,2 m, les côtés de la
    # voiture passent à x = 0,39 et 0,61 à cette hauteur. Vérifié sur les 128 clips de récupération
    # du 02/11 : « hors route » sur 100 % des débuts de clip, 2 % des fins.
    path_left: tuple = (0.37, 0.70, 0.42, 0.76)
    path_right: tuple = (0.58, 0.70, 0.63, 0.76)
    offroad_ratio: float = 0.5  # Part de route minimale dans la zone la plus mauvaise
    good_ratio: float = 0.9  # Au-dessus, la voiture est considérée parfaitement sur la route
    # Les lignes blanches de la route comptent comme de la route (pixels clairs et neutres)
    line_l_min: float = 150.0
    line_chroma_max: float = 7.0

    # Détection des barrières : DÉSACTIVÉE pour l'instant (décision du 19/12/2026). Le jeu a plusieurs
    # types de barrières (bois, glissières en métal, forêt) et la détection ne reconnaît que le bois
    # brun, en confondant les buissons. Désactivée, barrier_contact reste toujours faux : ni punition
    # ni fin d'épisode « barrière ». Le masque reste affiché par debug_vision.py.
    # Garde-fou : la récompense de vitesse est multipliée par la position sur la route (road_factor),
    # donc frotter une barrière, au bord et ralenti, ne rapporte rien. À surveiller à l'entraînement.
    barrier_enabled: bool = False

    # Zones de contact avec une barrière (de part et d'autre de la voiture).
    # ATTENTION : encore celles de la caméra de poursuite, à recaler avant de réactiver.
    barrier_left: tuple = (0.16, 0.55, 0.34, 0.85)
    barrier_right: tuple = (0.66, 0.55, 0.84, 0.85)
    barrier_ratio_min: float = 0.04  # Part de pixels "bois" dans la zone pour parler de contact
    # Pixel "barrière" = sombre ET chaud (bois brun). Valeurs en échelle Lab d'OpenCV.
    barrier_l_max: float = 95.0
    barrier_b_min: float = 14.0  # (b - 128) minimal : couleur jaune-brun
    barrier_a_max: float = -3.0  # (a - 128) maximal : pas de gris neutre

    # Estimation de la vitesse par flux optique sur le sol devant la voiture.
    # Dans le vrai jeu, elle tourne en tâche de fond à ~80 images/s (windows_io.SpeedMeter) : à
    # 15 images/s le sol bouge trop entre deux images et la mesure est fausse (HISTORIQUE.md, étape 13).
    # Réglage retenu après comparaison au compteur du jeu (erreur moyenne 10 km/h entre 0 et 145 km/h) :
    # bande de sol 0,55–0,65, juste sous l'horizon, en pleine résolution d'analyse.
    flow_roi: tuple = (0.0, 0.55, 1.0, 0.65)
    horizon_y: float = 0.50  # Ligne d'horizon (fraction de la hauteur), mesurée en vue capot
    flow_scale: float = 1.0  # Le flux est calculé sur l'image d'analyse en pleine résolution
    # Lignes ajoutées au-dessus et en dessous de la bande pour le calcul du flux : le flux optique
    # travaille sur des versions réduites de l'image pour suivre les grands mouvements, une bande trop
    # étroite le gêne (marge 12 : erreur 24 km/h ; marge 60 : 10 km/h, 6 ms par image).
    flow_margin: int = 60
    texture_min_grad: float = 25.0  # Seuil de contraste local : le flux n'est fiable que sur les zones texturées
    min_flow_pixels: int = 60  # En dessous, pas de mesure : la vitesse retombe doucement
    speed_window_s: float = 0.2  # Lissage : médiane des mesures des 0,2 dernières secondes
    dt_min: float = 0.004
    dt_max: float = 0.5


@dataclass
class RewardConfig:
    """Récompenses, punitions et règles de fin d'épisode.

    Deux modes, choisis par EnvConfig.full_throttle :
    - « toujours à fond » (par défaut depuis le 20/12/2026) : la voiture accélère en permanence et l'IA
      décide seulement quand freiner. Récompense = bonus par image bien sur la route - coût du frein.
      Freiner le moins possible revient à aller le plus vite possible : pas besoin de mesurer la vitesse,
      qui n'était pas fiable sur la carte à virages (HISTORIQUE.md, étape 14). Le frein est connu
      exactement, puisque c'est l'IA qui le commande ;
    - « vitesse » (ancien mode) : récompense = vitesse mesurée par vision x position sur la route.

    Ordre de grandeur : bien sur la route, la voiture gagne `road_weight` (ou `speed_weight` à pleine
    vitesse) par image (15 images/s). Une sortie de route coûte `offroad_end` d'un coup, plus toute la
    récompense qu'elle ne gagnera plus.
    """

    # Mode « toujours à fond » : bonus par image sur la route (x position sur la route, 0 au bord)
    road_weight: float = 1.0
    # ... et coût du frein, par image et par unité de frein (1 = frein à fond). Trop faible : l'IA freine
    # par prudence et roule au pas. Trop fort : elle ne freine jamais et sort dans les virages. À régler
    # en regardant les premiers entraînements (colonne mean_brake du journal).
    # 2,0 au départ : après 28 mises à jour, l'IA ne freinait jamais (étape 15). À 0,5, freiner 1 s
    # coûte 7,5 points, moins qu'une sortie (10 points, plus toute la conduite perdue ensuite).
    brake_weight: float = 0.5

    # Mode « vitesse » : vitesse (normalisée, 1 = vitesse max calibrée) x qualité de position sur la route
    speed_weight: float = 1.0
    speed_cap: float = 1.2  # Plafond, pour ne pas récompenser le bruit de mesure

    # Mode « vitesse » : malus de lenteur, proportionnel au manque de vitesse sous `slow_speed`
    slow_speed: float = 0.25
    slow_weight: float = 0.5

    # Punitions à chaque image passée hors route / contre une barrière
    offroad_step: float = 1.0
    barrier_step: float = 2.0

    # Fin d'épisode : nombre d'images consécutives avant de déclarer l'événement (anti-bruit).
    # Sortie de route : punie à chaque image, mais fin (touche R) seulement après ~4 s sans revenir
    # (22/12/2026, décision de Nathan). Dans les 208 clips de récupération, le retour prend 1,9 s en
    # médiane et 2,8 s ou plus pour un clip sur dix : les anciens délais (1,5 s avec un côté dans
    # l'herbe, 0,7 s avec les deux) coupaient l'épisode avant que l'IA ait pu se rattraper.
    # Les deux délais restent séparés pour pouvoir les régler chacun de leur côté.
    offroad_max_frames: int = 60  # ~4 s avec un côté hors route
    offroad_both_max_frames: int = 60  # ~4 s avec les deux côtés hors route
    offroad_both_ratio: float = 0.5  # Côté « hors route » sous cette part de route (= VisionConfig.offroad_ratio)
    # Après un respawn, la voiture est posée sur la voie de gauche : 2 s sans fin d'épisode pour sortie de
    # route, le temps qu'elle retrouve sa place (les punitions par image restent)
    respawn_grace_frames: int = 30
    barrier_max_frames: int = 3
    stuck_speed: float = 0.03  # Vitesse considérée comme "à l'arrêt"
    stuck_frames: int = 45  # ~3 s à l'arrêt
    grace_frames: int = 20  # Après une remise en route, pas de malus de lenteur (~1,3 s)

    # Punitions ponctuelles à la fin de l'épisode
    offroad_end: float = 10.0
    barrier_end: float = 15.0
    stuck_end: float = 5.0


@dataclass
class EnvConfig:
    """Environnement de conduite : pédales, empilement d'images et remise en route."""

    # Mode « toujours à fond » (idée de Nathan, 20/12/2026) : l'IA commande la direction et le frein.
    # Quand elle freine (frein > brake_deadzone), l'accélérateur est relâché ; sinon il est à max_throttle.
    # False : ancien mode, l'IA commande aussi l'accélérateur (récompense de vitesse).
    full_throttle: bool = True
    # Le modèle supervisé a appris à tourner à 0,4 d'accélérateur : à fond, il va bien plus vite que
    # ce qu'il a vu. On commence donc à 0,6, puis on monte (0,8 puis 1) avec train_rl.py --max-throttle
    # quand l'IA s'en sort.
    max_throttle: float = 0.6
    brake_deadzone: float = 0.1  # En dessous, le frein est ignoré (bruit d'exploration)

    n_stack: int = 4  # Image courante + 3 précédentes
    stack_stride: int = 1  # Écart entre images empilées (2 = une image sur deux, mouvement plus visible)
    max_episode_steps: int = 1000  # ~66 s, puis l'épisode est coupé (sans punition)

    # Remise en route après une sortie : bouton "Respawn" de Slow Roads
    # Dans Slow Roads (Steam), le respawn est la touche R du clavier (vérifié par Nathan le 19/12/2026).
    # Le jeu doit avoir la main (fenêtre active) pour recevoir la touche.
    respawn_mode: str = "keyboard"  # "gamepad" (bouton de la manette virtuelle) ou "keyboard" (touche)
    respawn_button: str = "Y"  # Utilisé seulement si respawn_mode == "gamepad"
    respawn_key: int = 0x52  # Touche R (code Windows), utilisée si respawn_mode == "keyboard"
    respawn_settle_s: float = 1.2  # Attente après le respawn avant de vérifier
    respawn_retries: int = 3
    respawn_min_road: float = 0.8  # Part de route exigée dans les zones de passage pour valider le respawn
    # Anti-boucle : la voiture est coincée (respawn toujours au même mauvais endroit, par exemple sur un pont
    # où le modèle n'avance pas) si `loop_episodes` épisodes de suite durent moins de `loop_short_steps`
    # images (~3 s), ou finissent tous « voiture arrêtée », ou si le respawn échoue.
    # Déblocage (idée de Nathan) : on coupe l'IA et la voiture roule tout droit à fond pendant
    # `unstick_seconds`, puis respawn normal. Si elle finit dans l'herbe, R la remet sur la route.
    loop_short_steps: int = 45
    loop_episodes: int = 3
    unstick_seconds: float = 15.0
    unstick_throttle: float = 1.0


@dataclass
class PPOConfig:
    """Hyperparamètres de PPO. Valeurs de départ prudentes pour affiner un modèle déjà bon."""

    rollout_steps: int = 1024  # ~68 s de conduite par mise à jour
    minibatch_size: int = 128
    epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    target_kl: float = 0.02  # Arrêt anticipé des epochs si la politique bouge trop
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.0

    # L'acteur sait déjà conduire, on l'affine. 3e-5 au départ : après 18 mises à jour, il n'avait presque
    # pas changé (et ne s'était pas abîmé, vérifié par Nathan avec play_rl.py) ; passé à 1e-4 (étape 15)
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4  # Plus grand : le critique part de zéro
    # Mises à jour où seul le critique apprend (l'acteur reste intact). 3 ne suffisaient pas dans le jeu :
    # le critique n'expliquait que 15 % des écarts de récompense (étape 15)
    critic_warmup_updates: int = 10

    # Bruit d'exploration initial (écart-type) : direction, accélérateur, frein
    init_std: tuple = (0.10, 0.15, 0.10)
    # Mode « toujours à fond » : direction, frein. Frein moyen 0,01 et bruit 0,08 : il dépasse le seuil
    # brake_deadzone (0,1) sur environ 13 % des images, de quoi découvrir le frein sans rouler au pas.
    # (Avec 0,05, seulement 4 % : au premier essai dans le jeu, l'IA n'a jamais freiné, étape 15.)
    full_throttle_std: tuple = (0.10, 0.08)
    # Exploration du frein en freinages tenus : le hasard ajouté au frein est gardé en moyenne
    # `brake_noise_hold_frames` images (~0,5 s) au lieu d'être retiré à chaque image. Un coup de frein de
    # 1/15 s ne ralentit pas la voiture : l'IA ne pouvait pas découvrir qu'un vrai freinage avant un
    # virage évite une sortie (étape 15). 1 = hasard indépendant à chaque image (ancien comportement).
    brake_noise_hold_frames: int = 8
    min_std: float = 0.02
    init_throttle: float = 0.4  # Même valeur que THROTTLE dans main.py
    init_brake: float = 0.02
    full_throttle_init_brake: float = 0.01


# Fichiers
CALIBRATION_PATH = "rl_calibration.json"
BC_MODEL_PATH = "model.pth"  # Modèle supervisé de départ
RL_MODEL_PATH = "model_rl.pth"  # Meilleur modèle RL
RUNS_DIR = "rl_runs"  # Journaux et sauvegardes d'entraînement
