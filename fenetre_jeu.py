"""Fenêtre du jeu Slow Roads (version Steam) : la retrouver, la placer, connaître sa zone de jeu.

Utilisé par lancer_jeu.py, et ensuite par la capture commune de recorder.py, main.py et
rl/windows_io.py, pour que tous capturent exactement la même image.
Windows uniquement (ctypes.windll), comme le reste du projet.

Vocabulaire Windows :
- « hwnd » : le numéro par lequel Windows désigne une fenêtre ;
- zone client : l'intérieur de la fenêtre, sans la barre de titre ni les bords. C'est l'image du jeu,
  appelée ici « zone de jeu ».
"""

import ctypes
import time
from ctypes import wintypes

# Taille et position voulues de la zone de jeu : 1280 × 720 (16:9), en haut à gauche d'un écran 1920 × 1080
LARGEUR = 1280
HAUTEUR = 720
POSITION = (0, 32)  # Coin haut-gauche de la zone de jeu, en pixels d'écran : fenêtre collée en haut à
# gauche (la barre de titre tient dans les 32 pixels du dessus), pour laisser voir le terminal à droite et en bas

NOM_PROCESSUS = "slowroads.exe"  # Le jeu Steam est une application Electron (Chromium embarqué)
STEAM_APP_ID = 3431300  # Numéro de Slow Roads sur Steam (steam://rungameid/3431300)


class ErreurFenetre(RuntimeError):
    """La fenêtre du jeu est introuvable ou n'a pas la bonne taille."""


# --- Fonctions de Windows (user32 / kernel32), avec leurs types pour éviter les erreurs en 64 bits ---

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

GW_OWNER = 4
GA_ROOT = 2
SW_RESTORE = 9
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SM_CXSCREEN, SM_CYSCREEN = 0, 1
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

user32.EnumWindows.argtypes = [_EnumWindowsProc, wintypes.LPARAM]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsZoomed.argtypes = [wintypes.HWND]
user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 + [wintypes.UINT]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.GetForegroundWindow.restype = wintypes.HWND
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def rendre_dpi_aware():
    """Demande à Windows de parler en vrais pixels, même si la mise à l'échelle n'est pas à 100 %.

    Sans ça, avec un écran à 125 %, Windows donnerait des tailles « virtuelles » et 1280 × 720
    ne correspondrait pas à 1280 × 720 vrais pixels. À appeler une fois, au début du programme.
    """
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 2 = un DPI par écran (Windows 8.1 et plus)
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()


def _nom_processus(pid):
    """Nom du programme (ex. « slowroads.exe ») qui possède le processus pid, ou "" si inaccessible."""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        taille = wintypes.DWORD(260)
        tampon = ctypes.create_unicode_buffer(taille.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, tampon, ctypes.byref(taille)):
            return ""
        return tampon.value.rsplit("\\", 1)[-1].lower()
    finally:
        kernel32.CloseHandle(handle)


def _rect_fenetre(hwnd):
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect


def zone_jeu(hwnd):
    """Position et taille de la zone de jeu à l'écran : (gauche, haut, largeur, hauteur) en pixels."""
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    coin = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(coin))  # Coin de la zone client, en coordonnées d'écran
    return coin.x, coin.y, rect.right - rect.left, rect.bottom - rect.top


def trouver_fenetre():
    """Retourne le hwnd de la fenêtre principale du jeu, ou None si le jeu n'est pas ouvert.

    Electron lance plusieurs processus slowroads.exe, mais un seul a une fenêtre visible :
    on garde la plus grande fenêtre visible, sans fenêtre « propriétaire », de ce programme.
    """
    candidats = []
    noms = {}  # pid -> nom du programme, pour ne pas le redemander à chaque fenêtre

    def examiner(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, GW_OWNER):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value not in noms:
            noms[pid.value] = _nom_processus(pid.value)
        if noms[pid.value] == NOM_PROCESSUS:
            rect = _rect_fenetre(hwnd)
            candidats.append(((rect.right - rect.left) * (rect.bottom - rect.top), hwnd))
        return True  # True = continuer l'énumération

    rappel = _EnumWindowsProc(examiner)  # Gardé dans une variable pour que Python ne le libère pas
    user32.EnumWindows(rappel, 0)
    if not candidats:
        return None
    return max(candidats)[1]


def attendre_fenetre(delai_max=90.0):
    """Attend que la fenêtre du jeu apparaisse (après un lancement par Steam). None si trop long."""
    fin = time.monotonic() + delai_max
    while time.monotonic() < fin:
        hwnd = trouver_fenetre()
        if hwnd is not None and zone_jeu(hwnd)[2] > 0:
            return hwnd
        time.sleep(0.5)
    return None


def est_plein_ecran(hwnd):
    """Vrai si la fenêtre couvre tout l'écran principal (mode plein écran du jeu)."""
    rect = _rect_fenetre(hwnd)
    largeur_ecran = user32.GetSystemMetrics(SM_CXSCREEN)
    hauteur_ecran = user32.GetSystemMetrics(SM_CYSCREEN)
    return (rect.left <= 0 and rect.top <= 0
            and rect.right >= largeur_ecran and rect.bottom >= hauteur_ecran)


TOUCHE_F11 = 0x7A


def quitter_plein_ecran(hwnd, attente=1.5):
    """Si le jeu est en plein écran, appuie sur F11 pour repasser en fenêtré. Vrai si c'est réussi.

    Slow Roads (Steam) démarre en plein écran et F11 le fait basculer. La touche n'est envoyée
    que si le jeu a la main : sinon elle irait à une autre fenêtre (VS Code, terminal...).
    """
    if not est_plein_ecran(hwnd):
        return True
    if user32.GetForegroundWindow() != hwnd:
        return False
    user32.keybd_event(TOUCHE_F11, 0, 0, 0)
    time.sleep(0.05)
    user32.keybd_event(TOUCHE_F11, 0, 2, 0)  # 2 = relâchement
    time.sleep(attente)  # Le temps que le jeu sorte du plein écran
    return not est_plein_ecran(hwnd)


def placer_fenetre(hwnd, largeur=LARGEUR, hauteur=HAUTEUR, position=POSITION, essais=3):
    """Redimensionne et déplace la fenêtre pour que sa zone de jeu soit exactement celle voulue.

    Windows place la fenêtre entière (bords et barre de titre compris) : on mesure donc l'épaisseur
    des bords, puis on agrandit la fenêtre d'autant. Lève ErreurFenetre en cas d'échec.
    """
    if est_plein_ecran(hwnd):
        raise ErreurFenetre(
            "Le jeu est en plein écran. Clique dessus, appuie sur F11, puis relance ce script."
        )
    if user32.IsIconic(hwnd) or user32.IsZoomed(hwnd):  # Réduite ou agrandie : on la restaure d'abord
        user32.ShowWindow(hwnd, SW_RESTORE)
        time.sleep(0.5)

    voulu = (position[0], position[1], largeur, hauteur)
    for _ in range(essais):
        fenetre = _rect_fenetre(hwnd)
        x, y, l, h = zone_jeu(hwnd)
        bord_gauche = x - fenetre.left  # Distance entre le bord de la fenêtre et la zone de jeu
        bord_haut = y - fenetre.top  # Barre de titre comprise
        en_plus_l = (fenetre.right - fenetre.left) - l
        en_plus_h = (fenetre.bottom - fenetre.top) - h
        user32.SetWindowPos(
            hwnd, None,
            position[0] - bord_gauche, position[1] - bord_haut,
            largeur + en_plus_l, hauteur + en_plus_h,
            SWP_NOZORDER | SWP_NOACTIVATE,
        )
        time.sleep(0.3)  # Laisse le jeu redessiner à la nouvelle taille
        if zone_jeu(hwnd) == voulu:
            return
    x, y, l, h = zone_jeu(hwnd)
    raise ErreurFenetre(
        f"Impossible d'obtenir une zone de jeu de {largeur} × {hauteur} en {position} : "
        f"elle fait {l} × {h} en ({x}, {y})."
    )


PAS_GRILLE = 80  # Écart entre deux points testés, en pixels (16 × 9 = 144 points sur 1280 × 720)


def fenetre_par_dessus(hwnd):
    """Nom d'une fenêtre qui recouvre la zone de jeu, ou None si le jeu est bien visible.

    La capture copie l'écran : une fenêtre posée sur le jeu serait vue par l'IA à la place de la route.
    On demande à Windows quelle fenêtre se trouve sous chaque point d'une grille. Une fenêtre de plus de
    80 pixels de côté est donc toujours vue ; une plus petite peut passer entre les points. Les surcouches
    qui laissent passer les clics (ex. NVIDIA), souvent invisibles, sont ignorées.
    """
    gauche, haut, largeur, hauteur = zone_jeu(hwnd)
    pid_jeu = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_jeu))
    deja_vues = {hwnd}
    for y in range(haut + PAS_GRILLE // 2, haut + hauteur, PAS_GRILLE):
        for x in range(gauche + PAS_GRILLE // 2, gauche + largeur, PAS_GRILLE):
            dessous = user32.WindowFromPoint(wintypes.POINT(x, y))
            racine = user32.GetAncestor(dessous, GA_ROOT) if dessous else None
            if not racine or racine in deja_vues:
                continue
            deja_vues.add(racine)
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(racine, ctypes.byref(pid))
            if pid.value != pid_jeu.value:  # Les fenêtres du jeu lui-même ne comptent pas
                titre = ctypes.create_unicode_buffer(200)
                user32.GetWindowTextW(racine, titre, 200)
                return titre.value or _nom_processus(pid.value) or "fenêtre inconnue"
    return None


def jeu_au_premier_plan(hwnd):
    """Vrai si le jeu a la main (nécessaire pour recevoir la touche R)."""
    return user32.GetForegroundWindow() == hwnd


def verifier_fenetre(largeur=LARGEUR, hauteur=HAUTEUR):
    """Retrouve le jeu et vérifie que sa zone de jeu a la bonne taille. Retourne (hwnd, zone).

    Pour les scripts de capture : ils refusent de démarrer si la fenêtre n'a pas été placée
    par lancer_jeu.py (ou a été redimensionnée depuis).
    """
    hwnd = trouver_fenetre()
    if hwnd is None:
        raise ErreurFenetre("Slow Roads n'est pas ouvert. Lance d'abord : uv run python lancer_jeu.py")
    zone = zone_jeu(hwnd)
    if zone[2:] != (largeur, hauteur):
        raise ErreurFenetre(
            f"La zone de jeu fait {zone[2]} × {zone[3]} au lieu de {largeur} × {hauteur}. "
            "Relance : uv run python lancer_jeu.py"
        )
    return hwnd, zone


class CaptureJeu:
    """Capture de la zone de jeu uniquement (1280 × 720, 16:9), en couleurs BGR.

    LA capture du projet : recorder.py, main.py et rl/windows_io.py l'utilisent tous, pour que
    le dataset, la conduite et l'entraînement voient exactement le même cadrage.
    On capture les pixels de l'écran à l'endroit de la fenêtre : le jeu doit donc être visible
    (pas caché derrière une autre fenêtre). Plus besoin de couper le haut de l'image.
    """

    def __init__(self):
        import mss

        rendre_dpi_aware()
        self.hwnd, _ = verifier_fenetre()  # Refuse de démarrer si le jeu n'est pas en 1280 × 720
        self.sct = mss.MSS()

    def grab_bgra(self):
        """Capture brute (BGRA, avec canal alpha), sans conversion : la plus rapide."""
        import numpy as np

        # Position relue à chaque image : si la fenêtre est déplacée, la capture la suit.
        # Si elle est redimensionnée, on s'arrête plutôt que d'enregistrer des images mal cadrées.
        gauche, haut, largeur, hauteur = zone_jeu(self.hwnd)
        if (largeur, hauteur) != (LARGEUR, HAUTEUR):
            raise ErreurFenetre(
                f"La zone de jeu fait maintenant {largeur} × {hauteur} au lieu de {LARGEUR} × {HAUTEUR}. "
                "Relance : uv run python lancer_jeu.py"
            )
        zone = {"left": gauche, "top": haut, "width": largeur, "height": hauteur}
        return np.array(self.sct.grab(zone))

    def grab(self):
        import cv2

        return cv2.cvtColor(self.grab_bgra(), cv2.COLOR_BGRA2BGR)  # Suppression du canal alpha


def mettre_au_premier_plan(hwnd):
    """Essaie de donner la main au jeu (clavier, touche R de respawn). Vrai si Windows l'a accepté.

    Windows refuse souvent qu'un programme lancé depuis un terminal prenne la main sur une autre
    fenêtre : dans ce cas il suffit de cliquer sur le jeu.
    """
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.2)
    return user32.GetForegroundWindow() == hwnd
