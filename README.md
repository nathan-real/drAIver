# drAIver

Une IA qui regarde l'écran et conduit une voiture dans le jeu [Slow Roads](https://slowroads.io).

Le programme capture l'écran 15 fois par seconde, envoie chaque image à un réseau de neurones qui décide de combien tourner, puis transmet cette décision au jeu via une manette virtuelle. Le réseau gère la direction ; la vitesse est fixe par défaut, ou réglée par une règle ou par l'apprentissage par renforcement (section 12).

---

## Sommaire

1. [Le principe en bref](#1-le-principe-en-bref)
2. [Les technologies utilisées](#2-les-technologies-utilisées)
3. [Installation](#3-installation)
4. [Utilisation](#4-utilisation)
5. [Le dataset](#5-le-dataset)
6. [Le parcours d'une image](#6-le-parcours-dune-image)
7. [Le réseau de neurones](#7-le-réseau-de-neurones)
8. [L'entraînement](#8-lentraînement)
9. [Les résultats](#9-les-résultats)
10. [Les fichiers du projet](#10-les-fichiers-du-projet)
11. [Limites et suite du projet](#11-limites-et-suite-du-projet)

---

## 1. Le principe en bref

On utilise l'**apprentissage supervisé par imitation**, aussi appelé *behavioral cloning*. L'idée est simple : un humain conduit, on enregistre ce qu'il voit et ce qu'il fait, puis on apprend à un réseau de neurones à reproduire ses gestes.

Le projet se déroule en trois phases :

```
1. ENREGISTRER    On conduit à la manette
   recorder.py -> dataset/ (images + valeurs de la manette)

2. ENTRAÎNER      Le réseau apprend à nous imiter
   train.py    -> model.pth (le modèle entraîné) + loss.png (la courbe)

3. CONDUIRE       L'IA conduit seule
   main.py     <- charge model.pth
```

À chaque image, le réseau répond à une seule question : **« sur cette image, de combien faut-il tourner ? »** Sa réponse est un nombre entre –1 (à fond à gauche) et +1 (à fond à droite).

> **Imitation ou renforcement ?** Ici, le modèle copie un humain : c'est de l'apprentissage **supervisé**. L'apprentissage **par renforcement** (RL), où l'IA apprend seule par essais et erreurs avec un système de récompenses, est l'objectif de la suite du projet.

---

## 2. Les technologies utilisées

| Technologie | Rôle dans le projet |
|---|---|
| **Python 3.12** | Langage de tout le projet |
| **uv** | Gestionnaire de projet : installe Python, les librairies et l'environnement virtuel (`.venv`) en une commande |
| **PyTorch** (`torch`) | Création, entraînement, sauvegarde et utilisation du réseau de neurones, sur la carte graphique (CUDA) si elle est disponible |
| **OpenCV** (`cv2`) | Lecture, écriture, redimensionnement et conversion de couleurs des images |
| **NumPy** | Manipulation des images et des valeurs sous forme de tableaux de nombres |
| **mss** | Capture d'écran rapide |
| **pygame** | Lecture de la manette PS4 pendant l'enregistrement |
| **vgamepad** + **ViGEmBus** | Création d'une fausse manette Xbox que le jeu croit réelle. vgamepad est la librairie Python, ViGEmBus le pilote Windows qu'elle utilise |
| **Matplotlib** | Tracé de la courbe d'apprentissage |
| **ctypes** (inclus dans Python) | Lecture du clavier même quand le jeu est au premier plan, via la fonction Windows `GetAsyncKeyState` |
| **winsound** (inclus dans Python) | Bips de début et de fin d'enregistrement |

Le projet fonctionne **uniquement sous Windows**, à cause de ViGEmBus, `ctypes.windll` et `winsound`.

---

## 3. Installation

### Prérequis

- Windows 10 ou 11.
- **uv**. S'il n'est pas installé, lancez la commande suivante, puis rouvrez le terminal :
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- Le pilote **ViGEmBus**. Pour vérifier qu'il est installé :
  ```powershell
  sc.exe query ViGEmBus
  ```
  Le service doit être à l'état `RUNNING`. Sinon, installez-le depuis [les releases de ViGEmBus](https://github.com/nefarius/ViGEmBus/releases), puis redémarrez le PC.
- Une carte graphique NVIDIA est conseillée pour l'entraînement, mais **pas obligatoire pour conduire** : sans elle, le modèle tourne sur le processeur.

### Installer le projet

Depuis le dossier du projet :

```powershell
uv sync
```

Cette commande crée le `.venv` et installe toutes les librairies, dont PyTorch avec CUDA 12.8. Le téléchargement est volumineux.

Pour vérifier que PyTorch voit la carte graphique :

```powershell
uv run python -c "import torch; print(torch.cuda.is_available())"
```

`True` signifie que la carte graphique sera utilisée, `False` que ce sera le processeur.

---

## 4. Utilisation

### Préparer le jeu

On utilise la version **Steam** de Slow Roads. Toutes les captures se font dans une **fenêtre de jeu de taille fixe, 1280 × 720**, pour avoir exactement le même cadrage sur tous les PC (voir `HISTORIQUE.md`, étapes 10 et 11).

```powershell
uv run python lancer_jeu.py
```

1. Le script lance le jeu par Steam s'il n'est pas ouvert, le passe en fenêtré (F11), puis place la fenêtre : zone de jeu de **1280 × 720**, centrée sur l'écran. Il s'arrête avec une erreur s'il n'y arrive pas.
2. **Cliquez sur le jeu** pour lui donner la main (manette virtuelle, touche R de respawn).
3. Utilisez les mêmes réglages que pendant l'enregistrement (printemps, plein jour, soleil) et la **caméra capot**, celle du dataset. Référence : `settings/capture_capot_2026-12-19_1280x720.png` (les autres captures de `settings/` montrent les menus de réglage). Si la voiture ne réagit pas, resélectionnez la manette dans le jeu, ou réassignez les commandes avec le mode manuel de `main.py`.
4. Ne déplacez pas, ne redimensionnez pas et ne cachez pas la fenêtre : on capture les pixels de l'écran à son emplacement. `recorder.py`, `main.py` et les scripts du RL refusent de démarrer si la zone de jeu ne fait pas 1280 × 720.

### Faire conduire l'IA

```powershell
uv run python main.py
```

Le programme démarre en **mode manuel**. Les flèches du clavier pilotent la manette virtuelle, ce qui permet de vérifier, ou de refaire, l'assignation des commandes dans le jeu avant de lancer l'IA.

| Touche | Action |
|---|---|
| ↑ | Accélérer à fond |
| ↓ | Freiner à fond |
| ← / → | Tourner à fond à gauche / à droite |
| **Entrée** | Activer ou couper l'IA |
| `Ctrl+C` dans le terminal | Quitter et relâcher la manette virtuelle |

**Conseils :**

- **Manette physique :** éteignez-la, sinon le jeu risque de la lire à la place de la manette virtuelle.
- **Pendant la conduite :** gardez une main sur Entrée. Si la voiture part dans l'herbe, un appui vous rend immédiatement le contrôle.
- **Vitesse :** elle se règle avec `THROTTLE`, en haut de `main.py`, réglé à `0.4`. Une vitesse plus basse facilite les virages.
- **Vitesse variable (à l'essai) :** `uv run python main.py --speed-rule` roule à 0,4 en ligne droite, ralentit quand le modèle braque et donne un coup de frein dans les virages serrés. Réglages dans `regle_vitesse.py`.
- **Anticiper les virages (à l'essai) :** ajoutez `--anticipate` à `--speed-rule`. Un second modèle, `model_virage.pth`, annonce le braquage dans environ 0,5 s et la voiture ralentit plus tôt. Il ne touche pas à la direction. Pour le réentraîner : `uv run python train_virage.py`.
- **Viser une vitesse (à l'essai) :** `uv run python main.py --target-speed`. Un troisième modèle, `model_vitesse.pth`, estime la vitesse à l'image. La voiture vise 80 km/h en ligne droite et 60 km/h en virage serré (à remonter petit à petit) : elle accélère en montée et freine en descente. Réglages dans `vitesse_visee.py`. Ne pas combiner avec `--speed-rule`. Chaque essai est noté dans `journaux/` ; F9 signale une sortie de route.
- **`Lag detected` :** si ce message s'affiche souvent, la machine n'arrive pas à tenir les 15 images/s. Fermez les autres applications.

### Enregistrer de nouvelles données

Branchez une manette PS4, puis lancez :

```powershell
uv run python recorder.py forest
```

La catégorie est `recovery`, `fast_recovery`, `forest`, `bridge` ou `fast` (sans argument, le programme la demande). Chacune a son dossier (`dataset/recovery`, `dataset/forest`, `dataset/bridge`, `dataset/fast`, `dataset/fast_recovery`) et son poids dans l'entraînement.

| Action | Effet |
|---|---|
| **Carré** | Démarre un clip, avec 2 bips aigus |
| **Carré** à nouveau | Arrête le clip, avec 1 long bip grave |
| **Rond** (catégorie `fast`) | Signale un choc ou une erreur : `train.py` ignore les 3 s avant et après |
| **Rond** (catégorie `fast_recovery`) | Retour raté : le clip s'arrête et va dans `dataset/fast_recovery/failed`, ignoré par l'entraînement |
| Une fenêtre recouvre le jeu | Le clip s'arrête, avec 3 bips aigus rapides ; ce qui précède est gardé |
| `Ctrl+C` | Quitte le programme |

Seul ce qui se passe entre deux appuis sur carré est enregistré. Chaque clip est sauvegardé dans son propre dossier : `run_<date>_<heure>/`, dans celui de sa catégorie. Un clip raté se supprime simplement en effaçant son dossier.

**Clips rapides :** conduite vers 90 à 120 km/h, propre, avec de vrais ralentissements avant les virages. La vitesse estimée par `model_vitesse.pth` est enregistrée avec chaque image (colonne `kmh`). Cachez le compteur du jeu (touche U) et n'utilisez pas la route de mesure `6a461b66`.

**Clips de retour :** comme la récupération, mais vers 80 à 100 km/h, en 3 à 5 s. Placez d'abord la voiture au bord ou un peu dans l'herbe, **puis** appuyez sur carré et revenez en douceur. Autant de clips de chaque côté : le programme les compte. Le poids de cette catégorie dans `train.py` sera choisi en comparant plusieurs entraînements.

Pour vérifier que la manette est bien lue :

```powershell
uv run python test.py
```

### Réentraîner le modèle

```powershell
uv run python train.py
```

Le script écrase `model.pth` et `loss.png`. Pensez à **copier l'ancien `model.pth`** avant de réentraîner si vous voulez pouvoir revenir en arrière. L'entraînement prend environ 2 à 3 minutes sur une RTX 3060 Ti.

---

## 5. Le dataset

Le dataset **n'est pas sur GitHub**, car il est trop volumineux (environ 420 Mo) et ignoré par `.gitignore`. Il faut le récupérer auprès de l'équipe et le placer ainsi :

```
dataset/
├── driving/                      conduite normale
│   ├── run_20261007_164612/
│   ├── run_20261025_145602/
│   └── ...                       8 sessions
├── recovery/                     clips de récupération
│   ├── run_20261102_213727/
│   └── ...                       208 clips
└── forest/                       clips de conduite en forêt
    ├── run_20261222_155231/
    └── ...                       13 clips
```

Il n'est nécessaire que pour **réentraîner** : `model.pth` suffit pour faire conduire l'IA.

### Le contenu d'une session

```
run_20261025_152111/
├── img/
│   ├── 00000.jpg        une image toutes les 1/15 de seconde
│   ├── 00001.jpg
│   └── ...
└── driving_log.csv
```

`driving_log.csv` contient une ligne par image :

```
image_path,     steering, throttle, brake
img\00000.jpg,  -0.214,   1.0,      0.0
```

| Colonne | Signification | Valeurs |
|---|---|---|
| `image_path` | Image correspondante | Chemin relatif |
| `steering` | Direction | –1 (gauche) à +1 (droite) |
| `throttle` | Accélérateur | 0 à 1 |
| `brake` | Frein | 0 à 1 |

Seule la colonne `steering` sert à l'entraînement pour l'instant.

### Deux types de données

| | Conduite normale | Clips de récupération |
|---|---|---|
| **Contenu** | Conduite propre, sans sortie de route | La voiture part du bord de la route ou de l'herbe, et y revient |
| **Quantité** | 8 sessions, **47 842 images**, environ 53 minutes | 128 clips, **4 300 images**, environ 5 minutes |
| **Durée par enregistrement** | 1 à 10 minutes | 1 à 5 secondes |
| **Répartition** | — | Moitié depuis la droite, moitié depuis la gauche |

S'y ajoutent 80 clips de récupération ciblés sur les lignes de bord (05/11/2026) et 13 clips de forêt (1 546 images, 22/12/2026).

**Au total : 55 445 images**, de 128 × 72 pixels.

### Pourquoi des clips de récupération ?

Si le modèle n'apprend qu'à partir d'une conduite parfaite, il ne voit jamais à quoi ressemble une voiture mal placée. Or, en conduisant seul, il dérive forcément un peu, et se retrouve alors dans une situation inconnue : il ne sait pas revenir, et il sort de la route.

Les clips de récupération lui montrent quoi faire dans ces cas-là. Pour qu'ils soient utiles, on a suivi quelques règles :

- **Rien d'autre que le retour :** seul le retour vers la route est enregistré, jamais la sortie volontaire. Sinon, le modèle apprendrait aussi à sortir.
- **Départ :** on appuie sur carré juste avant de braquer vers la route.
- **Fin :** on arrête une fois la voiture stabilisée.
- **Variété :** les clips sont pris des deux côtés, en ligne droite et en virage.
- **Tri :** les clips où l'on braquait d'abord dans le mauvais sens ont été supprimés, puis refaits.

---

## 6. Le parcours d'une image

Une image change de forme plusieurs fois avant d'arriver au réseau :

| Étape | Forme | Ce qui se passe |
|---|---|---|
| Capture de la fenêtre du jeu (`fenetre_jeu.CaptureJeu`, avec `mss`) | 720 × 1280 × 3 | Pixels de la zone de jeu seule, en 16:9, couleurs BGR (canal de transparence retiré) |
| `recorder.py` ou `main.py` | 72 × 128 × 3 | Réduction en 128 × 72. C'est ce format qui est enregistré en JPG |
| `process_frame` (`processing.py`) | 27 × 128 × 3 | Retire 26 lignes en haut (le ciel) et 19 en bas (le capot), passe les couleurs en YUV et ramène les valeurs entre 0 et 1 |
| `train.py` ou `main.py` | 3 × 27 × 128 | Format attendu par PyTorch : les canaux de couleur passent en premier |
| Lot d'entraînement | 128 × 3 × 27 × 128 | 128 images traitées en même temps |
| Sortie du réseau | 1 nombre par image | La direction, entre –1 et 1 |

**Point essentiel :** `train.py` et `main.py` utilisent **la même fonction `process_frame`**. Le réseau voit donc exactement le même type d'image pendant l'entraînement et pendant la conduite. Si cette préparation change, il faut réentraîner le modèle.

**Pourquoi le YUV ?** Ce format sépare la luminosité (Y) des couleurs (U et V). C'est le choix de PilotNet, le modèle de NVIDIA dont on s'est inspiré, et il aide à distinguer la route grise de l'herbe verte.

---

## 7. Le réseau de neurones

Le réseau est défini dans `model.py`. Il s'agit d'un **réseau de neurones convolutif** (CNN) inspiré de **PilotNet**, un modèle de NVIDIA pour la conduite autonome.

Il compte deux blocs. Les **convolutions** repèrent des motifs dans l'image, comme les bords ou la route. Les **couches linéaires** transforment ces motifs en une décision.

```
3 × 27 × 128     image d'entrée (Y, U, V)
      │
24 × 14 × 64     convolution 5×5 + ReLU        ┐
36 × 7 × 32      convolution 5×5 + ReLU        │ extraction de motifs
48 × 4 × 16      convolution 3×3 + ReLU        │ (features)
64 × 4 × 16      convolution 3×3 + ReLU        ┘
      │
4096 valeurs     mise à plat (Flatten)
100              linéaire + ReLU + Dropout     ┐
50               linéaire + ReLU               │ décision
1                linéaire + Tanh               ┘ (regressor)
      │
direction entre –1 et +1
```

| Élément | Rôle |
|---|---|
| **Convolution** (`Conv2d`) | Fait glisser de petits filtres sur l'image pour repérer des motifs. Chaque filtre apprend à reconnaître quelque chose |
| **`stride=2`** | Le filtre avance de 2 pixels : l'image est divisée par 2 à chaque couche |
| **ReLU** | Remplace les valeurs négatives par 0. Sans elle, le réseau ne pourrait apprendre que des relations très simples |
| **Flatten** | Transforme le bloc 64 × 4 × 16 en une liste de 4 096 valeurs |
| **Linéaire** (`Linear`) | Relie chaque entrée à chaque sortie avec un poids |
| **Dropout(0.3)** | Pendant l'entraînement, éteint 30 % des neurones au hasard, pour limiter l'apprentissage par cœur. Il est désactivé pendant la conduite |
| **Tanh** | Ramène la sortie entre –1 et 1, la plage de la direction |

Le réseau contient **481 573 paramètres**, c'est-à-dire des nombres réglés pendant l'entraînement.

### Le fichier `model.pth`

- **`model.py` est le plan :** il décrit les couches et leur enchaînement.
- **`model.pth` contient les réglages :** ce sont les 481 573 nombres trouvés pendant l'entraînement, soit environ 2 Mo.

L'un ne fonctionne pas sans l'autre. Le plan seul donne un réseau aux valeurs aléatoires, qui conduit n'importe comment. C'est pourquoi `main.py` fait :

```python
model = SteeringNet()                                # construit le réseau d'après le plan
model.load_state_dict(torch.load("model.pth"))       # lui donne ce qu'il a appris
model.eval()                                         # passe en mode conduite (désactive le Dropout)
```

Si on modifie les couches dans `model.py`, l'ancien `model.pth` ne se charge plus : il faut réentraîner.

---

## 8. L'entraînement

`train.py` fonctionne en plusieurs étapes.

### 1. Charger les données

Il lit toutes les sessions et tous les clips, passe chaque image dans `process_frame` et associe chaque image à sa direction.

### 2. Lisser la direction

À la manette, la direction est saccadée : elle change en moyenne de 0,16 d'une image à l'autre. On applique une **moyenne glissante sur 5 images** pour adoucir ces à-coups. Elle est calculée à l'intérieur de chaque session, pour ne pas mélanger des enregistrements sans rapport.

### 3. Séparer entraînement et test

Une partie des données est mise de côté et **jamais montrée au modèle pendant l'apprentissage**. Elle sert à vérifier qu'il sait généraliser à des images nouvelles :

- **Conduite normale :** toute la session `run_20261025_152111`.
- **Récupération :** 1 clip sur 10.
- **Forêt et pont :** 1 clip sur 5, dès qu'il y en a (au moins 2 clips par catégorie).

Cela donne **48 844 images d'entraînement et 6 601 images de test**.

On sépare **par session entière**, et non image par image. Deux images consécutives sont presque identiques : si l'une était en entraînement et sa voisine en test, le test serait trop facile, et le score trompeur.

### 4. Rééquilibrer

Les clips de récupération ne représentent qu'environ 8 % des images. Un `WeightedRandomSampler` les tire plus souvent, pour qu'ils pèsent **25 % de chaque lot**. Le modèle apprend ainsi vraiment à revenir sur la route.

Les clips de forêt (10 %) et de pont (5 %) sont traités de la même façon ; la conduite normale prend le reste. Une catégorie sans clip est ignorée. `train.py` affiche combien de fois chaque image est vue par epoch : si ce nombre est élevé (au-delà de 5 environ), il faut plus de clips, sinon le modèle les apprend par cœur. À la fin, il compare l'ancien et le nouveau modèle, catégorie par catégorie, sur les mêmes images de test.

### 5. Augmenter les données

Une image sur deux est **retournée en miroir**, avec la direction de signe opposé. Une route qui tourne à gauche devient une route qui tourne à droite. Le modèle voit ainsi plus de situations différentes, et reste équilibré entre la gauche et la droite.

### 6. Apprendre

Le réseau apprend sur **20 epochs**, une epoch étant un passage complet sur les données. Les images lui sont données par lots de 128, avec l'optimiseur **Adam**.

Pour chaque lot, il répète 4 étapes :

```python
optimizer.zero_grad()      # 1. efface les calculs du lot précédent
loss = mse_loss(...)       # 2. mesure l'erreur
loss.backward()            # 3. calcule comment chaque paramètre a contribué à l'erreur
optimizer.step()           # 4. ajuste un peu les paramètres pour réduire l'erreur
```

### 7. Garder le meilleur modèle

Après chaque epoch, le modèle est évalué sur les données de test. Il n'est sauvegardé dans `model.pth` que s'il bat son meilleur score : le fichier final contient donc la **meilleure** epoch, pas forcément la dernière.

### Qu'est-ce que la loss ?

La **loss**, ou fonction de perte, est une **note d'erreur** : plus elle est basse, mieux le modèle prédit. C'est la valeur que l'entraînement cherche à faire baisser.

On utilise la **MSE**, ou erreur quadratique moyenne. Pour chaque image, on calcule l'écart entre la prédiction et la vraie valeur, on le met au carré, puis on fait la moyenne.

| Direction réelle | Prédiction | Écart | Écart au carré |
|---|---|---|---|
| 0,5 | 0,2 | 0,3 | 0,09 |
| –0,8 | –0,7 | 0,1 | 0,01 |
| | | **MSE** | **(0,09 + 0,01) / 2 = 0,05** |

Le carré rend toutes les erreurs positives, et pénalise plus fortement les grosses erreurs.

### Les principaux réglages

Ils sont en haut de `train.py` :

| Réglage | Valeur | Signification |
|---|---|---|
| `EPOCHS` | 20 | Nombre de passages sur les données |
| `BATCH_SIZE` | 128 | Nombre d'images par lot |
| `LEARNING_RATE` | 0.001 | Taille des ajustements à chaque étape |
| `SMOOTHING_WINDOW` | 5 | Nombre d'images de la moyenne glissante |
| `CATEGORIES` | 0.25 / 0.10 / 0.05 | Dossier, part de chaque lot (récupération / forêt / pont) et part gardée pour le test |

---

## 9. Les résultats

### La courbe d'apprentissage (`loss.png`)

- **Courbe d'entraînement :** l'erreur sur les images apprises. Elle passe d'environ 0,13 à 0,03.
- **Courbe de test :** l'erreur sur les images jamais vues. Elle se stabilise vers 0,06 à partir de la 7ᵉ epoch.

L'écart entre les deux montre que le modèle commence à **apprendre par cœur** les images d'entraînement (*overfitting*). C'est sans gravité ici, car l'erreur de test ne remonte pas vraiment, et c'est le meilleur modèle sur le test qui est conservé.

### Les scores sur les données de test

| Données de test | Erreur du modèle (MSE) | Erreur si on ne tournait jamais | Bon sens de braquage* |
|---|---|---|---|
| Conduite normale (5 477 images) | **0,032** | 0,167 | **98 %** |
| Récupération (722 images) | **0,118** | 0,289 | **89 %** |
| Forêt (402 images) | **0,036** | 0,113 | **100 %** |

*\*Sur les images où le conducteur braquait nettement, au-delà de ±0,3.*

- **Conduite normale :** l'erreur du modèle est environ **5 fois plus faible** que celle d'un modèle qui ne tournerait jamais.
- **Récupération :** c'est plus difficile, avec des situations rares et des gestes rapides, mais le modèle braque dans le bon sens 9 fois sur 10.

### Dans le jeu

Le vrai test se fait dans le jeu, car un bon score sur des images enregistrées ne prouve pas que la voiture conduit bien. **La voiture suit la route de façon autonome**, et le modèle a été testé avec succès sur deux PC différents.

---

## 10. Les fichiers du projet

**Conduire**

| Fichier | Rôle |
|---|---|
| `main.py` | **Conduite par l'IA** : capture l'écran, prédit la direction et commande la manette virtuelle. Contient aussi le mode manuel aux flèches |
| `regle_vitesse.py` | Règle de vitesse simple, sans apprentissage, utilisée par `main.py --speed-rule` |
| `vitesse_visee.py` | Règle de `main.py --target-speed` : vitesse à viser selon le virage, et pédales pour la tenir |
| `vitesse_image.py` | Le modèle de vitesse, et la capture en continu qui l'alimente pendant la conduite |
| `model.py` | **Architecture** du réseau de neurones |
| `processing.py` | **Préparation des images** (crop, YUV, normalisation), commune à l'entraînement et à la conduite |
| `fenetre_jeu.py`, `lancer_jeu.py` | Fenêtre du jeu : la placer en 1280 × 720, la capturer, savoir si elle est recouverte |

**Enregistrer des données**

| Fichier | Rôle |
|---|---|
| `recorder.py` | **Enregistrement** du dataset, déclenché par la touche carré |
| `enregistrer_vitesse.py` | Enregistre la route (~80 images/s, en gris) et la vitesse du compteur du jeu dans `dataset/speed/`, pour entraîner plus tard un modèle qui estime la vitesse à l'image |
| `compteur_jeu.py` | Lit le compteur du jeu (touche U). Seulement pour l'enregistrement, jamais pendant la conduite |
| `test.py` | Affiche les valeurs de la manette PS4, pour vérifier qu'elle est bien lue |

**Entraîner les modèles supervisés**

| Fichier | Rôle |
|---|---|
| `train.py` | **Entraînement** du modèle |
| `train_virage.py` | Entraîne `model_virage.pth`, qui annonce les virages pour `main.py --speed-rule --anticipate` |
| `train_vitesse.py` | Entraîne `model_vitesse.pth` avec les sessions de `dataset/speed/` |

**Apprentissage par renforcement**

| Fichier | Rôle |
|---|---|
| `rl/` | **Apprentissage par renforcement** : vision (route, vitesse), récompenses, environnement, réseau acteur-critique, PPO, simulateur de test (voir la section 12) |
| `train_rl_vitesse.py`, `play_rl_vitesse.py` | RL de vitesse, volant bloqué : entraînement, puis conduite et mesure (`rl/speed_*.py`) |
| `train_rl_reglages.py` | **RL des réglages de vitesse** : 4 nombres, essais de 3,3 km, puis comparaison avec la règle (`rl/speed_settings.py`, `rl/settings_*.py`, `rl/menus.py`). Chrono : `play_rl_vitesse.py --reglages model_rl_reglages.json` |
| `train_rl_steering.py` | RL du volant : petite correction ajoutée au modèle supervisé, puis comparaison avec et sans (`rl/steer_*.py`). Chrono : `play_rl_vitesse.py --correction model_rl_steering.pth` |
| `calibrate.py` | **Calibration** de la couleur de la route et de l'échelle de vitesse, à faire avant le RL |
| `debug_vision.py` | **Affiche ce que la vision détecte** (route, vitesse, bande vue par le réseau), pour vérifier et régler ; F8 enregistre une capture |

**Modèles et réglages**

| Fichier | Rôle |
|---|---|
| `model.pth` | **Modèle entraîné** : les paramètres appris (versions précédentes : `archives/modeles/`) |
| `loss.png` | **Courbe d'apprentissage** du dernier entraînement |
| `settings/` | Captures des réglages du jeu utilisés |
| `pyproject.toml` / `uv.lock` | Liste des dépendances et versions exactes, utilisées par `uv sync` |
| `model_virage.pth`, `model_vitesse.pth` | Modèles qui annoncent les virages et estiment la vitesse |
| `model_rl_steering.pth` | Correction du volant apprise par RL (créé par `train_rl_steering.py`) |
| `model_rl_vitesse.pth` | Meilleur modèle du RL de vitesse (créé par `train_rl_vitesse.py`) |

**Documentation, tests et archives**

| Fichier | Rôle |
|---|---|
| `HISTORIQUE.md` | **Historique du projet** étape par étape, à compléter à chaque étape importante |
| `tests/` | **Tests**, sans avoir besoin du jeu |
| `archives/` | **Anciennes versions** gardées pour le rapport : premiers modèles, premier RL (voir `archives/LISEZMOI.md`) |

Comment les fichiers s'emboîtent :

```
recorder.py ──────────► dataset/
                           │
processing.py ──┐          ▼
model.py ───────┼──► train.py ──► model.pth, loss.png
                │                    │
                └──► main.py ◄───────┘
                        │
                        ▼
                manette virtuelle ──► Slow Roads
```

---

## 11. Limites et suite du projet

### Limites actuelles

- **Accélérateur et frein :** le modèle supervisé ne les gère pas. Une règle (`--target-speed`) ou le RL s'en charge.
- **Mémoire :** le modèle regarde **une seule image à la fois**, sans mémoire des précédentes. Il ne perçoit donc ni la vitesse ni le mouvement.
- **Reproduction des erreurs :** le modèle imite le conducteur, y compris ses imperfections, comme les coups de volant brusques.
- **Récupération :** sur ces situations, la précision reste plus faible qu'en conduite normale.

### Pistes d'amélioration

1. **Prédire l'accélérateur**, en ajoutant une deuxième sortie au réseau.
2. **Empiler les 2 ou 3 dernières images** en entrée, pour que le modèle perçoive le mouvement.
3. **Enrichir le dataset** avec plus de virages serrés, d'autres décors, ou d'autres moments de la journée.
4. **Passer à l'apprentissage par renforcement**, l'objectif final : l'IA apprendrait seule par essais et erreurs, à partir d'une récompense, comme le temps passé sur la route. Le modèle actuel pourrait lui servir de point de départ. **Mis en place dans la section 12.**

---

## 12. L'apprentissage par renforcement

> **État :** deux RL ont été faits. Le **premier** (direction et frein, décrit d'abord ci-dessous) a échoué : ses programmes sont dans `archives/premier_rl/`. L'**actuel** apprend seulement la vitesse : voir [RL de vitesse, volant bloqué](#rl-de-vitesse-volant-bloqué).

### Le principe

En apprentissage supervisé, le modèle imite un conducteur. Ici l'agent **conduit lui-même** : il reçoit une récompense quand il fait bien, une punition quand il fait mal, et ajuste son comportement pour maximiser ses récompenses. Il ne part pas de zéro : le modèle de `model.pth` lui sert de point de départ, il sait déjà suivre la route.

Tout est calculé **à partir de l'image seule**, sans jamais lire les données internes du jeu, pour que la méthode reste applicable à n'importe quel jeu de course.

### Mode « toujours à fond » (par défaut)

Idée de Nathan : en conduite, on est presque toujours sur l'accélérateur, et on freine surtout avant les virages. La voiture **accélère donc en permanence**, et l'agent ne commande que **la direction et le frein**. Quand il freine, l'accélérateur est relâché.

L'avantage : plus besoin de mesurer la vitesse pour la récompense. Puisque la voiture est à fond dès qu'elle ne freine pas, aller vite revient à **freiner le moins possible**, et le frein est connu exactement. L'agent doit trouver le compromis : freiner juste assez avant les virages pour ne pas sortir.

Le frein est **« fort ou rien »** : à chaque image, le réseau donne une chance de freiner et on tire au sort. Si c'est oui, la voiture freine à 0,9 pendant environ 0,5 s (`EnvConfig.brake_force`, `brake_hold_frames`), comme dans nos propres freinages. Le RL augmente cette chance là où freiner évite une sortie. Le frein a sa propre petite tête de réseau, qui apprend plus vite que la direction (`PPOConfig.brake_lr`). Les modèles d'avant le 22/12/2026, à frein progressif, ne sont plus compatibles.

L'accélérateur maximum commence à **0,6** (`--max-throttle`), car le modèle supervisé a appris à tourner à 0,4. On le monte ensuite à 0,8 puis à 1 quand l'agent s'en sort. L'ancien mode, où l'agent commande aussi l'accélérateur et est récompensé par la vitesse mesurée, reste disponible avec `--mode vitesse`.

### Récompenses et punitions

| Situation | Signal | Comment elle est détectée |
|---|---|---|
| Bien sur la route | Récompense à chaque image (mode « toujours à fond ») | Qualité de position sur la route (rien au bord) |
| Freinage | Malus proportionnel au frein (mode « toujours à fond ») | Frein commandé par l'agent |
| Conduite rapide sur la route | Récompense (mode « vitesse ») | Vitesse estimée, multipliée par la qualité de position sur la route |
| Conduite trop lente | Malus (mode « vitesse ») | Vitesse estimée sous 25 % de la vitesse maximale |
| Sortie de route | Punition à chaque image, puis fin de l'épisode après ~4 s sans revenir sur la route | La couleur de l'asphalte disparaît dans une des deux zones de passage (la chaussée juste devant le capot, là où passeront les côtés de la voiture) |
| Barrière touchée | Comme une sortie de route | Pas de détection à part : une barrière est toujours vue hors de la chaussée. Sur chaque ligne de l'image, seul le plus large morceau gris compte comme route, ce qui écarte glissières et murets |
| Voiture à l'arrêt ~3 s | Fin de l'épisode | Vitesse estimée proche de zéro |

La **vitesse** vient du défilement du sol d'une image à l'autre (flux optique), pas du compteur du jeu : le compteur est différent dans chaque jeu, alors que le mouvement de la route se voit partout. À 15 images par seconde, le sol bouge trop entre deux images pour être suivi. Un **compteur par vision** tourne donc en tâche de fond (`SpeedMeter`, dans `rl/windows_io.py`) : il capture et mesure environ 80 fois par seconde, et l'agent lit la dernière valeur à chaque décision. Le compteur du jeu ne sert qu'une fois, pendant `calibrate.py`, pour convertir la mesure en km/h. Cette mesure est fiable en ligne droite mais pas sur une carte à virages : en mode « toujours à fond », elle ne sert qu'à détecter la voiture arrêtée. Le modèle reçoit aussi **les 4 dernières images** empilées au lieu d'une seule, pour percevoir le mouvement.

Tous les poids de récompense sont dans `RewardConfig` (`rl/config.py`). C'est là qu'on règle l'équilibre. En mode « toujours à fond » : si le frein coûte trop peu (`brake_weight`), l'agent freine par prudence et roule au pas ; s'il coûte trop cher, il ne freine jamais et sort dans les virages. Le frein moyen est suivi dans `rl_runs/<session>/progress.png`.

`model_rl.pth` est la version de l'agent gardée quand la récompense moyenne des 5 dernières mises à jour bat son record (`PPOConfig.best_window`). Toutes les versions restent dans `rl_runs/<session>/policy_XXX.pth`.

### Du modèle supervisé à l'agent RL

Le réseau garde la même architecture, avec deux changements : la première couche reçoit 4 images (12 canaux au lieu de 3), et il a deux sorties en mode « toujours à fond » (direction, chance de freiner), trois en mode « vitesse » (direction, accélérateur, frein). Les poids de `model.pth` sont copiés pour l'image courante et mis à **zéro** pour les images passées : au départ, l'agent donne **exactement la même direction que le modèle supervisé** (vérifié par un test). Ensuite l'algorithme PPO l'améliore. Un second réseau, le *critique*, apprend à juger les situations ; il s'entraîne seul pendant les 3 premières mises à jour pour ne pas dégrader l'acteur.

Après une sortie de route, la voiture est **replacée automatiquement** avec la touche de respawn du jeu (**R** au clavier ; le jeu doit avoir la main), puis la vision vérifie qu'elle est bien revenue sur la route. L'agent peut donc s'entraîner longtemps sans surveillance.

### Mise en route

```
uv run python lancer_jeu.py       # 0. Ouvrir le jeu dans la fenêtre fixe 1280 × 720, puis cliquer dessus
uv run python debug_vision.py     # 1. Vérifier ce que la vision détecte (q pour quitter)
uv run python calibrate.py        # 2. Mesurer la route et l'échelle de vitesse (compteur du jeu affiché avec U) -> rl_calibration.json
uv run python archives/premier_rl/train_rl.py  # 3. Entraîner (Entrée = pause, Échap = arrêt)
uv run python archives/premier_rl/play_rl.py   # 4. Faire conduire le modèle appris (model_rl.pth)
uv run python tests/test_rl.py    # Tests, sans le jeu
```

Rien ne doit recouvrir la fenêtre du jeu, car la capture copie l'écran. Pendant `train_rl.py`, si une fenêtre passe sur le jeu, l'entraînement se met en pause et jette la collecte en cours ; cliquer sur le jeu le fait repartir. `recorder.py` arrête le clip dans ce cas ; `main.py` et `play_rl.py` n'ont pas cette protection.

Pendant `train_rl.py` et `play_rl.py`, une **fenêtre de suivi** s'ouvre à droite du jeu. Elle montre en direct la direction, l'accélérateur et le frein envoyés à la manette, les points gagnés ou perdus à chaque image (avec le total de l'épisode), la part de route vue devant les roues, et une courbe des 10 dernières secondes. `--sans-suivi` la désactive. Un seul programme doit piloter le jeu à la fois : Entrée et Échap sont lus sur tout le PC.

`train_rl.py --sim` lance la même chaîne sur un faux jeu intégré, pour vérifier que tout tourne sans Slow Roads. Le modèle supervisé n'y saura pas conduire (il a appris sur Slow Roads) : c'est un test de fonctionnement, pas de performance.

### RL de vitesse, volant bloqué

Nouvelle approche (étape 20 de l'historique). `model.pth` garde le volant ; l'IA choisit seulement de rouler plus ou moins vite que la règle de `--target-speed`. Elle gagne des points pour la distance parcourue et en perd à chaque choc contre une barrière (15 à 40, selon la vitesse perdue), sortie longue ou blocage (30). Mordre brièvement dans l'herbe ne coûte rien (étape 23).

```
uv run python lancer_jeu.py
uv run python train_rl_vitesse.py --updates 5                           # essai court, ~25 min
uv run python train_rl_vitesse.py --resume rl_runs/<session>/latest.pt  # continuer jusqu'à 80 (~6 h en tout)
uv run python play_rl_vitesse.py --km 6.5                               # le RL, chronométré sur 6,5 km
uv run python play_rl_vitesse.py --km 6.5 --rule                        # la règle seule, pour comparer
uv run python play_rl_vitesse.py --km 6.5 --rule --droite 105 --virage 70 --loin --frein-fort --volant model_rapide.pth
```

Avec `--rule` : `--droite` et `--virage` règlent les deux vitesses visées, `--frein-fort` freine à 0,8 dès 7 km/h de trop, `--loin` annonce les virages jusqu'à 1,5 s avant (étape 25).

Une fenêtre de suivi s'ouvre à droite du jeu (`rl/speed_dashboard.py`) : choix de l'IA, vitesse, chocs, sorties. `--sans-suivi` la retire.

`play_rl_vitesse.py` écrit deux journaux : un par décision, et un par image (`*_images.csv`) pour régler la détection des chocs. Appuyer sur F9 à chaque choc contre une barrière permet de la vérifier, aussi pendant l'entraînement (journal `images.csv` de la session).

**Route des mesures :** les temps sur 6,5 km se font sur la route de graine (seed) **`6a461b66`**, la même pour Nathan, la règle et le RL. La graine est notée dans chaque journal de `play_rl_vitesse.py`.

### RL des réglages de vitesse

Version actuelle (étape 28 de l'historique). L'IA apprend 4 nombres : vitesse visée en ligne droite, en virage moyen, en virage serré, et anticipation des virages. Elle garde chaque essai 3,3 km, essaie ensuite le réglage opposé sur la même route, et se déplace vers le meilleur. Chaque paire d'essais a une nouvelle route, relancée par les menus du jeu (`rl/menus.py`) : ne pas toucher à la souris pendant ce temps.

| Situation | Points (1 point = 1 seconde) |
|---|---|
| Rouler à 78 km/h sur la route | 0 |
| Rouler plus vite, ou moins vite | Les secondes gagnées ou perdues par rapport à 78 km/h |
| Hors de la route des deux côtés, sortie longue, attente après la touche R | −1 par seconde |
| Choc détecté, petit ou gros | −10 |
| Sortie longue ou voiture bloquée | −10 (une seule fois si elle vient d'un choc) |

```
uv run python lancer_jeu.py
uv run python train_rl_reglages.py --test-relance 5                                      # vérifie les menus, sans conduire
uv run python train_rl_reglages.py --test-hasard 6                                       # la règle deux fois sur 6 routes, ~35 min
uv run python train_rl_reglages.py --test-hasard 6 --updates 14                           # les deux à la suite : une nuit, ~6 h
uv run python train_rl_reglages.py --updates 2                                           # essai court, ~45 min
uv run python train_rl_reglages.py --resume rl_runs/<session>/state.json                 # une nuit : jusqu'à 14, ~5 h
uv run python train_rl_reglages.py --resume rl_runs/<session>/state.json --compare 120   # comparaison avec la règle, 2 h
uv run python play_rl_vitesse.py --reglages model_rl_reglages.json --km 6.5              # chrono
```

### Ce qui reste à valider dans le vrai jeu

- **Le respawn** : touche R, validé dans le jeu le 19/12/2026.
- **Les zones de détection** : recalées pour la caméra capot dans la fenêtre fixe 1280 × 720 et vérifiées dans le jeu (voir `HISTORIQUE.md`, étape 12).
- **Les barrières** : les toucher compte comme une sortie de route (voir le tableau des récompenses). À vérifier : les ponts, où la barrière touche peut-être la chaussée, et les murets qui paraîtraient plus larges que la route.
- **La mesure de vitesse** : fiable entre 0 et 145 km/h sur une ligne droite (erreur moyenne de 10 km/h), à environ 80 images/s. Au-delà, elle n'est plus fiable, mais on y roule rarement. Reste à la valider sur la carte à virages.
- **L'équilibre des récompenses** : valeurs de départ raisonnables, à ajuster en observant `rl_runs/<session>/progress.png`.
