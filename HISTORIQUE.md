# drAIver : historique du projet

Ce document retrace le projet **étape par étape**, dans l'ordre chronologique : ce qui a été fait, pourquoi, et ce que ça a donné. Il est complété à chaque étape importante, pour qu'à la fin du projet on puisse relire tout son déroulement.

**Équipe :** Nathan ADELMARD, Alex MAROT, Erwan PRUDHOMMEAUX

> **Règle :** à chaque étape importante (nouveau modèle, nouvelles données, nouvelle approche, essai dans le jeu, échec), on ajoute une entrée **à la fin** de la partie « Les étapes », avec le modèle donné tout en bas. On n'efface pas les anciennes entrées : si une idée est abandonnée, on l'écrit dans une nouvelle entrée.

---

## Sommaire

- [Objectifs du projet](#objectifs-du-projet)
- [Vue d'ensemble](#vue-densemble)
- [Les étapes](#les-étapes)
- [Où en est le projet](#où-en-est-le-projet)
- [Modèle d'entrée](#modèle-dentrée)

---

## Objectifs du projet

Une IA qui conduit dans un jeu de course en **n'observant que l'écran**, comme un joueur humain, et qui agit par une manette. Aucune donnée interne du jeu n'est lue : la méthode doit pouvoir s'appliquer à n'importe quel jeu de course. Le projet est mené sur **Slow Roads**, puis sur **Forza Horizon** à terme.

Objectifs par priorité :

1. Ne pas sortir de la route.
2. Avancer, freiner, tourner à gauche et à droite en commande analogique.
3. Viser la performance (vitesse, temps de parcours) avec une conduite d'allure humaine.

À long terme : éviter les obstacles (PNJ, arbres, barrières) et s'adapter à d'autres jeux.

---

## Vue d'ensemble

| # | Date | Étape | Résultat |
|---|---|---|---|
| 1 | 07/10 → 25/10/2026 | Enregistrement de la conduite normale | 8 sessions, 47 842 images |
| 2 | Octobre 2026 | Programmes annexes et squelette de conduite | Capture, manette et commandes du jeu validées |
| 3 | Octobre 2026 | Première tentative | **Échec** : la voiture ne tourne pas |
| 4 | 02/11/2026 | Nouveau départ, clips de récupération, premier modèle | **La voiture suit la route seule** |
| 5 | 03/11/2026 | README | Documentation complète du projet |
| 6 | 05/11/2026 | Second modèle : corriger l'attirance pour les lignes de bord | Défaut nettement réduit |
| 7 | 06/11/2026 | Courbe d'apprentissage lisible | Axe à partir de 0 |
| 8 | 10/12/2026 | Module d'apprentissage par renforcement | Code écrit, **pas encore essayé dans le jeu** |
| 9 | 19/12/2026 | Revue du module RL et organisation du dépôt | Tests OK, branche `rl`, cet historique |
| 10 | 19/12/2026 | Constat : le dataset mélange deux cadrages (16:10 et 16:9) | Capot décalé d'environ 5 % entre les deux |
| 11 | 19/12/2026 | Fenêtre de jeu fixe en 1280 × 720, respawn par la touche R | Capture identique pour les trois programmes |
| 12 | 19/12/2026 | Premiers essais dans le jeu, vision RL adaptée à la caméra capot | Sorties de route bien détectées, respawn R validé, barrières désactivées |
| 13 | 20/12/2026 | Test de la mesure de vitesse jusqu'à 190 km/h | **Échec** à 15 img/s ; à 82 img/s, fiable entre 0 et 145 km/h (erreur moyenne 10 km/h) |
| 14 | 20/12/2026 | Compteur de vitesse par vision en tâche de fond, calibration avec le compteur du jeu | 82 mesures/s ; caméra capot : erreur moyenne 10 km/h en ligne droite, **27 km/h sur la carte à virages** |
| 15 | 20/12/2026 | Mode « toujours à fond » : l'IA ne commande que la direction et le frein | Plus besoin de mesurer la vitesse pour la récompense ; 27/27 tests |
| 16 | 22/12/2026 | Bilan du premier RL, décision de repartir de zéro après corrections | Supervisé validé à 0,4 dans la fenêtre fixe ; délai avant respawn porté à ~4 s ; vision et frein du RL corrigés |
| 17 | 22/12/2026 | Troisième modèle supervisé, avec des clips de forêt | **Meilleur dans le jeu** ; erreur en forêt réduite de 36 % |
| 18 | 22/12/2026 | Longue session de RL (100 mises à jour) avec le frein « fort ou rien » | **Échec** : l'IA a désappris le frein, sort plus souvent, et la direction s'est un peu abîmée |
| 19 | 22/12/2026 | Vitesse estimée à l'image, et vitesse visée selon le virage | **Aucune sortie en 5,6 min** avec `--target-speed` ; vitesse estimée à 3 km/h près |
| 20 | 22/12/2026 | RL de vitesse, volant bloqué | Codé ; bat la règle dans un petit monde simulé ; tourne dans le jeu, longue session à faire. **Temps à battre sur 6,5 km : règle 5 min 41, Nathan 3 min 20** |
| 21 | 23/12/2026 | Rangement du dépôt | Anciens modèles et premier RL déplacés dans `archives/`, rien n'est supprimé |
| 22 | 23/12/2026 | Bilan de la longue session de RL de vitesse | 68 → 96 km/h pendant l'entraînement, mais deux fois plus de sorties ; l'IA relève la vitesse presque partout pareil. Chrono : ~4 min 30, mais 9 sorties |
| 23 | 23/12/2026 | Punir les chocs contre les barrières | Chocs repérés par la chute de vitesse (7 F9 sur 8 dans le jeu) ; en simulation, bien moins de chocs à vitesse proche. Entraînement à relancer |
| 24 | 23/12/2026 | Apprendre de la conduite rapide de Nathan | Session de RL arrêtée à la mise à jour 74 (~90 km/h, mais score plafonné et même écart partout) ; `recorder.py rapide` enregistre images, manette et vitesse |
| 25 | 23/12/2026 | Voir les virages plus loin, RL à deux réglages | `--loin` : 7 chocs contre 8, vitesse d'entrée presque inchangée ; deux réglages moins bons qu'un seul en simulation, nuit de RL annulée |
| 26 | 24/12/2026 | Nuit de RL à partir de 105 / 70 | 79 → 93 km/h, mais presque le même écart partout ; chronos : plus rapide que la règle, mais 10 chocs en 6,5 km et 12 en 13 km, contre 0 |
| 27 | 26/12/2026 | RL du volant, avec comparaison intégrée | Correction de ±0,3 ajoutée au volant supervisé ; essai de 2 h, puis une nuit avec 5 boutons : aucun gain, piste arrêtée comme prévu |
| 28 | 28/12/2026 | RL des réglages : 4 nombres, essais de 2 min 30 | Cause de l'échec du RL de vitesse trouvée (essais d'1 s trop courts) ; nouveau RL codé, meilleur que la règle en simulation ; première nuit dans le jeu : plus rapide (88 contre 81 km/h), puis comparaison sur 47 routes : **gain sûr de +20 points par essai** (88 contre 80 km/h, sans plus de chocs) |
| 29 | 30/12/2026 | RL des réglages élargi : 8 nombres, avec pédales et volant | Une nuit (112 essais) sans progrès visible, mais le réglage obtenu bat nettement la règle 105 / 70, chocs comptés au son : +38 points par essai sur 24 routes |
| 30 | 30/12/2026 | Diagnostic, puis nouveau conducteur : image et vitesse -> volant et pédales | Volant plus franc hors du jeu (73 % de la force de Nathan en virage serré, contre 65 %) ; pédales encore faibles ; pas encore essayé dans le jeu |

---

## Les étapes

### Étape 1 : enregistrement de la conduite normale

**Date :** du 07/10 au 25/10/2026

**Ce qui a été fait :** 8 sessions de conduite propre enregistrées à la manette PS4 dans Slow Roads, avec `recorder.py`. La voiture ne sort presque jamais de la route. Le jeu est réglé en printemps, plein jour, soleil ; les captures de `settings/` servent de référence pour les réglages et la caméra.

| Caractéristique | Valeur |
|---|---|
| Sessions | 8, de 1,1 à 9,7 minutes chacune |
| Images | 47 842, soit 53 minutes |
| Fréquence | 15 images par seconde |
| Résolution | 128 × 72 pixels, en couleur |
| Format | Images JPG + `driving_log.csv` (direction, accélérateur, frein) |
| Accélérateur | À fond sur 58 % des images, relâché sur 28 % |
| Frein | Utilisé sur 16 % des images |

**Pourquoi 128 × 72 :** une petite image suffit pour repérer la route, et rend l'entraînement et la conduite rapides.

---

### Étape 2 : programmes annexes, tests et squelettes

**Date :** octobre 2026

**Ce qui a été fait :** des petits programmes pour valider chaque maillon séparément, avant d'ajouter un modèle.

| Programme | Rôle |
|---|---|
| `recorder.py` | Enregistrement de l'écran et de la manette, 15 fois par seconde |
| `test.py` | Affiche les valeurs de la manette PS4, pour vérifier qu'elle est bien lue |
| `simulation.py` | Envoie au jeu un faux coup de volant et un accélérateur fixe, par une manette virtuelle |
| `main.py` | Squelette de conduite : capture, préparation de l'image, envoi des commandes |

**Résultat :** la capture d'écran, la lecture de la manette et le contrôle du jeu par manette virtuelle (vgamepad + ViGEmBus) fonctionnent.

---

### Étape 3 : première tentative, un échec instructif

**Date :** octobre 2026

**Ce qui a été fait :** un premier modèle construit en assemblant du code trouvé sur internet et du code fourni par les professeurs, entraîné sur la conduite normale seule.

**Résultat :** **échec**, la voiture ne tournait pas du tout.

**Causes identifiées avec le recul :**

- **Morceaux de code d'origines différentes**, pas pensés pour fonctionner ensemble, et dont on ne maîtrisait pas toutes les hypothèses.
- **Pas de clips de récupération** : le modèle n'avait jamais vu comment revenir sur la route.
- **Préparation d'image différente entre l'enregistrement et la conduite** : le programme de conduite capturait une autre zone de l'écran.

**Décision :** repartir sur une base simple et cohérente, en gardant ce qui marchait (capture, manette, manette virtuelle).

---

### Étape 4 : nouveau départ et premier modèle qui conduit

**Date :** 02/11/2026

**Commits :** `3b1e166` Premier commit, `3ccff52` et `b14d415` Première tentative réussie

**Méthode :** travail dirigé avec Claude Code. L'équipe fixe les objectifs, fait expliquer le plan avant tout code, valide les choix, produit et trie les données, teste dans le jeu, et relit le code pour le comprendre.

**Ce qui a été fait :**

1. **Enregistreur modifié** pour produire vite des clips courts : un appui sur **carré** démarre un clip, un second l'arrête ; chaque clip a son dossier ; des bips signalent le début et la fin, car le terminal est caché par le jeu.
2. **128 clips de récupération** (4 300 images, environ 4 min 45) : la voiture est placée au bord de la route ou dans l'herbe sans enregistrer, puis seul le **retour** sur la route est enregistré. Moitié depuis la droite, moitié depuis la gauche, en ligne droite et en virage.
3. **Contrôle qualité des clips :** 3 clips qui commençaient par un braquage dans le mauvais sens ont été supprimés et refaits ; braquages plus doux et vitesse plus faible après la première série.
4. **Réseau de neurones** (`model.py`) : petit CNN inspiré de **PilotNet** (NVIDIA), 4 convolutions + 3 couches linéaires, une sortie (la direction, de –1 à +1), 481 573 paramètres.
5. **Préparation d'image commune** (`processing.py`) : retrait du ciel et du capot (bande de 128 × 27), passage en YUV, valeurs entre 0 et 1. **La même fonction sert à l'entraînement et à la conduite**, leçon de l'étape 3.
6. **Entraînement** (`train.py`) : direction lissée sur 5 images, test sur une session entière et 1 clip sur 10, clips de récupération à 25 % de chaque lot, miroir une image sur deux, MSE, 20 passages, conservation du meilleur modèle sur le test. Environ 2 à 3 minutes sur une RTX 3060 Ti.
7. **Premier essai dans le jeu :** la voiture tournait bien mais n'avançait pas, car l'accélérateur n'était plus assigné dans le jeu. Ajout d'un **mode manuel aux flèches** du clavier pour refaire l'assignation, puis de la touche **Entrée** pour activer ou couper l'IA.

**Résultat :** **la voiture suit la route de façon autonome.** Testée avec succès sur plusieurs PC.

| Données de test | Erreur du modèle (MSE) | Erreur si on ne tournait jamais | Braquages nets dans le bon sens |
|---|---|---|---|
| Conduite normale (5 477 images) | 0,034 | 0,167 | 98 % |
| Récupération (526 images) | 0,125 | 0,290 | 89 % |

**Choix discutés et validés :**

- **Pas d'accélérateur prédit pour l'instant :** les données sont presque en tout ou rien, et une image seule montre mal la vitesse. Accélérateur fixé à 0,4.
- **Une seule image en entrée :** en imitation, plusieurs images risquent d'apprendre au modèle à prolonger le geste en cours. PilotNet montre qu'une image suffit pour suivre une route.

---

### Étape 5 : README

**Date :** 03/11/2026

**Commit :** `b61b3f2` Ajout du README

**Ce qui a été fait :** un README complet pour que toute l'équipe puisse installer, utiliser et comprendre le projet : technologies, dataset, parcours d'une image, réseau, entraînement, résultats, limites.

---

### Étape 6 : second modèle, corriger l'attirance pour les lignes de bord

**Date :** 05/11/2026

**Commits :** `9a8affa` Correction de naming de dossier, `b69f70d` Ajout de 80 nouveaux clips, nouveau modèle

**Problème observé dans le jeu :** en conduisant longtemps, le modèle avait tendance à suivre les lignes de bord, avec parfois de gros coups de volant vers l'extérieur, surtout le long des barrières.

**Analyse :** dans les données, la voiture roule centrée, avec la ligne du milieu sous le capot. Le modèle a appris à « garder une ligne blanche au centre de l'écran » sans distinguer laquelle. La ligne du milieu en pointillés s'efface par moments, alors qu'une ligne de bord reste continue. Et aucune image ne montrait une ligne de bord au centre avec le bon geste pour revenir.

**Ce qui a été fait :** 80 clips ciblés (40 de chaque côté, 1 757 images) : départ à cheval sur une ligne de bord, souvent le long d'une barrière, puis retour au centre. Réentraînement avec les mêmes réglages. L'ancien modèle est gardé sous `model_v1.pth` / `loss_v1.png` pour comparer.

**Dataset après cette étape :** 8 sessions et 208 clips, **53 899 images**, environ 1 heure, 291 Mo.

**Résultat :** dans le jeu, la voiture est moins attirée par les lignes de bord et en ressort plus souvent.

| Données de test | Premier modèle | Second modèle | Braquages nets dans le bon sens |
|---|---|---|---|
| Conduite normale (5 477 images) | 0,034 | 0,032 | 98 % → 98 % |
| Anciens clips de récupération (526 images) | 0,125 | 0,118 | 89 % → 89 % |
| Clips ciblés, ligne de bord au centre (196 images) | 0,134 | 0,090 | 83 % → 89 % |

Le second modèle apprend aussi moins par cœur : écart entraînement/test d'environ 0,024 contre 0,032, meilleur score de test de 0,052 contre 0,057.

**Même jour :** rédaction du rapport d'avancement pour le professeur d'IA.

---

### Étape 7 : courbe d'apprentissage lisible

**Date :** 06/11/2026 · **Auteur :** Erwan

**Commit :** `c6ff196` 0 sur le graphique

**Ce qui a été fait :** l'axe vertical de `loss.png` part maintenant de 0, pour comparer les courbes sans effet de zoom.

---

### Étape 8 : module d'apprentissage par renforcement

**Date :** 10/12/2026 · **Auteur :** Erwan

**Commit :** `33f23a9` test a essayer pour le rl

**Ce qui a été fait :** tout un module RL, ajouté à côté du code existant sans le modifier (dossier `rl/`, scripts `train_rl.py`, `play_rl.py`, `calibrate.py`, `debug_vision.py`, tests `tests/test_rl.py`, détail technique dans `RECAP_RL.txt`).

- **Algorithme :** PPO, avec un réseau acteur-critique.
- **Point de départ :** le modèle supervisé `model.pth`. Au départ, l'agent tourne exactement comme lui.
- **Entrée :** les 4 dernières images empilées, pour percevoir le mouvement.
- **Sorties :** direction, accélérateur et frein.
- **Récompenses calculées à partir de l'image seule :** vitesse estimée par le défilement du sol (flux optique) × position sur la route ; malus de lenteur ; punitions pour sortie de route et barrière touchée.
- **Remise en route automatique** par le bouton de respawn du jeu, pour s'entraîner sans surveillance.

**État :** testé sur un simulateur intégré, **pas encore essayé dans le vrai jeu.**

---

### Étape 9 : revue du module RL et organisation du dépôt

**Date :** 19/12/2026

**Ce qui a été fait :**

1. **Revue du code RL d'Erwan :** structure claire, aucune erreur de logique trouvée. Le transfert des poids de `model.pth`, la préparation des images et PPO sont corrects. Le commit ne modifie pas le code supervisé, qui reste utilisable tel quel.
2. **Tests :** 20 tests sur 20 passent. 4 échouaient au départ parce qu'OpenCV ne sait pas ouvrir sous Windows un fichier dont le nom contient `’` ou `é`. **Correction :** les captures de `settings/` sont renommées `capture_2026-10-07_142714.png` et `capture_2026-10-07_142801.png`.
3. **Branche `rl` créée** : les essais du RL dans le jeu s'y feront, et `main` garde la version qui conduit à coup sûr. On fusionnera dans `main` quand l'agent RL conduira mieux que le modèle supervisé.
4. **Création de cet historique** (`HISTORIQUE.md`).
5. **Projet renommé** `draiver` (au lieu de `drAIver2`).

**Points de vigilance sur le RL, à vérifier dans le jeu :**

- le bouton de respawn (Triangle / Y, non confirmé) ;
- les zones de détection de la route et des barrières, calées sur une seule capture ;
- la mesure de vitesse par flux optique, qui sature vers 70 km/h dans le simulateur ;
- l'équilibre des récompenses ;
- le choix du « meilleur modèle », fait sur une seule collecte d'environ 1 minute.

---

### Étape 10 : constat, le dataset mélange deux cadrages

**Date :** 19/12/2026

**Constat :** `recorder.py`, `main.py` et `rl/windows_io.py` capturaient **tout l'écran**, puis coupaient le haut de l'image pour revenir en 16:9. Or le dataset a été enregistré sur deux PC dont les écrans n'ont pas le même format :

| Données | PC | Écran | Ce que faisait le code |
|---|---|---|---|
| 8 sessions de conduite normale | Portable | 1280 × 800 (16:10) | Coupe 10 % en haut |
| 128 clips de récupération | PC fixe (RTX 3060 Ti) | 1920 × 1080 (16:9) | Ne coupe rien |
| 80 clips lignes de bord | Portable | 1280 × 800 (16:10) | Coupe 10 % en haut |

Le jeu ne cadre pas la scène de la même façon selon le format de l'écran : entre les deux, **le capot est décalé d'environ 5 % de la hauteur de l'image**. Le modèle supervisé `model.pth` a donc appris sur des images au cadrage légèrement différent selon leur origine.

**Pourquoi c'est un problème :** le modèle doit s'adapter à deux cadrages au lieu d'un, et la bande gardée par `processing.py` (ciel et capot retirés) ne tombe pas exactement au même endroit. Pour le RL, les zones de détection de la route et des barrières ont été calées sur une seule capture du portable en 16:10.

**Décision :** capturer désormais une **fenêtre de jeu de taille fixe**, identique sur tous les PC (étape 11). Pour un projet entièrement propre, il faudrait réenregistrer le dataset supervisé dans cette fenêtre et réentraîner ; ce n'est pas fait pour l'instant, on le fera si le RL a du mal au départ.

---

### Étape 11 : fenêtre de jeu fixe en 1280 × 720 et respawn par la touche R

**Date :** 19/12/2026

**Ce qui a été fait :**

1. **`lancer_jeu.py`** : lance Slow Roads par Steam s'il n'est pas ouvert (c'est la version Steam qui est utilisée, une application Electron, c'est-à-dire un navigateur Chromium embarqué). Le jeu démarre en plein écran : le script appuie sur **F11** pour le passer en fenêtré (seulement si le jeu a la main), puis place la fenêtre pour que sa **zone de jeu fasse exactement 1280 × 720, coin haut-gauche en (320, 180)**, centrée sur un écran 1920 × 1080. Il s'arrête avec une erreur s'il n'y arrive pas.
2. **`fenetre_jeu.py`** : module commun qui retrouve la fenêtre de `slowroads.exe`, mesure sa zone de jeu (l'intérieur, sans barre de titre ni bords), la place, et fournit **la capture commune `CaptureJeu`**. Le programme se déclare « DPI-aware », pour que 1280 × 720 corresponde à de vrais pixels même avec une mise à l'échelle de Windows différente de 100 %.
3. **`recorder.py`, `main.py` et `rl/windows_io.py` (`ScreenGrabber`) utilisent tous `CaptureJeu`** : ils capturent la zone de jeu seule, directement en 16:9, au lieu de l'écran entier coupé en haut. Ils refusent de démarrer si la zone ne fait pas 1280 × 720, et s'arrêtent si la fenêtre est redimensionnée en cours de route.
4. **Respawn :** dans Slow Roads (Steam), c'est la **touche R du clavier** (vérifié par Nathan). Le réglage par défaut du RL (`EnvConfig.respawn_mode` dans `rl/config.py`) passe de la manette à la touche R ; le code savait déjà envoyer une touche.

**Pourquoi :** avoir exactement le même cadrage pour l'enregistrement, la conduite et l'entraînement RL, quel que soit le PC (leçon des étapes 3 et 10).

**Résultat :** sur le PC fixe, la fenêtre est placée du premier coup ; la capture ne contient que la route, sans bord ni barre de titre. Une capture prend environ **12 ms**, largement sous les 66 ms d'une image à 15 images par seconde. Les 20 tests passent toujours.

**Contraintes :** on capture les pixels de l'écran, donc la fenêtre du jeu doit rester **visible** (pas cachée par une autre fenêtre) ; elle doit aussi **avoir la main** pour recevoir la manette virtuelle et la touche R. Windows refuse qu'un script lancé depuis VS Code donne lui-même la main au jeu : il faut cliquer dessus.

**Décision / suite :** revérifier les zones de détection du RL avec `debug_vision.py` dans cette fenêtre, puis recalibrer (`calibrate.py`).

---

### Étape 12 : premiers essais dans le jeu, vision du RL adaptée à la caméra capot

**Date :** 19/12/2026

**Méthode d'essai :** un script temporaire fait conduire le **modèle supervisé** dans le jeu (manette virtuelle, accélérateur 0,4), enregistre ce que la vision du RL détecte sur chaque image, puis force une sortie de route (braquage à droite) et appuie sur R. Personne ne conduit : on regarde ensuite les images annotées.

**Problèmes trouvés au premier essai :**

1. **La voiture ne bougeait pas** : les commandes de la manette virtuelle n'étaient pas assignées dans la version Steam. Nathan les a assignées ; il faut parfois resélectionner la manette dans le jeu.
2. **Mauvaise caméra :** les zones de la vision RL avaient été calées sur la capture de `settings/` prise en **caméra de poursuite** (voiture vue de derrière), alors que le dataset et le modèle supervisé utilisent la **caméra capot**. Résultat : « hors route » sur 100 % des images alors que la voiture était sur la chaussée (une zone « roue » tombait dans l'herbe), et le capot blanc compté comme une ligne de route.
3. **Barrières :** la détection ne reconnaît que le bois brun ; elle réagit aux buissons et aux arbres, mais pas aux glissières en métal gris. Le jeu a plusieurs types de barrières (bois, métal, passages en forêt).
4. **La touche R n'avait aucun effet :** la touche simulée n'avait pas de code « physique » (scancode), or les jeux web identifient les touches par ce code.

**Ce qui a été fait :**

- **Géométrie de la vue capot mesurée** sur environ 200 images du jeu : capot à partir de 0,767 de la hauteur au centre (plus bas sur les côtés), horizon à 0,50 (au lieu de 0,32).
- **`rl/config.py` / `rl/vision.py`** : la zone « voiture » devient la **zone du capot** (exclue de la route et de la mesure de vitesse) ; les zones « à côté des roues » sont placées sur la chaussée juste devant le capot, en x = 0,37–0,42 et 0,58–0,63, et **renommées `path_left` / `path_right`** (« zones de passage ») : les roues ne sont pas visibles en vue capot, ces zones regardent la route là où passeront les côtés de la voiture ; zone de mesure de la vitesse et horizon recalés.
- **Barrières désactivées** (`VisionConfig.barrier_enabled = False`), décision de Nathan. Le masque reste affiché par `debug_vision.py`. **Risque signalé par Nathan :** que l'IA apprenne à s'appuyer sur les barrières pour rester sur la route. Garde-fou existant : la récompense de vitesse est multipliée par la position sur la route, donc frotter une barrière (au bord et ralenti) ne rapporte rien. À surveiller pendant les premiers entraînements ; sinon, ajouter une punition pour les chocs (chute brutale de vitesse).
- **Respawn :** la touche R est envoyée avec son scancode (`press_key` dans `rl/windows_io.py`).
- **Simulateur** (`rl/sim.py`) passé en vue capot avec la même géométrie ; **tests** adaptés, avec une nouvelle capture de référence en vue capot : `settings/capture_capot_2026-12-19_1280x720.png`. Les 20 tests passent.

**Résultat :**

| Vérification | Anciennes zones | Nouvelles zones |
|---|---|---|
| 128 clips de récupération du 02/11, début du clip (voiture au bord ou dans l'herbe) : « hors route » | 100 % | 100 % |
| Mêmes clips, fin du clip (voiture revenue sur la route) : « hors route » à tort | 16 % | **2 %** |
| Conduite normale dans le jeu : « hors route » à tort | 100 % | **1 %** (images isolées) |

Au dernier essai, les « hors route » relevés pendant la conduite correspondaient à de **vraies sorties** (départ au bord de la route, puis le modèle supervisé parti dans l'herbe dans un virage). **La touche R replace bien la voiture au milieu de la route.** La vitesse mesurée augmente quand la voiture roule.

**Décision / suite :** calibrer (`calibrate.py`), puis un premier court entraînement RL en surveillant la voiture, en particulier le long des barrières.

---

### Étape 13 : la mesure de vitesse par flux optique échoue dans le vrai jeu

**Date :** 20/12/2026

**Contexte :** Nathan a fait la calibration (`calibrate.py`) et atteint 230 km/h au compteur du jeu, alors que la mesure de vitesse du RL plafonnait vers 70 km/h dans le simulateur.

**Ce qui a été fait :** sur une carte en ligne droite, un script maintient l'accélérateur 75 s (flèche du haut), puis freine 10 s, en enregistrant les 1 265 images. Le compteur du jeu (affiché avec la touche U) est lu toutes les 5 s : 0 → 87 → 128 → 146 → 164 → 188 → 190 km/h, puis 167 à 185 km/h selon le relief. La mesure par flux optique est ensuite rejouée sur ces images avec 7 réglages (hauteur de la bande de sol, résolution).

**Résultat :** **échec**, quel que soit le réglage. La corrélation avec le compteur reste entre 0,38 et 0,65 ; certaines mesures sont même négatives (réglage d'origine : 1,42 à l'arrêt, 0,10 à 128 km/h). Cause : à 15 images/s, la voiture avance de 1,6 m entre deux images à 87 km/h et de 3,5 m à 190 km/h ; le sol se déplace trop pour être suivi et le flux s'accroche à de mauvais motifs. La voiture atteint 87 km/h en 5 s : toute la conduite réelle se fait dans cette zone. Le simulateur ne le montrait pas, car on n'y roule pas aussi vite. L'échelle de vitesse de `rl_calibration.json` n'a donc pas de sens.

**Autre constat :** au premier essai, le jeu ne lisait pas la manette virtuelle (voiture restée à 0 km/h). Il faut parfois la resélectionner dans le jeu.

**Lire le compteur à l'écran ?** Écarté par Nathan : le projet vise la conduite par vision par ordinateur, la vitesse doit venir de l'image de la route, pas d'un affichage propre au jeu.

**Essai : capturer plus vite.** Même accélération (0 → 184 km/h), capture aussi rapide que possible : **82 images/s**, sans image en double (le jeu s'affiche au moins aussi vite). Mesure rejouée à 82, 41, 27 et 16 images/s :

| Meilleur réglage (bande 0,55–0,65, pleine résolution) | 16 img/s | 27 img/s | 41 img/s | 82 img/s |
|---|---|---|---|---|
| Corrélation avec le compteur | 0,26 | 0,28 | 0,39 | **0,79** |

À 82 images/s, la mesure moyenne par tranche de vitesse réelle vaut 1,2 (arrêt), 8,3 (5–60 km/h), 22,1 (60–110), 31,6 (110–145), **20,9 (145–170)**, 33,9 (170–190). La cadence aide nettement, mais la mesure dépend encore du paysage (texture de l'herbe, relief qui déplace l'horizon) : elle n'est pas toujours croissante avec la vitesse, donc pas encore utilisable comme récompense.

**Essai : vue de dessus (odométrie visuelle).** Idée : redresser la route juste devant la voiture comme vue d'en haut (un pixel = une distance fixe au sol), puis mesurer de combien elle glisse entre deux images, comme une souris optique. Proposition de Nathan : utiliser la **caméra « plaque d'immatriculation »**, plus basse, qui montre la route de plus près (le modèle supervisé y conduit correctement d'après son essai). Nouvelle accélération en ligne droite (0 → 190 km/h), à 81 images/s, bas de l'image en pleine résolution.

- **Obstacle n° 1 :** l'asphalte de Slow Roads n'a qu'un grain très fin, et une partie de ce grain est **fixe par rapport à l'écran** (effet de rendu du jeu) : la comparaison de deux images trouve un décalage nul, même à 66 km/h.
- **Parade :** soustraire ce qui reste fixe à l'écran (moyenne des images récentes) et interdire le décalage nul. Quand la mesure accroche, elle est cohérente (à 175 km/h, même défilement de 4,2–4,4 px/ms en comparant des images espacées de 1, 2 ou 3 captures ; ressemblance 0,86–0,98).
- **Reste :** elle décroche encore par moments (les lignes blanches continues la trompent), et l'échelle n'est pas encore proportionnelle à la vitesse (trapèze placé à la main, voiture pas centrée).

**Décision / suite :** piste prometteuse mais pas encore fiable ; elle demande encore du travail (masquer les lignes, placer le trapèze automatiquement, tester en virage).

**Recentrage sur la plage utile.** Nathan fait remarquer que sur la carte d'entraînement (le plus de virages possible), on dépasse rarement 140 km/h : à la manette, il n'a atteint 170 km/h qu'une fois, et s'est crashé. La mesure doit donc être juste entre 0 et environ 145 km/h, pas jusqu'à 190. En reprenant les données de l'essai à 82 images/s (vue capot) dans cette plage seulement (26 s) :

| Réglage | Images/s | Corrélation | Erreur moyenne |
|---|---|---|---|
| Actuel (bande 0,56–0,765, demi-résolution) | 16 | négative | 73 km/h |
| Bande 0,55–0,65, pleine résolution | 41 | 0,19 | 49 km/h |
| **Bande 0,55–0,65, pleine résolution** | **82** | **0,95** | **10 km/h** |

Avec ce dernier réglage, vitesse estimée par tranche réelle : 5 (arrêt), 18 (3–30 km/h), 49 (30–60), 78 (60–90), 109 (90–115), 134 (115–145). **Le flux optique actuel suffit dans la plage utile, à condition de capturer environ 80 images/s.** La caméra capot peut être gardée.

**Décision / suite :** mesurer la vitesse en tâche de fond à environ 80 images/s (l'IA continue de décider 15 fois par seconde), puis valider sur la carte à virages.

### Étape 14 : compteur de vitesse par vision en tâche de fond, nouvelle calibration

**Date :** 20/12/2026 · **Auteur :** Nathan (avec Claude)

**Ce qui a été fait :**
- **`SpeedEstimator`** (`rl/vision.py`) : la mesure de vitesse sort de `RoadAnalyzer` dans sa propre classe. Réglages de l'étape 13 : bande 0,55–0,65 en pleine résolution d'analyse (320 × 180), avec 60 lignes de marge autour (avec 12, l'erreur montait à 24 km/h), capot retiré, médiane des mesures sur les 0,2 dernières secondes.
- **`SpeedMeter`** (`rl/windows_io.py`) : deux fils en tâche de fond. L'un capture la fenêtre du jeu le plus vite possible ; l'autre calcule la vitesse sur chaque image. `ScreenGrabber` s'appuie dessus : l'IA décide toujours 15 fois par seconde, reçoit la dernière image et lit la dernière vitesse mesurée.
- **`calibrate.py`** : la phase « à fond » est remplacée par deux phases à vitesse stable (environ 50 et environ 100 km/h). Après chacune, on tape la vitesse lue au compteur du jeu. Le script en déduit l'échelle unités ↔ km/h (`units_per_kmh`) et vérifie que les deux phases donnent la même échelle. **Le compteur ne sert qu'à ce réglage, jamais pendant la conduite.** L'objectif de vitesse de la récompense (`speed_ref`) correspond maintenant à 130 km/h.
- Un ancien `rl_calibration.json` (sans `speed_ref_kmh`) est considéré comme non calibré : il faut refaire `calibrate.py`.
- `debug_vision.py` affiche la vitesse estimée en km/h et la cadence du compteur.
- 4 nouveaux tests : vitesse fournie par le compteur, compteur en tâche de fond sur le simulateur, échelle tirée du compteur, ancien fichier de calibration.

**Résultat :** 24/24 tests. Dans le vrai jeu, le compteur tourne à **82 captures et 82 mesures par seconde**, et il lit 0 voiture arrêtée. Sur les images de la ligne droite (étape 13), corrélation de 0,94 et erreur moyenne de 10 km/h entre 0 et 145 km/h ; le calcul prend 6,4 ms par image.

**Premier essai en direct (après la nouvelle calibration de Nathan) :** sur la ligne droite, le script conduit aux flèches (accélère, roue libre, freine, réaccélère, freine). Il compare la vitesse lue par l'agent au compteur du jeu, lu toutes les 0,5 s (68 points, 0 à 145 km/h) : **corrélation 0,88, erreur moyenne 14 km/h**, sans biais d'ensemble (−1 km/h). Erreur moyenne par tranche : 8 km/h sous 50 km/h, 11 entre 50 et 100, 19 entre 100 et 125, 16 entre 125 et 150. Il y a des creux ponctuels : 62 km/h mesurés pour 121 réels quand une haie et des arbres passent dans la bande de mesure. Constat : la caméra utilisée pendant cet essai n'avait **pas de capot visible** (caméra plus basse), alors que la vision est réglée pour la caméra capot.

**Autre changement :** la fenêtre du jeu est maintenant collée en haut à gauche de l'écran (`fenetre_jeu.POSITION = (0, 32)`), pour que Nathan voie le terminal pendant les essais.

**Même essai avec la caméra capot** (69 points, 0 à 133 km/h) :

| Caméra | Corrélation | Erreur moyenne | 100–125 km/h | Pire écart |
|---|---|---|---|---|
| Plus basse, sans capot | 0,88 | 14 km/h | 19 km/h | 63 km/h |
| **Capot** | **0,94** | **10 km/h** | 13 km/h | 44 km/h |

La caméra capot donne une mesure nettement meilleure, conforme aux images rejouées de l'étape 13. Il reste une légère sous-estimation vers 100–125 km/h (102 mesurés pour 112 réels en moyenne) et des creux ponctuels. `rl_calibration.json` n'a pas changé entre les deux essais (même échelle, fichier du 20/12 à 01:03).

**Décision :** on garde la caméra capot.

**Essai sur la carte à virages (caméra capot, Nathan à la manette, 90 s, compteur du jeu lu toutes les secondes, 52 à 152 km/h) : échec.** Corrélation 0,34 et erreur moyenne de 27 km/h ; la mesure sous-estime nettement au-dessus de 100 km/h (85 mesurés pour 111 réels entre 100 et 125 km/h, 99 pour 135 entre 125 et 150). Il y a aussi de gros écarts ponctuels : 14 km/h mesurés pour 114, 188 pour 152. La ligne droite ne montrait pas ce problème. Causes probables : la bande de mesure est juste sous l'horizon, où la correction de perspective divise par un très petit nombre. Le relief, qui fait monter et descendre toute l'image, y est fortement amplifié, et dans les virages, les arbres et les haies entrent dans la bande.

**Suite :** refaire l'essai en gardant toutes les images (82 par seconde), puis rejouer plusieurs corrections hors du jeu. Exemples : séparer le mouvement dû au relief, identique sur toutes les lignes, de celui dû à la vitesse, qui dépend de la ligne ; ou mesurer plus bas, sur la route juste devant le capot.

**Second essai sur la carte à virages, toutes les images gardées** (90 s, 7 303 images, Nathan à la manette, 67 à 146 km/h, moyenne de 107 km/h). Repère : répondre toujours « 107 km/h » donnerait une erreur moyenne de **14 km/h**. Une mesure utile doit faire mieux.

| Variante rejouée (erreur après la meilleure mise à l'échelle) | Virages | Ligne droite |
|---|---|---|
| Code actuel (bande 0,55–0,65) | 29 km/h | 12 km/h |
| Retirer le roulis (image qui penche dans les virages) | 26 | 15 |
| Retirer le mouvement du décor lointain (tangage) | 23 | 11 |
| Ajuster vitesse + relief sur plusieurs lignes | 23 à 77 | 17 à 55 |
| Retirer ce qui reste fixe à l'écran, bande 0,60–0,70 | **18** | 13 |
| Bandes plus basses (0,62–0,76), avec ou sans ce retrait | 32 à 73 | 25 à 93 |

**Constats :**
- Près de l'horizon, le sol ne défile que de **0,5 à 1,5 pixel par image** (image analysée de 320 × 180). Les bosses, les haies et l'herbe haute y pèsent donc beaucoup.
- Plus bas, le défilement est plus grand, mais la mesure reste fausse, même après avoir retiré le grain fixe de l'asphalte.
- La meilleure variante (18 km/h) fait encore moins bien que de répondre toujours la moyenne. **Le flux optique image par image, tel qu'il est, ne distingue pas 80 de 130 km/h sur la carte à virages.**

**Décision / suite :** voir l'étape 15.

### Étape 15 : mode « toujours à fond », l'IA apprend où freiner

**Date :** 20/12/2026 · **Auteur :** Nathan (idée), Claude (code)

**Idée de Nathan :** en conduite, on est presque toujours sur l'accélérateur, on le lâche quand on freine, et on freine surtout avant les virages. Pourquoi ne pas faire rouler la voiture toujours à fond et laisser l'IA apprendre où freiner ?

**Pourquoi ça débloque le projet :** l'IA n'a pas besoin de connaître sa vitesse pour conduire, puisqu'elle voit les 4 dernières images. La mesure de vitesse ne servait qu'à la récompense, pour dire « va vite ». Si la voiture est à fond dès qu'elle ne freine pas, « aller vite » revient à « freiner le moins possible ». Or le frein est connu exactement : c'est l'IA qui le commande. La mesure de vitesse, peu fiable sur la carte à virages (étape 14), n'entre donc plus dans la récompense. Elle ne sert plus qu'à détecter la voiture arrêtée, ce qu'elle fait bien (elle lit 0 à l'arrêt).

**Ce qui a été fait :**
- **Réseau** (`rl/policy.py`) : en mode « toujours à fond », 2 sorties, direction et frein. La direction part du modèle supervisé ; le frein part presque de zéro (0,01), avec un petit bruit d'exploration (0,05).
- **Pédales** (`rl/env.py`, `action_to_controls`) : frein au-dessus de 0,1, la voiture freine et lâche l'accélérateur ; sinon, accélérateur au maximum autorisé.
- **Accélérateur maximum** (`EnvConfig.max_throttle`, `--max-throttle`) : 0,6 au départ, car le modèle supervisé a appris à tourner à 0,4 et, à fond, il irait bien plus vite que ce qu'il a vu. À monter ensuite à 0,8 puis à 1.
- **Récompense** (`rl/reward.py`) : à chaque image, +1 × position sur la route (0 au bord), −2 × frein, et les mêmes punitions de sortie qu'avant. La vitesse mesurée ne compte plus, et le malus de lenteur disparaît.
- **Journal** : nouvelle colonne `mean_brake` (frein moyen) et nouvelle courbe dans `progress.png`, pour régler l'équilibre. Si l'IA freine tout le temps, le frein ne coûte pas assez ; si elle ne freine jamais et sort dans les virages, il coûte trop.
- L'ancien mode reste disponible avec `train_rl.py --mode vitesse`.
- 3 nouveaux tests (pédales, récompense, entraînement complet sur le simulateur dans ce mode).

**Résultat :** 27/27 tests ; `train_rl.py --sim` tourne de bout en bout dans ce mode. Pas encore essayé dans le vrai jeu.

**Premier entraînement dans le jeu (carte à virages, accélérateur 0,6, manette virtuelle) :** il s'est bloqué après 3 mises à jour sur 5, toutes d'échauffement du critique (l'IA conduit alors comme le modèle supervisé).

| Mise à jour | Récompense par image | Frein moyen | Épisodes (tous finis par une sortie de route) | Durée moyenne d'un épisode |
|---|---|---|---|---|
| 1 | 0,53 | 0,004 | 15 | 68 images (4,5 s) |
| 2 | 0,68 | 0,005 | 9 | 101 images |
| 3 | 0,75 | 0,004 | 7 | 136 images |

**Blocage :** après une sortie, la voiture a été remise sur la route par R, mais la vision l'a jugée « hors route » 3 fois de suite, et l'entraînement s'est mis en pause. Cause : **la route à l'ombre était trop sombre pour la calibration.** Sa couleur correspondait parfaitement, mais sa luminosité (81 à 95) était sous le seuil de 90 calculé par `calibrate.py` : luminosité la plus sombre vue (environ 115, au soleil) moins 25. Une partie des sorties de route du tableau étaient donc probablement fausses.

**Correction :** le seuil devient la moitié de la luminosité la plus sombre vue (`fit_road_color`), car c'est la couleur qui distingue l'herbe de la route. `rl_calibration.json` a été corrigé dans le même sens (`l_min` 90 → 57,5), sans refaire la calibration. Sur l'image du blocage, les deux zones de passage voient maintenant 100 % de route.

**Second entraînement, après la correction (5 mises à jour, sans blocage) :**

| Mise à jour | Récompense par image | Frein moyen | Sorties de route | Durée moyenne d'un épisode | Critique (variance expliquée) |
|---|---|---|---|---|---|
| 1 (échauffement) | 0,78 | 0,004 | 6 | 151 images (10 s) | 0,01 |
| 2 (échauffement) | 0,81 | 0,005 | 3 | 250 | −0,03 |
| 3 (échauffement) | 0,87 | 0,004 | 3 | 215 | 0,04 |
| 4 (l'IA apprend) | 0,81 | 0,004 | 5 | 200 | 0,02 |
| 5 (l'IA apprend) | 0,69 | 0,003 | 9 | 108 | 0,15 |

**Constats :**
- **La correction de la luminosité a marché** : 12 sorties en 3 mises à jour d'échauffement, contre 31 au premier essai, avec la même conduite. Plus aucun respawn refusé.
- **L'IA ne freine jamais** : frein moyen de 0,004, sous le seuil de 0,1. Avec un bruit d'exploration de 0,05, le frein dépasse rarement ce seuil. Elle n'a donc presque jamais l'occasion de découvrir qu'un coup de frein avant un virage évite une sortie.
- **Le critique ne sait pas encore juger les situations** : variance expliquée de 0,15 au mieux (1 = parfait). L'IA apprend donc à partir de jugements encore très bruités. La baisse aux mises à jour 4 et 5 peut venir de là, ou du simple hasard : 2 mises à jour, c'est trop peu pour conclure.

**Réglages retenus :** échauffement du critique de 10 mises à jour (au lieu de 3) et bruit d'exploration du frein de 0,08 (au lieu de 0,05).

**Troisième entraînement (40 mises à jour prévues), arrêté proprement après 6, toutes d'échauffement :** frein moyen de 0,02 (l'exploration fait maintenant freiner un peu) ; 3 à 14 sorties par mise à jour ; récompense par image entre 0,48 et 0,81 selon les portions de route. Le critique n'apprend pas encore : il explique entre 1 et 5 % des écarts de récompense. Session : `rl_runs/run_20261220_022040`, reprenable avec `--resume`.

**Cause de l'arrêt (Nathan, touche Échap) :** l'IA restait coincée dans une **boucle de respawn**. Le respawn pose la voiture sur la voie de gauche. Dans un virage à gauche, le modèle braque comme depuis la voie de droite, et une roue part dans l'herbe. Au bout de 0,7 s, l'épisode s'arrête, R ramène la voiture au même endroit, et tout recommence. Couper l'épisode aussi vite empêchait aussi l'IA d'apprendre à se rattraper.

**Changements :**
- **Sortie de route en deux niveaux** : une roue dans l'herbe reste punie à chaque image, mais l'épisode ne s'arrête qu'après ~1,5 s ; les deux côtés dans l'herbe l'arrêtent après ~0,7 s.
- **2 s de répit après chaque respawn** : pas de fin d'épisode pour sortie de route pendant ce temps, les punitions par image restant.
- **Garde-fou anti-boucle** : après 3 épisodes de suite de moins de 3 s, l'entraînement se met en pause et demande d'avancer la voiture avec les flèches.
- 28/28 tests, dont un pour le garde-fou.

**Reprise (mises à jour 7 à 28, arrêt par une erreur à la 29) :**

| Phase | Récompense par image | Sorties par mise à jour | Durée moyenne d'un épisode | Frein moyen | Critique (variance expliquée) |
|---|---|---|---|---|---|
| 7–10 (échauffement) | 0,65 | 2,3 | 478 images (32 s) | 0,019 | 0,01 |
| 11–19 (l'IA apprend) | 0,72 | 1,8 | 478 | 0,018 | 0,04 |
| 20–28 (l'IA apprend) | 0,72 | 1,9 | 521 | 0,019 | 0,09 |

- **Les nouvelles règles marchent** : environ 2 sorties par mise à jour au lieu de 3 à 14, des épisodes de plus de 30 s, et plus aucune boucle de respawn. La baisse vient surtout des règles (on laisse l'IA se rattraper), pas encore de l'apprentissage.
- **L'apprentissage reste faible** : la récompense passe de 0,65 à 0,72 (+10 %), mais elle varie de 0,62 à 0,82 d'une mise à jour à l'autre selon la route. L'IA ne s'est pas mise à freiner : le frein moyen de 0,02 ne vient que de l'exploration. Le critique progresse lentement (0,01 → 0,09). Meilleur modèle : mise à jour 24 (`model_rl.pth`, récompense 0,82).
- **Arrêt** : après la mise à jour 28, un respawn a été refusé et l'entraînement s'est mis en pause. À la reprise, la capture d'écran a échoué (`BitBlt`). C'est typique d'un écran éteint ou verrouillé par la mise en veille de Windows pendant la pause.

**Décision / suite :** `train_rl.py` et `play_rl.py` demandent maintenant à Windows de garder l'écran allumé (`windows_io.keep_awake`). Prochaine étape : Nathan regarde conduire `model_rl.pth` avec `play_rl.py`. Si le modèle ne s'est pas abîmé, on accélérera l'apprentissage de l'acteur.

**Essai de `model_rl.pth` avec `play_rl.py` (Nathan) :** l'IA reste sur sa voie, se rattrape sur les petites sorties, ne zigzague pas et ne coupe pas les virages. Le modèle ne s'est donc pas abîmé. Mais à 0,6 d'accélérateur, elle sort encore assez souvent dans les virages, faute de freiner.

**Pourquoi elle n'apprend pas à freiner :** l'exploration ne produisait que des coups de frein d'une image (1/15 s), trop courts pour ralentir la voiture. Le frein coûtait donc des points sans jamais éviter de sortie.

**Nouveaux réglages :**
- **Freinages d'exploration tenus** : le hasard ajouté au frein est gardé en moyenne 8 images (~0,5 s). Voir `trainer.ExplorationNoise` et `PPOConfig.brake_noise_hold_frames`.
- **Frein moins cher** : `brake_weight` passe de 2 à 0,5. Freiner 1 s coûte alors 7,5 points, moins qu'une sortie (10 points, plus toute la conduite perdue ensuite).
- **Apprentissage de l'acteur plus rapide** : taux de 3e-5 à 1e-4. À la reprise d'une session, ce sont les taux du réglage actuel qui s'appliquent, pas ceux de la sauvegarde.
- 29/29 tests.

**Suite :** reprise de la session à la mise à jour 28, jusqu'à 70.

**Reprise ratée (0 image) :** `play_rl.py` tournait encore. Il pilotait lui aussi une manette virtuelle, et son Entrée (IA on/off) a mis l'entraînement en pause, car les deux programmes lisent le clavier de tout le PC. À retenir : un seul programme qui pilote le jeu à la fois.

**Fenêtre de suivi en direct (demande de Nathan, `rl/dashboard.py`) :** une fenêtre à droite du jeu montre, à chaque image :
- les commandes envoyées à la manette (direction, accélérateur, frein) ;
- les points de l'image, détaillés, et le total de l'épisode, avec la raison de la fin du précédent ;
- la part de route vue dans les zones de passage gauche et droite ;
- une courbe des points des 10 dernières secondes.

Elle s'ouvre avec `train_rl.py` et `play_rl.py` (qui calcule les points comme à l'entraînement, pour information) ; `--sans-suivi` la désactive. Le texte est dessiné avec Pillow pour avoir les accents, en environ 15 ms par image, dans un budget de 66 ms.

**Session `run_20261220_104143` (mises à jour 29 à 62) :**
- **31–34 : la meilleure passe**, avec 0 ou 1 sortie par mise à jour, une récompense jusqu'à 0,92 et un critique qui explique jusqu'à 52 % des écarts.
- **35–55 : variable**, 1 à 6 sorties, plusieurs respawns refusés et une voiture coincée.
- **56–62 : faussées.** La voiture était bloquée sur un pont (le modèle supervisé ne sait pas avancer sur les ponts) : vitesse nulle, une dizaine de fins « voiture arrêtée » par mise à jour. Mais le bonus « sur la route » restait donné à l'arrêt, donc la récompense montait à 0,94 : `model_rl.pth` a été écrasé par ces faux « meilleurs » modèles (mises à jour 56 et 61).
- L'IA ne freine toujours pas d'elle-même (frein moyen 0,01–0,02).

**Corrections :**
- **Pas de points sans mouvement** : le bonus « sur la route » n'est donné que si la vitesse mesurée dépasse `stuck_speed`. La mesure de vitesse n'est pas fiable en km/h, mais elle l'est pour distinguer « arrêtée » de « roule ».
- **Déblocage automatique (idée de Nathan)** : quand la voiture est coincée au même endroit, on coupe l'IA et on roule tout droit à fond pendant 15 s (`DrivingEnv.unstick`, `EnvConfig.unstick_seconds`), puis on reprend. La voiture peut finir dans l'herbe : la vision le détecte et l'épisode suivant commence normalement. Déclencheurs : 3 épisodes de suite de moins de 3 s, 3 fins « voiture arrêtée » de suite, ou un respawn refusé. La pause humaine ne reste qu'en dernier recours, si le respawn échoue encore après le déblocage.
- **Une copie de l'IA à chaque mise à jour** (`rl_runs/<session>/policy_XXX.pth`), pour pouvoir revenir à n'importe quel moment, et option `--reset-best` pour oublier un meilleur score faux à la reprise.
- 32/32 tests.

**Suite :** reprise à la mise à jour 62 avec `--reset-best`, jusqu'à 100.

**Session `run_20261220_113902` (mises à jour 63 à 100, 38 912 images) :**
- **Le déblocage automatique marche** : 7 déblocages (sortie du pont, respawn refusé, boucles de respawn), la session est allée au bout sans intervention, à part une pause au tout début.
- **Le critique apprend enfin** : il explique 30 à 49 % des écarts de récompense en fin de session, contre 10 % au début.
- **La conduite ne progresse pas** : récompense par image autour de 0,65 en moyenne sur 81–100, environ 3 sorties par mise à jour, comme avant. Les mises à jour 71–72 ont été très mauvaises (12 à 18 sorties, vitesse presque nulle : voiture sans doute restée dans l'herbe après un déblocage).
- **L'IA ne freine toujours pas** (frein moyen 0,01–0,03). Cause trouvée : l'exploration du frein est trop faible. Le frein moyen vaut 0,01 et le hasard a un écart-type de 0,08, donc il ne dépasse le seuil de 0,1 que sur environ 13 % des images, et seulement avec des freinages légers (0,1 à 0,25). L'IA n'essaie jamais un vrai freinage avant un virage, donc elle ne peut pas découvrir que ça évite la sortie.
- Meilleur modèle : mise à jour 85 (récompense 0,82), dans `model_rl.pth` ; une copie de l'IA par mise à jour dans le dossier de la session.

### Étape 16 : bilan du premier RL et préparation d'un nouveau départ

**Date :** 22/12/2026 · **Auteur :** Nathan (observations, décisions), Claude (analyse, code)

**Observations de Nathan pendant l'entraînement :**
- sorties surtout dans les virages serrés qui suivent une ligne droite ;
- conduite plus erratique dans les forêts (ombres) ;
- modèle perdu sur les ponts, rares dans le dataset ;
- touche R trop rapide, alors que le modèle supervisé sait revenir sur la route.

**Essai du modèle supervisé seul (`main.py`, accélérateur 0,4, fenêtre fixe), par Nathan :** il tourne très bien. La fenêtre de 1280 × 720 ne le gêne donc pas.

**Analyse :**
- Le délai avant respawn était trop court : dans les 208 clips de récupération, le retour prend 1,9 s en médiane et 2,8 s ou plus pour un clip sur dix, contre 0,7 s (deux côtés dans l'herbe) ou 1,5 s (un côté) accordés à l'IA.
- R est aussi envoyé sans sortie de route : après chaque mise à jour et après 1 000 images.
- Le frein de départ (0,01) est au bord de la sigmoïde, où la correction transmise au réseau est environ 25 fois plus faible qu'au milieu : cause probable, en plus de l'exploration trop légère, du frein jamais appris.
- Ombres : sur la session de test, erreur de 0,039 à 0,041 sur les 25 % d'images les plus sombres, 0,024 à 0,031 sur les moyennes, mais 0,041 aussi sur les plus claires. Pas concluant.

**Décision :** repartir de zéro pour le RL (depuis le modèle supervisé), car une partie de l'apprentissage a été faussée (points gagnés à l'arrêt, règles changées en route). Les anciennes sessions sont gardées. Plan : revoir les zones de vision ; enregistrer des clips (ponts, forêts, virages serrés) et réentraîner le supervisé ; corriger le frein et le choix du meilleur modèle ; figer les règles ; relancer.

**Ce qui a été fait :**
- **Fin d'épisode après ~4 s hors route** (60 images), avec un ou deux côtés dans l'herbe. La punition par image reste.
- **`debug_vision.py`** : affichage à droite du jeu, cadre jaune montrant la bande vue par le réseau, touche F8 pour enregistrer une image brute et une image annotée dans `captures_vision/` (hors git).
- 32/32 tests. Le nouveau délai n'a pas encore été essayé dans le jeu.
- **Protection si une fenêtre recouvre le jeu** (la capture copie l'écran : l'IA verrait l'autre fenêtre). À chaque image, on demande à Windows quelle fenêtre se trouve sous 144 points de la zone de jeu (`fenetre_jeu.fenetre_par_dessus`). Si le jeu est recouvert, l'entraînement relâche les commandes, jette la collecte en cours et reprend seul quand le jeu est de nouveau visible et au premier plan. 34/34 tests.

- **Zones revues sur 16 captures de Nathan** (forêt, glissières, clôtures en bois, muret ; pas de pont trouvé en plus de 20 min) :
  - à l'ombre des forêts, la route est bien reconnue (89 à 100 % dans les deux zones) : les sorties y viennent plutôt de la conduite ;
  - contre une glissière, le métal gris était pris pour de la route, et la voiture jugée « sur la route » ;
  - la détection des barrières par couleur confondait le bois avec les arbres et l'herbe à l'ombre.
- **Correction** (`vision.keep_widest_run`) : sur chaque ligne de l'image, seul le plus large morceau gris compte comme route. Les 5 captures contre une barrière sont maintenant toutes « hors route » (4 sur 5 avant), les 11 autres restent « sur la route ». Sur le dataset, « hors route » passe de 3,4 à 3,5 % en conduite normale et de 1,0 à 1,4 % en fin de clip de récupération.
- **Détection des barrières supprimée** : toucher une barrière compte comme une sortie de route. Les deux zones de passage n'ont pas bougé. Deux captures servent de tests (`settings/capture_contre_*.png`). 36/36 tests.

**Reste à vérifier :** les ponts, une seule roue dans l'herbe, les virages très serrés.

**Préparation des nouveaux clips :**
- **`recorder.py`** : catégorie choisie au lancement (`recuperation`, `foret`, `pont`), un dossier par catégorie, clip arrêté avec un bip d'alerte si une fenêtre recouvre le jeu.
- **`train.py`** : part de chaque catégorie réglable (25 % récupération, 10 % forêt, 5 % pont, le reste en conduite normale), clips gardés pour le test dans chacune, comparaison ancien / nouveau modèle à la fin. Sans nouveaux clips, séparations et poids sont identiques à avant (vérifié).
- **Pas de catégorie « virages serrés »** (Nathan) : le dataset en contient déjà, et le modèle les passe à 0,4. Les sorties venaient surtout de la vitesse à 0,6.

**Constat sur le frein :** les 8 sessions de conduite contiennent 792 freinages (frein > 0,1 sur 16 % des images, 0,88 en moyenne environ quand on freine). Ces valeurs ne servent pas encore. Piste : les utiliser pour que l'IA sache déjà freiner au début du RL.

**Essai : prédire nos freinages à partir de l'image** (hors du dépôt, sessions `152111` et `162035` gardées pour le test, une à la fois). AUC : 0,5 = hasard, 1 = parfait.

| Réseau parti de `model.pth`, 10 passages | AUC toutes images | AUC juste avant l'appui | Freinages annoncés | Fausses alertes |
|---|---|---|---|---|
| 1 image | 0,71 à 0,73 | 0,59 à 0,64 | 29 à 40 % | 22 à 24 % |
| 4 images sur 0,2 s (comme le RL) | 0,67 à 0,71 | 0,58 à 0,63 | 33 à 37 % | 19 à 27 % |
| 4 images sur 0,6 s | 0,69 à 0,75 | 0,65 à 0,66 | 41 à 44 % | 22 % |

- Il y a un signal, mais trop faible pour freiner à notre place : plus de la moitié des freinages manqués, et une fausse alerte sur cinq moments calmes. Contrôle : le même code prédit « tourne à droite » avec une AUC de 0,93.
- Partis de zéro avec 30 passages, les réseaux donnent des résultats proches, mais instables avec 4 images (un réseau effondré). Un seul tirage au sort par réglage : les petits écarts du tableau ne prouvent rien.
- **Nos freinages sont courts et forts** : 0,6 s en médiane, presque toujours sans gaz, un toutes les 3,7 s environ. L'exploration du RL, elle, n'essayait que des freinages légers (0,1 à 0,25).

**Conclusion :** ne pas compter sur l'imitation seule pour le frein. S'inspirer plutôt de la forme de nos freinages (courts et forts) pour l'exploration du RL.

**Frein « fort ou rien » pour le RL :** à chaque image, le réseau donne une chance de freiner (1,5 % au départ) et on tire au sort ; un freinage est tenu à 0,9 pendant 8 images (~0,5 s). Il remplace le frein progressif.

**Mini-jeu d'essai** (hors du dépôt) : un signal apparaît dans l'image une seconde avant un « virage », et il faut freiner vraiment pour ne pas sortir. Vraie boucle d'entraînement, environ 15 virages par mise à jour.

| Version | Virages réussis au départ | Après environ 25 mises à jour | Chance de freiner par image : virage / ligne droite |
|---|---|---|---|
| Ancien frein progressif | 0 sur 17 | 0 sur 17 | (force) 0,010 / 0,010 : rien appris |
| Fort ou rien, même vitesse d'apprentissage que la direction (arrêté à 10) | 3 sur 16, 4 sur 17 | 4 sur 16, 5 sur 16 | 1,5 % / 1,5 % : rien appris |
| **Fort ou rien, avec sa propre tête, 10 fois plus rapide** (2 essais) | 1 sur 16, 1 sur 17 | **14 sur 14, 17 sur 17** | **44 à 54 % / 0,1 à 0,4 %** |

- Deux causes au frein jamais appris : des freinages trop faibles, et un apprentissage bien trop lent pour une sortie partie de zéro.
- Les anciens modèles RL ne sont plus compatibles (refusés avec un message clair) ; on repart de zéro de toute façon. 38/38 tests.
- **Limite :** dans le mini-jeu, le signal est évident et la direction ne compte pas. Le vrai jeu sera plus difficile. Rien n'a encore été essayé dans Slow Roads.

**Choix du meilleur modèle :** `model_rl.pth` est maintenant gardé sur la récompense moyenne des 5 dernières mises à jour, au lieu d'une seule. Exemple dans la session 63–100 : la mise à jour 85 avait été choisie pour son score de 0,82, alors que ses voisines faisaient 0,54 à 0,74 ; c'était surtout une portion de route facile. Avec la moyenne, ce serait la 89 (0,70 en moyenne). Le journal et la courbe montrent aussi cette moyenne. 39/39 tests.

**Clips de forêt et modèle candidat :** Nathan a enregistré 13 clips (1 546 images, 1 min 43), vérifiés un par un. Aucun pont trouvé en plus d'une heure de jeu : pas de clips de pont. Deux entraînements identiques, avec et sans les clips de forêt dans les lots :

| Erreur de test (MSE) | Modèle actuel | Réentraîné sans la forêt (témoin) | **Réentraîné avec la forêt** |
|---|---|---|---|
| Conduite normale (5 477 images) | 0,0320 | 0,0305 | 0,0318 |
| Récupération (722 images) | 0,1107 | 0,1113 | 0,1183 |
| Forêt (402 images, 3 clips) | 0,0565 | 0,0600 | **0,0362** |

- Erreur en forêt réduite de 36 %, et le témoin montre que cela vient bien des clips. La récupération est un peu moins bonne (+7 %) : écart à surveiller, peut-être dû au hasard (un seul entraînement par version).
- Le test forêt est petit, et ses clips viennent des mêmes trajets que ceux de l'entraînement.
- Le candidat est `model_foret.pth` (hors git) ; `model.pth` n'a pas changé. `main.py --model` permet de choisir. À comparer dans le jeu avant de remplacer.

**Suite :** enregistrer des clips de forêt (et de ponts si on en trouve), puis réentraîner le modèle supervisé.

### Étape 17 : troisième modèle supervisé, avec des clips de forêt

**Date :** 22/12/2026 · **Auteur :** Nathan (clips, essais dans le jeu), Claude (entraînement)

**Ce qui a été fait :** le modèle réentraîné avec les 13 clips de forêt (chiffres et témoin à l'étape 16) devient `model.pth`. L'ancien est gardé sous `model_v2.pth` / `loss_v2.png`.

**Pourquoi :** la conduite était plus erratique en forêt.

**Résultat :** comparé dans le jeu par Nathan, le nouveau modèle est meilleur que l'ancien. Sur les images de test, il braque dans le bon sens 98 % du temps en conduite normale, 89 % en récupération et 100 % en forêt.

**Décision / suite :** relancer le RL de zéro depuis ce modèle, avec les règles de l'étape 16, sans plus les changer pendant la session.

**Essai court du RL (5 mises à jour, toutes d'échauffement, session `run_20261222_173604`) :** la chaîne complète tourne dans le vrai jeu.

| Mise à jour | Note (points par image) | Freinages au hasard | Fins d'épisode |
|---|---|---|---|
| 1 | 0,74 | 15 | durée maximale |
| 2 | 0,52 | 13 | 1 sortie |
| 3 | 0,52 | 12 | 1 sortie |
| 4 | 0,41 | 19 | 1 sortie, 1 voiture arrêtée |
| 5 | 0,73 | 12 | durée maximale |

- 3 sorties en 5 mises à jour, contre 2 à 3 *par* mise à jour avant. Cela vient des nouvelles règles et du nouveau modèle supervisé, pas du RL, qui n'a encore rien appris.
- **Note corrigée :** à la limite de durée, les points futurs estimés par le critique étaient ajoutés à la note du journal, donc aussi au choix du meilleur modèle. L'apprentissage lui-même n'était pas touché. Nouvelle colonne `off_road_share` (part du temps hors route). 40/40 tests.
- **Boucle de respawn observée par Nathan** (voiture arrêtée à la mise à jour 4) : le respawn pose toujours la voiture à gauche. Dans un virage à gauche où une barrière commence à gauche, elle braque aussitôt et se bloque contre le début de la barrière, et tout recommence.
- **Protection anti-boucle corrigée :** un épisode compte comme « court » sous 8 s au lieu de 3 (depuis le délai de 4 s hors route, une sortie juste après le respawn n'était plus comptée), et le déblocage appuie d'abord sur R avant de rouler tout droit (sinon la voiture poussait dans la barrière). Les points et l'apprentissage ne changent pas. 42/42 tests, pas encore vu dans le jeu.

### Étape 18 : longue session de RL, l'IA désapprend le frein

**Date :** 22/12/2026 · **Auteur :** Nathan (session, observations), Claude (analyse)

**Ce qui a été fait :** RL de zéro depuis le troisième modèle supervisé, 100 mises à jour, règles inchangées pendant la session (`run_20261222_173604` puis `run_20261222_175411`).

**Observé par Nathan :** la conduite se dégrade petit à petit. L'IA ne freine presque jamais, et jamais au bon endroit. Elle sort souvent, surtout à cause de la vitesse, et parfois elle arrête de tourner en plein virage.

**Journal (moyennes par mise à jour, ~68 s de conduite) :**

| Mises à jour | Note | Freinages | Sorties | Temps hors route |
|---|---|---|---|---|
| 1 à 10 (échauffement) | 0,67 | 14,2 | 0,5 | 9 % (6 à 10 seulement) |
| 11 à 15 | 0,72 | 14,2 | 0 | 10 % |
| 16 à 25 | 0,57 | 8,6 | 0,5 | 18 % |
| 26 à 40 | 0,50 | 4,2 | 0,8 | 22 % |
| 41 à 60 | 0,53 | 3,0 | 1,05 | 21 % |
| 81 à 100 | 0,53 | 2,3 | 1,0 | 21 % |

**Vérification hors du jeu, sur les images de test du supervisé :**

| | Départ | Mise à jour 15 | Mise à jour 100 |
|---|---|---|---|
| Erreur de direction, conduite normale | 0,0318 | 0,0323 | 0,0363 |
| Erreur de direction, forêt | 0,0362 | 0,0383 | 0,0524 |
| Virages marqués où l'IA ne tourne presque pas | 1,8 % | 1,8 % | 2,6 % |
| Chance de freiner, par image | 1,5 % | 0,9 % | 0,2 % |
| ... aux moments où nous freinons | 1,5 % | 0,9 % | 0,2 % |

- **Frein :** l'IA a appris « ne jamais freiner », partout pareil, au lieu de choisir où. Explication probable : un freinage coûte tout de suite environ 3,6 points, alors que la sortie évitée est rare et arrive plus tard. Au hasard, la plupart des freinages tombent en ligne droite et ne rapportent rien.
- **Vitesse :** les sorties augmentent quand les freinages disparaissent. Les freinages au hasard ralentissaient sans doute assez la voiture pour l'aider (corrélation, pas une preuve).
- **Direction :** abîmée surtout à la fin, en forêt. La hausse est trop petite sur ces images pour expliquer à elle seule les virages lâchés vus dans le jeu ; ces images viennent de notre conduite, pas des situations où l'IA se met.
- `model_rl.pth` est la version de la mise à jour 15 : presque le modèle supervisé, avec des freinages au hasard. Ce n'est pas un progrès dû au RL.
- Le mini-jeu de l'étape 16 était trop facile (virage annoncé par un signal évident) : sa réussite ne prédisait pas celle du vrai jeu.

**Décision / suite (avec Nathan) :** ne pas prolonger cette session. Essayer d'abord une règle de vitesse sans apprentissage : `main.py --speed-rule` (`regle_vitesse.py`). Accélérateur à 0,6 en ligne droite, qui baisse jusqu'à 0,3 quand le modèle braque, et un seul coup de frein (0,9 pendant ~0,3 s) par virage serré. Limite : elle réagit au virage, elle ne l'anticipe pas. Premier essai dans le jeu (Nathan, 5 min) : 28 coups de frein et 11 sorties. Elle servira de référence à battre pour un RL plus simple (direction bloquée, vitesse seule à apprendre).

**Comparaison dans le jeu (Nathan, 5 min par essai, même route) :**

| Essai | Sorties | Virages serrés détectés |
|---|---|---|
| A. Règle avec frein (0,6 en ligne droite) | 11 | 28 |
| B. Même règle sans frein (remarque de Nathan : ne changer qu'une chose à la fois) | 18 | 31 |
| C. Accélérateur fixe à 0,4 | 6 | non mesuré |

- Les sorties arrivent toujours aux mêmes endroits ; A et C en évitent une partie.
- Le frein semble aider (A contre B), mais ne compense pas la vitesse prise en ligne droite (A contre C). Un seul essai de chaque : l'écart entre A et B, ou entre A et C, peut encore être en partie dû au hasard. À 5 min égales, A et B parcourent aussi sans doute plus de route que C.
- Même à 0,4, le modèle supervisé sort 6 fois : la vitesse n'est peut-être pas la seule cause.
- **Essai D, règle avec frein et 0,4 en ligne droite : 2 sorties en 5 min, le meilleur résultat.** Devient le réglage par défaut de `regle_vitesse.py`. Un seul essai : l'écart avec C (6 sorties) reste à confirmer.
- **Explication de Nathan :** le volant n'est pas en cause. Dans nos enregistrements, la voiture ralentit avant de tourner ; le modèle reproduit ce braquage, qui ne suffit plus si elle arrive trop vite. Certaines sorties ont lieu en descente, où la voiture va trop vite quel que soit l'accélérateur.
- **Vérifié dans nos enregistrements** (636 virages serrés, braquage au-dessus de 0,7) : environ 0,4 s avant ce seuil, nous freinons dans 30 % des cas, contre 14 % deux secondes avant, et l'accélérateur moyen passe de 0,64 à 0,44. Nous ralentissons donc avant le virage, alors que la règle ne freine qu'une fois le seuil atteint.
- **Limite restante :** la règle ne connaît pas la vitesse, donc elle ne voit pas qu'une descente fait accélérer la voiture.

**Peut-on prédire le virage qui arrive ? (essai hors du jeu, Claude)** Un réseau de la même forme que `model.pth` apprend, à partir d'une image, notre braquage maintenant et 0,3 / 0,5 / 0,8 / 1 s plus tard. Entraîné deux fois, testé chaque fois sur une session jamais vue (173 virages serrés humains en tout, braquage au-dessus de 0,7).

| À environ 10 alertes par minute | Session du 25/10 15:21 | Session du 25/10 16:20 |
|---|---|---|
| Virages annoncés au moins 0,3 s avant : braquage de `model.pth` | 15 % | 26 % |
| Virages annoncés au moins 0,3 s avant : prédiction à +0,5 s | **42 %** | **39 %** |
| Virages détectés, même tard : `model.pth` / prédiction à +0,5 s | 75 % / 58 % | 75 % / 61 % |
| Fausses alertes par minute : `model.pth` / prédiction à +0,5 s | 1,3 / 1,8 | 1,2 / 1,8 |

- Corrélation avec notre vrai braquage 0,5 s plus tard : 0,79 et 0,77. Viser plus loin (1 s) n'annonce pas plus de virages.
- La règle actuelle (seuil 0,7) n'annonce que 1 à 4 % des virages au moins 0,3 s avant : elle freine presque toujours après.
- La seconde session a servi à entraîner `model.pth`, ce qui l'avantage un peu.
- **Conclusion :** l'image permet d'anticiper une partie des virages, pas tous. À combiner avec le braquage actuel, pas à la place. Mesuré sur nos images de conduite, pas encore dans le jeu ; les descentes ne sont pas traitées.

**Option `--anticipate` :** `train_virage.py` entraîne `model_virage.pth` (même réseau que `model.pth`, réponse : notre braquage 8 images plus tard, corrélation 0,78 sur la session de test). `model.pth` garde la direction. La règle suit le plus fort des deux braquages, actuel ou annoncé, et freine une fois par virage et par côté (seuil annoncé : 0,55).

| Rejoué sur la session de test (67 virages serrés) | Règle actuelle | Avec anticipation |
|---|---|---|
| Coups de frein par minute | 3,5 | 8,5 |
| Virages serrés freinés au moins 0,3 s avant | 1 % | 31 % |
| Virages serrés freinés, en tout | 22 % | 63 % |
| Coups de frein inutiles par minute | 0,2 | 0,8 |
| Accélérateur moyen | 0,35 | 0,33 |

Sans l'option, les coups de frein sont identiques à avant. Le seuil a été choisi sur cette même session : chiffres un peu optimistes. Pas encore essayé dans le jeu. Référence à battre : 2 sorties en 5 min. Nathan a vu lui-même, avec le frein, la voiture passer des endroits où elle sortait sans : l'effet du frein est considéré comme acquis.

**Essai de `--anticipate` dans le jeu (Nathan, 5 min) : 2 sorties**, autant que sans, mais la voiture passe une descente où elle sortait dans tous les autres essais. En revanche, elle s'est arrêtée dans un virage en montée, car elle freinait trop (non compté comme une sortie).

**Relance ajoutée à la règle :** si l'image ne change presque plus pendant 1 s (écart moyen sous 4 sur 255), la voiture accélère à 0,6 sans freiner pendant 2 s. En roulant, l'écart n'est jamais descendu sous 8 dans nos enregistrements ; une image fixe légèrement bruitée donne 1,3. Aucun enregistrement ne montre une vraie voiture arrêtée : à vérifier dans le jeu. La relance répare l'arrêt, elle n'empêche pas de trop ralentir en montée.

**Relance vérifiée dans le jeu par Nathan : elle marche.**

### Étape 19 : préparer un modèle qui estime la vitesse à l'image

**Date :** 22/12/2026 · **Auteur :** Nathan (décision), Claude (code)

**Pourquoi :** la règle de vitesse ne connaît ni la pente ni la vitesse. Elle freine donc trop en montée, et parfois pas assez en descente.

**Ce qui a été fait :** `enregistrer_vitesse.py` enregistre la route à ~80 images/s (en gris, bande de 320 × 52 pixels, au-dessus du compteur) et la vitesse affichée par le jeu, lue 15 fois par seconde par `compteur_jeu.py`. Le compteur ne sert que de réponse pendant l'enregistrement : conforme à la décision de l'étape 13, la vitesse viendra de l'image pendant la conduite.

**Pourquoi un modèle appris, alors que le défilement du sol a échoué (étape 14) :** le calcul du défilement supposait un sol plat et se trompait avec le relief, les haies et les virages. Un modèle entraîné avec la bonne réponse peut apprendre à en tenir compte. Ce n'est pas garanti.

**Résultat :** lecteur testé sur les images du compteur gardées le 20/12 (0 à 184 km/h) : 78 lectures sur 78 justes, vérifiées à l'œil sur une première version ; la version finale refuse en plus environ 5 % des images quand elle hésite. 5 tests. Enregistreur essayé avec un jeu et une manette simulés seulement.

**Repère à battre :** sur la carte à virages, répondre toujours la moyenne donnait 14 km/h d'erreur, et la meilleure mesure par défilement 18 km/h (étape 14).

**Suite :** Nathan enregistre 15 à 20 min, puis entraînement et test sur des sessions jamais vues.

**Enregistrements (Nathan) :** 6 sessions, 26 min, 0 à 173 km/h, 79 images/s. Le lecteur se trompe parfois (« 97 » lu « 7 »), jusqu'à deux ou trois fois de suite : les lectures à plus de 10 km/h de la médiane voisine sont maintenant retirées (`drop_misreadings`). 6 tests.

**Premier entraînement (essai hors du jeu) :** chaque ligne est entraînée sur 5 sessions et testée sur la sixième, jamais vue. Erreur moyenne en km/h, après lissage (médiane de 8 estimations, ~0,5 s) :

| Entrée du modèle | Session de test 22:22 | Session de test 22:27 |
|---|---|---|
| Répondre toujours la moyenne | 34,2 | 23,4 |
| 1 seule image | 32,3 | 24,6 |
| 4 images sur 0,04 s | **6,7** | **4,4** |
| 5 images sur 0,1 s | 6,7 | 4,6 |

- **Réussite :** corrélation de 0,98 avec le compteur. 9 fois sur 10, l'erreur lissée est sous 14 et 10 km/h.
- Une seule image ne donne presque rien : le modèle lit bien le mouvement, il ne devine pas la vitesse d'après le décor.
- Au-dessus de 120 km/h, il sous-estime de 3 à 9 km/h ; près de l'arrêt, il surestime de 4 à 9 km/h.
- Les sessions de test viennent du même soir et du même type de carte. Pas encore essayé en direct dans le jeu.

**Modèle final et option `--target-speed` :**
- `train_vitesse.py` entraîne `model_vitesse.pth` (5 sessions, test sur celle de 22:27) : **3,0 km/h d'erreur moyenne**, 9 fois sur 10 sous 6 km/h, avec le lissage utilisé en conduite. Le réseau prédit un défilement, divisé par la durée réelle entre les images : avec une image sur deux, l'erreur reste à 3,8 km/h.
- `vitesse_visee.py` : 110 km/h en ligne droite, 85 en virage serré (actuel ou annoncé par `model_virage.pth`). Plus lent que la cible, la voiture accélère ; plus rapide, elle lève le pied, puis freine au-delà de 8 km/h d'excès. Si la vitesse est inconnue, l'ancienne règle prend le relais.
- Valeurs de départ tirées des enregistrements : en virage serré, Nathan roule surtout entre 85 et 115 km/h ; 0,45 d'accélérateur tient ~100 km/h ; lever le pied fait perdre ~7 km/h par seconde, freiner à 0,9 environ 30.
- 6 tests, dont une voiture simplifiée en montée et en descente, et le modèle en direct sur un enregistrement rejoué. `main.py` a tourné en entier avec un jeu simulé. **Pas encore essayé dans le vrai jeu.** Référence à battre : 2 sorties en 5 min.

**Premier essai de `--target-speed` dans le jeu (Nathan, 5 min) : 9 sorties**, contre 2 pour `--speed-rule --anticipate`. La voiture va trop vite et freine trop tard, ou pas du tout. Analyse des 303 lignes du terminal :
- **Vitesses visées trop hautes (110 / 85) :** en simulation, elle aborde les virages serrés vers 92 km/h, contre 60 pour la version à 2 sorties. Nathan les prend entre 85 et 115, mais il voit le virage bien plus tôt que l'IA.
- **À-coups :** la vitesse visée varie de plus de 10 km/h en une seconde dans 35 % des cas ; la voiture accélère à 0,8 un tiers du temps, puis doit freiner.
- **Estimations impossibles :** quelques pics d'une seconde (91, 194, 93 km/h), souvent juste avant une chute de vitesse. Cause pas encore connue (peut-être la voiture déjà dans l'herbe).

**Corrections :** 80 km/h en ligne droite et 60 en virage serré ; la vitesse visée remonte de 10 km/h par seconde au plus ; une hausse impossible de l'estimation est limitée ; chaque essai est noté image par image dans `journaux/` (gitignoré), et F9 signale une sortie. À essayer dans le jeu ; ensuite, remonter les vitesses par petits pas.

**Second essai dans le jeu (Nathan, 5,6 min, environ 6,5 km) : aucune sortie.** La voiture passe même la descente qui provoquait 3 à 4 sorties dans certains essais. C'est le meilleur résultat du projet.

| Journal de l'essai | |
|---|---|
| Vitesse moyenne / maximale (99 % du temps en dessous) | 69 / 81 km/h |
| Vitesse dans les virages serrés (braquage au-dessus de 0,6) | 65 km/h |
| Coups de frein | 15 par minute, 8 % du temps |
| Estimations impossibles | aucune |

- Aucun pic de vitesse impossible cette fois, alors que la voiture n'a pas quitté la route : cela va dans le sens de pics dus à l'herbe, sans le prouver.
- Un seul essai. Les vitesses en km/h viennent de l'estimation à l'image, pas du compteur.
- **Suite :** remonter les vitesses visées par petits pas (85 / 65, puis 90 / 70) jusqu'à trouver la limite.

**Troisième essai, 90 / 70 km/h (Nathan, 5,9 min) : 1 sortie**, à 77 km/h de moyenne (75 dans les virages serrés). Dans un virage à gauche pris à ~70 km/h, la direction passe de −0,70 à +0,69 en moins d'une seconde, alors que l'annonce restait à gauche juste avant : `model.pth` a lâché le virage, comme l'a vu Nathan. La vitesse n'est pas la cause évidente. L'estimation monte à 98 km/h juste après, au moment de la sortie : même genre de pic que dans l'essai à 9 sorties.

**Orientation du projet (Nathan) :** rapport à rendre fin janvier 2027. Priorité à un RL qui apprend la vitesse, avec pour but de battre le temps de Nathan sur la même portion. Les autres cartes, la météo et l'heure viendront après.

---

### Étape 20 : RL de vitesse, volant bloqué

**Date :** 22 et 23/12/2026 · **Auteur :** Nathan (avec Claude Code)

**Pourquoi :** le premier RL (étape 18) apprenait la direction et le frein en même temps : il a abîmé l'une et désappris l'autre. La vitesse estimée à l'image (étape 19) permet enfin une récompense claire : la distance parcourue.

**Ce qui a été fait :**

- **Ce que l'IA décide :** environ deux fois par seconde, un écart à la vitesse visée par la règle 80 / 60, de −30 à +30 km/h. La règle choisit ensuite les pédales. `model.pth` garde le volant et n'est jamais modifié.
- **Ce qu'elle voit :** vitesse, volant et virage annoncé sur la dernière seconde, route sous la voiture, et les 100 valeurs internes de `model.pth` et `model_virage.pth`, qui décrivent la route.
- **Récompense :** distance parcourue sur la route, moins 30 à chaque sortie, soit environ 16 s de conduite à 100 km/h.
- **Ce qui compte comme une sortie :** les deux côtés hors route pendant 1 s, ou un seul pendant 2 s. Mesuré sur 53 min de conduite humaine : 3 fausses sorties. La touche R vient après environ 4 s.
- **Fichiers :** `rl/speed_env.py`, `rl/speed_game.py`, `rl/speed_policy.py`, `rl/speed_trainer.py`, `rl/speed_sim.py`, `train_rl_vitesse.py`, `play_rl_vitesse.py`, `tests/test_rl_vitesse.py`.

**Résultat, dans un petit monde simulé seulement** (certains virages y passent plus vite que d'autres pour le même braquage). Test de 4 000 décisions, environ 35 min de conduite :

| | Vitesse moyenne | Sorties par 10 min | Score |
|---|---|---|---|
| Règle seule | 67 km/h | 0 | 0,67 |
| Règle + 9 km/h partout | 73 km/h | 3,9 | 0,62 |
| RL, 3 essais de 160 mises à jour | 75, 79 et 81 km/h | 0,3, 0,6 et 2,5 | 0,74, 0,78 et 0,74 |

- Premier réglage (gamma 0,97) : un essai sur trois faisait moins bien que la règle. Une décision est maintenant jugée sur les ~5 s qui suivent (gamma 0,9).
- L'IA va plus vite que la règle, mais **pas sans aucune sortie** : avec cette récompense, elle accepte d'en faire quelques-unes si elle gagne assez de vitesse.
- Ce monde est inventé : il prouve que le programme apprend, pas que le RL battra la règle dans Slow Roads.

**Premiers essais dans le jeu (nuit du 22 au 23/12/2026), sur 6,5 km, route de graine (seed) `6a461b66` :**

| Qui conduit | Temps | Moyenne | Sorties |
|---|---|---|---|
| Nathan (3 essais) | 3 min 25, 3 min 25, **3 min 20** | 114 à 117 km/h | non noté |
| Règle seule 80 / 60 | **5 min 41** | 69 km/h | 0 |

- Entraînement court (5 mises à jour, 11 min) : la chaîne tourne dans le jeu, une seule image en retard. 63 à 68 km/h et 2 sorties, les deux par la droite. Une seule mise à jour a fait apprendre l'IA : rien à conclure sur ses progrès.
- Limite connue : l'IA ne peut viser que 110 km/h au plus en ligne droite (règle + 30), sous la moyenne de Nathan. Elle peut battre la règle, pas Nathan. Il faudra relever ce plafond si elle s'en approche.
- Ajout d'une fenêtre de suivi en direct (`rl/speed_dashboard.py`), avec les points gagnés et les punitions.

**Longue session (23/12/2026), route de graine `210b05da` :** choisie différente de la route des mesures (`6a461b66`), pour ne pas tester l'IA sur une route apprise. Les mises à jour 1 à 5 viennent de l'essai court, dont la graine n'a pas été notée.

- Arrêt à la mise à jour 11 : la fenêtre du jeu est passée à 1078 pixels de large. **Cause :** connexion avec Moonlight, téléphone en portrait. Le serveur a créé un écran virtuel de 1080 × 1920 et Windows y a réduit la fenêtre. Le programme se met maintenant en pause et replace la fenêtre au lieu de s'arrêter. Mieux vaut quand même ne pas se connecter pendant un entraînement.
- **Plafond +30 (mises à jour 1 à 41) :** l'écart moyen passe de 0 à +26 km/h et la vitesse de 66 à environ 90 km/h, sans hausse nette des sorties (5 en 23 min au début, 4 en 20 min entre les mises à jour 31 et 39). L'IA distingue encore peu les routes : +27 en ligne droite, +24 en virage serré.
- **Plafond relevé à +50 après la mise à jour 41** (idée de Nathan) : 45 % des essais butaient sur +30, donc l'IA ne pouvait plus comparer les vitesses au-dessus. Points et réseau inchangés. Dans les courbes, il faut lire **deux phases**. L'IA d'avant est gardée dans `archives/modeles/model_rl_vitesse_plafond30.pth`.

**Décision / suite :** longue session de 160 mises à jour, puis comparaison avec la règle seule et avec Nathan sur les mêmes 6,5 km.

---

### Étape 21 : rangement du dépôt

**Date :** 23/12/2026 · **Auteur :** Nathan (avec Claude Code)

**Ce qui a été fait :** ce qui ne sert plus à conduire est déplacé dans `archives/`, avec un `LISEZMOI.md` qui explique chaque élément : `simulation.py`, `model_v1.pth`, `model_v2.pth`, leurs courbes, `model_rl.pth`, et le premier RL (`train_rl.py`, `play_rl.py`, `RECAP_RL.txt`). Les étapes précédentes citent ces fichiers à leur ancienne place, à la racine.

**Pourquoi :** alléger la racine sans perdre ce qui servira au rapport.

**Décision / suite :** rien n'est supprimé. Les modules du premier RL restent dans `rl/`, car le RL de vitesse en réutilise une grande partie. La graine de la route de mesure est maintenant notée dans les journaux de `play_rl_vitesse.py`.

---

### Étape 22 : bilan de la première longue session de RL de vitesse

**Date :** 23/12/2026 · **Auteur :** Nathan, avec Claude Code

**Ce qui a été fait :** 160 mises à jour, environ 6 h de conduite sur la route `210b05da`, volant bloqué. Plafond de l'écart à +30 km/h jusqu'à la mise à jour 41, puis +50.

| Mises à jour | Plafond | Score | Vitesse moyenne | Sorties par 10 min | Écart en ligne droite / virage serré |
|---|---|---|---|---|---|
| 1–10 | +30 | 0,62 | 68 km/h | 2,2 | +1 / +1 |
| 11–20 | +30 | 0,71 | 78 km/h | 2,2 | +11 / +10 |
| 21–30 | +30 | 0,82 | 86 km/h | 1,3 | +22 / +18 |
| 31–41 | +30 | 0,82 | 89 km/h | 2,4 | +28 / +25 |
| 42–60 | +50 | 0,79 | 92 km/h | 4,4 | +31 / +28 |
| 61–80 | +50 | 0,86 | 96 km/h | 3,3 | +35 / +33 |
| 81–100 | +50 | 0,74 | 99 km/h | 7,9 | +43 / +40 |
| 101–120 | +50 | 0,81 | 97 km/h | 5,3 | +40 / +36 |
| 121–140 | +50 | 0,81 | 95 km/h | 4,6 | +37 / +34 |
| 141–160 | +50 | 0,83 | 96 km/h | 4,4 | +37 / +35 |

**Résultat :**

- Pendant l'entraînement, la vitesse moyenne passe de 68 à 96 km/h, mais les sorties doublent (2,2 à 4,4 par 10 min).
- Le score ne progresse plus nettement après la mise à jour 30 : la vitesse gagnée est compensée par les sorties.
- L'IA est montée trop haut (mises à jour 81 à 100), puis a ralenti d'elle-même : elle réagit bien aux sorties.
- **Elle a surtout appris de combien relever la règle, pas où ralentir :** 2 à 3 km/h d'écart seulement entre ligne droite et virage serré.
- 89 % des sorties suivent un virage serré dans les 3 s précédentes (62 % des moments de conduite ordinaires), à environ 100 km/h.
- Les chiffres comprennent le hasard ajouté pour explorer. Ils ne remplacent pas les chronos sur `6a461b66`.

**Décision / suite :** chronos sur 6,5 km : règle, RL plafond +30, RL plafond +50. L'IA finale (mise à jour 160) et les courbes sont gardées dans `archives/modeles/`.

**Premier chrono sur `6a461b66`** (23/12, journal `rl_vitesse_20261223_120251.csv`, écart maximal observé +30, donc sans doute l'IA au plafond +30) :

- Environ 4 min 30 en roulant (Nathan a compté 4 min 40), 86 km/h de moyenne, contre 5 min 41 pour la règle. Les 55 premières secondes ne comptent pas : voiture immobile, problème de manette.
- **9 sorties signalées avec F9, seulement 2 détectées par le programme**, contre 0 pour la règle. Les 7 autres étaient brèves : la voiture revenait avant le seuil (1 s des deux côtés, 2 s d'un seul).
- **Même défaut à l'entraînement :** entre les mises à jour 141 et 160, environ 150 passages avec au moins un côté hors route, dont 19 seulement punis. Leur fréquence double entre les mises à jour 1–10 et 141–160 (14 à 33 par 10 min). Une partie peut être fausse, car les zones regardent devant la voiture.
- L'IA a donc appris que mordre brièvement dans l'herbe ne coûte presque rien. À corriger avant tout nouvel entraînement.

### Étape 23 : punir les chocs contre les barrières

**Date :** 23/12/2026 · **Auteur :** Nathan et son groupe, avec Claude Code

**Constat du groupe :** 8 des 9 sorties du chrono étaient des chocs contre une barrière. La barrière renvoie la voiture sur la route, donc la sortie est trop brève pour être comptée. Mordre dans l'herbe sans perdre de vitesse n'est pas un problème, c'est même utile pour gagner du temps.

**Ce qui a été fait :**

- **Détection des chocs** (`rl/speed_shock.py`, idée du groupe) : plus de 10 km/h perdus en ~0,5 s **en plus de ce que le frein explique**, avec un côté hors route dans la dernière seconde (idée de Nathan).
- **Punition selon la vitesse perdue :** de −15 à −40. Sortie longue ou blocage : −30. Herbe brièvement : 0. Un choc suivi d'une sortie n'est pas payé deux fois.
- **Choix tenus ~1 s** au lieu de 0,5 s. `gamma` passe de 0,9 à 0,81 pour garder le même horizon d'environ 5 s.
- Mesures détaillées, une ligne par image, dans les journaux de `play_rl_vitesse.py`.

**Idées du groupe écartées, et pourquoi :**

- Récompenser la durée des accélérations : on paierait le moyen et non le but, et une récompense exponentielle écraserait les punitions.
- Récompenser un freinage avant un gros virage : l'IA pourrait freiner pour rien et toucher le bonus. Le RL relie déjà un choc aux décisions des secondes d'avant.

**Résultat, détection sur les trajets réels** (sans la condition hors route, absente de ces journaux) : 6 des 9 F9 retrouvés, aucune alerte en trop sur ce chrono, une seule pendant les 5 min 41 de la règle. Seuil réglé sur ces mêmes trajets : à vérifier sur un nouveau. Dans les données d'entraînement, la condition hors route retire environ un tiers des alertes au début (mises à jour 1 à 41). Seule, elle ne suffit pas : en virage serré, les zones voient souvent de l'herbe pendant un freinage normal.

**Résultat, en simulation** (3 essais par version, même durée de conduite, barrières ajoutées au petit monde) :

| Version | Vitesse | Vrais chocs par 10 min |
|---|---|---|
| Règle seule | 68 km/h | 0 |
| Anciennes règles | 83 à 84 km/h | 9 à 19 |
| Chocs punis, choix de 0,5 s | 79 à 83 km/h | 1 à 3 |
| Chocs punis, choix de 1 s (retenu) | 78 à 79 km/h | 0,2 à 3 |

L'essentiel du progrès vient de la punition des chocs. En simulation, les choix de 1 s n'apportent pas de gain net ; ils sont gardés pour le vrai jeu, où la voiture réagit en ~0,8 s.

**Vérification dans le jeu** (23/12, `6a461b66`, IA au plafond +30, journal `rl_vitesse_20261223_133805`) : 6,5 km en 4 min 32, 87 km/h, 8 chocs signalés avec F9, 3 sorties longues, aucun R.

- Seuil de 10 km/h, choisi avant ce trajet : 7 des 8 F9 retrouvés, 3 alertes en trop. Sans la condition hors route : 5 en trop.
- Seuil relevé à **12 km/h** : toujours 7 sur 8, une seule alerte en trop, pendant un fort freinage. Le choc manqué est léger.
- Dans l'herbe, la vitesse estimée monte à tort (100 → 137 km/h) juste avant beaucoup de chocs. Le détecteur en tient compte.

**Session arrêtée après 4 mises à jour** (`vitesse_20261223_135407`, encore dans l'échauffement), sur deux remarques de Nathan :

- De petits chocs à basse vitesse n'étaient pas comptés. Le seuil devient **12 % de la vitesse**, entre 7 et 12 km/h. Sur le chrono précédent : toujours 7 F9 sur 8, 2 alertes en trop au lieu d'une. L'effet à basse vitesse reste à vérifier.
- Des chocs et des passages dans l'herbe étaient punis comme des sorties. Une sortie demande maintenant **2 s des deux côtés ou 3 s d'un seul** (avant : 1 s et 2 s).
- F9 marche aussi pendant l'entraînement, et chaque session écrit un journal image par image (`images.csv`).

**Deuxième session arrêtée** (`vitesse_20261223_141827`, échauffement) : 7 chocs comptés en 11 min, alors que Nathan n'en a vu qu'un. Dans l'herbe, la vitesse estimée se trompe dans les deux sens (53 → 83 → 57, 69 → 57 → 71), et le seuil abaissé rendait ces erreurs visibles.

- Le détecteur juge maintenant **tout le passage hors route** : vitesse sur la route avant, moins vitesse sur la route après, moins l'effet des pédales. Une chute brutale doit être confirmée par cette perte (2 km/h ou plus). Une perte de 10 km/h, ou une chute de 18, suffit seule.
- Sur les mêmes trajets : 7 F9 sur 8 et une alerte en trop au chrono ; un seul choc dans la session arrêtée (heure non notée par Nathan, donc à confirmer).
- Le choc est annoncé ~0,5 s après le retour sur la route. Réglé sur ces trajets : à vérifier sur la prochaine session.

**Décision / suite :** repartir de zéro sur `210b05da` ; les anciennes sessions ne peuvent pas être reprises. Référence à battre pour la nouvelle IA : 4 min 32 et 8 chocs.

### Étape 24 : apprendre de la conduite rapide de Nathan

**Date :** 23/12/2026 · **Auteurs :** Nathan et Claude

**Session `vitesse_20261223_143418`** (chocs punis, `210b05da`), arrêtée à la mise à jour 74 sur 80 : de 71 à environ 90 km/h. Le score plafonne dès la mise à jour 30 environ, puis baisse : 0,79 (31 à 40), 0,77 (41 à 52), 0,70 (53 à 74, avec 8,5 chocs comptés par 10 min contre 5,3). L'écart est presque le même en ligne droite (+25,8) et en virage serré (+24,8). Meilleure version gardée : mise à jour 41 (0,82 sur 5 mises à jour).

**Pourquoi l'IA ne relie pas vitesse et virage** (mises à jour 21 à 52, accidents dans les 4 s environ après une décision, en virage serré) : 7,6 % quand le hasard demande moins vite, 8,0 % quand il demande plus vite. Le hasard change chaque seconde : un virage entier n'est presque jamais pris plus lentement. La vitesse réelle compte pourtant : environ 5 % entre 75 et 95 km/h, 8,6 % entre 95 et 105, 35 % au-delà (37 cas seulement).

**Chrono sur `6a461b66`** (F9 = choc vu par Nathan) :

| IA | Temps | Vitesse moyenne | Écart moyen | Chocs F9 | Sorties longues |
|---|---|---|---|---|---|
| Plafond +30, chocs non punis | 4 min 30 | 87 km/h | +27 | 8 | 3 |
| Chocs punis, mise à jour 41 | 4 min 30 | 87 km/h | +25 | 9 | 0 |

- Punir les chocs n'a donc pas réduit leur nombre dans le jeu, contrairement à la simulation. Un seul chrono par IA : 8 ou 9, c'est pareil.
- **Sept chocs sur neuf tombent aux mêmes endroits** que l'autre IA, à environ 100 m près (km 1,6 ; 1,9 ; 3,2 ; 3,3 ; 3,6 ; 4,7 ; 5,0). Souvent, le volant passe d'un côté à l'autre juste avant, vers 80 à 100 km/h.
- Détection : 7 F9 sur 9 (certains à 2 ou 3 s d'écart), 3 alertes en trop. Moins bon que sur le trajet qui a servi au réglage (7 sur 8, une en trop).

**Vitesse dans l'herbe corrigée** (`RoadSpeed`, `rl/speed_shock.py`) : hors route, la vitesse utilisée pour les pédales et les points ne peut plus dépasser celle que les pédales expliquent. Sur les deux chronos, environ 20 % des images freinées venaient de cette erreur. Le détecteur garde la vitesse brute : avec l'autre, il retrouve 11 chocs sur 17 au lieu de 14. Pas encore essayé dans le jeu.

**Idées discutées :**
- DAgger, écarté pour l'instant (Nathan) : reprendre la main une fois dehors n'apprend rien, et un choc est trop rapide pour réagir.
- Clips rapides (Nathan) : les sessions de départ étaient calmes, le volant connaît mal la vitesse.
- Apprendre la vitesse de Nathan à chaque endroit de la route, au lieu du moment où il freine (essai de l'étape 16, trop peu précis). Le RL partirait ensuite de cette vitesse.

**Ce qui a été fait :** `recorder.py rapide` enregistre l'image, la manette et la vitesse estimée (`model_vitesse.pth`). Rond signale une erreur : `train.py` ignore 3 s avant et après. Ces clips pèsent 55 % des lots (25 % prévus au départ). Tests : `tests/test_recorder.py`.

**Clip d'essai `run_20261223_202753` :** 68 s, 1 016 images correctes, 131 km/h en moyenne (estimation peu sûre au-dessus de 120). Le bouton rond reste à vérifier.

**Rouler des deux côtés de la route gêne-t-il le volant ?** (question de Nathan) Place estimée d'après les bords de la route, mesure approximative. En ligne droite dans l'heure de conduite, la voiture est au milieu environ une fois sur deux, et sinon autant à gauche qu'à droite. Sur la session de test, l'erreur de `model.pth` varie peu : 0,031 à gauche, 0,028 au milieu, 0,039 à droite. Ce n'est donc sans doute pas la cause principale.

**Cadrage, rappel de l'étape 10 :** les 8 sessions de conduite normale ont toutes l'ancien cadrage (capot 2 lignes plus haut sur 72, route plus large). Les clips de forêt, les clips rapides et le jeu pendant la conduite ont le nouveau. Effet sur les virages ratés : possible, pas encore mesuré.

**Clips rapides de Nathan :** 7 clips, 37 min, 104 à 131 km/h de moyenne selon le clip, 14 erreurs signalées avec rond.

**Quel mélange pour le volant ?** (hors du dépôt, 10 passages, une seule graine, chaque recette testée sur deux clips rapides jamais vus, A et B)

| Part conduite / récupération / forêt / rapide | Rapide A | Rapide B | Conduite normale (A, B) | Récupération (A, B) |
|---|---|---|---|---|
| `model.pth` actuel | 0,043 | 0,060 | 0,032 | 0,118 |
| 65 / 25 / 10 / 0 | 0,044 | 0,055 | 0,032 ; 0,032 | 0,133 ; 0,129 |
| 40 / 25 / 10 / 25 | 0,032 | 0,043 | 0,034 ; 0,032 | 0,121 ; 0,115 |
| **15 / 20 / 10 / 55** | **0,032** | **0,040** | 0,035 ; 0,034 | 0,119 ; 0,114 |
| 0 / 25 / 10 / 65 | 0,033 | 0,041 | 0,097 ; 0,104 | 0,118 ; 0,119 |

- `model.pth` tourne trop peu à haute vitesse : 69 % et 56 % du braquage de Nathan dans les virages serrés, contre 78 % et 65 % avec la recette retenue.
- Sans aucun ancien clip, rien de gagné à haute vitesse et une erreur triplée sur l'ancien cadrage : refaire l'heure de conduite normale n'est pas nécessaire.
- **Ligne du milieu** (question de Nathan : faut-il l'enlever ?) : effacée par ordinateur sur 40 % des images d'entraînement, aucun gain net (0,031 et 0,041 avec 55 % de rapide). L'erreur de `model.pth` ne change pas quand on l'efface : il ne semble pas s'appuyer dessus.

**Peut-on apprendre la vitesse de Nathan ?** Réseau : une image -> sa vitesse 1 s plus tard, testé tour à tour sur 5 clips jamais vus. Erreur de 10,3 à 11,0 km/h sur quatre clips, contre 12,6 à 13,8 en répondant toujours la moyenne (16,5 contre 18,8 sur le cinquième) ; corrélation 0,37 à 0,56. Avec le braquage seul, réel et 0,5 s à l'avance : 0,24 à 0,35. Le signal existe, plus net que pour les freinages, mais reste partiel.

**`model_rapide.pth`** : recette 15 / 20 / 10 / 55, `train.py --output model_rapide.pth` (courbe : `loss_rapide.png`). Erreur de test, ancien puis nouveau : clips rapides 0,054 -> 0,042 ; forêt 0,036 -> 0,030 ; récupération 0,118 -> 0,123 ; conduite normale 0,032 -> 0,036. À comparer dans le jeu avant de remplacer `model.pth`. `play_rl_vitesse.py` accepte `--volant` et `--plus` (règle plus rapide partout) pour comparer deux volants à la même vitesse visée.

**Chronos à vitesse visée égale** (Nathan, `6a461b66`, 6,5 km, règle +25 km/h partout ; trois faux départs écartés) :

| Conduite | Temps | Vitesse moyenne | Chocs F9 | Temps avec un côté hors route |
|---|---|---|---|---|
| RL, chocs punis | 4 min 30 | 87 km/h | 9 | 7,3 % |
| Règle +25, `model.pth` | 4 min 31 | 87 km/h | 10 | 8,8 % |
| Règle +25, `model_rapide.pth` | 4 min 27 | 88 km/h | 8 | 6,0 % |

- **La règle +25 fait comme le RL :** il n'a rien appris de plus qu'un réglage uniforme.
- **Le nouveau volant ne règle pas le problème :** 8 chocs contre 10 sur un seul essai chacun, écart trop faible pour conclure. Sept des huit sont aux mêmes endroits qu'avec l'ancien.
- **Où ça casse :** sur 18 chocs, 15 sorties du côté droit, dont 12 en tournant à gauche. Souvent, `model_virage.pth` annonce le virage 1 à 2 s avant, le volant ne monte que peu à peu (−0,3 à −0,5), et n'arrive à −0,8 ou −0,9 qu'une fois la voiture déjà trop à droite : il tourne trop tard et trop peu.

**Deux corrections du volant :**
- `play_rl_vitesse.py --gain 1.25` : volant envoyé au jeu 25 % plus fort, sans changer la vitesse visée.
- `train.py --lead 2` -> `model_rapide_avance.pth` : même recette, mais chaque image apprend le geste fait 2 images (0,13 s) plus tard.

Sur un clip rapide jamais vu (`210705`), entrée de virage = 0,27 s après un volant presque droit, 0,27 s avant un braquage de plus de 0,6 :

| Volant | Décalage avec Nathan | Braquage en entrée de virage (Nathan : 0,40) | Force en virage serré |
|---|---|---|---|
| `model.pth` | 1 image de retard | 0,28 | 62 % |
| `model_rapide.pth` | 1 image de retard | 0,35 | 68 % |
| `model_rapide_avance.pth` | aucun | 0,39 | 70 % |

**Dans le jeu** (Nathan, `6a461b66`, 6,5 km, règle +25, un seul essai par réglage) :

| Volant | Temps | Chocs F9 | Chocs détectés | Un côté hors route | Changements de côté du volant par min |
|---|---|---|---|---|---|
| `model.pth` | 4 min 31 | 10 | 7 | 8,8 % | 30 |
| `model_rapide.pth` | 4 min 27 | 8 | 6 | 6,0 % | 28 |
| `model_rapide_avance.pth` | 4 min 32 | 11 | 16 | 17,2 % | 30 |
| `model_rapide.pth`, gain 1,25 | 4 min 29 | 6, dont une sortie | 6 | 9,8 % | 42 |

- **En avance : nettement moins bien**, écarté. La voiture sort maintenant autant à gauche qu'à droite. Mieux imiter le geste hors du jeu n'a donc pas donné une meilleure conduite.
- **Gain 1,25 : pas de conclusion.** Cinq des sept endroits habituels passent (km 1,57 à 3,52), mais de nouveaux chocs arrivent dans le premier kilomètre et le volant change de côté 50 % plus souvent. Après la sortie du km 4,8, Nathan a fait un respawn : la voiture, ralentie, a peut-être évité le choc habituel du km 4,97. On peut donc compter 6 ou 7.
- **Un essai de 4 min 30 ne suffit pas** à départager deux réglages proches.

**Voir les virages plus loin ?** (question de Nathan ; essai hors du jeu et hors du dépôt) Un réseau prédit, à partir d'une image, le braquage le plus fort dans quatre tranches de temps. Entraîné sur les clips rapides, la forêt et une partie de la conduite normale, testé sur deux clips rapides jamais vus. Question : le volant est encore presque droit (moins de 0,25), un virage serré (plus de 0,6) arrive-t-il ?

| Virage dans | AUC nouveau (deux clips) | AUC `model_virage.pth` | Détectés à 20 % de fausses alertes, nouveau | `model_virage.pth` |
|---|---|---|---|---|
| 0 à 0,5 s | 0,78 ; 0,82 | 0,59 ; 0,68 | 62 % ; 68 % | 34 % ; 47 % |
| 0,5 à 1 s | 0,75 ; 0,75 | 0,61 ; 0,61 | 58 % ; 55 % | 39 % ; 33 % |
| 1 à 1,5 s | 0,75 ; 0,68 | 0,60 ; 0,57 | 54 % ; 42 % | 37 % ; 29 % |
| 1,5 à 2 s | 0,64 ; 0,59 | 0,55 ; 0,56 | 38 % ; 32 % | 30 % ; 27 % |

- Utile jusqu'à 1 s, encore un peu jusqu'à 1,5 s, presque plus au-delà. Garder plus de haut d'image n'aide pas.
- L'annonce actuelle est faible à haute vitesse : c'est sans doute une partie des virages abordés trop vite.

**Option `--loin` de `play_rl_vitesse.py`** (avec `--rule`) : `model_virage_loin.pth` (`virage_loin.py`, `train_virage_loin.py`) remplace l'annonce dans la règle, avec les tranches jusqu'à 1,5 s. Vitesse que viserait la règle 80 / 60 sur un clip rapide jamais vu à l'entraînement (il a servi à régler les seuils), 100 entrées de virage serré :

| Annonce | Moyenne | 1 s avant | 0,5 s avant | À l'entrée |
|---|---|---|---|---|
| Aucune | 71,4 | 73,6 | 74,3 | 68,5 |
| `model_virage.pth` | 68,7 | 70,3 | 69,6 | 65,7 |
| **`model_virage_loin.pth`** | 67,7 | 68,1 | 66,5 | 64,1 |
| Parfaite (vrai braquage à venir) | 62,7 | 60,0 | 60,0 | 60,0 |

Gain réel mais modeste : 3 km/h de moins 0,5 s avant le virage, pour 1 km/h de moins en moyenne. À essayer dans le jeu.

**Limite connue :** `model.pth` ne voit qu'une image, donc pas sa vitesse. Si le même virage demande un autre braquage à haute vitesse, il apprendra une moyenne.

**Suite :** chrono avec `--loin` ; comparer les réglages du volant sur des essais plus longs ; modèle de vitesse de Nathan comme base, puis RL avec deux réglages (ligne droite et virage).

---

### Étape 25 : voir les virages plus loin, et RL à deux réglages

**Date :** 23/12/2026 · **Auteur :** Nathan et Claude

**Ce qui a été fait :**
- Chrono de Nathan avec la nouvelle annonce (`--loin`), règle +25, volant `model_rapide.pth`.
- RL à deux réglages (`--deux-reglages`) : un écart pour les lignes droites, un pour les virages, gardé pendant toute la portion. Essayé seulement en simulation.
- La sauvegarde de session réessaie pendant 2 s si Windows bloque le fichier : un essai simulé avait planté pour ça.

**Pourquoi :** l'IA relevait la vitesse partout pareil. On espérait qu'un choix gardé pendant tout le virage lui montre mieux l'effet de sa vitesse.

**Résultat du chrono (6,5 km, `6a461b66`) :** 4 min 28 et **7 chocs** (F9), contre 4 min 28 et 8 chocs sans `--loin`. La vitesse à l'entrée des virages n'a presque pas changé : 88,5 km/h contre 89,9 (44 et 45 entrées, volant à 0,5). Pas de vrai progrès.

**Résultat en simulation (IA sans hasard, 40 min simulées par mesure) :**

| Version | Annonce du virage | Score selon la graine | Chocs par 10 min |
|---|---|---|---|
| Un réglage | 0,6 s | 0,76 / 0,75 | 0 / 1 |
| Deux réglages | 0,6 s | 0,70 / 0,67 / 0,68 | 1,7 / 2,2 / 2,2 |
| Un réglage | 1,5 s | 0,78 / 0,47 / 0,77 | 0,2 / 7,2 / 1 |
| Deux réglages | 1,5 s | 0,64 / 0,64 / 0,71 | 5 / 4,5 / 3,7 |

L'IA à deux réglages n'a **pas appris à ralentir en virage** : son écart y est de +14 à +24 km/h, souvent plus qu'en ligne droite. Explication probable, non prouvée : un choix gardé environ 2 s l'empêche de s'adapter quand elle voit que le virage est difficile. Les deux versions n'ont pas eu exactement la même durée d'entraînement (182 à 300 min simulées), et ce monde simulé n'est pas Slow Roads.

**Décision / suite :** pas de nuit d'entraînement avec cette version. Elle reste en option, et un seul réglage redevient la version par défaut. Prochaine piste à discuter : mieux freiner avant les virages, puisque l'annonce lointaine n'a pas fait baisser la vitesse d'entrée.

**Suite, le 23/12 au soir : freiner plus fort, idée de Nathan.** Comparaison entre ses 7 clips rapides et deux chronos de l'IA (règle +25, avec et sans `--loin`) :

| | Nathan | IA |
|---|---|---|
| Force du frein (médiane) | 1,0 | 0,42 à 0,51 |
| Durée d'un freinage (médiane) | 0,47 à 0,67 s | 0,30 à 0,33 s |
| Freinages par minute | 11 à 23 | environ 8 |
| Vitesse perdue par freinage (médiane) | 12 à 21 km/h | environ 7 km/h |

Autre cause : la règle +25 visait encore 85 km/h en virage serré, donc elle ne demandait presque pas de ralentir. Deux options ajoutées à `play_rl_vitesse.py --rule` : `--droite` et `--virage` (deux vitesses visées séparées), et `--frein-fort` (frein à fond dès 5 km/h de trop, relâché à 2).

En simulation, un trajet de 40 km par version :

| Version | Vitesse | Chocs détectés | Sorties |
|---|---|---|---|
| +25 partout | 79 km/h | 103 | 32 |
| 105 / 70 | 77 km/h | 21 | 10 |
| 105 / 70, frein fort | 76 km/h | 12 | 6 |

À vérifier dans le jeu : un chrono avec 105 / 70, puis le même avec le frein fort.

**Résultat dans le jeu (6,5 km, `6a461b66`, volant `model_rapide.pth`, `--loin`) :**

| Version | Temps | Vitesse | Chocs (F9) | Vitesse à l'entrée des virages | Un côté hors route |
|---|---|---|---|---|---|
| +25 partout (105 / 85) | 4 min 28 | 88 km/h | 7 | 88,5 km/h | 7,3 % |
| **105 / 70** | **4 min 54** | 80 km/h | **1** | 77,7 km/h | 3,7 % |
| **105 / 70, frein fort** | 5 min 04 | 78 km/h | **0** | 74,3 km/h | 5,5 % |

Pour comparer : règle 80 / 60, 5 min 41 et 0 choc ; Nathan, 3 min 20. Ralentir dans les virages fait donc presque disparaître les chocs, pour 26 s de plus. Un seul essai par version : 1 choc contre 0 ne départage pas les deux freins.

Nathan trouve le frein fort parfois excessif, et le journal le confirme : à chaque freinage, la voiture descend environ 5 km/h **sous** la vitesse visée (plus de 10 km/h dans 15 % des cas), alors que le frein progressif s'arrête environ 3 km/h au-dessus. La détection automatique signale aussi 4 chocs (105 / 70) et 3 (frein fort), presque tous non signalés par Nathan.

**Suite : frein adouci et RL sur la base 105 / 70.**
- **Frein fort adouci** : 0,8 dès 7 km/h de trop, relâché à 5 (avant : 1,0, dès 5, relâché à 2). Pas encore essayé dans le jeu.
- **Frottements** : Nathan a vu de petits frottements qu'il ne considère pas comme des chocs. La vitesse perdue ne permet pas de les séparer : 10 à 29 km/h pour la plupart des chocs signalés avec F9, 9 à 37 pour les détections non signalées. La punition ne change donc pas (−15 pour les plus petites pertes).
- **RL** : `train_rl_vitesse.py` part maintenant de 105 / 70, frein fort, `--loin` et `model_rapide.pth`. Un seul réglage, écart de −30 à +30 km/h.

En simulation (virage annoncé ~1,5 s avant, 40 min simulées par mesure, 60 mises à jour) :

| Version | Vitesse | Chocs par 10 min | Score |
|---|---|---|---|
| Règle 105 / 70, −10 partout | 67 km/h | 0 | 0,67 |
| Règle 105 / 70 | 75 km/h | 3,5 | 0,64 |
| Règle 105 / 70, +10 partout | 79 km/h | 16,7 | 0,16 |
| **RL, 3 graines** | **80 à 84 km/h** | **0,7 à 1,2** | **0,77 à 0,81** |

Le RL va plus vite que la règle et tape moins : il apprend donc où accélérer, ce qu'un écart fixe ne peut pas faire. Dans ce monde simulé, la difficulté d'un virage est visible, ce qui n'est pas garanti dans le jeu.

**Chrono avec le frein adouci (105 / 70, `6a461b66`) :** 5 min 02, 78 km/h, **0 choc** signalé (3 petites détections, 11 à 13 km/h perdus). La voiture ne descend plus que d'environ 1 km/h sous la vitesse visée (5 avant), et de plus de 10 km/h dans 6 % des freinages (15 % avant). C'est la base de la nuit de RL. La force du frein reste fixe : l'IA choisit seulement la vitesse visée.

### Étape 26 : une nuit de RL à partir de la base 105 / 70

**Date :** 24/12/2026 · **Auteur :** Nathan, avec Claude

**Ce qui a été fait :** session de RL de 80 mises à jour (`rl_runs/vitesse_20261223_234208`, 23 h 42 à 5 h 50 environ, route d'entraînement `210b05da`), un seul réglage, base 105 / 70, frein adouci, `--loin`, `model_rapide.pth`.

**Résultat (analyse des mises à jour 1 à 78, hasard d'exploration compris) :**

| Mises à jour | Vitesse | Chocs détectés par 10 min | Sorties longues par 10 min |
|---|---|---|---|
| 1 à 4 (échauffement) | 79 km/h | 5,5 | 0 |
| 5 à 20 | 83 | 8,2 | 0,4 |
| 21 à 40 | 91 | 7,9 | 0,6 |
| 41 à 60 | 93 | 5,5 | 0,6 |
| 61 à 78 | 94 | 8,1 | 0,9 |

Les chocs détectés comprennent des frottements et de fausses alertes. Meilleure version enregistrée à 3 h 34, vers la mise à jour 51.

L'IA ajoute presque le même écart partout (mises à jour 41 à 60) : +17,2 km/h en ligne droite, +17,0 en virage moyen, +16,5 en virage serré, où elle vise donc 92 km/h. Elle va plus vite, mais **n'a pas appris à choisir ses virages**, contrairement à la simulation. Freinage : 24 % → 19 % du temps en ligne droite, 36 % → 34 % en virage moyen.

**Décision / suite :** modèle archivé (`archives/modeles/model_rl_vitesse_105_70.pth`). Chrono sur `6a461b66` à faire ; à battre : 4 min 54 et 1 choc. Si les chocs reviennent, ne pas relancer la même nuit : chercher d'abord si ralentir rapporte trop peu de points ou si l'IA voit mal les virages à venir.

**Chrono de l'IA de la nuit (`6a461b66`, 24/12) :** 4 min 27, 88 km/h, **10 chocs signalés**, 0 sortie longue. 7 des 10 chocs sont à moins de 120 m de ceux de la règle +25 (4 min 28, 7 chocs signalés). L'IA revient donc à peu près à cette règle, avec +19 km/h en ligne droite et +17 en virage serré.

Mêmes points que pendant l'entraînement, calculés sur les chocs **détectés automatiquement** (frottements et fausses alertes compris) :

| Route | Conduite | Vitesse | Chocs détectés par 10 min | Score |
|---|---|---|---|---|
| Entraînement `210b05da` | mises à jour 1 à 4 (presque la règle) | 79 km/h | 5,5 | 0,70 |
| Entraînement `210b05da` | mises à jour 47 à 51 | 92 | 3,5 | **0,86** |
| Mesure `6a461b66` | règle 105 / 70, frein adouci | 78 | 6,0 | **0,70** |
| Mesure `6a461b66` | IA de la nuit | 88 | 27 | **0,27** |

Sur la route d'entraînement, accélérer partout était donc rentable ; sur la route de mesure, c'est une mauvaise affaire. L'IA a suivi ses points, mais **sur une route où la vitesse est peu punie**. La punition des chocs n'est pas en cause en premier. Limites : un seul chrono, et les mises à jour 47 à 51 sont parmi les meilleures (7,2 chocs par 10 min sur toute la nuit).

**Suite :** comprendre ce qui rend la route d'entraînement plus facile (réglages du jeu ou tracé), puis s'entraîner sur des routes plus variées, sans jamais utiliser `6a461b66`.

**Correction (24/12), sur une remarque de Nathan :** la conclusion « route d'entraînement trop facile » ne tient pas telle quelle. Les routes sont procédurales, les réglages identiques, et la nuit a couvert 546 km. Découpée en morceaux de 6,5 km, elle donne (chocs détectés automatiquement) :

| Morceaux de 6,5 km | Vitesse | Chocs détectés |
|---|---|---|
| Entraînement, mises à jour 1 à 10 (9 morceaux) | ~80 km/h | 3,6 en moyenne, 6 au maximum |
| Entraînement, mises à jour 21 à 80 (65 morceaux) | ~92 | 3,0 en moyenne, **8 au maximum** |
| Chrono de l'IA sur `6a461b66` | 88 | **12** |

C'est donc plutôt **le départ de `6a461b66` qui est inhabituellement difficile à cette vitesse** : aucun morceau de la nuit n'est aussi mauvais. En moyenne sur la nuit, l'IA va plus vite que la règle sans plus de chocs détectés. Tous nos chronos viennent de ces mêmes 6,5 km : ils ne suffisent pas pour juger une version.

**Suite :** comparer la règle 105 / 70 et l'IA sur une deuxième route jamais vue, avant tout nouvel entraînement.

**Deuxième route de mesure (`fcd12842`, 13 km, jamais vue à l'entraînement) :**

| Conduite | Temps | Vitesse | Chocs signalés (F9) | Chocs détectés | Score |
|---|---|---|---|---|---|
| Règle 105 / 70, frein adouci | 9 min 52 | 79 km/h | **0** | 2 | **0,77** |
| IA de la nuit | 8 min 35 | 91 km/h | **12** | 18 | 0,55 |

L'IA gagne 1 min 17, mais tape environ une fois par kilomètre. L'idée que seul `6a461b66` était difficile est donc fausse : **sur les deux routes de mesure, l'IA est moins bonne que la règle selon nos propres points.** Essais écartés : deux sur `b03efa64` (arrêtés tous les deux à 4,58 km, sur une sortie ; bug du jeu selon Nathan) et un de l'IA sur `fcd12842` (F9 manqué).

**Pourquoi la nuit paraissait bonne :** la route ne se répétait pas et le rythme des images était le même (67 ms). À environ 88 km/h, le volant dépasse 0,5 pendant ~15 % du temps au début des deux routes de mesure, contre 8 à 10 % en moyenne la nuit : ces départs sont plus sinueux. Cela n'explique pas tout : la deuxième moitié de `fcd12842` ressemble à la nuit (10 %), avec 8 chocs détectés contre 3 en moyenne. Cause restante inconnue.

**Suite proposée :** 1) chrono de la règle 120 / 70, pour savoir si on peut accélérer hors des virages serrés sans choc ; 2) si oui, RL avec un écart limité dans les virages serrés et libre en ligne droite. Juger toute version sur les deux routes de mesure, pas sur les chiffres de l'entraînement.

**Chrono de la règle 120 / 70 (`fcd12842`, 13 km) :** 9 min 39, 81 km/h, **1 choc signalé** (7 détectés, contre 2 à 105 / 70), score 0,68 contre 0,77. Seulement 13 s gagnées : la route n'a presque pas de longues lignes droites, et la vitesse visée n'atteint son plafond que 1,5 % du temps. **On garde 105 / 70.**

Le choc (12,3 km) vient du volant, comme l'a vu Nathan. Sur une route annoncée droite, à ~97 km/h, il tourne légèrement à droite (0,1 à 0,2) pendant environ 1 s ; la voiture mord à droite ; il corrige à gauche jusqu'à −0,7 en étant hors route, puis à droite (0,8), et la voiture finit contre la barrière de gauche. La vitesse visée n'est pas la cause directe.

**Suite proposée :** améliorer d'abord le volant (écarts sans raison et retour sur la route à 80-100 km/h, avec de nouveaux clips de récupération), puis le RL avec un écart limité dans les virages serrés, puisqu'il dépend du volant.

**Enregistreur des retours à vitesse élevée :** nouvelle catégorie `recorder.py retour` (`dataset/retour`). Par rapport à `recuperation` : vitesse enregistrée, départ sans attendre les bips, côté du retour compté, et rond pour écarter un retour raté. Testé sans le jeu. `train.py` ne lit pas encore ces clips : leur poids sera choisi en comparant plusieurs entraînements.

**Noms du dataset en anglais (demande de Nathan, 24/12) :** `foret` → `forest`, `pont` → `bridge`, `rapide` → `fast`, `vitesse` → `speed`, `retour` → `fast_recovery` (ratés dans `failed`). `driving` et `recovery` ne changent pas. Les catégories de `recorder.py` portent les mêmes noms que les dossiers. Les entrées plus anciennes gardent les anciens noms. **Chaque membre de l'équipe doit renommer ses dossiers de la même façon.**

**Clips d'essai `fast_recovery` (26/12) :** 5 clips et 1 raté, tous lisibles, vitesse connue partout (80 à 128 km/h), 3 retours depuis la droite et 2 depuis la gauche. Ils sont courts (1,4 à 2,3 s), et 3 s'arrêtent avant que la voiture soit stabilisée. Sur ces 5 clips, `model_rapide.pth` braque du bon côté 88 % du temps, mais seulement à 62 % de la force de Nathan (erreur 0,29) : il lui manque bien ces situations. 5 clips seulement, donc ordre de grandeur.

**Idée de Nathan : un RL pour le volant aussi.** Le premier (étape 18) apprenait direction et frein ensemble et avait un peu abîmé la direction. Version proposée : volant supervisé figé, le RL n'ajoute qu'une petite correction, vitesse fixée par la règle 105 / 70. À tester d'abord en simulation.

**Bilan avant tout nouveau RL (26/12), à la demande de Nathan :**

- **Clips `fast_recovery` : pas de gain mesurable hors du jeu.** 39 clips (20 depuis la gauche, 19 depuis la droite, 94 s). Erreur sur des retours jamais vus : 0,222 sans ces clips, 0,215 à 0,217 avec (essai 0) ; 0,183 sans, 0,182 à 0,184 avec (essai 1). Donner 3 images au lieu d'une n'aide pas nettement non plus (2 entraînements sur 4 ont échoué). Entraînements courts, une seule graine par essai. On garde `model_rapide.pth`.
- **Cause des chocs :** sur les 83 chocs signalés avec F9 dans nos chronos, 61 commencent par une sortie vers **l'extérieur d'un virage**, à ~92 km/h en médiane (classement automatique, approximatif).
- **Nathan passe ces virages plus vite :** ~105 km/h à l'entrée des virages serrés (867 virages de ses clips rapides, 14 erreurs signalées sur ~67 km), contre 88 à 94 pour l'IA quand elle tape. Il braque par coups brefs (0,46 s au-dessus de 0,5), l'IA mollement et longtemps (0,83 à 0,92 s). À 88-94 km/h, la limite est donc surtout le volant, pas la voiture. Routes différentes, vitesse estimée à l'image.
- **Imiter davantage ne semble plus suffire :** le modèle fait la moyenne de gestes brefs.

**Proposition :** RL du volant (petite correction, volant de base figé), d'abord en session courte dans le jeu, en alternant avec et sans correction sur la même route pour comparer honnêtement. Arrêt si aucun gain. Base de secours pour le rapport : règle 105 / 70 avec frein adouci.

### Étape 27 : RL du volant, comparé à lui-même

**Date :** 26/12/2026 · **Auteur :** Nathan (idée du RL du volant), Claude (code)

**Ce qui a été fait :** `train_rl_steering.py` (`rl/steer_env.py`, `rl/steer_trainer.py`, `rl/steer_sim.py`).

- **Principe :** `model_rapide.pth` tourne le volant, l'IA ajoute une correction limitée à ±0,3, choisie toutes les 4 images (~0,27 s). Zéro correction = exactement la conduite actuelle.
- **Vitesse :** règle 105 / 85 avec frein fort et annonce à 1,5 s. À 105 / 70, il n'y a presque pas de chocs, donc rien à apprendre.
- **Nouvelle mesure, la place sur la route** (`lane_position` dans `rl/vision.py`) : 0 = milieu, ±1 = bords, au-delà = dehors. Vérifiée à l'œil sur 16 captures, dont 6 en forêt et plusieurs contre une barrière.
- **Points :** on en perd près du bord (rien dans la moitié centrale, 1 point par ~0,5 s au bord), aux chocs (15 à 40) et aux sorties (30), plus un très petit coût pour les corrections fortes ou changeantes.
- **Comparaison :** après l'entraînement, la voiture conduit tour à tour avec et sans correction, par relais de 90 s et sans hasard. Le programme donne l'écart, son incertitude et une conclusion. Avec une correction inutile, il annonce un gain à tort dans moins de 6 % des cas (test).

**Pourquoi :** les chiffres de la nuit du 24/12 paraissaient bons, mais les chronos ont montré l'inverse. Il fallait une mesure honnête dans la session elle-même.

**Résultat en simulation (4 graines, 16 mises à jour) :** ~23 à 29 chocs par 10 min sans correction, 0 avec. Cela vérifie le code, **pas** le jeu : ce monde est bien plus simple, et nos simulations nous ont déjà trompés deux fois.

**Suite :** essai de ~2 h dans le jeu. Gain net : une nuit, puis chronos sur `6a461b66` et `fcd12842`. Aucun gain : on arrête, et on garde la règle 105 / 70 pour le rapport.

**Résultat de l'essai dans le jeu (26/12, 18 h 43 à 20 h 36, route `210b05da`, 16 mises à jour puis 26 relais de 90 s) :** *pas de différence sûre*.

| | Sans correction | Avec correction | Écart (95 %) |
|---|---|---|---|
| Points perdus au bord, par min | 7,3 | 5,8 | −67 % à +67 % |
| Temps hors route | 4,2 % | 3,8 % | −70 % à +135 % |
| Chocs détectés, total sur 18 min | 11 | 8 | −100 % à +100 % |
| Sorties longues | 2 | 3 | |
| Vitesse | 91 km/h | 90 km/h | |

- **Le dernier relais pèse très lourd :** avec correction, 4 chocs et 3 sorties en 85 s. Juste avant, le volant supervisé tournait à gauche alors que la voiture était déjà à gauche ; la correction ne valait qu'environ 0,03. Elle n'a pas causé l'accident, mais n'a rien rattrapé. Ce relais compte dans le résultat : l'enlever après coup serait tricher.
- **L'IA corrige très peu :** 0,04 en moyenne, 0,12 au maximum, pour 0,3 permis. Au bord, elle pousse en moyenne vers le milieu, mais de 0,02 seulement.
- **Retards d'image :** environ 0,5 % des images, surtout entre 20 et 60 min et après 80 min ; cause inconnue.
- **Copie du modèle :** `archives/modeles/model_rl_steering_2h.pth`.

**Suite : 5 boutons au lieu d'une valeur libre (idée de Nathan).** Les corrections de l'essai étaient trop petites pour que leur effet se voie. L'IA choisit maintenant entre −0,30, −0,15, 0, +0,15 et +0,30 (`ButtonPolicy` dans `rl/speed_policy.py`).

- **Pourquoi pas 7 boutons (avec 0,1 et 0,2) :** 0,1 est à peine plus que le hasard de l'essai (0,09), et chaque bouton serait essayé moins souvent.
- **Contre les zigzags :** « rien » a 7 chances sur 10 au départ, le volant change d'au plus 0,15 par image, et changer de bouton coûte quelques points.
- **En simulation (3 graines) :** environ 25 chocs par 10 min sans correction, 0 avec. Comme la version précédente y arrivait aussi, cela ne prouve rien pour le jeu.
- **Règle fixée avant la nuit :** 60 mises à jour, puis 2 h de comparaison. Gain sûr : chronos sur `6a461b66` et `fcd12842`. Sinon, on arrête le RL du volant et on garde la règle 105 / 70.

**Résultat de la nuit (26/12, 23 h 47, au 27/12, 6 h 27 ; route `210b05da`, 60 mises à jour puis 80 relais) : aucun gain.** Selon la règle fixée avant la nuit, on arrête le RL du volant.

| Sur 57 min de chaque | Sans correction | Avec correction | Écart (95 %) |
|---|---|---|---|
| Points perdus au bord, par min | 6,9 | 6,5 | −25 % à +19 % |
| Temps hors route | 3,8 % | 3,6 % | −31 % à +28 % |
| Chocs détectés, par 10 min | 2,5 (14) | 5,1 (29) | +17 % à +300 % |
| Sorties longues | 2 | 1 | |

- **La comparaison a surtout opposé le volant seul à lui-même.** Sans hasard, l'IA prend le bouton le plus probable, et c'était « rien » dans 99,3 % des cas. C'est une limite du programme : en apprentissage, avec le hasard, elle corrigeait encore ~16 % du temps.
- **L'écart sur les chocs est donc sans doute surtout du hasard :** les corrections n'ont duré que ~25 s sur 57 min. Un nombre de chocs varie beaucoup, même sur une heure.
- **Avec le hasard, elle ne faisait pas mieux non plus :** mises à jour 31 à 60, ~5,4 chocs par 10 min et ~3,9 % du temps hors route.
- **Ce qu'elle a appris :** surtout à ne pas corriger, un peu à pousser à droite quand la voiture est à gauche, et à réduire le coup de volant en virage serré.
- **Retards d'image :** 872 à la mise à jour 57 (~1 sur 5), 0,6 % en moyenne environ sur la nuit.
- **Copie du modèle :** `archives/modeles/model_rl_steering_boutons.pth`.

### Étape 28 : RL des réglages, avec des essais de 2 min 30

**Date :** 28/12/2026 · **Auteur :** Nathan (décisions), Claude (analyse et code)

**Pourquoi le RL de vitesse accélérait partout** (20 480 décisions de la nuit du 24/12, effet du hasard d'exploration sur les ~4 s suivantes) :
- viser 10 km/h de plus pendant 1 s n'ajoute qu'environ 2 km/h en moyenne : la voiture n'a pas le temps de changer de vitesse ;
- en virage serré, le gain de distance est net, mais l'effet sur les chocs est invisible (−0,001 choc, entre −0,012 et +0,011 à 95 %) ;
- l'IA voyait donc ce que la vitesse rapporte, pas ce qu'elle coûte.

**Ce qui a été fait :** `train_rl_reglages.py` (`rl/speed_settings.py`, `rl/settings_trainer.py`).
- **4 réglages :** vitesse visée en ligne droite, en virage moyen, en virage serré, et anticipation des virages. Départ : exactement la règle 105 / 70 avec frein adouci.
- **Essais longs** (2 min 30 au départ, 3,3 km ensuite), par paires opposées (réglage actuel + un écart, puis − le même écart). L'IA se déplace vers le meilleur côté. Méthode : PGPE, un gradient de politique dont le hasard porte sur les réglages et non sur chaque décision.
- **Points en secondes :** distance / 78 km/h − temps écoulé − 10 s par choc ou sortie. 10 s : choix de Nathan.
- **Comparaison** règle / réglage appris par relais, comme à l'étape 27, avec au moins 8 paires pour conclure.

**La punition n'est pas plus forte qu'avant :** l'ancienne valait en moyenne ~13 s par choc à 78 km/h (10 s pour les plus petits). C'est la durée des essais qui change.

**Vérification sur les anciens chronos** (nouveaux points par minute, chocs détectés / chocs signalés avec F9) :

| Conduite | `6a461b66` | `fcd12842` |
|---|---|---|
| Règle 105 / 70, frein adouci | −6,1 / −0,1 | −1,1 / +0,9 |
| RL de la nuit du 24/12 | −19,6 / −15,1 | −11,0 / −4,0 |
| Règle 120 / 70 | | −5,1 / +1,2 |

Les points classent donc la règle devant l'ancien RL sur les deux routes. L'IA apprend avec les chocs **détectés**, qui comprennent des frottements et de fausses alertes.

**Résultat en simulation (6 graines, 18 mises à jour, puis 24 essais de mesure) :** de −12 à −19 points par essai, contre −24 pour la règle, et 0,1 à 0,6 accident par essai contre 2. Les 6 baissent la vitesse en virage serré (62 à 67 km/h). Ce monde n'est pas Slow Roads : cela vérifie le code et la méthode, pas le gain dans le jeu.

**Même route pour les deux essais d'une paire (idée de Nathan, 28/12 au soir) :** le premier code comparait deux morceaux de route différents. Sur la nuit du 24/12, le hasard d'un morceau de 2 min 30 est de ±15 à 18 points, et deux morceaux voisins ne se ressemblent pas plus que deux morceaux pris au hasard.
- `rl/menus.py` relance la route par les menus du jeu : nouvelle seed pour chaque paire, puis la même à 0 km pour le deuxième essai. Boutons cherchés dans l'image ; seed et km recopiés et vérifiés avant « générer ». Les routes de mesure ne sont jamais tirées.
- Un essai fait 3,3 km au lieu de 2 min 30 : à durée égale, la voiture la plus rapide verrait d'autres virages. Il part à l'arrêt, donc la règle de départ est un peu sous 0.
- Même principe pour la comparaison finale. La seed de chaque essai est notée dans `trials.csv`.
- `--test-relance` vérifie les menus ; `--test-hasard` conduit la règle deux fois sur chaque route, pour mesurer ce que l'idée apporte.
- **Menus testés dans le vrai jeu (28/12, 23 h 15) :** 10 relances sur 10 réussies, ~18 s chacune. Images de départ identiques pour une même seed (ressemblance 1,00), différentes sinon (0,44 à 0,74).
- **Nuit sans surveillance :** menus bloqués, le programme réessaie pendant 10 min ; voiture qui ne peut plus repartir, la paire recommence sur une autre route.
- En simulation, le hasard baisse peu (±14 à ±12), car les accidents y sont surtout tirés au sort ; dans le jeu, les chocs reviennent souvent aux mêmes endroits.

**Simulation refaite avec cette version (6 graines) :** de −17 à −21 points par essai contre −24 pour la règle, et 0,4 à 0,5 accident par essai contre 1,8.

**Règle fixée avant les essais :** test des menus, mesure du hasard, puis un essai court, puis 2 nuits au plus (28 mises à jour), puis 2 h de comparaison. Gain sûr : chronos sur `6a461b66` et `fcd12842`. Sinon, on garde la règle 105 / 70 et on passe au rapport.

**Première nuit dans le jeu (28 au 29/12, 23 h 28 à 4 h 59, `reglages_20261228_232748`) :** 12 essais de la règle, puis 14 mises à jour (112 essais, 56 routes), sans aucune intervention.
- **Hasard :** ±8 points toutes routes confondues, ±8 sur la même route (6 routes seulement). Le temps se répète bien d'un passage à l'autre, les chocs non.
- **Réglage appris** (moyenne de la 2e moitié) : 106,7 / 93,2 / 85,4 km/h, anticipation 1,06. Seule la vitesse en virage serré a beaucoup changé (70 au départ).
- **Effet mesuré dans les paires**, pour +8 km/h visés en virage serré : +7 points (95 % : +3 à +11), surtout grâce au temps (−4,7 s). Ligne droite, virage moyen et anticipation : aucun effet sûr sur les points.
- **Par tranche de vitesse en virage serré** (sans la route `593b8d2f`) : 55-70 : −15 points ; 70-76 : −5 ; 76-80 : +4 ; 80-84 : +9 ; 84-88 : +4 ; 88-96 : +4. Les tranches au-dessus de 76 ne se départagent pas. Au-dessus de 88, les chocs de 17 km/h ou plus sont nettement plus fréquents (1,2 par essai, contre 0,1 à 0,5 entre 76 et 88).
- **Contre la règle, comparaison indirecte** (routes différentes) : 34 essais proches du réglage appris font 88 km/h, 1,2 accident par essai et +5 ± 4 points ; la règle, 81 km/h, 0,7 accident et −1 ± 4. Le gain n'est donc pas prouvé.
- **Il dépend du prix d'un choc :** à 20 s au lieu de 10, les deux se valent (−6 contre −8).
- **Route `593b8d2f` :** 9 respawns en deux essais, −112 et −124 points. Les deux côtés de la paire sont touchés, donc peu d'effet sur l'apprentissage.

**Suite décidée après cette nuit :** comparaison directe de 4 h sur les mêmes routes avant toute deuxième nuit.

**Comparaison directe (29/12, 12 h 15 à 16 h 28) : gain sûr.** 47 routes nouvelles, chacune conduite par la règle 105 / 70 et par le réglage appris, dans un ordre alterné.

| Par essai de 3,3 km | Règle 105 / 70 | Réglage appris | Écart (95 %) |
|---|---|---|---|
| Points | −13,9 | +6,1 | **+20,0** (+13,7 à +25,9) |
| Temps | 148,7 s | 135,1 s | −13,6 s (−15,8 à −11,0) |
| Vitesse moyenne | 80,2 km/h | 88,3 km/h | |
| Accidents (chocs et sorties) | 1,81 | 1,17 | −0,64 (−1,13 à −0,17) |
| Essais sans accident | 9 / 47 | 19 / 47 | |

- Le réglage appris a plus de points sur 42 routes sur 47, et il est plus rapide sur 46.
- Le gain reste sûr avec un choc à 5 s comme à 30 s, et en ne comptant que les chocs de 17 km/h ou plus (+16).
- La baisse des accidents est moins solide : en ne gardant que les chocs de 12 km/h ou plus, l'écart (−0,36 par essai) n'est plus sûr. Personne n'a appuyé sur F9, et le détecteur se trompe parfois.
- Toujours 9 sorties chacun : le réglage ne corrige pas les endroits où le volant échoue. Sur `b0b629b0`, le réglage appris a eu 4 sorties, la règle aucune.
- La comparaison indirecte faite après la nuit laissait attendre plus d'accidents que la règle : c'était faux. Les 12 essais de la règle (0,7 accident par essai) étaient tombés sur des routes favorables.

**Chronos du réglage appris (29/12, un seul trajet par route) :** plus rapide, mais pas plus propre.

| Route | Conduite | Temps | Chocs F9 | Sorties avec R | Points (F9, trajet entier) |
|---|---|---|---|---|---|
| `6a461b66`, 6,5 km | Règle 105 / 70 | 5 min 02 | 0 | 0 | −2 |
| | Réglage appris | **4 min 35** | 5 | 1 (même accident qu'un choc) | −25 |
| `fcd12842`, 13 km | Règle 105 / 70 | 9 min 52 | 0 | 0 | +8 |
| | Réglage appris | **8 min 59** | 2 | 1 | +31 |
| | RL du 24/12 | 8 min 35 | 12 | 0 | −34 |

Une route gagnée, une perdue, total identique (+6) : deux trajets ne suffisent pas à trancher.

**Détecteur de chocs contre F9 (14 chronos, 23 au 29/12) :** il retrouve 64 chocs sur 92 (70 %), et 67 de ses 125 alertes sont confirmées (54 %). Les alertes sous 17 km/h perdus sont confirmées 25 fois sur 60. Le RL apprend donc avec un signal bruité. Dans la comparaison, la baisse du nombre d'accidents est à prendre avec prudence ; le gain de temps n'est pas touché.

**Ce qui limite l'accélération :** hors départ, l'accélérateur n'est à son maximum (0,8) que 5 à 7 % du temps. La vitesse visée, elle, remonte à son plafond de 10 km/h par seconde (`TARGET_RISE`) 46 à 60 % du temps. Passer de 0,8 à 1 seul changerait donc peu.

**Pont :** la route `593b8d2f` contient un pont (vu par Nathan), vers les km 1,1 à 1,3 : 7 des 9 replacements y ont eu lieu. Autres endroits à regarder : `b0b629b0` km 1,5 ; `655ad2e4` km 2,6 et `6698db3e` km 0,6 (sortie avec les deux réglages) ; `c867a7b5` km 1,6.

**Ponts confirmés par Nathan (29/12), avec le km où se placer :** `593b8d2f` km 1 ; `b0b629b0` km 1,4 ; `655ad2e4` km 2,7 ; `c867a7b5` km 1,4. À utiliser pour les clips `bridge`.

**Détecter les chocs au son (idée de Nathan, 29/12) :** dans les menus du jeu, on peut couper tous les sons sauf les collisions, et le son est plus fort quand l'impact l'est. `son_jeu.py` écoute la sortie son du PC et affiche chaque bruit (force, durée). `play_rl_vitesse.py` note maintenant le son à chaque image (colonne `sound`) et garde l'enregistrement en `.wav`. L'écoute fonctionne sur ce PC, mais n'a **pas encore entendu un choc du jeu**. Les points du RL ne changent pas pour l'instant : le seuil sera choisi en comparant le son avec les F9.

**Premier test du son (Nathan à la manette, volume à 50, 13 bruits) :**

| Situation | Force du son |
|---|---|
| Route, pont, touche R | aucun bruit |
| Roues hors de la route (bruit de vent) | 0,002 à 0,008 |
| Frottement contre une barrière | 0,033 à 0,047 |
| Choc modéré | 0,057 (« vraiment trop doux »), 0,125 et 0,188 |
| Gros choc | 0,226 à 0,312 |

Les groupes ne se chevauchent pas, mais il n'y a que 3 essais par groupe. Le bruit dure aussi longtemps que le frottement. Seuil envisagé : 0,05, à vérifier sur un chrono avec F9, à la vitesse de l'IA.

**Deuxième test, l'IA au volant (29/12, `6a461b66`, 6,5 km, réglage appris, journal `rl_vitesse_20261229_212702`) :** 4 min 30, 87 km/h, 5 chocs signalés avec F9, aucune sortie.

| | Chocs F9 retrouvés | Alertes sans F9 |
|---|---|---|
| Son | **5 sur 5** (force 0,134 à 0,259) | 1 (force 0,164, vitesse 91 → 82 : sans doute un vrai choc oublié) |
| Ancien détecteur (vitesse) | 2 sur 5 | 3 |

Le vent hors de la route reste à 0,002 à la vitesse de l'IA. Un seul trajet, mais l'écart est net : **le son remplace l'ancien détecteur dans le RL des réglages et dans les chronos.**

**Nouveaux points (prix choisis avec Nathan) :** frottement (0,02 et plus) 2 s, choc (0,05 et plus) 10 s, gros choc (0,2 et plus) 15 s, sortie 10 s. Un contact est payé une fois, au prix de son moment le plus fort ; un choc et une sortie dans le même accident, au prix du plus cher. Avec ces prix, ce trajet perd 70 s de points, soit −39 au total ; la règle 105 / 70 avait fait −2 sur cette route (0 choc F9, un trajet, avant l'écoute du son).

**Conséquences :**
- Sur ce trajet, l'ancien détecteur a manqué 4 chocs sur 6. La comparaison des 47 routes reste valable pour le temps, **pas pour les chocs** : elle est à refaire avec le son.
- Les anciennes sessions ne se reprennent plus (`--resume` refuse). `--depart model_rl_reglages.json` commence une nouvelle session à partir des réglages appris.
- L'apprentissage s'arrête si le son n'est plus écouté, ou après 8 essais sans aucun bruit.

**Volant avec ponts, `model_ponts.pth` (29/12) :** 27 clips `bridge` de Nathan sur 3 ponts, tous en ligne droite (`593b8d2f`, `b0b629b0`, `655ad2e4`). Le pont de `c867a7b5` n'a aucun clip : il sert de test.
- **À-coups de la manette (joycon drift) :** dans les 24 premiers clips, 70 coups brusques vers la gauche au milieu des ponts, soit 409 images sur 5 295. Elles sont marquées dans une colonne `ignore`, pas effacées. `train.py` les saute et ne laisse pas l'à-coup déborder par le lissage. Critère : volant sous −0,15 avec une chute brutale, au moins 1 s après l'entrée du pont. De vrais gestes à gauche ont pu être retirés aussi ; le miroir gauche/droite de l'entraînement évite de créer un penchant.
- **Entraînement :** même recette que `model_rapide.pth`, avec 5 % de ponts.

| Erreur de test (MSE) | `model_rapide.pth` | `model_ponts.pth` |
|---|---|---|
| Ponts (6 clips jamais appris, mais mêmes ponts) | 0,056 | **0,013** |
| Récupération | 0,123 | 0,109 |
| Clips rapides | 0,042 | 0,042 |
| Conduite normale | 0,036 | 0,037 |
| Forêt | 0,030 | 0,039 |

- L'ancien volant tournait jusqu'à 0,3 à 0,57 au milieu d'un pont droit ; le nouveau reste sous 0,14.
- **Pas encore essayé dans le jeu.** Comparaison prête : `train_rl_reglages.py --volants model_rapide.pth model_ponts.pth --depart model_rl_reglages.json --compare 90`. Mêmes routes pour les deux, chocs au son, et 2 passages chacun sur le pont jamais vu, comptés à part.
- **Comparaison dans le jeu (29/12, 22 h 16 - 0 h, session `reglages_20261229_221615`) :**
  - Pont jamais vu `c867a7b5`, 2 passages chacun : l'ancien sort de la route 2 fois au même endroit (km 1,48, touche R) ; le nouveau passe 2 fois, dont une avec un gros choc (0,34). Points : -66,9 contre -37,3. Le reste de cette route est difficile pour les deux (chocs aux km 0,4, 0,7 et 1,0).
  - 18 routes au hasard : ancien +7,7, nouveau +2,7. Écart -5,0 (95 % : -14,8 à +5,7), donc **pas de différence sûre**. Chocs 17 contre 25, sorties 1 contre 3 ; gros chocs (0,2 et plus) 7 contre 3.
  - Aucune fausse sortie vue par la détection à l'image sur ce pont ; les 2 sorties de l'ancien volant sont réelles (vitesse tombée, R).
  - **Décision :** ne pas trancher encore. Refaire une comparaison plus longue la nuit, puis regrouper les routes au hasard des deux sessions.
- **Deuxième comparaison (30/12, 0 h 11 - 2 h 52, session `reglages_20261230_001156`, arrêtée avant la fin prévue) :**
  - Règle fixée avant : garder le nouveau volant s'il perd moins de 5 points sur l'ensemble des deux sessions.
  - 46 routes au hasard en tout : ancien +3,6, nouveau -9,3. Écart **-12,9** (95 % : -23,2 à -2,8). Chocs 56 contre 108, sorties 7 contre 15.
  - Pont `c867a7b5`, 2 passages chacun cette nuit : sorties 9 contre 1, le nouveau y reste bien meilleur.
  - Limite : arrêt décidé en voyant le bilan provisoire (45 routes). Il aurait fallu environ +14 points par essai sur les 20 routes restantes pour changer la décision.
  - **Décision :** on garde `model_rapide.pth`. Les clips de ponts ont amélioré les ponts, mais la conduite est moins bonne ailleurs.

### Étape 29 : RL des réglages élargi aux pédales et au volant

**Date :** 30/12/2026 · **Auteur :** Nathan, avec Claude

**Ce qui a été fait :** le RL des réglages apprend 8 nombres au lieu de 4. Nouveaux : reprise (de combien la vitesse visée remonte après un virage, 10 km/h par s au départ), pédales (force du frein et accélérateur maximal, 0,8), moment du freinage (7 km/h de trop) et volant en virage serré (x 1). Mêmes points, au son, et même méthode (PGPE, paires sur la même route).

**Pourquoi :** la vitesse visée est à son plafond de remontée environ la moitié du temps, et 37 des 71 contacts entendus le 29/12 suivent un dépassement d'au moins 10 km/h de la vitesse visée (4 % du temps de conduite ; indice seulement, car la vitesse estimée fait des sauts). Idées de Nathan : pédales jusqu'à 1, et RL du volant avec la nouvelle méthode.

**Résultat :** pas encore essayé dans le jeu. En simulation, 4 apprentissages complets sur 4 font mieux que leur départ, mais le volant n'y a aucun effet et finit quand même entre x 0,97 et x 1,14 : **un réglage sans effet dérive au hasard**, à ne pas interpréter. Avec 4 réglages (anciens fichiers), la conduite est inchangée.

**Suite :** choisir le volant (comparaison de nuit), puis `train_rl_reglages.py --depart model_rl_reglages.json --volant <modèle>`. Résultat dans `model_rl_conduite.json` ; `model_rl_reglages.json` reste intact. Comparaison finale contre la règle, ou contre d'autres réglages avec `--contre`.

**Nuit du 30/12** (`rl_runs/reglages_20261230_025400`, 2 h 54 à 7 h 48, départ `model_rl_reglages.json`, volant `model_rapide.pth`) : 112 essais sur 56 routes, sans arrêt. Réglage obtenu, dans `model_rl_conduite.json` : 107 / 100 / 88 km/h, anticipation 1,01, reprise 12,9, pédales 0,84, frein dès +7,5, volant x 0,97. Départ : 107 / 93 / 85, 1,06, 10, 0,8, 7, 1.

- **Pas de progrès visible :** +4,7 ± 4,3 points par essai pour les mises à jour 1 à 7, +3,6 ± 5,3 pour 8 à 14, sans la route `9adcfd8d`. Les routes changent, donc ce n'est pas une comparaison directe.
- **Aucun réglage n'a d'effet net sur les points** (régression sur les paires, intervalles à 95 % qui contiennent tous 0). Par cran d'exploration : pédales +0,1 : -2,9 à +2,6 points ; volant +0,1 : -3,4 à +3,3 ; reprise +4 : -2,6 à +2,3. Un effet de quelques points reste possible.
- **Virage serré :** viser 8 km/h de plus gagne environ 3 s, mais les accidents en coûtent à peu près autant (-3,6 points, entre -6,9 et -0,5).
- **Route `9adcfd8d` :** -446 et -264 points, 13 replacements en tout, premières sorties vers le km 1,6 dans les deux essais. Mise à part dans les calculs ci-dessus ; cause pas encore regardée.
- Le réglage du volant est bien appliqué : la correction notée dans le journal suit le réglage sur les 112 essais.

**Décision / suite :** pas de deuxième nuit d'apprentissage. Il manque la comparaison au son entre la règle 105 / 70 et le réglage appris : celle des 47 routes (étape 28) comptait les chocs avec l'ancien détecteur.

**Comparaison au son du 30/12** (9 h 30 à 11 h 38, même dossier, `verdict.txt`) : la règle 105 / 70 et `model_rl_conduite.json` sur les mêmes 24 routes au hasard, 3,3 km par essai, volant `model_rapide.pth`.

| Par essai | Règle 105 / 70 | Réglage appris |
|---|---|---|
| Points | -21,8 | +16,4 |
| Temps | 150 s | 130 s |
| Vitesse moyenne | 79,5 km/h | 91,5 km/h |
| Chocs (total) | 50 | 13 |
| Sorties (total) | 6 | 4 |
| Essais sans choc ni sortie | 4 sur 24 | 15 sur 24 |

- **Écart : +38 points par essai (95 % : +29 à +48)**, meilleur sur 23 routes sur 24. Il reste net avec un prix des accidents divisé par 2 (+29) ou multiplié par 3 (+75).
- La différence de sorties est trop petite pour conclure.
- **Pourquoi la règle tape plus en roulant moins vite : pas démontré.** Elle freine 12,6 % du temps contre 6,9 %, et 81 % de ses chocs suivent un freinage de moins de 2 s (58 % pour un moment au hasard). Piste : les gros freinages avant les virages gênent la tenue de route. Cela peut aussi venir des virages eux-mêmes, où l'on freine et où l'on tape.
- **Portée :** cela compare la règle au réglage final. Cela ne dit pas si les 4 nouveaux réglages apportent quelque chose par rapport à `model_rl_reglages.json`.

**Décision :** réglage appris gardé, selon la règle fixée avant la comparaison. Restent les chronos sur `6a461b66` et `fcd12842`.

**Chronos du 30/12 au soir** (`model_rl_conduite.json`, un trajet par route, chocs au son) :

| Route | Règle 105 / 70 (23 et 24/12, chocs signalés avec F9, sans le son) | Réglage appris |
|---|---|---|
| `6a461b66`, 6,5 km | 5 min 02, 0 choc | 4 min 23, 7 chocs, 1 sortie (8 F9) |
| `fcd12842`, 13 km | 9 min 52, 0 choc | 8 min 49, 12 chocs, 3 sorties (F9 non utilisé) |

- **Plus rapide, mais environ 1 choc par km, contre 0,15 dans la comparaison sur 24 routes.** Nathan l'a vu en regardant : son impression est juste.
- **Pas d'erreur de règle dans la comparaison :** la visée des 4 premiers essais, recalculée image par image, correspond à 100 % (à moins de 1 km/h) à la conduite notée, et pas du tout à l'autre. Volant noté dans la session et dans le fichier : `model_rapide.pth`.
- Les routes de mesure sont plus sinueuses : 8 à 11 % du temps en virage serré, contre 5 % dans la comparaison.
- **Non expliqué :** la règle tape 0,55 fois par km sur les routes au hasard, mais aucun choc n'a été signalé sur les routes de mesure. Elle n'y a jamais roulé avec l'écoute du son.

**Suite :** refaire les deux chronos avec la règle et le son avant de conclure pour les routes sinueuses.

**Chronos de la règle avec le son (30/12, 21 h 22 à 21 h 37)**, un trajet par route :

| Route | Conduite | Temps | Chocs entendus | Gros chocs | Sorties | Points |
|---|---|---|---|---|---|---|
| `6a461b66`, 6,5 km | Règle 105 / 70 | 5 min 00 | 3 | 0 | 0 | -29 |
| | Réglage appris | 4 min 23 | 7 | 2 | 1 | -47 à -57 |
| `fcd12842`, 13 km | Règle 105 / 70 | 9 min 53 | 5 | 0 | 0 | -50 |
| | Réglage appris | 8 min 49 | 12 | 1 | 3 | -59 à -89 |

- **La règle n'était pas à 0 choc :** elle tape 0,41 fois par km ici, proche des 0,55 de la comparaison. Les anciens « 0 choc » venaient de F9, sans le son. Cela lève la contradiction notée plus haut.
- **Sur ces deux routes, la règle a plus de points, mais le réglage appris est plus rapide** (36 s et 64 s). Un seul trajet chacun.
- **Sur `fcd12842`, tout se joue dans la partie sinueuse :** km 0 à 6,5, règle 0 choc et réglage appris 10 ; km 6,5 à 13, règle 5 et réglage appris 2.

### Étape 30 : diagnostic, et nouveau conducteur

**Date :** 30/12/2026 · **Auteurs :** Nathan (questions, idées), Claude

**Diagnostic (demande de Nathan : pourquoi autant de mal ?) :**

1. **Le volant ne connaît pas la vitesse.** Il voit une image, sans mémoire. Depuis novembre, on règle la vitesse autour de lui.
2. **Le RL des réglages apprend très peu :** une nuit = environ 225 000 images, mais 112 notes, pour 8 nombres.
3. **La règle interdit la conduite de Nathan.** Clips rapides : accélérateur à fond 47 % du temps, relâché 26 %, 103 km/h en virage serré, plus de 107 km/h 51 % du temps. IA (réglage appris) : 0 %, 7 %, 88 à 89 km/h, et 107 km/h visés au plus.

**La résolution est-elle trop faible ? (question de Nathan) Non.** Même réseau, 27 min de conduite (`dataset/speed`), 3 découpages. Repérer un virage serré 0,5 à 1 s avant (0,5 = hasard, 1 = parfait) : 0,67 en 64, 128 et 320 pixels de large ; **0,79 avec la vitesse en plus**, 0,76 avec 3 images et sans la vitesse. Une partie du gain peut venir de ce que Nathan ralentit déjà avant les virages.

**Ce qui a été fait :** `conducteur.py` et `train_conducteur.py`. Un seul réseau reçoit l'image et la vitesse estimée, et donne une probabilité par geste possible (21 pour le volant, 5 pour les pédales). Mêmes clips et mêmes clips de test que `model_rapide.pth`, sans les ponts. Pédales apprises seulement sur les clips rapides. Sous 50 km/h, accélérateur à fond : les clips ne montrent presque pas de départ.

**Résultat hors du jeu :**

| Clips de test | Erreur `model_rapide.pth` | Nouveau | Force en virage serré, ancien | Nouveau |
|---|---|---|---|---|
| Rapides | 0,0415 | 0,0370 | 65 % | 73 % |
| Conduite normale | 0,0362 | 0,0349 | 72 % | 83 % |
| Récupération | 0,1227 | 0,1310 | 59 % | 67 % |
| Forêt (402 images) | 0,0302 | 0,0433 | 77 % | 85 % |

- La vitesse elle-même apporte peu au volant ici (0,0378 quand elle est cachée) : le gain vient surtout du nouveau réseau, sans qu'on ait séparé ses causes.
- **Pédales : point faible.** À fond 56 % du temps, comme Nathan, mais pas aux mêmes moments (corrélation 0,3). En rejouant ses images avec une vitesse simulée, le conducteur retrouve mal où Nathan ralentit (corrélation 0,1 à 0,2). Risque : aller vite partout.
- Mieux imiter hors du jeu a déjà donné une moins bonne conduite (étape 24) : seule la comparaison dans le jeu compte.

**Corrections à la main, écartées (Nathan) :** impossible de prévoir assez tôt comment la voiture va taper. Le RL devra donc apprendre seul de ses chocs.

**Suite :** `train_rl_reglages.py --volants model_rapide.pth model_conducteur_volant.pth model_conducteur.pth --depart model_rl_conduite.json --compare 90` : volant seul, puis volant et pédales, chacun contre la version actuelle. Le RL partira de la meilleure version. Point d'arrêt : si rien ne bat la version actuelle vers le 8 janvier, on la garde et on écrit le rapport.

**Nuits à distance (30/12).** Nathan part 3 jours et lancera les nuits avec Moonlight, qui peut changer la sortie son et prendre
la main sur le jeu. `son_jeu.py` (`AllSounds`) écoute donc toutes les sorties son à la fois, garde le bruit le plus fort et suit
celles qui apparaissent ou disparaissent. Si le jeu reste visible sans avoir la main pendant 2 min, le programme clique dessus.
Testé avec de fausses sorties, et l'ouverture des vraies sorties du PC marche. Pas encore essayé avec Moonlight : il reste à
vérifier que les chocs gardent la même force sur sa sortie son.

**Seed collée dans les km (30/12).** L'interface du jeu avait été agrandie (échelle 0,67 → 0,75). Le dé y est dessiné autrement :
ressemblance 0,59 avec son modèle, contre 0,77 pour la remise à zéro, prise à sa place. Le dé est maintenant situé à partir de la
remise à zéro (reconnue à 0,97), juste au-dessus. Vraie capture ajoutée aux tests. Aucune mauvaise route n'a été lancée : la
vérification de la seed bloquait.

**Manette ignorée par le jeu (30/12, avec Moonlight).** Windows voyait bien la manette virtuelle, mais le jeu écoutait la manette
n° 0 alors que celle de l'IA avait pris un autre numéro (réglage passé de 0 à 2 quand Nathan l'a choisie). La raison du changement
de numéro n'est pas connue. Les programmes attendent maintenant, avant de partir, que la manette soit choisie dans le jeu
(`choose_pad`, dans `tester_manette.py`), avec de petits appuis sur l'accélérateur pour qu'elle apparaisse.

## Où en est le projet

*À mettre à jour à chaque nouvelle étape.*

- **Ce qui marche :** `main.py --target-speed` (étape 19) : **aucune sortie en 5,6 min**, à 69 km/h de moyenne. `model.pth` donne la direction, `model_virage.pth` annonce les virages, `model_vitesse.pth` estime la vitesse à l'image, et `vitesse_visee.py` choisit les pédales.
- **En cours :** RL des réglages de vitesse (étape 28), plus rapide que la règle 105 / 70 sur 47 routes (149 s contre 135 s par essai), chocs comptés avec l'ancien détecteur ; RL à 8 réglages (étape 29) : bat la règle de 38 points par essai sur 24 routes, chocs comptés au son. Premiers chronos : 4 min 35 et 8 min 59, plus rapides mais avec des chocs. Versions précédentes : accélérateur fixe à 0,4 (6 sorties en 5 min), `--speed-rule` avec ou sans `--anticipate` (2 sorties). La longue session de RL a échoué (étape 18). Toutes les captures se font dans la fenêtre fixe de 1280 × 720 (`uv run python lancer_jeu.py` avant tout le reste).
- **Vision du RL :** adaptée à la caméra capot (étape 12) et revue sur 16 captures (étape 16) ; toucher une barrière compte comme une sortie de route.
- **Vitesse du RL :** mesurée par vision en tâche de fond à environ 80 images/s (étape 14). Fiable en ligne droite, pas sur la carte à virages. Depuis l'étape 15, elle ne sert plus qu'à détecter la voiture arrêtée : la récompense passe par le frein (mode « toujours à fond »).
- **Prochaines étapes :**
  1. meilleure version sur routes au hasard : `model_rl_conduite.json` (étape 29) ; ancienne base : 105 / 70 avec le frein adouci, 5 min 02 et 0 choc signalé (étape 25) ;
  2. chronos de `model_rl_conduite.json` sur les deux routes de mesure, puis rapport. Chocs au son, clips de ponts et RL à 8 réglages : faits ; volant des ponts écarté (étape 28) ;
  3. RL du volant arrêté (étape 27) : aucun gain. Tester la règle 105 / 70 telle quelle dans 3 ou 4 autres conditions (nuit, météo, cartes) ;
  4. vérifier la vision sur les ponts dès qu'on en trouve un.
- **Si le RL a du mal au départ :** réenregistrer le dataset supervisé dans la fenêtre fixe et réentraîner `model.pth` (étape 10).
- **Plus tard :** adapter le système à Forza Horizon.

---

## Modèle d'entrée

À copier à la fin de « Les étapes », puis ajouter une ligne au tableau de la vue d'ensemble et mettre à jour « Où en est le projet ».

```markdown
### Étape N : titre court

**Date :** JJ/MM/AAAA · **Auteur :** prénom

**Commits :** `abc1234` message du commit

**Ce qui a été fait :** ...

**Pourquoi :** ...

**Résultat :** ce qui a marché, ce qui n'a pas marché, chiffres si possible.

**Décision / suite :** ...
```
