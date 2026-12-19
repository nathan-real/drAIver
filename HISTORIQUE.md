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

## Où en est le projet

*À mettre à jour à chaque nouvelle étape.*

- **Ce qui marche :** le modèle supervisé (second modèle, `model.pth`) suit la route seul avec un accélérateur fixe.
- **En cours :** valider le module RL dans le vrai jeu, sur la branche `rl`.
- **Prochaines étapes :**
  1. vérifier la vision en conduisant (`debug_vision.py`) ;
  2. calibrer la couleur de la route et l'échelle de vitesse (`calibrate.py`) ;
  3. vérifier le bouton de respawn ;
  4. lancer un court entraînement RL (`train_rl.py --updates 5`) en surveillant la voiture, puis ajuster les récompenses.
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
