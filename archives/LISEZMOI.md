# Archives

Ce qui ne sert plus à faire conduire la voiture, gardé pour le rapport et pour comprendre le projet. Le récit complet est dans [HISTORIQUE.md](../HISTORIQUE.md).

| Élément | Ce que c'est | Pourquoi il est ici | Étape |
|---|---|---|---|
| `simulation.py` | Premier test de la manette virtuelle, avec de faux mouvements | Remplacé par `main.py` | 2 |
| `modeles/model_v1.pth`, `loss_v1.png` | Premier modèle supervisé | Remplacé | 4 |
| `modeles/model_v2.pth`, `loss_v2.png` | Deuxième modèle supervisé, avant les clips de forêt | Remplacé par `model.pth` | 6 |
| `modeles/model_rl.pth` | Meilleur modèle du premier RL | Pas un progrès sur le modèle supervisé | 18 |
| `modeles/model_rl_vitesse_plafond30.pth` | RL de vitesse limité à +30 km/h, vers la mise à jour 41 | Gardé pour comparer avec le plafond à +50 | 20 |
| `modeles/model_rl_vitesse_plafond50.pth` | RL de vitesse limité à +50 km/h, mise à jour 160 | Fin de la première longue session | 22 |
| `modeles/model_rl_vitesse_chocs.pth` | RL de vitesse avec chocs punis, mise à jour 41 de la session `143418` | Pas mieux que le plafond à +30 au chrono | 24 |
| `modeles/courbe_rl_vitesse.png` | Courbes de cette session | Pour le rapport | 22 |
| `modeles/model_rl_vitesse_105_70.pth` | IA de vitesse de la nuit du 24/12, base 105 / 70 | Copie de sauvegarde, chrono à faire | 26 |
| `modeles/courbe_rl_vitesse_105_70.png` | Courbes de cette session | Pour le rapport | 26 |
| `premier_rl/train_rl.py`, `play_rl.py` | Premier RL : direction et frein appris ensemble | Échec, remplacé par `train_rl_vitesse.py` | 8 à 18 |
| `premier_rl/RECAP_RL.txt` | Description technique de ce premier RL | Ne décrit pas le RL de vitesse | 8 à 18 |

Ces programmes marchent encore. Ils se lancent depuis la racine du projet :

```
uv run python archives/premier_rl/play_rl.py
uv run python main.py --model archives/modeles/model_v2.pth
```

Les modules du premier RL restent dans `rl/`, car le RL de vitesse en réutilise une grande partie (voir `rl/__init__.py`).
