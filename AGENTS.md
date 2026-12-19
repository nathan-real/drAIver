# Consignes pour les assistants IA

- Projet en français : code commenté, messages et documentation en français.
- **Tenir `HISTORIQUE.md` à jour.** Après chaque étape importante (nouveau modèle, nouvelles données, nouvelle approche, essai dans le jeu, échec, changement d'organisation du dépôt), ajouter une entrée à la fin de « Les étapes » avec le modèle d'entrée donné en bas du fichier, ajouter une ligne au tableau « Vue d'ensemble » et mettre à jour « Où en est le projet ». Ne jamais effacer les anciennes entrées.
- Les essais d'apprentissage par renforcement se font sur la branche `rl` ; `main` garde la version supervisée qui conduit.
- `train.py` et `main.py` doivent utiliser la même préparation d'image (`processing.py`) : si elle change, il faut réentraîner.
