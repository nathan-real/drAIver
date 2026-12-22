"""Entraîne le modèle qui annonce les virages (option --anticipate de main.py).

    uv run python train_virage.py

Même réseau et mêmes images que train.py, mais la réponse à trouver est notre braquage AHEAD_FRAMES images PLUS TARD
(~0,5 s). Le modèle ne conduit pas : la direction reste celle de model.pth. Il sert seulement à ralentir plus tôt
(regle_vitesse.py). Seules les sessions de conduite normale servent : les clips courts commencent hors de la route
ou n'ont pas assez de suite.
"""

import numpy as np
import torch

from model import SteeringNet
from train import DRIVING, load_run, split_runs

MODEL_PATH = "model_virage.pth"
AHEAD_FRAMES = 8  # ~0,5 s à 15 images/s. Viser 1 s n'annonçait pas plus de virages (HISTORIQUE.md, étape 18)
EPOCHS = 15
BATCH_SIZE = 256
LEARNING_RATE = 2e-3  # Maximum du cycle : monte puis redescend pendant l'entraînement
SEED = 42


def load_ahead(run_dirs):
    """Images et braquage AHEAD_FRAMES plus tard. La fin de chaque session n'a pas de suite : on l'enlève."""
    images, targets = [], []
    for run_dir in run_dirs:
        run_images, steering = load_run(run_dir)
        images += run_images[:-AHEAD_FRAMES]
        targets.append(steering[AHEAD_FRAMES:])
    return torch.stack(images), torch.tensor(np.concatenate(targets), dtype=torch.float32)


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_runs, val_runs = split_runs()
    images, targets = (t.to(device) for t in load_ahead(train_runs[DRIVING]))
    val_images, val_targets = (t.to(device) for t in load_ahead(val_runs[DRIVING]))
    print(f"{len(images)} images d'entraînement, {len(val_images)} de test")

    model = SteeringNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    steps = len(images) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=EPOCHS * steps)

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(images), device=device)
        for step in range(steps):
            batch = order[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
            x, y = images[batch], targets[batch]
            # Image en miroir une fois sur deux : la direction change de signe
            flip = torch.rand(len(batch), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            y = torch.where(flip, -y, y)
            loss = torch.nn.functional.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            predicted = torch.cat([model(x) for x in val_images.split(1024)])
        print(f"Epoch {epoch + 1}/{EPOCHS} | test : {torch.nn.functional.mse_loss(predicted, val_targets):.4f}")

    # Dernière version gardée (pas la meilleure sur le test) : la note de test reste honnête
    correlation = np.corrcoef(predicted.cpu().numpy(), val_targets.cpu().numpy())[0, 1]
    print(f"Corrélation avec notre braquage {AHEAD_FRAMES} images plus tard : {correlation:.2f}")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Modèle enregistré : {MODEL_PATH}")


if __name__ == "__main__":
    main()
