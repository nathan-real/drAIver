import argparse
import csv
import glob
import os
import random

import cv2
import matplotlib

matplotlib.use("Agg")  # Sauvegarde la courbe sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import SteeringNet
from processing import process_frame

DRIVING_RUNS = "dataset/driving/run_*"
VAL_DRIVING_RUN = "run_20261025_152111"  # Session complète gardée pour le test

# Clips courts enregistrés avec recorder.py, par catégorie :
#   (dossiers, part de chaque lot, 1 clip sur N gardé pour le test)
# La conduite normale prend le reste. Une catégorie sans clip est ignorée : sa part revient à la conduite.
# Clips rapides en majorité : meilleure des recettes comparées le 23/12/2026 (HISTORIQUE, étape 24).
CATEGORIES = {
    "recovery": ("dataset/recovery/run_*", 0.20, 10),
    "forest": ("dataset/forest/run_*", 0.10, 5),
    "bridge": ("dataset/bridge/run_*", 0.05, 5),
    "fast": ("dataset/fast/run_*", 0.55, 5),
}
DRIVING = "driving"  # Nom de la conduite normale dans les affichages

MODEL_PATH = "model.pth"
PLOT_PATH = "loss.png"

EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
MISTAKE_BEFORE, MISTAKE_AFTER = 45, 45  # Images ignorées autour d'une erreur signalée (rond) : 3 s avant, 3 s après
SMOOTHING_WINDOW = 5  # Nombre d'images de la moyenne glissante (impair)
SEED = 42


def smooth(values):
    # Moyenne glissante, en répétant les valeurs du bord pour garder la même longueur
    half = SMOOTHING_WINDOW // 2
    padded = np.pad(values, half, mode="edge")
    kernel = np.ones(SMOOTHING_WINDOW) / SMOOTHING_WINDOW
    return np.convolve(padded, kernel, mode="valid")


def keep_mask(rows):
    # Clips rapides : on n'apprend pas des images autour d'une erreur signalée par le conducteur
    keep = np.ones(len(rows), bool)
    for i, row in enumerate(rows):
        if row.get("erreur") == "1":
            keep[max(0, i - MISTAKE_BEFORE) : i + MISTAKE_AFTER + 1] = False
    return keep & ~ignored(rows)


def ignored(rows):
    # Images où la manette a donné un faux geste (à-coups des clips de ponts) : colonne « ignore », facultative
    return np.array([row.get("ignore") == "1" for row in rows], bool)


def read_steering(rows):
    """Volant lissé. Les faux gestes sont d'abord remplacés par une ligne entre leurs voisins : sinon, le lissage les
    étalerait sur les bonnes images d'à côté."""
    steering, good = np.array([float(row["steering"]) for row in rows]), ~ignored(rows)
    if good.any():
        places = np.arange(len(rows))
        steering = np.interp(places, places[good], steering[good])
    return smooth(steering)


def lead_labels(steering, keep, lead):
    """Donne à chaque image le geste fait `lead` images plus tard. Les dernières images, sans réponse, sont retirées."""
    if lead == 0:
        return steering, keep
    later = np.concatenate([steering[lead:], np.zeros(lead)])
    kept = np.concatenate([keep[:-lead] & keep[lead:], np.zeros(lead, bool)])
    return later, kept


def load_run(run_dir, lead=0):
    with open(os.path.join(run_dir, "driving_log.csv"), newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    steering = read_steering(rows)
    steering, keep = lead_labels(steering, keep_mask(rows), lead)
    images = []
    for row in (row for row, kept in zip(rows, keep) if kept):
        image_path = os.path.join(run_dir, row["image_path"].replace("\\", "/"))
        # Même traitement que dans main.py, puis passage au format (C, H, L) de PyTorch
        image = process_frame(cv2.imread(image_path))
        images.append(torch.from_numpy(image).permute(2, 0, 1))

    return images, steering[keep]


def load_runs(runs, lead=0):
    """Charge {catégorie: [dossiers]}. Retourne (images, directions, numéro de catégorie de chaque image)."""
    all_images, all_steering, all_groups = [], [], []

    for group, run_dirs in enumerate(runs.values()):
        for run_dir in run_dirs:
            images, steering = load_run(run_dir, lead)
            all_images += images
            all_steering.append(steering)
            all_groups += [group] * len(images)

    return (
        torch.stack(all_images),
        torch.tensor(np.concatenate(all_steering), dtype=torch.float32),
        torch.tensor(all_groups),
    )


def split_runs():
    """Retourne (entraînement, test) : deux dictionnaires {catégorie: [dossiers]} de mêmes catégories."""
    # On sépare par session entière : deux images qui se suivent sont presque identiques
    driving = sorted(glob.glob(DRIVING_RUNS))
    val = {DRIVING: [run for run in driving if os.path.basename(run) == VAL_DRIVING_RUN]}
    train = {DRIVING: [run for run in driving if run not in val[DRIVING]]}

    for name, (pattern, _, val_every) in CATEGORIES.items():
        clips = sorted(glob.glob(pattern))
        if not clips:
            continue
        if len(clips) == 1:
            raise ValueError(f"Un seul clip « {name} » : il en faut au moins 2 (un pour le test).")
        val[name] = clips[::val_every]
        train[name] = [clip for clip in clips if clip not in val[name]]

    return train, val


def group_shares(names):
    # Part de chaque catégorie présente ; la conduite normale prend ce qui reste
    shares = {name: CATEGORIES[name][1] for name in names if name != DRIVING}
    shares[DRIVING] = 1 - sum(shares.values())
    return [shares[name] for name in names]


def sample_weights(groups, shares):
    # Poids choisis pour que chaque catégorie pèse sa part, malgré son nombre d'images
    weights = torch.zeros(len(groups))
    for group, share in enumerate(shares):
        weights[groups == group] = share / (groups == group).sum()
    return weights


class DrivingDataset(Dataset):
    def __init__(self, images, steering, flip=False):
        self.images = images
        self.steering = steering
        self.flip = flip

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, steering = self.images[index], self.steering[index]

        # Image en miroir : la direction change de signe
        if self.flip and random.random() < 0.5:
            image, steering = torch.flip(image, dims=[2]), -steering

        return image, steering


def run_train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, steering in loader:
        images, steering = images.to(device), steering.to(device)

        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(images), steering)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def squared_errors(model, images, steering, device):
    # Erreur au carré de chaque image de test
    model.eval()
    errors = []

    for start in range(0, len(images), 512):
        batch = images[start : start + 512].to(device)
        target = steering[start : start + 512].to(device)
        errors.append((model(batch) - target).pow(2).cpu())

    return torch.cat(errors)


def evaluate(model, images, steering, weights, device):
    # Erreur pondérée, avec le même équilibre entre catégories qu'à l'entraînement
    errors = squared_errors(model, images, steering, device)
    return ((errors * weights).sum() / weights.sum()).item()


def print_comparison(names, groups, old_errors, new_errors):
    # Erreur par catégorie, sur les mêmes images de test : ancien modèle contre nouveau
    print(f"{'Erreur de test (MSE)':22s} {'images':>7s} {'ancien':>8s} {'nouveau':>8s}")
    for group, name in enumerate(names):
        selected = groups == group
        old = f"{old_errors[selected].mean():8.4f}" if old_errors is not None else f"{'-':>8s}"
        print(f"{name:22s} {selected.sum():7d} {old} {new_errors[selected].mean():8.4f}")


def save_plot(train_losses, val_losses, path=PLOT_PATH, ymax=None):
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label="Entraînement")
    plt.plot(epochs, val_losses, label="Test")
    plt.xlabel("Epoch")
    plt.ylabel("Erreur (MSE)")
    plt.title("Courbe d'apprentissage")
    plt.ylim(0, ymax)
    plt.legend()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Entraîne le modèle de direction.")
    parser.add_argument("--output", default=MODEL_PATH, help="Fichier du nouveau modèle, comparé à model.pth")
    parser.add_argument("--lead", type=int, default=0,
                        help="Apprend le geste fait N images plus tard (15 par seconde), pour compenser le retard")
    args = parser.parse_args()
    output = args.output

    random.seed(SEED)
    torch.manual_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_runs, val_runs = split_runs()
    if not val_runs[DRIVING]:
        raise ValueError(f"{VAL_DRIVING_RUN} not found in {DRIVING_RUNS}")
    names = list(train_runs)
    shares = group_shares(names)

    print("Loading images...")
    train_images, train_steering, train_groups = load_runs(train_runs, args.lead)
    val_images, val_steering, val_groups = load_runs(val_runs, args.lead)
    train_weights = sample_weights(train_groups, shares)
    for group, (name, share) in enumerate(zip(names, shares)):
        count = (train_groups == group).sum().item()
        repeats = share * len(train_images) / count  # Trop élevé : le modèle risque d'apprendre ces clips par cœur
        print(f"  {name:13s} {len(train_runs[name]):4d} runs, {count:6d} images, {share:4.0%} des lots "
              f"(chaque image vue ~{repeats:.1f} fois par epoch) | test : {len(val_runs[name])} runs, "
              f"{(val_groups == group).sum()} images")

    train_dataset = DrivingDataset(train_images, train_steering, flip=True)
    sampler = WeightedRandomSampler(
        train_weights, num_samples=len(train_dataset)
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_weights = sample_weights(val_groups, shares)

    model = SteeringNet().to(device)

    # Erreurs du modèle actuel, mesurées avant qu'il soit remplacé, pour comparer à la fin
    old_errors = None
    if os.path.exists(MODEL_PATH):
        old_model = SteeringNet().to(device)
        old_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        old_errors = squared_errors(old_model, val_images, val_steering, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_train_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_images, val_steering, val_weights, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        message = f"Epoch {epoch:2d}/{EPOCHS} | train {train_loss:.4f} | test {val_loss:.4f}"

        # On garde uniquement le modèle qui a le meilleur score sur le test
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output)
            message += " | saved"

        print(message)

    plot = PLOT_PATH if output == MODEL_PATH else output.replace("model", "loss").replace(".pth", ".png")
    save_plot(train_losses, val_losses, plot)
    model.load_state_dict(torch.load(output, map_location=device))  # Le meilleur, pas le dernier
    print_comparison(names, val_groups, old_errors, squared_errors(model, val_images, val_steering, device))
    print(f"Best test loss: {best_val_loss:.4f}. Model: {output}, curve: {plot}.")


if __name__ == "__main__":
    main()
