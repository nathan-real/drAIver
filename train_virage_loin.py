"""Entraîne model_virage_loin.pth : quel est le virage le plus serré dans les 1,5 s à venir ?

  uv run python train_virage_loin.py

La réponse est dans les enregistrements : le braquage du conducteur quelques images plus loin. Le clip rapide VAL_RUN
n'est jamais vu à l'entraînement : il sert au test et au réglage des seuils.
"""

import csv
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from processing import process_frame
from train import CATEGORIES, DRIVING_RUNS, VAL_DRIVING_RUN, keep_mask, smooth
from virage_loin import MODEL_PATH, WINDOWS, FarTurnNet

VAL_RUN = "run_20261223_210705"
FAST_SHARE = 0.7  # Part des clips rapides dans chaque lot
SLOW_STEP = 2  # Une image sur 2 des autres clips : deux images voisines se ressemblent
STEPS = 3500
BATCH = 128
STRAIGHT_SHARE, TIGHT_SHARE = 0.55, 0.90  # Seuils : 55 % des images sans ralentir, 10 % ralenties au maximum


def load_run(run_dir, step=1):
    """Retourne (images en uint8, braquage le plus fort par tranche), sans les images proches d'une erreur signalée."""
    with open(os.path.join(run_dir, "driving_log.csv"), newline="") as file:
        rows = list(csv.DictReader(file))
    steering = np.abs(smooth(np.array([float(r["steering"]) for r in rows])))
    keep, end = keep_mask(rows), WINDOWS[-1][1]
    index = [i for i in range(0, len(rows) - end, step) if keep[i : i + end].all()]
    labels = [[steering[i + a : i + b].max() for a, b in WINDOWS] for i in index]

    def read(i):
        image = process_frame(cv2.imread(os.path.join(run_dir, rows[i]["image_path"].replace("\\", "/"))))
        return np.round(image * 255).astype(np.uint8).transpose(2, 0, 1)

    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(read, index))
    return images, labels


def load_runs(runs, device, step=1):
    images, labels = [], []
    for run in runs:
        new_images, new_labels = load_run(run, step)
        images += new_images
        labels += new_labels
    return torch.from_numpy(np.stack(images)).to(device), torch.tensor(np.array(labels), dtype=torch.float32, device=device)


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast = sorted(glob.glob(CATEGORIES["rapide"][0]))
    slow = sorted(glob.glob(CATEGORIES["foret"][0])) + [r for r in sorted(glob.glob(DRIVING_RUNS))
                                                        if os.path.basename(r) != VAL_DRIVING_RUN]
    print("Chargement des images...")
    x_fast, y_fast = load_runs([r for r in fast if os.path.basename(r) != VAL_RUN], device)
    x_slow, y_slow = load_runs(slow, device, SLOW_STEP)
    x_val, y_val = load_runs([r for r in fast if os.path.basename(r) == VAL_RUN], device)
    print(f"{len(x_fast)} images rapides, {len(x_slow)} autres, {len(x_val)} de test")

    net = FarTurnNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, STEPS)
    n_fast = round(FAST_SHARE * BATCH)
    for step in range(1, STEPS + 1):
        i = torch.randint(len(x_fast), (n_fast,), device=device)
        j = torch.randint(len(x_slow), (BATCH - n_fast,), device=device)
        x = torch.cat([x_fast[i], x_slow[j]]).float() / 255
        y = torch.cat([y_fast[i], y_slow[j]])
        flip = torch.rand(BATCH, device=device) < 0.5  # Miroir : la force du virage ne change pas
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(net(x), y)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 700 == 0:
            print(f"  étape {step}/{STEPS} | erreur {loss.item():.4f}")

    net.eval()
    with torch.no_grad():
        guess = torch.cat([net(part.float() / 255) for part in x_val.split(1024)])
        net.low.copy_(torch.quantile(guess, STRAIGHT_SHARE, dim=0))
        net.high.copy_(torch.quantile(guess, TIGHT_SHARE, dim=0))
    for k, (start, end) in enumerate(WINDOWS):
        corr = np.corrcoef(guess[:, k].cpu(), y_val[:, k].cpu())[0, 1]
        print(f"{start / 15:.1f} à {end / 15:.1f} s : corrélation {corr:.2f}, seuils {net.low[k]:.2f} et {net.high[k]:.2f}")
    torch.save(net.state_dict(), MODEL_PATH)
    print(f"Modèle : {MODEL_PATH}")


if __name__ == "__main__":
    main()
