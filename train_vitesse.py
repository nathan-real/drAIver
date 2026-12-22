"""Entraîne le modèle qui estime la vitesse à l'image (model_vitesse.pth), avec dataset/vitesse.

    uv run python train_vitesse.py

Une session entière est gardée pour le test. L'erreur affichée est mesurée comme pendant la conduite : 15 estimations
par seconde, avec le même lissage que LiveSpeed.
"""

import glob
import os

import numpy as np
import torch

from enregistrer_vitesse import OUTPUT_DIR, load_session
from vitesse_image import MODEL_PATH, N_FRAMES, NOMINAL_SPAN, SMOOTHING_CALLS, WINDOWS, SpeedNet, to_kmh

VAL_RUN = "run_20261222_222745"  # Session gardée pour le test
STEPS = 2000
BATCH_SIZE = 128
LEARNING_RATE = 2e-3  # Maximum du cycle : monte puis redescend pendant l'entraînement
DOUBLE_STRIDE = 0.25  # Part des exemples avec une image sur deux : le modèle accepte une capture plus lente
SEED = 42


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = sorted(glob.glob(os.path.join(OUTPUT_DIR, "run_*")))
    bands, times, speeds, usable, is_val = [], [], [], [], []
    for run in runs:
        b, t, v, _ = load_session(run)
        bands.append(np.array(b))
        times.append(t)
        speeds.append(v)
        # Il faut des images avant (jusqu'à 2 x 3) et une vitesse connue
        usable.append(~np.isnan(v) & (np.arange(len(t)) >= 2 * (N_FRAMES - 1)))
        is_val.append(np.full(len(t), os.path.basename(run) == VAL_RUN))
    bands = torch.from_numpy(np.concatenate(bands)).to(device)
    usable, is_val = np.concatenate(usable), np.concatenate(is_val)
    times, speeds = np.concatenate(times), np.concatenate(speeds)
    t_gpu = torch.from_numpy(times).to(device)
    v_gpu = torch.from_numpy(np.nan_to_num(speeds)).float().to(device)
    train = torch.from_numpy(np.flatnonzero(usable & ~is_val)).to(device)
    print(f"{len(runs)} sessions, {len(train)} images d'entraînement, {is_val.sum()} de test")

    model = SpeedNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=STEPS)

    def example(index, stride):
        images = torch.stack([bands[index - k * stride] for k in range(N_FRAMES)], 1)
        return images, (t_gpu[index] - t_gpu[index - (N_FRAMES - 1) * stride]).float()

    for step in range(STEPS):
        index = train[torch.randint(len(train), (BATCH_SIZE,), device=device)]
        stride = 1 + (torch.rand(BATCH_SIZE, device=device) < DOUBLE_STRIDE).long()
        images, span = example(index, stride)
        flip = torch.rand(BATCH_SIZE, device=device) < 0.5
        images = torch.where(flip[:, None, None, None], images.flip(3), images)
        target = v_gpu[index] / 100 * span / NOMINAL_SPAN  # Le défilement attendu pour cette durée
        loss = torch.nn.functional.smooth_l1_loss(model(images), target, beta=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 500 == 0:
            print(f"Étape {step + 1}/{STEPS} | erreur d'entraînement {loss.item():.4f}", flush=True)

    model.eval()
    first, last = np.flatnonzero(is_val)[[0, -1]]
    for stride, name in ((1, "cadence normale"), (2, "une image sur deux")):
        ticks = np.arange(first + 2 * (max(WINDOWS) + N_FRAMES), last, 5)  # ~15 par seconde
        estimates = []
        with torch.no_grad():
            for window in WINDOWS:
                index = torch.from_numpy(ticks - window * stride).to(device)
                parts = []
                for part in index.split(512):
                    images, span = example(part, stride)
                    parts.append(to_kmh(model(images), span))
                estimates.append(torch.cat(parts).cpu().numpy())
        estimates = np.stack(estimates, 1)
        smooth = np.array([np.median(estimates[max(0, i - SMOOTHING_CALLS + 1) : i + 1]) for i in range(len(ticks))])
        known = ~np.isnan(speeds[ticks])
        error, truth = (smooth - speeds[ticks])[known], speeds[ticks][known]
        print(f"Test, {name} : erreur moyenne {np.abs(error).mean():.1f} km/h, "
              f"9 fois sur 10 sous {np.quantile(np.abs(error), 0.9):.0f} km/h")
        print("   écart moyen par vitesse :", ", ".join(
            f"{a}-{a + 30} : {error[(truth >= a) & (truth < a + 30)].mean():+.0f}" for a in range(0, 150, 30)))

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Modèle enregistré : {MODEL_PATH}")


if __name__ == "__main__":
    main()
