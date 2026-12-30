"""Entraîne le nouveau conducteur (conducteur.py) sur la conduite de Nathan.

    uv run python train_conducteur.py

Mêmes clips, mêmes parts et mêmes clips de test que model_rapide.pth, donc sans les ponts : ils avaient abîmé la conduite
ailleurs (HISTORIQUE, étape 28). Enregistre deux fichiers : volant et pédales, et le même réseau en volant seul. Les pédales ne s'apprennent que sur les clips rapides : ailleurs,
Nathan roulait calmement ou se remettait sur la route. La vitesse n'est connue que dans ces clips ; pendant l'entraînement,
elle est aussi cachée de temps en temps, pour que le volant sache s'en passer.
"""

import argparse
import csv
import os

import cv2
import numpy as np
import torch

from conducteur import PEDAL_LEVELS, STEER_LEVELS, DriverNet, save
from model import SteeringNet
from processing import process_frame
from train import DRIVING, group_shares, keep_mask, read_steering, split_runs

MODEL_PATH = "model_conducteur.pth"
WHEEL_PATH = "model_conducteur_volant.pth"
LEFT_OUT = "bridge"
OLD_MODEL = "model_rapide.pth"
STEPS = 4000
BATCH_SIZE = 256
LEARNING_RATE = 2e-3
HIDE_SPEED = 0.15
PEDAL_WEIGHT = 0.5  # Le volant compte deux fois plus que les pédales


def load_group(run_dirs, fast):
    images, steering, pedals, kmh = [], [], [], []
    for run in run_dirs:
        with open(os.path.join(run, "driving_log.csv"), newline="") as file:
            rows = list(csv.DictReader(file))
        keep = keep_mask(rows)
        steering.append(read_steering(rows)[keep])
        pedals.append(np.array([float(r["throttle"]) - float(r["brake"]) if fast else np.nan for r in rows])[keep])
        kmh.append(np.array([float(r["kmh"]) if fast and r["kmh"] else np.nan for r in rows])[keep])
        for row in (r for r, kept in zip(rows, keep) if kept):
            image = process_frame(cv2.imread(os.path.join(run, row["image_path"].replace("\\", "/"))))
            images.append(torch.from_numpy(image).permute(2, 0, 1).half())
    return torch.stack(images), *(torch.tensor(np.concatenate(v), dtype=torch.float32) for v in (steering, pedals, kmh))


def load(runs, device):
    parts = [load_group(dirs, name == "fast") for name, dirs in runs.items()]
    groups = torch.cat([torch.full((len(p[0]),), i) for i, p in enumerate(parts)])
    return [torch.cat(values).to(device) for values in zip(*parts)] + [groups.to(device)]


def two_nearest(values, levels):
    """Bonne réponse partagée entre les deux gestes voisins : 0,23 -> surtout 0,2, un peu 0,3."""
    place = ((values.clamp(-1, 1) + 1) / 2 * (levels - 1)).clamp(0, levels - 1)
    low = place.floor().long().clamp(max=levels - 2)
    target = torch.zeros(len(values), levels, device=values.device)
    target.scatter_(1, low[:, None], (1 - (place - low))[:, None])
    return target.scatter_(1, low[:, None] + 1, (place - low)[:, None])


def train_net(data, shares, device, seed=0, steps=STEPS):
    images, steering, pedals, kmh, groups = data
    torch.manual_seed(seed)
    weights = torch.zeros(len(groups), device=device)
    for group, share in enumerate(shares):
        weights[groups == group] = share / (groups == group).sum()
    net = DriverNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=steps)
    for _ in range(steps):
        i = torch.multinomial(weights, BATCH_SIZE, replacement=True)
        flip = torch.rand(BATCH_SIZE, device=device) < 0.5
        x = images[i].float()
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        s = torch.where(flip, -steering[i], steering[i])
        v = torch.where(torch.rand(BATCH_SIZE, device=device) < HIDE_SPEED, torch.nan, kmh[i])
        known = ~torch.isnan(pedals[i])
        steer_scores, pedal_scores = net(x, v)
        loss = torch.nn.functional.cross_entropy(steer_scores, two_nearest(s, STEER_LEVELS))
        if known.any():
            loss = loss + PEDAL_WEIGHT * torch.nn.functional.cross_entropy(
                pedal_scores[known], two_nearest(pedals[i][known], len(PEDAL_LEVELS)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return net.eval()


@torch.no_grad()
def predict(function, *inputs):
    """function appliquée par morceaux ; retourne un tableau (images, sorties)."""
    parts = [function(*chunk) for chunk in zip(*(v.split(1024) for v in inputs))]
    parts = [torch.stack(p, 1) if isinstance(p, tuple) else p[:, None] for p in parts]
    return torch.cat(parts).float().cpu().numpy()


def report(names, data, old, net):
    images, steering, pedals, kmh, groups = data
    truth, group = steering.cpu().numpy(), groups.cpu().numpy()
    before = predict(lambda x: old(x.float()), images)[:, 0]
    after = predict(lambda x, v: net.drive(x.float(), v), images, kmh)
    blind = predict(lambda x: net.drive(x.float(), torch.full((len(x),), torch.nan, device=x.device)), images)[:, 0]
    print(f"{'Volant, clips de test':22s}{'images':>8s}{'erreur ancien':>15s}{'nouveau':>9s}{'sans vitesse':>14s}"
          f"{'force en serré ancien':>23s}{'nouveau':>9s}")
    for g, name in enumerate(names):
        m = group == g
        sharp = m & (np.abs(truth) > 0.6)
        force = [(p[sharp] * np.sign(truth[sharp])).mean() / np.abs(truth[sharp]).mean() if sharp.any() else np.nan
                 for p in (before, after[:, 0])]
        errors = [((p[m] - truth[m]) ** 2).mean() for p in (before, after[:, 0], blind)]
        print(f"{name:22s}{m.sum():8d}{errors[0]:15.4f}{errors[1]:9.4f}{errors[2]:14.4f}{force[0]:22.0%} {force[1]:8.0%}")
    known = ~np.isnan(pedals.cpu().numpy())
    real, guess = pedals.cpu().numpy()[known], after[known, 1]
    print(f"Pédales, clips rapides de test : corrélation {np.corrcoef(real, guess)[0, 1]:.2f} | moyenne Nathan {real.mean():+.2f}, "
          f"conducteur {guess.mean():+.2f} | à fond {(real > 0.9).mean():.0%} / {(guess > 0.9).mean():.0%} | "
          f"frein {(real < -0.05).mean():.0%} / {(guess < -0.05).mean():.0%}")


def main():
    parser = argparse.ArgumentParser(description="Entraîne le conducteur (volant et pédales, avec la vitesse)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_runs, test_runs = split_runs()
    for runs in (train_runs, test_runs):
        runs.pop(LEFT_OUT, None)
    names = list(train_runs)
    assert names[0] == DRIVING
    print("Lecture des images...", flush=True)
    data, test = load(train_runs, device), load(test_runs, device)
    print(f"{len(data[0])} images d'entraînement, {len(test[0])} de test", flush=True)
    net = train_net(data, group_shares(names), device, args.seed)
    old = SteeringNet().to(device)
    old.load_state_dict(torch.load(OLD_MODEL, map_location=device))
    report(names, test, old.eval(), net)
    save(net, MODEL_PATH)
    net.pedals = False
    save(net, WHEEL_PATH)
    print(f"Enregistrés : {MODEL_PATH} (volant et pédales) et {WHEEL_PATH} (volant seul)")


if __name__ == "__main__":
    main()
