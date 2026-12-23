"""Annonce les virages jusqu'à 1,5 s à l'avance (option --loin de play_rl_vitesse.py).

À partir d'une image, model_virage_loin.pth prédit le braquage le plus fort dans trois tranches : 0 à 0,5 s, 0,5 à 1 s
et 1 à 1,5 s. Au-delà, l'image n'en dit presque plus rien (HISTORIQUE, étape 24). Entraînement : train_virage_loin.py.
"""

import torch
import torch.nn as nn

MODEL_PATH = "model_virage_loin.pth"
WINDOWS = ((0, 8), (8, 15), (15, 23))  # En images, à 15 par seconde


def block(inputs, outputs, stride):
    return [nn.Conv2d(inputs, outputs, 3, stride, 1), nn.BatchNorm2d(outputs), nn.ReLU()]


class FarTurnNet(nn.Module):
    """Image préparée par process_frame (3, 27, 128) -> braquage le plus fort (0 à 1) dans chaque tranche."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            *block(3, 32, (1, 2)), *block(32, 48, 2), *block(48, 64, 2), *block(64, 96, 2),
            nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(96 * 4 * 8, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(WINDOWS)),
        )
        # Prédictions (une par tranche) traitées comme une ligne droite, et comme un virage serré.
        # Réglées par train_virage_loin.py et enregistrées avec le modèle.
        self.register_buffer("low", torch.zeros(len(WINDOWS)))
        self.register_buffer("high", torch.ones(len(WINDOWS)))

    def forward(self, x):
        return self.layers(x)

    def turn(self, x):
        """Virage annoncé, de 0 (ligne droite) à 1 (serré) : la plus forte des trois tranches."""
        return ((self(x) - self.low) / (self.high - self.low)).clamp(0, 1).max(1).values


def load(path, device):
    net = FarTurnNet().to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.eval()
