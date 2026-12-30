"""Nouveau conducteur : un seul réseau voit l'image ET la vitesse, et donne le volant ET les pédales (HISTORIQUE, étape 30).

Il remplace le volant (model_rapide.pth), l'annonce des virages et la vitesse visée. Entraînement : train_conducteur.py.

Pour chaque commande, il ne prédit pas une valeur mais une probabilité par geste possible. Nathan braque et accélère par
coups francs : un réseau qui prédit une seule valeur en fait une moyenne molle, un geste que Nathan ne fait jamais.
"""

import torch
import torch.nn as nn

KIND = "conducteur"
STEER_LEVELS = 21  # -1, -0,9, ... 0,9, 1
PEDAL_LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)  # Un seul axe : -1 = frein à fond, 0 = rien, 1 = accélérateur à fond
SHARP = (1.0, 3.0)  # Volant, pédales. 1 : moyenne des gestes selon leur probabilité ; plus grand : va vers le plus probable.
# À 3, les pédales sont à fond 55 % du temps sur les clips de test, comme Nathan (56 %) ; à 1, seulement 19 %

LAUNCH_KMH = 50.0  # En dessous, accélérateur à fond : les clips rapides ne montrent presque jamais un départ


def block(inputs, outputs, stride):
    return [nn.Conv2d(inputs, outputs, 3, stride, 1), nn.BatchNorm2d(outputs), nn.ReLU()]


class DriverNet(nn.Module):
    """(image de process_frame, vitesse en km/h ou NaN si inconnue) -> scores des gestes du volant et des pédales."""

    def __init__(self, sharp=SHARP, pedals=True):
        """pedals : False, le réseau ne sert que de volant et la règle de vitesse garde les pédales."""
        super().__init__()
        self.sharp, self.pedals = tuple(sharp), pedals
        self.features = nn.Sequential(
            *block(3, 32, (1, 2)), *block(32, 48, 2), *block(48, 64, 2), *block(64, 96, 2),
            nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(), nn.Dropout(0.4),
        )
        self.decide = nn.Sequential(nn.Linear(96 * 4 * 8 + 2, 128), nn.ReLU(), nn.Dropout(0.3),
                                    nn.Linear(128, STEER_LEVELS + len(PEDAL_LEVELS)))
        self.register_buffer("steer_levels", torch.linspace(-1, 1, STEER_LEVELS), persistent=False)
        self.register_buffer("pedal_levels", torch.tensor(PEDAL_LEVELS), persistent=False)

    def forward(self, images, kmh):
        known = ~torch.isnan(kmh)
        speed = torch.stack([torch.where(known, kmh / 100, 0.0), known.float()], 1)
        return self.decide(torch.cat([self.features(images), speed], 1)).split([STEER_LEVELS, len(PEDAL_LEVELS)], 1)

    def drive(self, images, kmh):
        """(volant, pédales), entre -1 et 1."""
        steer, pedals = self(images, kmh)
        return ((steer * self.sharp[0]).softmax(1) @ self.steer_levels,
                (pedals * self.sharp[1]).softmax(1) @ self.pedal_levels)


def split_pedals(axis, kmh):
    """Axe des pédales -> (accélérateur, frein), avec le démarrage forcé."""
    if kmh is not None and kmh < LAUNCH_KMH:
        return 1.0, 0.0
    return max(axis, 0.0), max(-axis, 0.0)


def save(net, path):
    torch.save({"kind": KIND, "sharp": net.sharp, "pedals": net.pedals, "weights": net.state_dict()}, path)


def is_driver(saved):
    return isinstance(saved, dict) and saved.get("kind") == KIND


def build(saved, device):
    net = DriverNet(saved["sharp"], saved["pedals"]).to(device)
    net.load_state_dict(saved["weights"])
    return net.eval()
