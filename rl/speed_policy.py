"""Réseau acteur-critique du RL de vitesse : petit, car la route est déjà résumée par les modèles supervisés.

Entrée (speed_env.OBS_SIZE valeurs) : vitesse, volant, annonce et cible récents, plus 100 valeurs internes de model.pth
et model_virage.pth. Sortie : l'écart de vitesse (loi normale). La dernière couche part de zéro : au départ, l'IA
propose un écart nul en moyenne, donc conduit comme la règle.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .speed_env import N_EXTRA, N_FEATURES, N_SCALARS

HIDDEN = 64


def mlp(inputs, outputs=1):
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
                         nn.Linear(HIDDEN, outputs))


class SpeedPolicy(nn.Module):
    ACTION_DIM = RAW_DIM = 1

    def __init__(self, init_std=0.3, min_std=0.05, two_settings=False, scalars=N_SCALARS):
        """two_settings : une sortie pour les lignes droites et une pour les virages, chacune avec son hasard.
        scalars : nombre de mesures avant les valeurs internes (différent pour le RL du volant)."""
        super().__init__()
        self.two, self.scalars = two_settings, scalars
        # Les valeurs internes n'ont pas d'échelle connue : on les ramène à une échelle fixe
        self.norm = nn.LayerNorm(N_FEATURES, elementwise_affine=False)
        inputs = scalars + N_FEATURES + N_EXTRA * two_settings
        self.actor, self.critic = mlp(inputs, 1 + two_settings), mlp(inputs)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.tensor([float(init_std)] * (1 + two_settings)).log())
        self.min_log_std = float(torch.tensor(float(min_std)).log())

    def _prepare(self, x):
        end = self.scalars + N_FEATURES
        return torch.cat([x[:, :self.scalars], self.norm(x[:, self.scalars:end]), x[:, end:]], dim=1)

    @property
    def std(self):
        return self.log_std.clamp(min=self.min_log_std, max=0.0).exp()

    def _normal(self, x):
        if not self.two:
            return Normal(self.actor(x), self.std)
        turn = x[:, self.scalars + N_FEATURES].long().unsqueeze(1)  # Seul le réglage de la portion actuelle compte
        return Normal(self.actor(x).gather(1, turn), self.std[turn])

    @torch.no_grad()
    def act(self, x, deterministic=False):
        x = self._prepare(x)
        normal = self._normal(x)
        raw = normal.mean if deterministic else normal.sample()
        return raw, normal.log_prob(raw).sum(-1), self.critic(x).squeeze(1)

    def value(self, x):
        return self.critic(self._prepare(x)).squeeze(1)

    def evaluate(self, x, raw):
        x = self._prepare(x)
        normal = self._normal(x)
        return normal.log_prob(raw).sum(-1), normal.entropy().sum(-1), self.critic(x).squeeze(1)

    def actor_parameters(self):
        return list(self.actor.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.critic.parameters())


class ButtonPolicy(SpeedPolicy):
    """Choix entre 5 corrections du volant au lieu d'une valeur libre (1 = correction maximale).

    Au départ, « rien » a 7 chances sur 10, quelle que soit la situation. Sans hasard, on prend le choix le plus probable."""

    BUTTONS = (-1.0, -0.5, 0.0, 0.5, 1.0)

    def __init__(self, scalars, nothing=0.7):
        super().__init__(scalars=scalars)
        del self.log_std  # Le hasard vient des probabilités des boutons
        self.actor = mlp(scalars + N_FEATURES, len(self.BUTTONS))
        nn.init.zeros_(self.actor[-1].weight)
        other = (1 - nothing) / (len(self.BUTTONS) - 1)
        start = torch.tensor([nothing if b == 0 else other for b in self.BUTTONS])
        self.actor[-1].bias.data.copy_(start.log())
        self.register_buffer("buttons", torch.tensor(self.BUTTONS))

    @torch.no_grad()
    def act(self, x, deterministic=False):
        x = self._prepare(x)
        choice = Categorical(logits=self.actor(x))
        index = choice.probs.argmax(-1) if deterministic else choice.sample()
        return self.buttons[index].unsqueeze(1), choice.log_prob(index), self.critic(x).squeeze(1)

    def evaluate(self, x, raw):
        x = self._prepare(x)
        choice = Categorical(logits=self.actor(x))
        index = (raw - self.buttons).abs().argmin(1)  # raw : (n, 1), une valeur de bouton
        return choice.log_prob(index), choice.entropy(), self.critic(x).squeeze(1)

    def actor_parameters(self):
        return list(self.actor.parameters())
