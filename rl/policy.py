"""Réseau acteur-critique pour le RL, démarré à partir du modèle supervisé.

L'ACTEUR (la politique) reprend l'architecture de SteeringNet (model.py), avec trois
différences :
  1. la première convolution reçoit N images empilées (3*N canaux) au lieu d'une (3) ;
  2. plusieurs sorties au lieu d'une : direction (tanh) puis pédales (sigmoïde). Mode « toujours à
     fond » : direction et chance de freiner (2 sorties) ; ancien mode : direction, accélérateur, frein (3) ;
  3. pas de Dropout (il rendrait la politique aléatoire entre la collecte et l'apprentissage).

Le CRITIQUE estime la valeur d'une situation (la récompense future attendue). Il a son propre
réseau convolutif, initialisé au hasard : il apprend sans toucher aux réglages de l'acteur.

TRANSFERT DU MODÈLE SUPERVISÉ (`load_supervised`) :
  - les convolutions et les couches linéaires sont copiées telles quelles ;
  - la première convolution : poids copiés pour l'image COURANTE (les 3 derniers canaux),
    mis à ZÉRO pour les images passées. Au départ l'acteur ignore donc l'historique et
    donne exactement la même direction que model.pth. L'historique ne servira que si le RL
    y trouve un intérêt ;
  - pédales initialisées à `init_throttle` / `init_brake`, indépendamment de l'image
    (en mode « toujours à fond », seule la chance de freiner, faible : `brake_start_prob`).

FREIN « FORT OU RIEN » (mode « toujours à fond ») : la sortie frein est une probabilité. À chaque image, on tire
au sort : freiner ou non. Un freinage commencé est tenu plusieurs images (BrakeHold) ; pendant ce temps il n'y a
pas de décision de frein, donc rien à apprendre de ces images pour le frein. L'action brute contient une 3e
valeur, « décision libre » (1 ou 0), pour que PPO le sache. Avantage sur un frein progressif parti de presque
zéro : la correction d'un tirage au sort n'est pas écrasée au bord de la sigmoïde.
"""

import math

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal

from .config import PPOConfig


def conv_stack(in_channels):
    # Même enchaînement que SteeringNet.features (les indices 0, 2, 4, 6 sont les convolutions)
    return nn.Sequential(
        nn.Conv2d(in_channels, 24, kernel_size=5, stride=2, padding=2),  # 24 x 14 x 64
        nn.ReLU(),
        nn.Conv2d(24, 36, kernel_size=5, stride=2, padding=2),  # 36 x 7 x 32
        nn.ReLU(),
        nn.Conv2d(36, 48, kernel_size=3, stride=2, padding=1),  # 48 x 4 x 16
        nn.ReLU(),
        nn.Conv2d(48, 64, kernel_size=3, padding=1),  # 64 x 4 x 16
        nn.ReLU(),
    )


def mlp_head(outputs):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 4 * 16, 100),
        nn.ReLU(),
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, outputs),
    )


def logit(p):
    return math.log(p / (1.0 - p))


class BrakeHold:
    """Tient un freinage commencé pendant `hold_frames` images (mode « toujours à fond »)."""

    def __init__(self, hold_frames=8):
        self.hold_frames = max(1, int(hold_frames))
        self.reset()

    def reset(self):
        self.remaining = 0

    @property
    def active(self):
        """Vrai si le freinage en cours impose encore de freiner à la prochaine image."""
        return self.remaining > 0

    def update(self, braking):
        """À appeler après chaque action, avec le frein choisi. Retourne vrai si un freinage commence."""
        if self.remaining > 0:
            self.remaining -= 1
            return False
        if braking:
            self.remaining = self.hold_frames - 1
        return bool(braking)


class ActorCritic(nn.Module):
    def __init__(self, n_stack=4, init_std=(0.10, 0.15, 0.10), min_std=0.02, stack_stride=1, full_throttle=False):
        super().__init__()
        self.n_stack = n_stack
        self.stack_stride = stack_stride  # Écart entre images empilées : doit être le même au jeu qu'à l'entraînement
        self.full_throttle = full_throttle
        # Actions : (direction, frein) en mode « toujours à fond », sinon (direction, accélérateur, frein)
        self.ACTION_DIM = 2 if full_throttle else 3
        # Action brute mémorisée pour PPO : (direction, frein 0/1, décision de frein libre 0/1) en mode « toujours
        # à fond », les 3 actions sinon
        self.RAW_DIM = 3
        n_std = 1 if full_throttle else 3  # Le frein tiré au sort n'a pas d'écart-type
        if len(init_std) != n_std:
            raise ValueError(f"init_std doit avoir {n_std} valeurs, reçu {init_std}")
        self.min_log_std = math.log(min_std)

        self.actor_features = conv_stack(3 * n_stack)
        # Mode « toujours à fond » : la direction garde la tête du modèle supervisé, et le frein a sa propre petite
        # tête, pour apprendre plus vite (PPOConfig.brake_lr) sans dérégler la direction
        self.actor_head = mlp_head(1 if full_throttle else 3)
        self.brake_head = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 16, 64), nn.ReLU(), nn.Linear(64, 1)
        ) if full_throttle else None
        self.log_std = nn.Parameter(torch.log(torch.tensor(init_std, dtype=torch.float32)))

        self.critic_features = conv_stack(3 * n_stack)
        self.critic_head = mlp_head(1)

    # ----- Transfert depuis le modèle supervisé -----

    def load_supervised(self, state_dict, init_throttle=0.4, init_brake=0.02):
        """Charge les poids de model.pth (SteeringNet) dans l'acteur. Voir l'en-tête du fichier."""
        state = dict(state_dict)
        actor = self.actor_features.state_dict()
        for key in actor:
            if key == "0.weight":
                # (24, 3, 5, 5) -> (24, 3N, 5, 5) : image courante = derniers canaux, le reste à zéro
                weight = torch.zeros_like(actor[key])
                weight[:, -3:] = state["features.0.weight"]
                actor[key] = weight
            else:
                actor[key] = state[f"features.{key}"]
        self.actor_features.load_state_dict(actor)

        head = self.actor_head.state_dict()
        head["1.weight"], head["1.bias"] = state["regressor.1.weight"], state["regressor.1.bias"]
        head["3.weight"], head["3.bias"] = state["regressor.4.weight"], state["regressor.4.bias"]
        head["5.weight"] = torch.zeros_like(head["5.weight"])  # Pédales : indépendantes de l'image au départ
        head["5.bias"] = torch.zeros_like(head["5.bias"])
        head["5.weight"][0] = state["regressor.6.weight"][0]  # Ligne 0 = direction
        head["5.bias"][0] = state["regressor.6.bias"][0]
        if self.full_throttle:
            with torch.no_grad():  # Même chance de freiner partout au départ
                self.brake_head[3].weight.zero_()
                self.brake_head[3].bias.fill_(logit(init_brake))
        else:
            head["5.bias"][1] = logit(init_throttle)
            head["5.bias"][2] = logit(init_brake)
        self.actor_head.load_state_dict(head)

    # ----- Calcul -----

    @staticmethod
    def _normalize(x):
        # Les observations sont stockées en uint8 ; process_frame les donnait divisées par 255
        return x.float() / 255.0 if x.dtype == torch.uint8 else x

    def _outputs(self, x):
        features = self.actor_features(self._normalize(x))
        out = self.actor_head(features)
        return torch.cat([out, self.brake_head(features)], dim=1) if self.full_throttle else out

    def mean_action(self, x):
        """Direction et pédales ; en mode « toujours à fond » : direction et probabilité de freiner."""
        out = self._outputs(x)
        return torch.cat([torch.tanh(out[:, :1]), torch.sigmoid(out[:, 1:])], dim=1)

    def value(self, x):
        return self.critic_head(self.critic_features(self._normalize(x))).squeeze(1)

    def distributions(self, x):
        """(loi normale de la direction ou des 3 actions, tirage au sort du frein ou None)."""
        std = torch.clamp(self.log_std, min=self.min_log_std).exp()
        if self.full_throttle:
            out = self._outputs(x)
            return Normal(torch.tanh(out[:, :1]), std), Bernoulli(logits=out[:, 1])
        return Normal(self.mean_action(x), std), None

    @torch.no_grad()
    def act(self, x, deterministic=False, held_brake=False):
        """Retourne (action brute, log-probabilité, valeur). L'action brute est l'échantillon non
        borné : c'est lui qui sert aux calculs de PPO. Pour le jeu, passer par to_env_action.

        held_brake : un freinage commencé est encore tenu (BrakeHold.active) : on freine, sans décider.
        deterministic : pas de hasard sur la direction (ni sur les pédales de l'ancien mode). Le frein « fort
        ou rien » reste tiré au sort : une chance de 20 % par image pendant une seconde veut dire « freine
        presque sûrement », alors qu'un seuil à 50 % ne freinerait jamais."""
        normal, brake = self.distributions(x)
        raw = normal.mean if deterministic else normal.sample()
        if brake is not None:
            braking = torch.ones_like(raw) if held_brake else brake.sample()[:, None]
            free = torch.full_like(raw, 0.0 if held_brake else 1.0)
            raw = torch.cat([raw, braking, free], dim=1)
        return raw, self._log_prob(normal, brake, raw), self.value(x)

    @staticmethod
    def _log_prob(normal, brake, raw):
        if brake is None:
            return normal.log_prob(raw).sum(-1)
        # Frein tenu : pas une décision, donc aucune part dans la probabilité de l'action
        return normal.log_prob(raw[:, :1]).sum(-1) + raw[:, 2] * brake.log_prob(raw[:, 1])

    def evaluate(self, x, raw_action):
        normal, brake = self.distributions(x)
        entropy = normal.entropy().sum(-1)
        if brake is not None:
            entropy = entropy + raw_action[:, 2] * brake.entropy()
        return self._log_prob(normal, brake, raw_action), entropy, self.value(x)

    def to_env_action(self, raw):
        """Borne l'action pour le jeu : direction dans [-1, 1], pédales dans [0, 1]. En mode « toujours à
        fond », seulement (direction, frein 0 ou 1)."""
        raw = raw[:, : self.ACTION_DIM]
        low = torch.zeros(raw.shape[-1], device=raw.device)
        low[0] = -1.0
        return torch.minimum(torch.maximum(raw, low), torch.ones_like(raw))

    def actor_parameters(self):
        return list(self.actor_features.parameters()) + list(self.actor_head.parameters()) + [self.log_std]

    def brake_parameters(self):
        return list(self.brake_head.parameters()) if self.full_throttle else []

    def critic_parameters(self):
        return list(self.critic_features.parameters()) + list(self.critic_head.parameters())


def new_policy(config=None, n_stack=4, stack_stride=1, full_throttle=False):
    """Acteur-critique vide, avec le bon nombre d'actions et le bruit d'exploration du mode choisi."""
    config = config or PPOConfig()
    init_std = config.full_throttle_std if full_throttle else config.init_std
    return ActorCritic(n_stack, init_std, config.min_std, stack_stride, full_throttle)


def build_policy(supervised_path=None, config=None, n_stack=4, device="cpu", stack_stride=1, full_throttle=False):
    """Crée l'acteur-critique, et y charge le modèle supervisé si un chemin est donné."""
    config = config or PPOConfig()
    policy = new_policy(config, n_stack, stack_stride, full_throttle)
    if supervised_path:
        state = torch.load(supervised_path, map_location="cpu")
        brake = config.brake_start_prob if full_throttle else config.init_brake
        policy.load_supervised(state, config.init_throttle, brake)
    return policy.to(device)


def check_brake_format(data, path):
    """Refuse clairement les modèles d'avant le frein « fort ou rien » : leur réseau n'a pas la même forme."""
    if data.get("full_throttle") and not data.get("brake_on_off"):
        raise SystemExit(f"{path} date d'avant le 22/12/2026 (frein progressif) : il n'est plus compatible. "
                         "Relancez un entraînement, ou revenez au commit 1530ae5 pour le rejouer.")


def save_policy(policy, path):
    # Contrairement à model.pth, on sauvegarde aussi n_stack (forme de la 1re couche), l'écart entre
    # images empilées et le mode de pédales : sans eux, le modèle ne peut pas être rejoué correctement
    torch.save({"n_stack": policy.n_stack, "stack_stride": policy.stack_stride,
                "full_throttle": policy.full_throttle, "brake_on_off": policy.full_throttle, "state_dict": policy.state_dict()}, path)


def load_policy(path, config=None, device="cpu"):
    data = torch.load(path, map_location=device)
    check_brake_format(data, path)
    policy = new_policy(config, data["n_stack"], data.get("stack_stride", 1), data.get("full_throttle", False))
    policy.load_state_dict(data["state_dict"])
    return policy.to(device).eval()
