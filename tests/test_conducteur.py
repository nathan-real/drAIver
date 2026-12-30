"""Tests du nouveau conducteur, sans le jeu : uv run python tests/test_conducteur.py"""

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import conducteur
from conducteur import DriverNet, split_pedals
from rl.speed_env import Reading
from rl.speed_settings import SettingsEnv
from rl.speed_sim import RouteWorld, ToyWorld
from train_conducteur import two_nearest


def test_two_nearest():
    levels = torch.linspace(-1, 1, 21)
    values = torch.tensor([-1.0, -0.23, 0.0, 0.57, 1.0, 1.4])
    target = two_nearest(values, 21)
    assert torch.allclose(target @ levels, values.clamp(-1, 1), atol=1e-5) and torch.allclose(target.sum(1), torch.ones(6))


def test_network():
    net = DriverNet().eval()
    images, kmh = torch.rand(3, 3, 27, 128), torch.tensor([80.0, float("nan"), 130.0])
    with torch.no_grad():
        steer, pedals = net.drive(images, kmh)
        assert steer.shape == pedals.shape == (3,) and not torch.isnan(steer).any() and max(steer.abs().max(), pedals.abs().max()) <= 1
        net.pedals = False
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "c.pth")
            conducteur.save(net, path)
            saved = torch.load(path)
            assert conducteur.is_driver(saved) and not conducteur.is_driver(torch.load("model_rapide.pth"))
            again = conducteur.build(saved, "cpu")
        assert not again.pedals and torch.equal(again.drive(images, kmh)[0], steer)


def test_pedals():
    assert split_pedals(0.7, 90) == (0.7, 0.0) and split_pedals(-0.4, 90) == (0.0, 0.4)
    assert split_pedals(-1.0, 10) == (1.0, 0.0), "Au démarrage, la voiture doit accélérer"
    assert split_pedals(-0.4, None) == (0.0, 0.4)


class Scripted(ToyWorld):
    def __init__(self, pedals):
        super().__init__()
        self.wanted, self.sent = pedals, []

    def send(self, *values):
        self.sent.append(values)
        super().send(*values)

    def read(self):
        return Reading(0.7, 0.7, 120.0, 1.0, 1.0, 20.0, pedals=self.wanted)


def test_env():
    """Conducteur complet : ses pédales et son volant partent tels quels. Volant seul : la règle freine et le réglage du volant agit."""
    settings = (105, 87.5, 70, 1, 10, 0.8, 7, 0.9)
    for wanted, expected in ((1.0, (0.7, 1.0, 0.0)), (-0.5, (0.7, 0.0, 0.5)), (None, (0.63, 0.0, 0.8))):
        world = Scripted(wanted)
        env = SettingsEnv(world, settings=settings)
        env.reset()
        for _ in range(3):
            env.step(0.0)
        assert np.allclose(world.sent[-1], expected), (wanted, world.sent[-1])


def test_game():
    """Dans GameWorld, on passe de l'ancien volant au conducteur complet, puis au volant seul."""
    import cv2

    from rl.speed_game import GameWorld

    image = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    seen = []

    class Live:
        grab = staticmethod(lambda: image)
        speed = staticmethod(lambda: 90.0)

    world = GameWorld("cpu", live=Live(), pad=ToyWorld(), steering_model="model_rapide.pth")
    for path in ("model_rapide.pth", "model_conducteur.pth", "model_conducteur_volant.pth"):
        world.use_steering(path)
        seen.append(world.read())
    assert seen[0].pedals is None and -1 <= seen[1].pedals <= 1 and seen[2].pedals is None
    assert seen[1].steering == seen[2].steering != seen[0].steering and seen[1].features.shape == (100,)
    from processing import process_frame

    x = torch.from_numpy(process_frame(cv2.resize(image, (128, 72), interpolation=cv2.INTER_LINEAR))).permute(2, 0, 1)[None]
    with torch.no_grad():
        steer = world.wheels["model_conducteur.pth"].drive(x, torch.tensor([90.0]))[0].item()
    assert abs(steer - seen[1].steering) < 1e-5


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("OK", name)
