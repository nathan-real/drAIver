"""Courbes du RL des réglages : points, vitesse, chocs, et les 4 réglages au fil des mises à jour."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_plot(state, path):
    figure = Figure(figsize=(16, 8))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3).ravel()
    x = [r["update"] for r in state["rows"]]
    for axis, name, title in zip(axes, ("points", "kmh", "accidents"),
                                 ("Points par minute (0 = 78 km/h sans choc)", "Vitesse moyenne (km/h)",
                                  "Chocs et sorties par 10 min")):
        axis.plot(x, [r[name] for r in state["rows"]], marker="o")
        axis.set_title(title)
    centers = np.array(state["centers"])
    for i, label in enumerate(("ligne droite", "virage moyen", "virage serré")):
        axes[3].plot(centers[:, i], label=label)
    axes[3].set_title("Vitesses visées (km/h)")
    axes[3].legend()
    axes[4].plot(centers[:, 3])
    axes[4].set_title("Anticipation des virages (1 = règle de départ)")
    axes[5].axis("off")
    for axis in axes[:5]:
        axis.set_xlabel("Mise à jour")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
