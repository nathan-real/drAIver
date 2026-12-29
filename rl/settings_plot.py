"""Courbes du RL des réglages : points, vitesse, chocs, et les 8 réglages au fil des mises à jour."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_plot(state, path):
    figure = Figure(figsize=(18, 12))
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 3).ravel()
    x = [r["update"] for r in state["rows"]]
    for axis, name, title in zip(axes, ("points", "kmh", "accidents"),
                                 ("Points par essai (0 = 78 km/h sans choc)", "Vitesse moyenne (km/h)",
                                  "Chocs et sorties par 10 min")):
        axis.plot(x, [r[name] for r in state["rows"]], marker="o")
        axis.set_title(title)
    centers = np.array(state["centers"])
    for i, label in enumerate(("ligne droite", "virage moyen", "virage serré")):
        axes[3].plot(centers[:, i], label=label)
    axes[3].set_title("Vitesses visées (km/h)")
    axes[3].legend()
    for axis, i, title in zip(axes[4:], range(3, 8), ("Anticipation des virages (règle : 1)", "Reprise après un virage, en km/h par s (règle : 10)",
                                                     "Pédales : frein et accélérateur maximal (règle : 0,8)",
                                                     "Freiner dès ... km/h de trop (règle : 7)", "Volant en virage serré (règle : x 1)")):
        axis.plot(centers[:, i])
        axis.set_title(title, fontsize=10)
    for axis in axes:
        axis.set_xlabel("Mise à jour")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
