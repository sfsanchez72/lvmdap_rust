"""Render the same figure inputs with headless Matplotlib."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def main():
    source, destination = map(Path, sys.argv[1:3])
    destination.mkdir(exist_ok=True, parents=True)
    for name, panels in sorted(json.loads(source.read_text()).items()):
        fig, axes = plt.subplots(*( (2, 1) if name == "spectrum" else (1, 2) ),
                                 figsize=(10, 6.5), layout="constrained")
        for ax, p in zip(axes, panels):
            ax.set(title=p["title"], xlabel=p["xlabel"], ylabel=p["ylabel"],
                   xlim=p["xlim"], ylim=p["ylim"])
            if "image" in p:
                lo, hi = p["clim"]
                im = ax.imshow(np.asarray(p["image"], dtype=float), origin="lower",
                               extent=[*p["xlim"], *p["ylim"]], cmap="viridis",
                               interpolation="nearest", vmin=lo, vmax=hi)
                fig.colorbar(im, ax=ax, label=p["unit"])
            else:
                for y, color, label in zip(p["curves"], ["#222222", "#b33b37"], ["Observed", "Stellar model"]):
                    ax.plot(p["x"], np.asarray(y, dtype=float), color=color, label=label)
                if len(p["curves"]) > 1:
                    ax.legend()
        fig.savefig(destination / (name + ".svg"), metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
