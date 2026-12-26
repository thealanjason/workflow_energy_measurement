#!/usr/bin/env python
"""Step 3, post-processing (CPU): plot the temperature field.

    python scripts/postprocess.py --config out/config.yaml --outdir out

Reads:  config.yaml (from assemble.py), x.npy (from solve.py)
Writes: temperature_map.png
"""

import matplotlib
matplotlib.use("Agg")  # headless, works on all OSes / clusters
import matplotlib.pyplot as plt
import numpy as np

from common import config_from_cli


def validate_plot_config(cfg):
    """Check the plot settings. Here and not in common.py, so only this step needs matplotlib."""
    if cfg["plot"]["colormap"] not in matplotlib.colormaps:
        raise SystemExit(f"Invalid config: plot.colormap '{cfg['plot']['colormap']}' "
                         "is not a matplotlib colormap")
    if cfg["plot"]["dpi"] <= 0:
        raise SystemExit("Invalid config: plot.dpi must be > 0")


def postprocess(cfg):
    n, outdir = int(cfg["run"]["n"]), cfg["run"]["outdir"]
    x = np.load(outdir / "x.npy")
    if x.size != n * n:
        raise SystemExit(f"x.npy has {x.size} entries, expected n^2 = {n * n}")
    T_full = np.pad(x.reshape(n, n), 1)  # add the T = 0 boundary

    vmax = float(np.abs(T_full).max()) or 1.0  # symmetric around T = 0 (sources vs sinks)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(T_full.T, origin="lower", extent=[0, 1, 0, 1],
                   cmap=cfg["plot"]["colormap"], vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, label="T")
    ax.set(xlabel="x", ylabel="y", title=f"Steady-state temperature (n={n})")
    fig.tight_layout()
    out = outdir / "temperature_map.png"
    fig.savefig(out, dpi=cfg["plot"]["dpi"])
    plt.close(fig)
    print(f"[postprocess] -> {out}")


def main():
    cfg = config_from_cli(__doc__, ("outdir",))
    validate_plot_config(cfg)
    postprocess(cfg)


if __name__ == "__main__":
    main()
