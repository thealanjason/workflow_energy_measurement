#!/usr/bin/env python
"""Step 1, pre-processing (CPU): build the linear system A x = b.

    python scripts/assemble.py --config heat_cond-config.yaml --outdir out

Reads:  the config file
Writes: A.npz, b.npy, config.yaml (the settings used, for the next steps),
        git_info.txt, git_diff.patch
"""

import sys

import numpy as np
import scipy.sparse as sp

from common import DEFAULT_CONFIG, config_from_cli, is_under_resolved, save_provenance, warn


def draw_parameters(seed, dis, src):
    """Draw all random parameters with scalar calls in order.

    A parameter with <name>_random: false takes its fixed value instead. It is still drawn
    (and the draw discarded), so the other parameters keep their values for a given seed.
    """
    rng = np.random.default_rng(seed)
    k_lo, k_hi = (int(k) for k in dis["frequency_range"])
    ph_lo, ph_hi = (p * np.pi for p in dis["phase_range_pi"])

    a = rng.uniform(*dis["amplitude_range"])
    p = dict(A_c=a if dis["amplitude_random"] else dis["amplitude_fixed"])
    for key in ("k_x", "k_y"):
        k = int(rng.integers(k_lo, k_hi + 1))
        p[key] = k if dis["frequency_random"] else dis["frequency_fixed"]
    for key in ("phi_x", "phi_y"):
        phi = rng.uniform(ph_lo, ph_hi)
        p[key] = phi if dis["phase_random"] else dis["phase_fixed_pi"] * np.pi
    p["sources"] = []
    for m in range(int(src["count"])):
        q = rng.uniform(*src["strength_range"])
        xy = (rng.uniform(*src["position_range"]), rng.uniform(*src["position_range"]))
        p["sources"].append((q if src["strength_random"] else src["strength_fixed"],
                             *(xy if src["position_random"] else src["position_fixed"][m])))
    return p


def assemble(cfg):
    run, dis, src = cfg["run"], cfg["dissipation"], cfg["sources"]
    n, seed, outdir = int(run["n"]), run["seed"], run["outdir"]
    sigma = float(src["sigma"])
    h = 1.0 / (n + 1)

    if is_under_resolved(n, sigma):
        warn(f"n={n}: grid is under-resolved (sigma={sigma} < 3h = {3 * h:.4f}).")

    p = draw_parameters(seed, dis, src)

    # Negative 2D Laplacian (five-point stencil) as the Kronecker sum I⊗D1 + D1⊗I of the
    # 1D second-difference matrix, with zero Dirichlet BCs
    D1 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)) / h**2
    I = sp.identity(n)
    A_laplacian = sp.kron(I, D1) + sp.kron(D1, I)

    # Interior grid; indexing="ij" gives X[i-1, j-1] = x_i, so ravel() (C order)
    # gives k = (i-1) n + (j-1)
    pts = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(pts, pts, indexing="ij")

    c = dis["constant"] + p["A_c"] * np.sin(np.pi * p["k_x"] * X + p["phi_x"]) \
                               * np.sin(np.pi * p["k_y"] * Y + p["phi_y"])
    f = np.zeros_like(X)
    for q, xm, ym in p["sources"]:
        f += q * np.exp(-((X - xm) ** 2 + (Y - ym) ** 2) / (2 * sigma**2))

    A = (A_laplacian + sp.diags(c.ravel())).tocsr()
    b = f.ravel()

    outdir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(outdir / "A.npz", A)
    np.save(outdir / "b.npy", b)
    print(f"[assemble] n={n} N={n * n} nnz={A.nnz} seed={seed} -> {outdir}/A.npz, b.npy")


def main():
    cfg = config_from_cli(__doc__, ("n", "seed", "outdir", "device"), DEFAULT_CONFIG)
    save_provenance(cfg, sys.argv)
    assemble(cfg)


if __name__ == "__main__":
    main()
