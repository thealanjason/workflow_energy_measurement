#!/usr/bin/env python
"""Step 2, simulation (GPU or CPU): solve A x = b with Conjugate Gradient.

    python scripts/solve.py --config out/config.yaml --outdir out

Reads:  config.yaml, A.npz, b.npy (from assemble.py)
Writes: x.npy, run_record.json

Uses SciPy's CG (scipy.sparse.linalg.cg) on the CPU, or CuPy's CG
(cupyx.scipy.sparse.linalg.cg) on an NVIDIA GPU, depending on run.device (cpu, gpu or auto).
The device used is recorded. Exits with code 1 if CG does not converge.
"""

import inspect
import json
import math
import platform
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

from common import config_from_cli, is_under_resolved, warn


def get_backend(device):
    """Return (array module, CSR constructor, CG solver, device->host copy, device name)."""
    if device != "cpu":
        try:
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix
            from cupyx.scipy.sparse.linalg import cg
            if cp.cuda.runtime.getDeviceCount() > 0:
                name = cp.cuda.runtime.getDeviceProperties(0)["name"]
                name = name.decode() if isinstance(name, bytes) else name
                return cp, csr_matrix, cg, cp.asnumpy, f"gpu:{name}"
        except Exception as e:  # ImportError, or CUDA driver/runtime problems
            if device == "gpu":
                raise SystemExit(f"device 'gpu' requested but CuPy/CUDA unavailable: {e}")
        warn("no CUDA GPU/CuPy found, running CG on the CPU.")
    from scipy.sparse.linalg import cg
    return np, sp.csr_matrix, cg, np.asarray, "cpu"


def cpu_model():
    """Return the CPU model name (Linux, macOS, Windows), or "unknown"."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or "unknown"


def conjugate_gradient(cg, A, b, xp, tol, maxiter):
    """Solve Ax = b from x0 = 0 with the library CG (SciPy on CPU, CuPy on GPU).

    CG stops on its recursively updated residual, which drifts from the true residual
    ||b - Ax|| through rounding on long runs. If the true residual is still above tol when
    CG stops, CG is restarted from the current x (which recomputes the residual exactly),
    until the true residual is below tol or maxiter iterations are used in total.

    Returns (x, iterations, restarts, true relative residual ||b - Ax|| / ||b||).
    """
    b_norm = float(xp.linalg.norm(b))
    if b_norm == 0.0:  # no sources: x = 0 is exact (CuPy's CG would divide 0/0 here)
        return xp.zeros_like(b), 0, 0, 0.0

    iterations = 0

    def count(_xk):  # called by the library once per CG iteration
        nonlocal iterations
        iterations += 1

    # Newer SciPy names the relative tolerance `rtol`, older SciPy and CuPy call it `tol`.
    tol_kw = "rtol" if "rtol" in inspect.signature(cg).parameters else "tol"

    x = xp.zeros_like(b)
    restarts = -1
    while True:
        restarts += 1
        before = iterations
        # atol=0: stop only on the relative criterion ||r|| <= tol * ||b||
        x, _info = cg(A, b, x0=x, maxiter=maxiter - iterations, atol=0.0,
                      callback=count, **{tol_kw: tol})
        rel_res = float(xp.linalg.norm(b - A @ x)) / b_norm  # true residual
        # Stop when converged, when the iteration budget is used up, or when a pass made
        # no progress (CG already saw its residual below tol, so a restart would not help).
        if rel_res < tol or iterations >= maxiter or iterations == before:
            return x, iterations, restarts, rel_res


def solve(cfg):
    outdir = cfg["run"]["outdir"]
    tol = float(cfg["solver"]["tolerance"])
    maxiter = int(cfg["solver"]["max_iterations"])

    A_cpu = sp.load_npz(outdir / "A.npz").tocsr().astype(np.float64)
    b_cpu = np.load(outdir / "b.npy").astype(np.float64)

    xp, csr_matrix, cg, to_host, dev_name = get_backend(cfg["run"]["device"])
    A, b = csr_matrix(A_cpu), xp.asarray(b_cpu)  # host -> device (no-op on CPU)

    t0 = time.perf_counter()
    x, iters, restarts, rel_res = conjugate_gradient(cg, A, b, xp, tol, maxiter)
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - t0

    converged = rel_res < tol
    n = math.isqrt(b_cpu.size)
    record = {
        "n": n,
        "seed": cfg["run"]["seed"],
        "under_resolved": is_under_resolved(n, cfg["sources"]["sigma"]),
        "converged": converged,
        "iterations": iters,
        "restarts": restarts,
        "final_relative_residual": rel_res,
        "tolerance": tol,
        "max_iterations": maxiter,
        "device": dev_name,
        "cpu_model": cpu_model(),
        "N": b_cpu.size,
        "solve_time_s": elapsed,
    }
    with open(outdir / "run_record.json", "w") as fh:
        json.dump(record, fh, indent=2)

    x_path = outdir / "x.npy"
    if restarts:
        print(f"[solve] CG restarted {restarts} time(s): its own residual estimate had drifted "
              f"below the tolerance before the true residual reached it.")
    if converged:
        np.save(x_path, to_host(x))  # device -> host
        print(f"[solve] converged on {dev_name} in {iters} iterations ({elapsed:.3f} s), "
              f"rel. residual {rel_res:.3e} -> {x_path}")
    else:
        # Don't leave a solution or plot from an earlier run next to this run's record
        x_path.unlink(missing_ok=True)
        (outdir / "temperature_map.png").unlink(missing_ok=True)
        print(f"[solve] NOT converged on {dev_name} after {iters} iterations ({elapsed:.3f} s), "
              f"rel. residual {rel_res:.3e}; solution not saved.", file=sys.stderr)
    return record


def main():
    cfg = config_from_cli(__doc__, ("outdir", "device"))
    if not solve(cfg)["converged"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
