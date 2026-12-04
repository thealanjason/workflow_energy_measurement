# 2D Steady-State Heat Conduction

Solves 2D steady-state heat conduction on the unit square with zero-temperature (Dirichlet) boundaries:

$$
-\nabla^2 T(x,y) + c(x,y)\,T(x,y) = f(x,y) \quad \text{in } (0,1)^2, \qquad T = 0 \text{ on } \partial\Omega
$$

- $c(x,y) = \text{base} + A_c \sin(\pi k_x x + \phi_x)\sin(\pi k_y y + \phi_y)$ is a spatially varying heat-loss coefficient.
- $f(x,y)$ is a sum of $M$ Gaussian heat sources with strength $q_m \ge 0$. A range with negative values would also allow heat sinks ($q_m < 0$).

All random parameters are drawn from a seeded generator, so the same seed always gives the same problem. Each of them can also be fixed to a set value (see [Fixing parameters](#fixing-parameters)).

## Model details

### Default parameters

With the default config, the coefficient and the sources are

$$
c(x,y) = 2.0 + A_c \sin(\pi k_x x + \phi_x)\sin(\pi k_y y + \phi_y), \qquad
f(x,y) = \sum_{m=1}^{5} q_m \exp\left(-\frac{(x - x_m)^2 + (y - y_m)^2}{2\sigma^2}\right), \quad \sigma = 0.1
$$

with the random parameters drawn independently as

$$
A_c \sim \mathcal{U}(0.5, 1.5), \quad k_x, k_y \sim \mathcal{U}\{1, 2, 3\}, \quad \phi_x, \phi_y \sim \mathcal{U}(0, 2\pi), \quad q_m \sim \mathcal{U}(0, 10), \quad x_m, y_m \sim \mathcal{U}(0.15, 0.85)
$$

Since $|A_c| \le 1.5$, $c(x,y) \ge 0.5 > 0$ everywhere, which keeps $A$ symmetric positive definite for CG.

### Order of the random draws

The generator is `rng = numpy.random.default_rng(seed)`. Each parameter is drawn with a separate scalar call, in this order (shown with the default ranges; the code takes them from the config):

1. `A_c = rng.uniform(0.5, 1.5)`
2. `k_x = rng.integers(1, 4)`, then `k_y = rng.integers(1, 4)`
3. `phi_x = rng.uniform(0, 2*np.pi)`, then `phi_y = rng.uniform(0, 2*np.pi)`
4. For each source $m = 1, \dots, M$: `q_m = rng.uniform(0, 10)`, `x_m = rng.uniform(0.15, 0.85)`, `y_m = rng.uniform(0.15, 0.85)`

Any reimplementation has to keep this order to reproduce the same problem for a given seed.

### Fixing parameters

Each random parameter can be fixed in the config: set `<name>_random: false` (`amplitude`, `frequency`, `phase`, `strength` or `position`), and the value in `<name>_fixed` is used instead (`phase_fixed_pi` for the phase). The default fixed values are the midpoints of the ranges: $A_c = 1$, $k_x = k_y = 2$, $\phi_x = \phi_y = \pi$, $q_m = 5$. For positions, the midpoint would put every source at the centre, so `position_fixed` is a list with one `[x, y]` per source (as many as `sources.count`); the default is five points in a dice pattern around the centre.

A fixed parameter is still drawn, and the draw is discarded, so fixing one parameter doesn't change the values of the others for the same seed.

### Grid and vector ordering

The interior grid points are $(x_i, y_j) = (ih, jh)$ for $i, j = 1, \dots, n$, with $h = 1/(n+1)$. The boundary points ($i$ or $j$ equal to $0$ or $n+1$) are fixed at $T = 0$ and are not unknowns.

All vectors (`b.npy`, `x.npy`, the diagonal $c$) use the 0-based index map

$$
k = (i-1)\,n + (j-1)
$$

so $\mathbf{x} = [T_{1,1}, T_{1,2}, \dots, T_{1,n}, T_{2,1}, \dots, T_{n,n}]$. `x.npy` is the temperature at the interior points: `x.reshape(n, n)` gives the field with the first index along $x$, and padding it with a ring of zeros adds the boundary.

All arrays are stored and computed in `float64`, so that CG can reach the $10^{-8}$ residual tolerance.

### Resolution check

A run is flagged as under-resolved (a warning, and `"under_resolved": true` in `run_record.json`) when a source spans fewer than three grid steps, $\sigma < 3h$. With $\sigma = 0.1$ this flags $n \le 28$. The original specification uses the cutoff $n < 30$; the two differ only at $n = 29$, where $\sigma = 3h$ exactly.

## Files

| File | Purpose |
|---|---|
| `heat_conduction_2d.py` | The pipeline (assembly, solver, plot) |
| `heat_cond-config.yaml` | All adjustable parameters |
| `heat_cond-env-cpu.yaml` | micromamba/conda environment for the CPU |
| `heat_cond-env-gpu.yaml` | the same plus CuPy, for an NVIDIA GPU |
| `run_heat.sh` | Submits the pipeline as a Slurm job (see [Running on a Slurm cluster](#running-on-a-slurm-cluster)) |

## Setup

Requires [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html). Works on macOS, Linux and Windows.

```bash
micromamba create -f heat_cond-env-cpu.yaml
micromamba activate heat_cond-cpu
```

The dependency versions are deliberately not pinned, so the environment resolves on as many machines as possible. For reproducible measurement runs, versions can be pinned.

### GPU (optional)

The solver can run on an NVIDIA GPU through CuPy. On a Linux or Windows machine with an NVIDIA GPU, use the GPU environment instead (or in addition):

```bash
micromamba create -f heat_cond-env-gpu.yaml
micromamba activate heat_cond-gpu
```

It contains everything from the CPU environment plus CuPy, so it can also run CPU solves. Set `cuda-version` in `heat_cond-env-gpu.yaml` to match your machine: `nvidia-smi` shows the highest CUDA version the installed driver supports.

`device: cpu` (the default) always uses the CPU. To use a GPU, set `device: gpu` or `device: auto`. With `auto`, the solve falls back to the CPU with a warning when CuPy or a GPU is missing (for example on macOS). With `gpu`, the script stops with an error instead. The `device` field in `run_record.json` shows which device was actually used.

## Usage

Run the full pipeline with the parameters from `heat_cond-config.yaml`:

```bash
python heat_conduction_2d.py
```

`n`, `seed`, `outdir` and `device` can be overridden for a single run, and another config file can be used:

```bash
python heat_conduction_2d.py --n 128 --seed 3 --device cpu --outdir out_128
python heat_conduction_2d.py --config my-config.yaml
```

The pipeline runs three steps in sequence:

| Step | What it does | Output |
|---|---|---|
| `assemble` | Builds the sparse matrix $A$ and right-hand side $b$ (CPU) | `A.npz`, `b.npy` |
| `solve` | Solves $Ax = b$ with Conjugate Gradient (GPU or CPU) | `x.npy`, `run_record.json` |
| `postprocess` | Plots the temperature field (CPU) | `temperature_map.png` |

All outputs are written to `outdir` (default `out/`, relative to the directory you run the script from). A later run with the same `outdir` overwrites them. Before the first step, every run also records what produced it:

| File | Content |
|---|---|
| `config.yaml` | The settings actually used: the config with command-line overrides applied, and the seed actually used (also when `seed: null`) |
| `git_info.txt` | The command line, the git commit, and the files with uncommitted changes |
| `git_diff.patch` | The uncommitted changes to tracked files, if any |

Untracked files appear in `git_info.txt` only by name, so commit before measurement runs. Without git or outside a repository, `git_info.txt` says the commit is unknown.

## Running on a Slurm cluster

On a cluster, submit the pipeline with `run_heat.sh`. Run it with `bash`, not `sbatch`; it submits itself:

```bash
bash run_heat.sh                          # parameters from heat_cond-config.yaml
bash run_heat.sh --n 128 --seed 3         # options are passed on to heat_conduction_2d.py
bash run_heat.sh --config my-config.yaml
```

The script works from any directory. Relative paths given with `--config` or `--outdir` are relative to the directory of `run_heat.sh`, not to the directory you run it from. It needs the micromamba environments from [Setup](#setup), with `micromamba shell init` done: the CPU environment always (it is used to read the config before submitting), and the GPU environment for GPU jobs.

### How it works

1. **On the login node**, the script reads `device` from the config, using the config loader of `heat_conduction_2d.py`. An invalid config is reported here, before the job is submitted. The script then submits itself with `sbatch`, requesting a GPU when `device` is `gpu` or `auto`:

   | `device` | The job requests | Environment | The solver then uses |
   |---|---|---|---|
   | `cpu` | a node in `CPU_PARTITION`, no GPU | `heat_cond-cpu` | the CPU |
   | `gpu` | one GPU (`--gres=gpu:1`) in `GPU_PARTITION` | `heat_cond-gpu` | the GPU, or stops with an error |
   | `auto` | one GPU (`--gres=gpu:1`) in `GPU_PARTITION` | `heat_cond-gpu` | the GPU, or the CPU with a warning |

   If the needed environment doesn't exist, the script stops before submitting.

   `CPU_PARTITION` and `GPU_PARTITION` are set at the top of `run_heat.sh`. A GPU job runs entirely on a node in `GPU_PARTITION`: only the CG solve runs on the GPU, while assembly, data transfers, plotting and file output run on that node's own CPU. `CPU_PARTITION` doesn't apply to GPU jobs.

   CPU and GPU partitions can have different CPUs. On RWTH CLAIX, `c23ms` and `c23g` nodes have the same Intel Xeon CPU.

2. **On the compute node**, it runs `heat_conduction_2d.py`, which reads the same config, picks the device and records it in `run_record.json`. `OMP_NUM_THREADS` is set to the number of allocated cores.

The device is set only in the config, so `run_heat.sh` does not accept `--device`. The script submits with `--export=ALL`, so the job finds micromamba even on clusters whose `sbatch` defaults to `--export=NONE` (for example RWTH CLAIX).

### Output

Each job writes to `out_<jobid>/` in the directory of `run_heat.sh` (an `--outdir` option overrides the folder):

| File | Content |
|---|---|
| `heat2d_<jobid>.out` | The job log (output and errors) |
| the other files | The pipeline outputs and the run record from [Usage](#usage) |

While the job runs, the log is in the directory of `run_heat.sh`, because Slurm creates it before the output folder exists. It is moved into the output folder when the job ends, also after a failure. If the job is stopped at its time limit, cancelled with `scancel`, or fails before the output folder was created, the log may stay in the directory of `run_heat.sh`.

Follow a running job with `tail -f heat2d_<jobid>.out`, and check the queue with `squeue -u $USER`.

When a job is submitted, Slurm keeps a copy of `run_heat.sh`, and `run_heat.sh` copies the config to `submitted/`; the job reads that copy. Editing either file therefore doesn't affect waiting jobs. `heat_conduction_2d.py` and the environment are read when the job starts: don't change them while jobs are waiting.

After a successful run, the copy in `submitted/` is deleted (the output folder has `config.yaml`). Copies from failed or cancelled jobs stay; delete them when no jobs are waiting or running.

### Resources

The defaults (4 cores, 8 GB memory, 30 minutes) are set in the `#SBATCH` lines of `run_heat.sh`. They are enough for the default $n = 300$. For larger $n$, raise the time limit and memory, and `solver.max_iterations` in the config (CG needs roughly $4n$ iterations). For example, $n = 3000$ takes about 30 minutes on the CPU. To change the resources for one run, use Slurm's environment variables:

```bash
SBATCH_TIMELIMIT=02:00:00 bash run_heat.sh --n 3000
SBATCH_MEM_PER_NODE=32G bash run_heat.sh --n 5000
```

To use another partition for one run, set `CPU_PARTITION` or `GPU_PARTITION`. For example, a quick test on the short-job partition `devel` of RWTH CLAIX (1 hour limit; jobs there can share cores, so don't use it for measurements):

```bash
CPU_PARTITION=devel bash run_heat.sh --n 128
```

Slurm's own `SBATCH_PARTITION` has no effect, because `run_heat.sh` always passes the partition.

### On another cluster

Partitions, accounts and limits differ between clusters. Check these before the first run:

- **`CPU_PARTITION` and `GPU_PARTITION`** at the top of `run_heat.sh` (set for RWTH CLAIX): set them to the cluster's partitions (`sinfo -s` lists them). An empty `CPU_PARTITION` uses the cluster's default partition. Leave `GPU_PARTITION` empty if `--gres=gpu:1` alone gets a GPU node.
- **Account:** if the cluster requires one, use `SBATCH_ACCOUNT=<project> bash run_heat.sh`.
- **GPU request:** some clusters expect `--gpus=1` or a GPU type such as `--gres=gpu:a100:1`. If so, change the `--gres` option in `run_heat.sh`.

## Configuration

`heat_cond-config.yaml` contains every adjustable parameter, with comments:

- `run`: grid size `n` (interior points per dimension, $N = n^2$ unknowns), `seed`, `outdir`, `device` (`auto`, `gpu` or `cpu`)
- `dissipation`: the parameters of $c(x,y)$, the ranges its random values are drawn from, and whether each is random or fixed
- `sources`: number of sources $M$, Gaussian width $\sigma$, and the ranges for source strength and position, each random or fixed
- `solver`: relative residual tolerance and maximum number of iterations
- `plot`: colormap and resolution

Invalid values (for example a range with `lo > hi`, or parameters that would make $c(x,y)$ negative) are rejected with a message before anything runs.

## Solver and run record

The system is solved with unpreconditioned Conjugate Gradient from $x_0 = 0$, using `cupyx.scipy.sparse.linalg.cg` on the GPU and `scipy.sparse.linalg.cg` on the CPU. The solve stops when the relative residual $\|Ax - b\|_2 / \|b\|_2$ drops below `solver.tolerance` (default $10^{-8}$) or after `solver.max_iterations` iterations.

CG stops on its own, recursively updated residual. On long runs (large $n$), rounding makes it drift from the true residual $\|b - Ax\|_2$, so CG can stop while the true residual is still slightly above the tolerance. In that case the solver restarts CG from the current solution, which recomputes the residual exactly, until the true residual is below the tolerance or `solver.max_iterations` iterations are used in total. Small runs converge without a restart.

Every solve writes `run_record.json`:

```json
{
  "n": 64,
  "seed": 0,
  "under_resolved": false,
  "converged": true,
  "iterations": 213,
  "restarts": 0,
  "final_relative_residual": 9.87e-09,
  "tolerance": 1e-08,
  "max_iterations": 10000,
  "device": "cpu",
  "cpu_model": "Intel(R) Xeon(R) Platinum 8468",
  "N": 4096,
  "solve_time_s": 0.004
}
```

- `seed` is the seed actually used. With `seed: null`, a random seed is drawn and recorded here, so the run can be reproduced.
- `under_resolved` is `true` when the source width is smaller than three grid steps ($\sigma < 3h$).
- `iterations` is the total over all CG passes, and `restarts` is the number of restarts (see above).
- `final_relative_residual` is the true residual, recomputed after the solve.
- `device` is `cpu` or `gpu:<GPU name>`.
- `cpu_model` is the CPU of the machine that ran the solve, also for GPU runs. Run times and energy are only comparable between runs on the same hardware.
- `solve_time_s` covers the CG solve and the final residual check, not file loading, transfers to or from the GPU, or plotting. On the GPU, it also includes CuPy's one-time startup on the first GPU call (loading or compiling its GPU kernels), which can take several seconds and varies between runs. For small $n$, this startup can be most of `solve_time_s`.

If the solve does not converge, no `x.npy` or plot is saved (old ones in `outdir` are removed), and the script exits with code 1.
