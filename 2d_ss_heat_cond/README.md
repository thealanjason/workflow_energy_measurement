# 2D Steady-State Heat Conduction

Solves 2D steady-state heat conduction on the unit square with zero-temperature (Dirichlet) boundaries:

$$
-\nabla^2 T(x,y) + c(x,y)\,T(x,y) = f(x,y) \quad \text{in } (0,1)^2, \qquad T = 0 \text{ on } \partial\Omega
$$

- $c(x,y) = \text{constant} + A_c \sin(\pi k_x x + \phi_x)\sin(\pi k_y y + \phi_y)$ is a spatially varying heat-loss coefficient.
- $f(x,y)$ is a sum of $M$ Gaussian heat sources with strength $q_m \ge 0$. A range with negative values would also allow heat sinks ($q_m < 0$).

All random parameters are drawn from a seeded generator, so the same seed always gives the same problem. Each of them can also be fixed to a set value.

## Numerics

### Grid and vector ordering

The unit square is covered by a uniform grid with spacing $h = 1/(n+1)$, with points $(x_i, y_j) = (ih, jh)$ for $i, j = 0, \dots, n+1$. The points on the boundary ($i$ or $j$ equal to $0$ or $n+1$) have the known value $T = 0$. The remaining $n \times n$ interior points, $i, j = 1, \dots, n$, are the unknowns, so there are $N = n^2$ of them.

To get a linear system, the unknowns $T_{i,j}$ are stacked into one vector. The index $j$ (the $y$ direction) runs fastest:

$$
k = (i-1)\,n + (j-1), \qquad k = 0, \dots, N-1
$$

$$
\mathbf{x} = [\,T_{1,1}, T_{1,2}, \dots, T_{1,n},\; T_{2,1}, \dots, T_{2,n},\; \dots,\; T_{n,1}, \dots, T_{n,n}\,]
$$

The right-hand side `b.npy` ($f$ at the grid points) and the diagonal of $c$ use the same ordering as `x.npy`, the computed temperature at the interior points. In NumPy terms:

- `x.reshape(n, n)[i-1, j-1]` is $T_{i,j}$, so the first index runs along $x$ and the second along $y$.
- `np.pad(x.reshape(n, n), 1)` adds the ring of boundary zeros, giving the full $(n+2) \times (n+2)$ field.

All arrays are stored and computed in `float64`, so that CG can reach the $10^{-8}$ residual tolerance.

### Discretization

The problem is discretized with **finite differences** on the grid above. At each interior point, $-\nabla^2 T$ is replaced by the standard five-point stencil, which is second-order accurate ($O(h^2)$ error for smooth solutions):

$$
\frac{4T_{i,j} - T_{i-1,j} - T_{i+1,j} - T_{i,j-1} - T_{i,j+1}}{h^2} + c_{i,j}\,T_{i,j} = f_{i,j}, \qquad i,j = 1,\dots,n
$$

with $c_{i,j} = c(x_i, y_j)$ and $f_{i,j} = f(x_i, y_j)$. Neighbours on the boundary have $T = 0$, so they drop out and no boundary terms are needed. Writing one such equation per interior point, in the order given by $k$, gives the linear system $A\mathbf{x} = \mathbf{b}$ with

- $\mathbf{x}$: the unknown temperatures $T_{i,j}$,
- $\mathbf{b}$: the source $f$ sampled at the grid points, $b_k = f_{i,j}$ (not integrated, as it would be in a finite element method),
- $A = L + \operatorname{diag}(c)$: the discrete operator $L$ for $-\nabla^2$ plus the heat-loss coefficient $c$ on the diagonal, since $c$ multiplies $T$ pointwise.

**Structure of $A$.** With this ordering, $A$ is block tridiagonal with $n \times n$ blocks:

$$
A = \frac{1}{h^2}
\begin{bmatrix}
B_1 & -I & & \\
-I & B_2 & -I & \\
& \ddots & \ddots & \ddots \\
& & -I & B_n
\end{bmatrix},
\qquad
B_i = \operatorname{tridiag}\!\left(-1,\; 4 + h^2 c_{i,j},\; -1\right)_{j=1,\dots,n}
$$

Each row has at most five nonzeros, so $A$ has about $5n^2$ nonzeros for $N = n^2$ unknowns, and it is stored as a sparse CSR matrix. $A$ is symmetric positive definite as long as $c > 0$, which is why the conjugate gradient method applies.

**Building $L$ with Kronecker products.** Let $D$ be the 1D second-difference matrix

$$
D = \frac{1}{h^2}\operatorname{tridiag}(-1, 2, -1) \in \mathbb{R}^{n \times n}
$$

which approximates $-\partial^2/\partial x^2$ on one grid line. In the ordering $k = (i-1)n + (j-1)$, the index $j$ (the $y$ direction) varies fastest. Then $I \otimes D$ applies $D$ along $y$ within each block of $n$ unknowns, and $D \otimes I$ applies it along $x$, between blocks. The 2D operator is their sum:

$$
L = I \otimes D + D \otimes I
$$

In the code, `A_laplacian` is $L$ (the negative Laplacian, which is positive definite), built with `scipy.sparse.kron`. Adding `diags(c.ravel())` gives $A$.

**References.**

- R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*, SIAM, 2007: the five-point stencil for the Poisson equation and the resulting block-tridiagonal matrix.
- G. Strang, *Computational Science and Engineering*, Wellesley-Cambridge Press, 2007: the Kronecker-product form $I \otimes D + D \otimes I$ of the 2D matrix.

## Parameters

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

### Resolution check

A run is flagged as under-resolved (a warning, and `"under_resolved": true` in `run_record.json`) when a source spans fewer than three grid steps, $\sigma < 3h$. With the default $\sigma = 0.1$, this flags $n \le 28$. The original specification uses the cutoff $n < 30$; the two differ only at $n = 29$, where $\sigma = 3h$ exactly.

## Files

| File | Purpose |
|---|---|
| `scripts/assemble.py` | Step 1, pre-processing: builds the linear system |
| `scripts/solve.py` | Step 2, simulation: solves it on the GPU or CPU |
| `scripts/postprocess.py` | Step 3, post-processing: plots the temperature |
| `scripts/heat_conduction_2d.py` | Runs all three steps in one Python process, using the same code |
| `scripts/common.py` | Shared by the steps: config loading and checks, command line, provenance |
| `heat_cond-config.yaml` | All adjustable parameters |
| `envs/heat_cond-env-cpu.yaml` | micromamba/conda environment for the CPU |
| `envs/heat_cond-env-gpu.yaml` | the same plus CuPy, for an NVIDIA GPU |
| `envs/heat_cond-env-assemble.yaml`, `envs/heat_cond-env-solve.yaml`, `envs/heat_cond-env-postprocess.yaml` | One environment per step, with only what that step needs (see [One environment per step](#one-environment-per-step)) |
| `run_heat_cpu.sh`, `run_heat_gpu.sh` | Slurm job scripts for the CPU and the GPU (see [Running on a Slurm cluster](#running-on-a-slurm-cluster)) |
| `submit.sh` | Optional: checks a run and submits the job script that matches the config's `device` |

## Setup

Requires [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html). Works on macOS, Linux and Windows.

```bash
micromamba create -f envs/heat_cond-env-cpu.yaml
micromamba activate heat_cond-cpu
```

The dependency versions are deliberately not pinned, so the environment resolves on as many machines as possible. For reproducible measurement runs, versions can be pinned.

### GPU (optional)

The solver can run on an NVIDIA GPU through CuPy. On a Linux or Windows machine with an NVIDIA GPU, use the GPU environment instead (or in addition):

```bash
micromamba create -f envs/heat_cond-env-gpu.yaml
micromamba activate heat_cond-gpu
```

It contains everything from the CPU environment plus CuPy, so it can also run CPU solves. Set `cuda-version` in `envs/heat_cond-env-gpu.yaml` to match your machine: `nvidia-smi` shows the highest CUDA version the installed driver supports.

`device: cpu` (the default) always uses the CPU. To use a GPU, set `device: gpu` or `device: auto`. With `auto`, the solve falls back to the CPU with a warning when CuPy or a GPU is missing (for example on macOS). With `gpu`, the script stops with an error instead. The `device` field in `run_record.json` shows which device was actually used.

### One environment per step

The CPU and GPU environments above can run everything. To run the steps as separate processes, each can also have its own environment, as in a workflow that combines different software:

```bash
micromamba create -f envs/heat_cond-env-assemble.yaml
micromamba create -f envs/heat_cond-env-solve.yaml
micromamba create -f envs/heat_cond-env-postprocess.yaml
```

| Environment | NumPy | SciPy | CuPy | Matplotlib |
|---|:-:|:-:|:-:|:-:|
| `heat_cond-assemble` | ✓ | ✓ | | |
| `heat_cond-solve` | ✓ | ✓ | ✓ | |
| `heat_cond-postprocess` | ✓ | | | ✓ |

`heat_cond-solve` needs an NVIDIA GPU machine, with `cuda-version` set as described above. On other machines, run `solve.py` in `heat_cond-cpu`.

## Usage

Run all commands from this folder. Run the full pipeline with the parameters from `heat_cond-config.yaml`:

```bash
python scripts/heat_conduction_2d.py
```

`n`, `seed`, `outdir` and `device` can be overridden for a single run, and another config file can be used:

```bash
python scripts/heat_conduction_2d.py --n 128 --seed 3 --device cpu --outdir out_128
python scripts/heat_conduction_2d.py --config my-config.yaml
```

Each step is also its own script, for example for a workflow manager. The steps pass data through the files in `outdir`:

```bash
python scripts/assemble.py    --config heat_cond-config.yaml --outdir out
python scripts/solve.py       --config out/config.yaml --outdir out
python scripts/postprocess.py --config out/config.yaml --outdir out
```

To use the environment of each step without activating it, put `micromamba run -n heat_cond-<step>` in front, for example `micromamba run -n heat_cond-solve python scripts/solve.py ...`.

`solve.py` and `postprocess.py` need the `config.yaml` written by `assemble.py`, which includes any command-line overrides. `--n` and `--seed` can therefore only be set for `assemble.py`.

The pipeline runs three steps in sequence:

| Step | What it does | Output |
|---|---|---|
| `assemble` | Builds the sparse matrix $A$ and right-hand side $b$ (CPU) | `A.npz`, `b.npy` |
| `solve` | Solves $Ax = b$ with Conjugate Gradient (GPU or CPU) | `x.npy`, `run_record.json` |
| `postprocess` | Plots the temperature field (CPU) | `temperature_map.png` |

All outputs are written to `outdir` (default `out/`, relative to the directory you run the script from). A later run with the same `outdir` overwrites them. Before the first step, every run also records what produced it:

| File | Content |
|---|---|
| `config.yaml` | The settings actually used: the config with command-line overrides applied |
| `git_info.txt` | The command line, the git commit, and the files with uncommitted changes |
| `git_diff.patch` | The uncommitted changes to tracked files, if any |

Untracked files appear in `git_info.txt` only by name, so commit before measurement runs. Without git or outside a repository, `git_info.txt` says the commit is unknown.

## Running on a Slurm cluster

### Overview

Three scripts take part. The two job scripts are plain Slurm scripts; `submit.sh` is an optional helper that submits them:

```
bash submit.sh ──> reads the config ──> sbatch run_heat_cpu.sh  (device: cpu)
                   checks it            sbatch run_heat_gpu.sh  (device: gpu or auto)
                                                │
                                                ▼  on a compute node
                                scripts/heat_conduction_2d.py ──> out_<jobid>/
```

| Script | What it is | Partition (RWTH CLAIX) | Requests | Environment |
|---|---|---|---|---|
| `run_heat_cpu.sh` | Job script, runs with `--device cpu` | `c23ms` | 4 cores, 8 GB, 30 min | `heat_cond-cpu` |
| `run_heat_gpu.sh` | Job script, runs with `--device gpu` | `c23g` | 4 cores, one GPU, 8 GB, 30 min | `heat_cond-gpu` |
| `submit.sh` | Optional helper: checks the run and submits the matching job script | – | – | `heat_cond-cpu` |

There are two ways to submit a run: with `submit.sh` or with `sbatch` directly. Both run the same job scripts and give the same results.

### Before the first run

1. Create the environments from [Setup](#setup) on the cluster: `heat_cond-cpu` (always needed) and `heat_cond-gpu` (for GPU runs).
2. Run `micromamba shell init` once, so that micromamba is found.
3. `cd` into this folder. All commands below are run from here.

### Way 1: `submit.sh`

Set `device` and the other parameters in the config, then:

```bash
bash submit.sh                                    # uses heat_cond-config.yaml
bash submit.sh --config exp1.yaml                 # another config file
bash submit.sh --n 128 --seed 3                   # override single values
SBATCH_OPTS="--time=02:00:00" bash submit.sh      # extra options for sbatch
```

What it does, in order:

1. Reads `device` from the config and checks the whole config. An invalid config stops here, before the job waits in the queue.
2. Picks the job script: `device: cpu` → `run_heat_cpu.sh`, `device: gpu` or `auto` → `run_heat_gpu.sh`.
3. Checks that the job script's environment exists.
4. Copies the config to `submitted/`. The job reads this copy, so you can edit the config right after submitting without affecting the waiting job.
5. Submits with `sbatch --export=ALL`.

The device is set only in the config, so `--device` is not accepted. Relative paths given with `--config` or `--outdir` are relative to this folder.

### Way 2: `sbatch` directly

```bash
sbatch --export=ALL run_heat_cpu.sh                       # CPU
sbatch --export=ALL run_heat_gpu.sh                       # GPU
sbatch --export=ALL run_heat_cpu.sh --n 128 --seed 3      # options after the script go to scripts/heat_conduction_2d.py
sbatch --export=ALL --time=02:00:00 run_heat_cpu.sh       # options before the script go to sbatch
```

- **The script you pick sets the device**, overriding `device` in the config.
- **`--export=ALL` is needed on clusters whose `sbatch` defaults to `--export=NONE`,** such as RWTH CLAIX. Without it, the job fails with `micromamba: command not found`. On other clusters it can be left out.
- **The job reads the config when it starts, not when it is submitted.** Don't edit the config while jobs submitted this way are waiting, or use a separate config file per experiment.

### After submitting

| To | Run |
|---|---|
| See your waiting and running jobs | `squeue -u $USER` |
| Follow the output of a running job | `tail -f heat2d-cpu_<jobid>.out` (or `heat2d-gpu_...`) |
| See the state and run time of a finished job | `sacct -j <jobid> -X -o JobID,State,Elapsed` |
| Cancel a job | `scancel <jobid>` |

Each job writes its results to `out_<jobid>/` (an `--outdir` option overrides the folder): the pipeline outputs, `run_record.json`, and the provenance files `config.yaml`, `git_info.txt` and `git_diff.patch` (see [Usage](#usage)). The job log, `heat2d-cpu_<jobid>.out` or `heat2d-gpu_<jobid>.out`, stays in this folder.

Clean up from time to time, when no jobs are waiting: the config copies in `submitted/` are not deleted automatically.

The Python scripts and the environments are used when a job starts: don't change them while jobs are waiting, with either way of submitting.

### CPU and GPU jobs

A GPU job runs entirely on a GPU node: only the CG solve runs on the GPU, while assembly, plotting and file output run on that node's CPU. On RWTH CLAIX, `c23ms` and `c23g` nodes have the same Intel Xeon CPU, so `cpu_model` in `run_record.json` is the same for CPU and GPU runs. A GPU job always requests exactly one GPU, because the solver uses only one.

### Resources and partitions

The defaults (4 cores, 8 GB memory, 30 minutes) are in the `#SBATCH` lines of the job scripts. They are enough for the default $n = 300$. For larger $n$, raise the time limit and memory, and `solver.max_iterations` in the config (CG needs roughly $4n$ iterations). For example, $n = 3000$ takes about 30 minutes on the CPU.

Options given to `sbatch` override the `#SBATCH` lines for one run:

```bash
SBATCH_OPTS="--time=02:00:00 --mem=16G" bash submit.sh --n 3000
sbatch --export=ALL --time=02:00:00 --mem=16G run_heat_cpu.sh --n 3000
```

For a quick test, use RWTH CLAIX's short-job partition `devel` (1 hour limit). Jobs there can share cores with other jobs, so don't use it for measurements:

```bash
SBATCH_OPTS="--partition=devel" bash submit.sh --n 128
sbatch --export=ALL --partition=devel run_heat_cpu.sh --n 128
```

### On another cluster

Partitions, accounts and limits differ between clusters. Check these before the first run:

- **Partitions:** change the `--partition` lines in the job scripts to the cluster's partitions (`sinfo -s` lists them), or remove them to use the default partition.
- **Account:** if the cluster requires one, add `--account=<project>` to the `sbatch` options.
- **GPU request:** some clusters expect `--gpus=1` or a GPU type such as `--gres=gpu:a100:1`. If so, change the `--gres` line in `run_heat_gpu.sh`.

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

- `seed` is the seed used for the random draws. It must be set in the config (or with `--seed`); `seed: null` gives an error.
- `under_resolved` is `true` when the source width is smaller than three grid steps ($\sigma < 3h$).
- `iterations` is the total over all CG passes, and `restarts` is the number of restarts (see above).
- `final_relative_residual` is the true residual, recomputed after the solve.
- `device` is `cpu` or `gpu:<GPU name>`.
- `cpu_model` is the CPU of the machine that ran the solve, also for GPU runs. Run times and energy are only comparable between runs on the same hardware.
- `solve_time_s` covers the CG solve and the final residual check, not file loading, transfers to or from the GPU, or plotting. On the GPU, it also includes CuPy's one-time startup on the first GPU call (loading or compiling its GPU kernels), which can take several seconds and varies between runs. For small $n$, this startup can be most of `solve_time_s`.

If the solve does not converge, no `x.npy` or plot is saved (old ones in `outdir` are removed), and the script exits with code 1.
