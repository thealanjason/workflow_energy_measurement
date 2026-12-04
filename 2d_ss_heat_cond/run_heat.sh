#!/usr/bin/env bash
# Submit heat_conduction_2d.py as a Slurm job. Run with bash, not sbatch:
#
#   bash run_heat.sh [--config FILE] [other options for heat_conduction_2d.py]
#
# Reads `device` from the config and submits this script: cpu runs in the CPU environment,
# gpu/auto get a GPU and run in the GPU environment.
# The device is set only in the config, so --device is not accepted.
# The config is copied to submitted/ at submission, so later edits don't affect waiting jobs.
# The copy is deleted after a successful run (the output folder has config.yaml).
# The job log is moved into the output folder when the job ends.
#SBATCH --job-name=heat2d
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=heat2d_%j.out

set -euo pipefail

# micromamba environments, from heat_cond-env-cpu.yaml and heat_cond-env-gpu.yaml.
# Reading the config on the login node uses the CPU environment, so it is always needed.
ENV_CPU=heat_cond-cpu
ENV_GPU=heat_cond-gpu
# Partitions are cluster-specific. A cpu job runs on a node in CPU_PARTITION. A gpu/auto job
# runs entirely on a node in GPU_PARTITION: CG on its GPU, everything else (assembly, plot)
# on that node's own CPU, so CPU_PARTITION doesn't apply to it.
# Override a partition for a single submission, e.g. for a quick test:
#   CPU_PARTITION=devel bash run_heat.sh
# Set a partition to empty to use the cluster's default (for GPU_PARTITION: where
# --gres=gpu:1 alone is enough to get a GPU node).
CPU_PARTITION="${CPU_PARTITION-c23ms}"
GPU_PARTITION="${GPU_PARTITION-c23g}"
MICROMAMBA="${MAMBA_EXE:-micromamba}"

if ! command -v "$MICROMAMBA" >/dev/null; then
    echo "ERROR: micromamba not found. Run 'micromamba shell init'," \
         "and submit with 'bash run_heat.sh', not sbatch." >&2
    exit 1
fi

config=heat_cond-config.yaml
outdir=""
prev=""
for arg in "$@"; do
    case "$arg" in
        --device*) echo "ERROR: set the device in the config file." >&2; exit 2 ;;
        --config=*) config="${arg#*=}" ;;
        --outdir=*) outdir="${arg#*=}" ;;
    esac
    [[ "$prev" == --config ]] && config="$arg"
    [[ "$prev" == --outdir ]] && outdir="$arg"
    prev="$arg"
done

# On the login node: read the device from the config, then submit this script.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    cd "$(dirname "$0")"

    # Snapshot the config; the job uses this copy.
    mkdir -p submitted
    snapshot="submitted/config_$(date +%Y%m%d_%H%M%S)_$$.yaml"
    cp "$config" "$snapshot"

    # Use the Python script's own loader, which also validates the config.
    device=$("$MICROMAMBA" run -n "$ENV_CPU" python -c 'import sys, heat_conduction_2d as h
print(h.load_config(sys.argv[1], {})["run"]["device"])' "$snapshot") || { rm "$snapshot"; exit 1; }

    opts=(--export=ALL)   # pass the micromamba settings on (RWTH defaults to NONE)
    if [[ "$device" == cpu ]]; then
        env=$ENV_CPU env_file=heat_cond-env-cpu.yaml
        opts+=(${CPU_PARTITION:+--partition=$CPU_PARTITION})
    else
        env=$ENV_GPU env_file=heat_cond-env-gpu.yaml
        opts+=(--gres=gpu:1 ${GPU_PARTITION:+--partition=$GPU_PARTITION})
    fi
    # Fail now, not after waiting in the queue, if the environment is missing.
    "$MICROMAMBA" run -n "$env" true 2>/dev/null || {
        echo "ERROR: environment $env not found. Create it with" \
             "'micromamba create -f $env_file'." >&2
        rm "$snapshot"; exit 1; }
    echo "config: $config (copied to $snapshot), device: $device, env: $env -> sbatch ${opts[*]}"
    export CONFIG_SNAPSHOT="$snapshot" RUN_ENV="$env"
    exec sbatch "${opts[@]}" "$(basename "$0")" "$@"
fi

# On the compute node: run the pipeline with one thread per allocated core.
# python -u writes output immediately, so the log stays in order and can be followed live.
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # also used by OpenBLAS and MKL
: "${CONFIG_SNAPSHOT:?Submit with 'bash run_heat.sh', not sbatch.}"
outdir="${outdir:-out_$SLURM_JOB_ID}"

# Slurm opens the log before the output folder exists, so move it there when the job ends,
# also after a failure. Slurm keeps writing to the moved file.
log="heat2d_$SLURM_JOB_ID.out"
trap 'if [[ -d "$outdir" && -f "$log" ]]; then mv "$log" "$outdir/"; fi' EXIT

# The snapshot always replaces --config.
"$MICROMAMBA" run -n "$RUN_ENV" python -u heat_conduction_2d.py \
    "$@" --outdir "$outdir" --config "$CONFIG_SNAPSHOT"

# Reached only if the run succeeded (set -e); the output folder has config.yaml.
rm "$CONFIG_SNAPSHOT"
