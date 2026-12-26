#!/usr/bin/env bash
# Optional helper: checks a run and submits run_heat_cpu.sh or run_heat_gpu.sh. Run with bash:
#
#   bash submit.sh [--config FILE] [other options for heat_conduction_2d.py]
#
# Compared to calling sbatch directly, it
#   - picks the job script from `device` in the config (cpu -> CPU script, gpu/auto -> GPU script),
#   - checks the config and the environment before the job waits in the queue,
#   - copies the config to submitted/, so later edits don't affect waiting jobs,
#   - adds --export=ALL, so the job finds micromamba (RWTH CLAIX defaults to --export=NONE).
# Options for sbatch go in front:  SBATCH_OPTS="--partition=devel --time=01:00:00" bash submit.sh
set -euo pipefail
cd "$(dirname "$0")"   # relative paths are relative to this folder
MICROMAMBA="${MAMBA_EXE:-micromamba}"

config=heat_cond-config.yaml
prev=""
for arg in "$@"; do
    case "$arg" in
        --device*) echo "ERROR: set the device in the config file." >&2; exit 2 ;;
        --config=*) config="${arg#*=}" ;;
    esac
    [[ "$prev" == --config ]] && config="$arg"
    prev="$arg"
done

# Read and check the config with the pipeline's own loader (in the CPU environment).
device=$(PYTHONPATH=scripts "$MICROMAMBA" run -n heat_cond-cpu python -c 'import sys, common, postprocess
cfg = common.load_config(sys.argv[1], {})
postprocess.validate_plot_config(cfg)
print(cfg["run"]["device"])' "$config")
if [[ "$device" == cpu ]]; then kind=cpu; else kind=gpu; fi
script=run_heat_$kind.sh

# The environment the job script uses (the name after `run -n` in it) must exist.
env=$(sed -n 's/.* run -n \([^ ]*\) .*/\1/p' "$script")
"$MICROMAMBA" run -n "$env" true 2>/dev/null || {
    echo "ERROR: environment $env not found. Create it with 'micromamba create -f envs/heat_cond-env-$kind.yaml'." >&2
    exit 1; }

# Snapshot the config; the job reads this copy (a later --config overrides the earlier one).
mkdir -p submitted
snapshot="submitted/config_$(date +%Y%m%d_%H%M%S)_$$.yaml"
cp "$config" "$snapshot"

echo "config: $config (copied to $snapshot), device: $device -> $script"
sbatch --export=ALL ${SBATCH_OPTS:-} "$script" "$@" --config "$snapshot"
