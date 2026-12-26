#!/usr/bin/env bash
# Run scripts/heat_conduction_2d.py on the CPU as a Slurm job. Submit from this folder:
#
#   sbatch run_heat_cpu.sh [options for heat_conduction_2d.py, e.g. --n 128 --seed 3]
#
# On clusters whose sbatch defaults to --export=NONE (e.g. RWTH CLAIX), add --export=ALL,
# so the job finds micromamba:  sbatch --export=ALL run_heat_cpu.sh
#SBATCH --job-name=heat2d-cpu
#SBATCH --partition=c23ms
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=heat2d-cpu_%j.out

set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # one thread per allocated core

"${MAMBA_EXE:-micromamba}" run -n heat_cond-cpu python -u scripts/heat_conduction_2d.py \
    --device cpu --outdir "out_$SLURM_JOB_ID" "$@"
