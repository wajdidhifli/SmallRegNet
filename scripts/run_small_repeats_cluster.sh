#!/usr/bin/env bash
#SBATCH --job-name=smallregnet-repeat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=smallregnet-%j.log
#PBS -N smallregnet-repeat
#PBS -l select=1:ncpus=20:mem=40gb
#PBS -l walltime=12:00:00
#PBS -j oe
set -euo pipefail

cd "${PBS_O_WORKDIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
python_bin=${SMALLREGNET_PYTHON:-"$PWD/.venv/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 SMALLREGNET_NETREX_TF_GRAM=0
log_dir="outputs/cluster_small_repeats/${PBS_JOBID:-${SLURM_JOB_ID:-manual-$$}}"

if [[ ${1:-} == --check ]]; then
    "$python_bin" -c 'import numpy, pandas, scipy, sklearn, torch, progressbar'
    for n in 5 10 20; do
        "$python_bin" scripts/run_pairs_cap_followup.py --repeat-small "$n"
    done
    exit
fi
if [[ -z ${PBS_JOBID:-} && -z ${SLURM_JOB_ID:-} ]]; then
    echo 'Submit this file with sbatch or qsub. Use bash with --check for a dry run.' >&2
    exit 2
fi

allocated_cpus=${SLURM_CPUS_PER_TASK:-20}
if [[ -n ${PBS_NODEFILE:-} && -r $PBS_NODEFILE ]]; then
    allocated_cpus=$(wc -l < "$PBS_NODEFILE")
fi
workers=$(( (allocated_cpus - 2) / 3 ))
if (( workers < 1 )); then
    echo 'Request at least five CPUs for three concurrent lanes.' >&2
    exit 2
fi
if (( workers > 9 )); then
    workers=9
fi
echo "Using $workers NetREX workers per lane on $allocated_cpus allocated CPUs."

mkdir -p "$log_dir"
pids=()
for n in 5 10 20; do
    (
        "$python_bin" scripts/run_pairs_cap_followup.py --repeat-small "$n" \
            --netrex-workers "$workers" --retry-incomplete --execute &&
        "$python_bin" scripts/evaluate_pairs_cap_followup.py --repeat-small "$n" --execute
    ) >"$log_dir/N$n.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if (( status != 0 )); then
    echo "At least one lane failed. See $log_dir/N*.log" >&2
fi
exit "$status"
