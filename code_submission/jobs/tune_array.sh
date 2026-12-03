#!/bin/bash
# ---------------------------------------------------------------------------
# TUNING job array: one job per combination in tune.py's grid (45 in total).
# Every job runs ONE combination through the nine folds on 10% of the data.
#
# Submit from the repo root on the server (jobs/logs/ must exist):
#     cd ~/<repo>
#     sbatch jobs/tune_array.sh
# Follow:    timeout 10 squeue -u $USER         (one line per running/waiting job)
# Afterwards (on the login computer, takes seconds):
#     conda activate citibike-thesis
#     python modeling/tune.py summary       -> winners -> outputs/tables/best_params.json
#
# If some jobs failed or hit the time limit: submit the array again.
# Finished combinations are skipped, only the missing ones run.
#
# Output: jobs/logs/tune.<array>_<task>.out / .err   one pair per combination
#         jobs/carbon_tune/task_<n>/                 CarbonTracker per job
#         outputs/tables/tuning_sample10/combo_<nn>.csv      results per combination
# ---------------------------------------------------------------------------
#SBATCH -J cv-tune                     # job name, shown in squeue
#SBATCH -p GPU                         # partition (queue)
#SBATCH -N 1                           # one node
#SBATCH --gres=gpu:1                   # one GPU (used by xgboost and nn combinations)
#SBATCH --cpus-per-task=4              # GPU4EDU allows at most 4 cores per job
#SBATCH --mem=32G                      # memory
#SBATCH -t 0-06:00                     # time limit PER combination (D-HH:MM)
#SBATCH --array=0-44%6                 # combinations 0..44, at most 6 at the same time
#SBATCH -o jobs/logs/tune.%A_%a.out
#SBATCH -e jobs/logs/tune.%A_%a.err

# --- environment -----------------------------------------------------------
. /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate citibike-thesis
cd "$SLURM_SUBMIT_DIR"                      # the repo root, where sbatch was run

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # use exactly the 4 cores SLURM gave
export PYTHONUNBUFFERED=1                     # print every line immediately
export SAMPLE_FRAC=0.10                       # tune on 10% of every month

# --- GPU check (a few seconds) -----------------------------------------------
echo "== combination $SLURM_ARRAY_TASK_ID | node: $(hostname) | cores: $(nproc) | start: $(date)"
python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU works:', ok, torch.__version__); sys.exit(0 if ok else 1)" \
    || { echo "== STOP: PyTorch cannot use the GPU"; exit 1; }

# --- run this job's combination, with energy measurement ---------------------
# tune.py reads its combination number from SLURM_ARRAY_TASK_ID itself
carbontracker --log_dir jobs/carbon_tune/task_${SLURM_ARRAY_TASK_ID} \
    python modeling/tune.py

echo "== done: $(date)"