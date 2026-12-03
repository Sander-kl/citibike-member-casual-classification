#!/bin/bash
# ---------------------------------------------------------------------------
# FULL job: run_cv.py on ALL data, all models (the results reported in the thesis).
# Submit from the repo root on the server (jobs/logs/ must exist):
#     cd ~/<repo>
#     sbatch jobs/full_cv.sh
# If the job hits the time limit, submit it again: run_cv.py skips every run
# already saved in cv_results.csv and continues where it stopped.
# Output: jobs/logs/slurm.<node>.<jobnumber>.out (everything printed)
#         jobs/logs/slurm.<node>.<jobnumber>.err (warnings and errors)
#         jobs/logs/gpu_<jobnumber>.log          (GPU power, every second)
#         jobs/carbon_full/                      (CarbonTracker logs)
#         outputs/tables/cv_results.csv                  (results)
# ---------------------------------------------------------------------------
#SBATCH -J cv-full                     # job name, shown in squeue
#SBATCH -p GPU                         # partition (queue)
#SBATCH -N 1                           # one node
#SBATCH --gres=gpu:1                   # one GPU
#SBATCH --cpus-per-task=4              # GPU4EDU allows at most 4 cores per job
#SBATCH --mem=32G                      # memory
#SBATCH -t 1-12:00                     # time limit = the 36-hour maximum; resubmit = continue
#SBATCH -o jobs/logs/slurm.%N.%j.out
#SBATCH -e jobs/logs/slurm.%N.%j.err

# --- environment -----------------------------------------------------------
. /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate citibike-thesis
cd "$SLURM_SUBMIT_DIR"                      # the repo root, where sbatch was run

# use exactly the cores SLURM gave this job (prevents slow over-subscription)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1              # print every line to the .out file immediately

# --- GPU check -------------------------------------------------------------
echo "== node: $(hostname) | cores: $(nproc) | start: $(date)"
nvidia-smi
python -c "import torch; ok = torch.cuda.is_available(); print('GPU works:', ok, torch.cuda.get_device_name(0) if ok else '')"

# --- run, with energy measurement -------------------------------------------
nvidia-smi dmon -i 0 -s mpucv -d 1 -o TD > jobs/logs/gpu_${SLURM_JOB_ID}.log &
DMON=$!

export SAMPLE_FRAC=full
carbontracker --log_dir jobs/carbon_full python modeling/run_cv.py

kill $DMON
echo "== done: $(date)"
