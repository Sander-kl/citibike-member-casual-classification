#!/bin/bash
# ---------------------------------------------------------------------------
# FINAL TEST: train on all of 2024, score once on 2025 (final_test.py).
# Submit from the repo root on the server (jobs/logs/ must exist):
#     cd ~/<repo>
#     sbatch jobs/final_test.sh
# If the job hits the time limit, submit it again: final_test.py skips every run
# already saved in final_test_results.csv and continues where it stopped.
# Output: jobs/logs/slurm.<node>.<jobnumber>.out (everything printed)
#         jobs/logs/slurm.<node>.<jobnumber>.err (warnings and errors)
#         jobs/logs/gpu_<jobnumber>.log          (GPU power, every second)
#         jobs/carbon_final/                      (CarbonTracker logs)
#         outputs/tables/final_test_results.csv          (results)
# ---------------------------------------------------------------------------
#SBATCH -J final-test                    # job name, shown in squeue
#SBATCH -p GPU                         # partition (queue)
#SBATCH -N 1                           # one node
#SBATCH --gres=gpu:1                   # one GPU
#SBATCH --cpus-per-task=4              # GPU4EDU allows at most 4 cores per job
#SBATCH --mem=32G                      # memory
#SBATCH -t 0-12:00                     # 12 h; resubmit = continue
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
python -c "import torch; ok = torch.cuda.is_available(); print('GPU works:', ok, torch.__version__, torch.cuda.get_device_name(0) if ok else '')"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "== STOP: PyTorch cannot use the GPU (driver / CUDA version mismatch)"; exit 1; }
python -c "import numpy as np, xgboost as xgb; xgb.XGBClassifier(device='cuda', n_estimators=5).fit(np.random.rand(1000, 5), np.random.randint(0, 2, 1000)); print('XGBoost GPU works:', xgb.__version__)" \
    || { echo "== STOP: XGBoost cannot use the GPU"; exit 1; }

# --- run, with energy measurement -------------------------------------------
nvidia-smi dmon -i 0 -s mpucv -d 1 -o TD > jobs/logs/gpu_${SLURM_JOB_ID}.log &
DMON=$!

carbontracker --log_dir jobs/carbon_final python modeling/final_test.py

kill $DMON
echo "== done: $(date)"