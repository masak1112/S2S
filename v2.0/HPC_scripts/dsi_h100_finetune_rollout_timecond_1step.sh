#!/bin/bash -l

#SBATCH --job-name=ft_roll_1step
#SBATCH --output=ft_rollout_%x_%j.out
#SBATCH --error=ft_rollout_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:4
#SBATCH --mail-user=gongbing@uchicago.edu
#SBATCH --mem=500G

# TIME-CONDITIONED variant of dsi_h100_finetune_rollout.sh.
#   * decoder (upsample + layer4) gets zero-init FiLM conditioning on the decimal year of the predicted
#     state (--time_cond_dim, networks/pangu.py TimeFiLM) to learn the climate-trend offset
#   * rollout curriculum goes up to 20 daily steps (--max_rollout_steps=20)
#   * starts from the V2 checkpoints: config exp16_dsi_v2.yaml points VAE c1 / deterministic / SI-UNet at
#     checkpoints_UC-S2S_V2/loaded/{1,2}_* and fallback_not_loaded/, and INIT_CKPT (default below) is
#     loaded on top: 3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar (weights only; the new
#     time-conditioning tensors stay at their zero init; optimizer / epoch / iters start fresh)
#   * resuming (FINETUNE_CKPT / RESUME_RUN) uses the normal --finetune_ckpt path and ignores INIT_CKPT
#
# DSI port of midway_finetune_rollout.sh (rollout CRPS fine-tuning).
# Config: ../config/exp16_dsi_v2.yaml (exp16_midway_v2.yaml with DSI paths, wandb online)
# Fresh fine-tune (no --finetune_ckpt): retrains the decoder with multi-step rollout CRPS from the
# base models set in the config: VAE c1, deterministic Pangu, and the latent SI UNet.
# Encoders are frozen.
#
# general partition: 4x H100 on one node.
# Usage:  sbatch dsi_h100_finetune_rollout.sh
#   env:  RUN_NUM (default finetune_rollout_crps_dsi_fresh), PORT (default 29504)
#         FINETUNE_CKPT  resume from a rollout checkpoint (passes --finetune_ckpt)
#         RESUME_RUN     resume from the newest readable checkpoint of that earlier run_num
# Output: results/S2S/rollout_finetune_<run_num>/training_checkpoints/
set -o pipefail   # a crashed python fails the job instead of tee returning 0

ulimit -l unlimited
export PATH=/net/spaces/monsoon/bing/myenv/bin:$PATH   # /net/monsoon is not mounted on compute nodes
export PYTHONPATH=/net/spaces/monsoon/bing/wandb_pkgs${PYTHONPATH:+:$PYTHONPATH}   # wandb 0.31.3 (env copy has 0.21.0, which rejects the new API key)
export WANDB_MODE=online
export WANDB_BASE_URL=https://api.wandb.ai   # wandb 0.31.3 defaults to the CoreWeave host; our key is for wandb.ai
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NUM_GPUS=4
echo "host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=$SLURM_JOB_GPUS"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

cd /net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts || exit 1

config_file=../config/exp16_dsi_v2.yaml
run_num=${RUN_NUM:-finetune_rollout_timecond_1step_3000}
MAX_ITERS=${MAX_ITERS:-3200}   # stop here (iteration counter continues from the start checkpoint: 200 + 3000)
START_CKPT=${START_CKPT:-/net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts/results/S2S/rollout_finetune_finetune_rollout_timecond_1to20/training_checkpoints/rollout_ckpt_200.tar}
INIT_CKPT=${INIT_CKPT:-/net/spaces/monsoon/bing/checkpoints_UC-S2S_V2/loaded/3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar}
TIME_COND_DIM=${TIME_COND_DIM:-64}
BATCH_SIZE=${BATCH_SIZE:-2}   # per GPU (config default 4). The FiLM layers add decoder activations and the 4-per-GPU setup was already near the 80 GB limit

# RESUME_RUN=<run_num of an earlier run>: continue from its newest readable checkpoint (resolved when
# this job starts, so it works as a dependent job). The newest file by mtime is tried first; one that
# fails to load (e.g. a save cut off by the time limit) is skipped.
if [[ -z "$FINETUNE_CKPT" && -n "$RESUME_RUN" ]]; then
  ckdir=results/S2S/rollout_finetune_${RESUME_RUN}/training_checkpoints
  for f in $(ls -t $ckdir/rollout_ckpt_*.tar $ckdir/rollout_last.tar 2>/dev/null); do
    if python -c "import sys,torch; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$f" 2>/dev/null; then
      FINETUNE_CKPT=$(readlink -f "$f"); break
    fi
    echo "skipping unreadable checkpoint: $f"
  done
  [[ -n "$FINETUNE_CKPT" ]] || { echo "ABORT: no readable checkpoint in $ckdir"; exit 1; }
fi
# first job of the chain: resume (weights + optimizer + iteration counter 200) from START_CKPT
if [[ -z "$FINETUNE_CKPT" ]]; then FINETUNE_CKPT=$START_CKPT; fi
[[ -f "$FINETUNE_CKPT" ]] || { echo "ABORT: checkpoint not found: $FINETUNE_CKPT"; exit 1; }
# a later chained job exits at once when the target iteration count has already been reached
done_iters=$(python -c "import sys,torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('iters', 0))" "$FINETUNE_CKPT")
echo "checkpoint iterations=$done_iters max_iters=$MAX_ITERS"
if (( done_iters >= MAX_ITERS )); then echo "training already complete"; exit 0; fi
echo "finetune_ckpt=${FINETUNE_CKPT:-<none, fresh start>}"
EXTRA=""
if [[ -n "$FINETUNE_CKPT" ]]; then
  EXTRA="--finetune_ckpt=$FINETUNE_CKPT"
else
  [[ -f "$INIT_CKPT" ]] || { echo "ABORT: INIT_CKPT not found: $INIT_CKPT"; exit 1; }
  EXTRA="--init_ckpt=$INIT_CKPT"
fi
echo "init_ckpt=${INIT_CKPT} time_cond_dim=${TIME_COND_DIM}"

mkdir -p logs
log=logs/${run_num}_$(date +%Y%m%d_%H%M).log
echo "logging to $log"

# Fine-tune decoder with multi-step rollout CRPS loss.
# Rollout steps increase by 1 every rollout_step_interval iterations, up to max_rollout_steps.
# CRPS is averaged uniformly over all lead times at each iteration.
python -m torch.distributed.run --master_port=${PORT:-29504} --nproc_per_node=$NUM_GPUS \
    ../train_finetune_rollout.py \
    --yaml_config=$config_file \
    --run_num=$run_num \
    --epochs=10 \
    --run_iter=1 \
    --max_rollout_steps=1 \
    --max_iters=$MAX_ITERS \
    --time_cond_dim=$TIME_COND_DIM \
    --batch_size=$BATCH_SIZE \
    --rollout_step_interval=200 \
    --initial_rollout_steps=1 \
    --val_every=200 \
    --sst_weight=0.1 \
    --sst_bias_weight=0.5 \
    $EXTRA \
    2>&1 | tee $log
