#!/bin/bash -l
#SBATCH --account=pi-pedramh
#SBATCH --time=47:10:00
#SBATCH -p pedramh-gpu
#SBATCH --nodes=1
#SBATCH --mem=500G
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH -o midway_finetune_rollout_%x_%j.out
#SBATCH -e midway_finetune_rollout_%x_%j.err

# Midway port of nvidia_brev_finetune_rollout.sh (rollout CRPS fine-tuning).
# Config: ../config/exp16_midway_v2.yaml (exp16_nvidia_v2.yaml with Midway paths, wandb online)
# Fresh fine-tune (no --finetune_ckpt): retrains the decoder with multi-step rollout CRPS from the
# base models set in the config: VAE c1, deterministic Pangu, and the latent SI UNet
# (fallback_not_loaded/latent_si_c1_full_state). Encoders are frozen.
#
# Usage: sbatch midway_finetune_rollout.sh
# Output: results/S2S/rollout_finetune_<run_num>/training_checkpoints/

ulimit -l unlimited
ml python
conda activate /project/pedramh/bing/env
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /project/pedramh/bing/S2S/v2.0/HPC_scripts

export NUM_TASKS_PER_NODE=$(nvidia-smi -L | wc -l)
echo "NUM_TASKS_PER_NODE= ${NUM_TASKS_PER_NODE}"

config_file=../config/exp16_midway_v2.yaml
run_num=finetune_rollout_crps_midway_fresh

mkdir -p logs
log=logs/${run_num}_$(date +%Y%m%d_%H%M).log
echo "logging to $log"

# Fine-tune decoder with multi-step rollout CRPS loss.
# Rollout steps increase by 1 every rollout_step_interval iterations, up to max_rollout_steps.
# CRPS is averaged uniformly over all lead times at each iteration.
/project/pedramh/bing/env/bin/python -m torch.distributed.run --master_port=29504 --nproc_per_node=$NUM_TASKS_PER_NODE \
    ../train_finetune_rollout.py \
    --yaml_config=$config_file \
    --run_num=$run_num \
    --epochs=10 \
    --run_iter=1 \
    --max_rollout_steps=10 \
    --rollout_step_interval=1000 \
    --initial_rollout_steps=1 \
    --val_every=200 \
    --sst_weight=0.1 \
    --sst_bias_weight=0.05 \
    2>&1 | tee $log
