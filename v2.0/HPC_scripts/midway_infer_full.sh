#!/bin/bash -l
#SBATCH --account=pi-pedramh
#SBATCH --time=23:10:00
#SBATCH -p pedramh-gpu
#SBATCH --nodes=1
#SBATCH --mem=500G
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH -o midway_infer_full_%x_%j.out
#SBATCH -e midway_infer_full_%x_%j.err

# Midway port of nvidia_brev_infer_full.sh (full pipeline, every checkpoint on):
#   VAE c1, Pangu backbone, rollout-finetuned latent SI + decoder, postprocess SI.
# Checkpoints: /project/pedramh/bing/checkpoints_UC-S2S_V2/loaded/{1..4}_*
# Config: ../config/exp16_midway_v3_full.yaml (exp16_nvidia_v3_full.yaml with Midway paths)
# Postprocess: blend 1.0, feedback base, MC dropout off, 45 steps, 50 init dates
# (2019-01-03 .. 2020-02-24). Members are sharded over GPUs; relaunching skips
# finished member files.
#
# Usage: sbatch midway_infer_full.sh   (NUM_MEMBERS=4 by default; override with --export)
# Output: results/S2S/full_pp_si/predictions/

ulimit -l unlimited
ml python
conda activate /project/pedramh/bing/env
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /project/pedramh/bing/S2S/v2.0/HPC_scripts

NGPU=$(nvidia-smi -L | wc -l)
NUM_MEMBERS=${NUM_MEMBERS:-4}

config_file=../config/exp16_midway_v3_full.yaml
run_num=full_pp_si
pp_ckpt=/project/pedramh/bing/checkpoints_UC-S2S_V2/loaded/4_postprocess_si/pp_si_ckpt_10800.tar

mkdir -p logs
log=logs/${run_num}_$(date +%Y%m%d_%H%M).log
echo "logging to $log"

/project/pedramh/bing/env/bin/python -m torch.distributed.run --master_port=29544 --nproc_per_node=$NGPU \
    ../inference_postprocess_si.py \
    --yaml_config=$config_file \
    --config=S2S \
    --run_num=$run_num \
    --pp_ckpt=$pp_ckpt \
    --blend=1.0 \
    --feedback=base \
    --base_latent=si \
    --mc_dropout=off \
    --num_members=$NUM_MEMBERS \
    --inference_steps=45 \
    --years 2019 2020 --max_dates 50 \
    2>&1 | tee $log
