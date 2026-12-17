#!/bin/bash -l
# One arm of the polar loss-weight test: one-step (24 h) fine-tune of the deterministic Pangu
# backbone (checkpoint_path_det of the config) with a chosen latitude weighting of the L1 loss.
#
#   GPU=0 ./brev_finetune_det_1step_polar.sh <run_name> [extra args for train_finetune_det_1step.py]
#
# Arms (same data, iterations, learning rate; only the latitude weights and the seed differ):
#   GPU=0 ./brev_finetune_det_1step_polar.sh cos_s0      --lat_weight=cos   --seed=0   # control
#   GPU=1 ./brev_finetune_det_1step_polar.sh cos_s1      --lat_weight=cos   --seed=1   # control, 2nd seed
#   GPU=2 ./brev_finetune_det_1step_polar.sh floor05_s0  --lat_weight=floor --lat_floor=0.5 --seed=0
#   GPU=3 ./brev_finetune_det_1step_polar.sh uniform_s0  --lat_weight=floor --lat_floor=1.0 --seed=0
#
# Output: results/S2S/det1step_<run_name>/{train.log, val_metrics.csv, training_checkpoints/}
source /home/nvidia/miniforge3/etc/profile.d/conda.sh
conda activate /home/nvidia/miniforge3/envs/s2s_env

run=$1; shift
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# the W&B key on this machine belongs to this entity, not the one in the yaml
export WANDB_MODE=${WANDB_MODE:-online}
export WANDB_ENTITY=${WANDB_ENTITY:-beauwdli-the-university-of-chicago}

mkdir -p logs
# GPU=0,1,2,3 trains on several GPUs (same global batch, split over the GPUs; see the script's docstring)
ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
if [ "$ngpu" -gt 1 ]; then
    launch=(python -u -m torch.distributed.run --nproc_per_node=$ngpu --master_port=$((29760 + ${CUDA_VISIBLE_DEVICES%%,*})))
else
    launch=(python -u)
fi
"${launch[@]}" ../train_finetune_det_1step.py \
    --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml \
    --run_num=$run \
    --max_iters=3000 --batch_size=4 --lr=1e-5 --warmup_iters=100 \
    --val_every=250 --val_samples=24 --save_every=1000 \
    --wandb "$@" \
    2>&1 | tee logs/det1step_${run}_$(date +%Y%m%d_%H%M).log
