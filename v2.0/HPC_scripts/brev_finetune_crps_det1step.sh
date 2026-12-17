#!/bin/bash -l
# CRPS fine-tune of the decoder on the new deterministic backbone + the latent SI fine-tuned on it.
#
#   GPU=2,3 ./brev_finetune_crps_det1step.sh <run_num> [extra args for train_finetune_rollout.py]
#
# Config block S2S_CRPS_DET1STEP of config/exp16_nvidia_v3_det_backbone.yaml:
#   encoders    <- model_det of results/S2S/det1step_cos_s0_cont/training_checkpoints/ckpt_045732.tar (frozen)
#   SI UNet     <- results/S2S_SI_DET1STEP/si_ft_det1step_cos_s0_it045732/.../diff_ckpt_8001.tar    (frozen)
#   VAE (SST)   <- checkpoints_UC-S2S_V2/loaded/1_vae_c1/ckpt.tar                                    (frozen)
#   decoder     <- DECODER_CKPT (default: the time-conditioned CRPS decoder rollout_ckpt_200.tar):
#                  upsample / layer4 / patchrecovery2d / patchrecovery3d / time_embed only. Fresh Adam
#                  at lr 1e-5, iteration 0.
#
# Schedule (the 1to20 recipe, with a longer 1-step phase first):
#   iterations 1..ONE_STEP_ITERS (1000): 1-step CRPS
#   then 2 rollout steps, +1 every ROLLOUT_INTERVAL (200) iterations, up to MAX_ROLLOUT (20) steps
#   (20 steps from iteration 1000 + 18*200 + 1 = 4601). Stops at MAX_ITERS.
# Loss per step: W_SFC*CRPS surface + W_UA*CRPS upper air + W_PRECIP*CRPS precip + SST_CRPS_W*ocean SST CRPS
# + SST_BIAS_W*|SST bias| (defaults 0.2 / 0.2 / 0.8 / 0.1 / 0.5); 2 members per sample, BATCH (2) samples per
# GPU, decoder gradients averaged over GPUs.
# ONE_STEP_ITERS=0 uses the plain curriculum instead: 1 step, +1 every ROLLOUT_INTERVAL from iteration 0.
#
# Output: results/S2S_CRPS_DET1STEP/rollout_finetune_<run_num>/
#   train_loss.csv       every iteration: rollout steps, loss and its parts, lr, s/iter
#   valid_metrics.csv    every VAL_EVERY iterations and before the first update (= the starting
#                        weights): CRPS / SSR vs ERA5 for T2m, Z500, precip at leads 1, 5, 10, 20, 42 d
#                        and the ocean SST bias, 4 ICs (2018) x 4 members, fixed noise draws
#   loss_curve.png       redrawn every 50 iterations and after each validation
#   rollout_finetune.log training log;  training_checkpoints/rollout_ckpt_<iter>.tar every SAVE_EVERY
# Redraw the plot at any time:  python ../utils/plot_crps_finetune.py results/S2S_CRPS_DET1STEP/rollout_finetune_<run_num>
#
# Resume / extend: RESUME=<rollout_ckpt_*.tar of this run> continues from it (same schedule flags;
# MAX_ITERS counts the resumed iterations).
source /home/nvidia/miniforge3/etc/profile.d/conda.sh
conda activate /home/nvidia/miniforge3/envs/s2s_env

run=$1; shift
export CUDA_VISIBLE_DEVICES=${GPU:-2,3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Local logging only: no W&B (log_to_wandb is False in the config block as well).
export WANDB_MODE=disabled
ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
DECODER_CKPT=${DECODER_CKPT:-/data/bing/checkpoints_UC-S2S_V2_time_embedding/loaded/3b_base_full_state_rollout_finetuned_timecond_1to20/rollout_ckpt_200.tar}
if [[ -n "$RESUME" ]]; then
  start=(--finetune_ckpt "$RESUME")
else
  start=(--init_decoder_ckpt "$DECODER_CKPT")
  [ "${VAL_AT_START:-1}" = 1 ] && start+=(--val_at_start)   # VAL_AT_START=0 skips the iteration-0 validation
fi

mkdir -p logs
python -m torch.distributed.run --nproc_per_node=$ngpu --master_port=$((29540 + ${CUDA_VISIBLE_DEVICES%%,*})) \
    ../train_finetune_rollout.py \
    --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml \
    --config=S2S_CRPS_DET1STEP \
    --run_num=$run \
    "${start[@]}" \
    --time_cond_dim=64 \
    --batch_size=${BATCH:-2} \
    --one_step_iters=${ONE_STEP_ITERS:-1000} \
    --max_rollout_steps=${MAX_ROLLOUT:-20} \
    --rollout_step_interval=${ROLLOUT_INTERVAL:-200} \
    --max_iters=${MAX_ITERS:-5000} \
    --epochs=100 \
    --val_every=${VAL_EVERY:-200} \
    --save_every=${SAVE_EVERY:-200} \
    --plot_every=50 \
    --w_surface=${W_SFC:-0.2} \
    --w_upper_air=${W_UA:-0.2} \
    --w_precip=${W_PRECIP:-0.8} \
    --sst_weight=${SST_CRPS_W:-0.1} \
    --sst_bias_weight=${SST_BIAS_W:-0.5} \
    "$@" \
    2>&1 | tee logs/crps_ft_det1step_${run}_$(date +%Y%m%d_%H%M).log
