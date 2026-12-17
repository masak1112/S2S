#!/bin/bash -l
# Fine-tune the latent SI on the 1-step fine-tuned deterministic backbone.
#
#   GPU=2,3 ./brev_finetune_si_det1step.sh <run_num> [extra args for train_diffusion.py]
#
#   GPU=2,3 ./brev_finetune_si_det1step.sh si_ft_det1step_cos_s0
#
# Config block S2S_SI_DET1STEP of config/exp16_nvidia_v3_det_backbone.yaml:
#   model_det   <- results/S2S/det1step_cos_s0_cont/training_checkpoints/ckpt_045732.tar  (frozen)
#   VAE (SST)   <- checkpoints_UC-S2S_V2/loaded/1_vae_c1/ckpt.tar                        (frozen)
#   SI UNet     <- checkpoints_UC-S2S_V2_time_embedding/fallback_not_loaded/latent_si_c1_full_state/last_ckpt.tar
#                  on the first launch (UNet weights only, fresh Adam at lr 1e-5, iteration 0)
#   gradients averaged over the GPUs; one sample per GPU (global batch_size 2 in the config:
#   the SI training step supports only 1 sample per GPU, so batch_size must equal the GPU count).
#
# Output: results/S2S_SI_DET1STEP/<run_num>/
#   train_loss.csv     loss (mean over GPUs), lr, grad scale, overflow flag, s/iter, every iteration
#   valid_loss.csv     validation loss every VAL_EVERY iterations and before the first update
#                      (= the original SI on the new backbone): same SI loss as training, averaged
#                      over the first 60 S2S init dates (sel_dates: Mon/Thu Jan-Apr 2019, Jan-Mar
#                      2020, 00 UTC; 30 per GPU) with fixed noise draws
#   loss_curve.png     both curves, redrawn every 500 iterations and at the end
#   out.log            training log;  training_checkpoints/{last_ckpt.tar, diff_ckpt_<iters>.tar}
# Redraw the plot at any time:  python ../utils/plot_loss_curve.py results/S2S_SI_DET1STEP/<run_num>
#
# Relaunching the same run_num resumes from training_checkpoints/last_ckpt.tar (saved every 2000
# iterations, at the end of each epoch, and at MAX_ITERS); MAX_ITERS counts the resumed iterations.
source /home/nvidia/miniforge3/etc/profile.d/conda.sh
conda activate /home/nvidia/miniforge3/envs/s2s_env

run=$1; shift
export CUDA_VISIBLE_DEVICES=${GPU:-2,3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Local logging only: no W&B (log_to_wandb is False in the config block as well).
export WANDB_MODE=disabled
ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)

mkdir -p logs
python -m torch.distributed.run --nproc_per_node=$ngpu --master_port=$((29520 + ${CUDA_VISIBLE_DEVICES%%,*})) \
    ../train_diffusion.py \
    --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml \
    --config=S2S_SI_DET1STEP \
    --run_num=$run \
    --max_iters=${MAX_ITERS:-20000} \
    --val_every=${VAL_EVERY:-1000} \
    --val_at_start \
    --plot_every=500 \
    "$@" \
    2>&1 | tee logs/si_ft_det1step_${run}_$(date +%Y%m%d_%H%M).log
