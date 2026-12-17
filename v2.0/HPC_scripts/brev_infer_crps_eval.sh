#!/bin/bash -l
# 45-day ensemble rollouts of a CRPS decoder fine-tune checkpoint (latent SI on, no postprocess SI),
# on the same init dates as the deterministic evaluations (brev_infer_det_1step_eval.sh), so the bias
# maps and bias-vs-lead curves can be compared date by date.
#
#   GPU=2,3 CKPT=<rollout_ckpt_*.tar> ./brev_infer_crps_eval.sh <run_name>
#
#   GPU=2,3 CKPT=results/S2S_CRPS_DET1STEP/rollout_finetune_crps_det045732_si8001_dec200/training_checkpoints/rollout_ckpt_400.tar \
#       ./brev_infer_crps_eval.sh polar_eval_crps_it000400
#
# Old pipeline (old encoder + original SI + the same time-conditioned decoder):
#   GPU=2,3 DET_CKPT=/data/bing/checkpoints_UC-S2S_V2/loaded/2_pangu_deterministic/ckpt.tar \
#   CKPT=/data/bing/checkpoints_UC-S2S_V2_time_embedding/loaded/3b_base_full_state_rollout_finetuned_timecond_1to20/rollout_ckpt_200.tar \
#       ./brev_infer_crps_eval.sh polar_eval_crps_old_ck200
#
# New backbone + fine-tuned latent SI with the backbone's OWN deterministic decoder (no CRPS decoder,
# no time conditioning): the SI fine-tune checkpoint is a full state whose model_det = ckpt_045732.
#   GPU=2,3 TIME_COND_DIM=0 \
#   CKPT=results/S2S_SI_DET1STEP/si_ft_det1step_cos_s0_it045732/training_checkpoints/diff_ckpt_8001.tar \
#       ./brev_infer_crps_eval.sh polar_eval_si8001_detdec
#
# Model: the checkpoint is a full state (VAE encoder + model_det incl. the time-conditioned decoder +
# latent-SI UNet), loaded last over the config's det checkpoint (--base_ckpt). time_cond_dim 64.
# Sampling as in the earlier latent-SI CRPS inference: base_temperature 1.0 (config), MC dropout
# off, no postprocess SI. To sample as the CRPS fine-tune trains (SI temperature 1.5, dropout on):
# BASE_TEMPERATURE=1.5 MC_DROPOUT=on. NUM_MEMBERS (default 2) are split over the GPUs.
# Init dates: the config's sel_dates (Mondays and Thursdays, January-April) of YEARS (default 2019).
# Output: results/S2S/<run_name>/predictions/*_ens_<m>.nc with T2m, SST and Z500 only.
# Existing files are skipped, so relaunching resumes.
source /home/nvidia/miniforge3/etc/profile.d/conda.sh
conda activate /home/nvidia/miniforge3/envs/s2s_env

run=$1
: "${CKPT:?set CKPT to a rollout_ckpt_*.tar}"
export CUDA_VISIBLE_DEVICES=${GPU:-2,3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)

mkdir -p logs
python -m torch.distributed.run --master_port=${PORT:-$((29760 + ${CUDA_VISIBLE_DEVICES%%,*}))} --nproc_per_node=$ngpu \
    ../inference_postprocess_si.py \
    --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml \
    --config=S2S \
    --run_num=$run \
    --det_ckpt=${DET_CKPT:-/data/bing/S2S_wt2/v2.0/HPC_scripts/results/S2S/det1step_cos_s0_cont/training_checkpoints/ckpt_045732.tar} \
    --base_ckpt="$CKPT" \
    --time_cond_dim=${TIME_COND_DIM:-64} \
    --base_latent=si \
    --mc_dropout=${MC_DROPOUT:-off} \
    ${BASE_TEMPERATURE:+--base_temperature=$BASE_TEMPERATURE} \
    --no_correction \
    --num_members=${NUM_MEMBERS:-2} \
    --inference_steps=45 \
    --years ${YEARS:-2019} \
    --save_vars 2m_temperature sea_surface_temperature geopotential \
    --save_levels 500 \
    "${@:2}" \
    2>&1 | tee logs/${run}_$(date +%Y%m%d_%H%M).log
