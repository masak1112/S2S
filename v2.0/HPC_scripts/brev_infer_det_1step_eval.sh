#!/bin/bash -l
# 45-day deterministic rollouts of a deterministic-backbone checkpoint, for the polar loss-weight
# test. Same settings as nvidia_brev_infer_det_backbone.sh (latent SI bypassed, no postprocess SI,
# MC dropout off, one member); only the deterministic checkpoint changes.
#
#   GPU=0 ./brev_infer_det_1step_eval.sh <run_name> [det_ckpt]
#
#   GPU=0 ./brev_infer_det_1step_eval.sh polar_eval_baseline                    # config's checkpoint_path_det
#   GPU=1 ./brev_infer_det_1step_eval.sh polar_eval_cos_s0 results/S2S/det1step_cos_s0/training_checkpoints/last_ckpt.tar
#
# Init dates: the config's sel_dates (Mondays and Thursdays, January-April) of 2019 and 2020.
# Output: results/S2S/<run_name>/predictions/*.nc, only the scored variables (about 0.4 GB per file).
# Existing files are skipped, so relaunching resumes.
# SAVE_VARS overrides the saved variables, e.g. for the stratospheric wind maps:
#   GPU=0 SAVE_VARS="u_component_of_wind 2m_temperature" ./brev_infer_det_1step_eval.sh polar_eval_baseline_u
# SAVE_LEVELS keeps only these pressure levels (hPa) in the files, e.g. SAVE_LEVELS="10 50 500 850".
source /home/nvidia/miniforge3/etc/profile.d/conda.sh
conda activate /home/nvidia/miniforge3/envs/s2s_env

run=$1
ckpt=$2
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
port=$((29700 + ${GPU:-0}))

extra=()
[ -n "$ckpt" ] && extra+=(--det_ckpt="$ckpt")
[ -n "$SAVE_LEVELS" ] && extra+=(--save_levels $SAVE_LEVELS)

mkdir -p logs
python -m torch.distributed.run --master_port=$port --nproc_per_node=1 \
    ../inference_postprocess_si.py \
    --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml \
    --config=S2S \
    --run_num=$run \
    --base_latent=deterministic \
    --no_correction \
    --num_members=1 \
    --inference_steps=45 \
    --years ${YEARS:-2019 2020} \
    --save_vars ${SAVE_VARS:-2m_temperature mean_sea_level_pressure sea_surface_temperature geopotential temperature} \
    "${extra[@]}" \
    2>&1 | tee logs/${run}_$(date +%Y%m%d_%H%M).log
