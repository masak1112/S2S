#!/bin/bash -l
# UC-S2S V3 ("bias fixed") hindcast: 45-day ensemble rollouts from the start dates of one year listed in
# v2.0/dates_for_bing (2).txt (section A reforecast dates plus the section B gap Mondays of that year).
#
#   GPU=4,5,6,7 YEAR=2020 NUM_MEMBERS=4 ./brev_infer_v3_hindcast.sh hindcast2020_v3_ck600
#
# Checkpoints (copies in /data/bing/checkpoints_UC_S2S_V3_bias_fixed, see its MANIFEST.md):
#   --vae_ckpt  1_vae_c1/ckpt.tar                           VAE for the SST conditioning (same as V2 1_vae_c1)
#   --det_ckpt  2_det_backbone/ckpt_045732.tar             deterministic Pangu backbone (det1step_cos_s0_cont)
#   --base_ckpt 4_crps_rollout_decoder/rollout_ckpt_600.tar full state, loaded last: VAE + model_det + latent-SI
#               UNet. Its encoder and SI UNet are bit-identical to ckpt_045732 and to the SI fine-tune
#               3_latent_si/diff_ckpt_8001.tar (both frozen in the CRPS fine-tune); its decoder is the
#               CRPS-fine-tuned one (run crps_dec200_s2000_r400x13_w1-1-0.2_sstb0.2, iteration 600).
# BASE_CKPT=<rollout_ckpt_*.tar> swaps in another checkpoint of the same CRPS fine-tune (default iteration 600).
# Sampling: SI temperature 1.5 (as in the CRPS fine-tune), MC dropout off, no postprocess SI.
# TREND=<file> turns on the ERA5 trend offset (--trend_shift; default off): the linear 1979-2018 trend offset of the
#   start date is removed from the initial state, the model is rolled out in its training climate, and the offset of
#   each valid time is added back before saving (utils/trend_shift.py, inference_postprocess_si.py _to_model_frame /
#   _to_real_frame). The file is built by `python -m utils.trend_shift` from ERA5 only. Example:
#   TREND=/data/bing/S2S/v2.0/HPC_scripts/results/S2S/trend_shift/era5_trend_1979-2018.nc
# DATE_SLICE=a:b runs only dates a..b-1 (0-based) of the sorted list, with --seed_offset=a so each (date, member)
#   gets the same seed as in a run over the whole list. Use it to split one run over several jobs / GPU sets.
# Saved: 2m_temperature, sea_surface_temperature, geopotential and u_component_of_wind at 10, 50 and 500 hPa.
#   The level list is shared by the upper-air variables, so Z10, Z50 and u500 are written as well.
# NUM_MEMBERS are split over the GPUs (rank r runs members r, r+ngpu, ...). Existing member files are
# skipped, so relaunching resumes, and raising NUM_MEMBERS later adds only the new members.
# Output: results/S2S/<run_name>/predictions/*_<YYYYMMDD00>_ens_<m>.nc
source /home/nvidia/miniforge3/etc/profile.d/conda.sh
conda activate /home/nvidia/miniforge3/envs/s2s_env

run=${1:?usage: ./brev_infer_v3_hindcast.sh <run_name> [extra args]}
YEAR=${YEAR:-2020}
CK=${CK_DIR:-/data/bing/checkpoints_UC_S2S_V3_bias_fixed}
DATES_FILE=${DATES_FILE:-"/data/bing/S2S_wt2/v2.0/dates_for_bing (2).txt"}
TREND=${TREND:-}                                   # ERA5 trend-offset file; empty = no offset
[ -z "$TREND" ] || [ -f "$TREND" ] || { echo "TREND file not found: $TREND"; exit 1; }
dates=$(grep -v '^#' "$DATES_FILE" | grep -oE "\b${YEAR}-[0-9]{2}-[0-9]{2}\b" | sort -u)
SEED_OFFSET=0
if [ -n "${DATE_SLICE:-}" ]; then
    a=${DATE_SLICE%%:*}; b=${DATE_SLICE##*:}
    dates=$(echo "$dates" | sed -n "$((a + 1)),${b}p")
    SEED_OFFSET=$a
fi
ndates=$(echo "$dates" | grep -c .)
[ "$ndates" -gt 0 ] || { echo "no $YEAR dates in $DATES_FILE"; exit 1; }
echo "$YEAR: $ndates init dates from $DATES_FILE (slice ${DATE_SLICE:-all}, seed offset $SEED_OFFSET); trend offset: ${TREND:-off}"

export CUDA_VISIBLE_DEVICES=${GPU:-4,5,6,7}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)

mkdir -p logs
python -m torch.distributed.run --master_port=${PORT:-29810} --nproc_per_node=$ngpu \
    ../inference_postprocess_si.py \
    --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml \
    --config=S2S \
    --run_num=$run \
    --vae_ckpt=$CK/1_vae_c1/ckpt.tar \
    --det_ckpt=$CK/2_det_backbone/ckpt_045732.tar \
    --base_ckpt=${BASE_CKPT:-$CK/4_crps_rollout_decoder/rollout_ckpt_600.tar} \
    --time_cond_dim=64 \
    --base_latent=si \
    --mc_dropout=off \
    --base_temperature=1.5 \
    --no_correction \
    ${TREND:+--trend_shift=$TREND} \
    --seed_offset=$SEED_OFFSET \
    --num_members=${NUM_MEMBERS:-4} \
    --inference_steps=45 \
    --years $YEAR \
    --init_dates $dates \
    --save_vars 2m_temperature sea_surface_temperature geopotential u_component_of_wind \
    --save_levels 10 50 500 \
    "${@:2}" \
    2>&1 | tee logs/${run}${DATE_SLICE:+_d${DATE_SLICE/:/-}}_$(date +%Y%m%d_%H%M).log
