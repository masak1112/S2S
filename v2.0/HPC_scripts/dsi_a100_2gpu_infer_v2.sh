#!/bin/bash -l

#SBATCH --job-name=infer_v2
#SBATCH --output=infer_v2_%x_%j.out
#SBATCH --error=infer_v2_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:2
#SBATCH --exclude=g002,h001,h002
#SBATCH --mail-user=gongbing@uchicago.edu
#SBATCH --mem=250G

# Ensemble inference with the UC-S2S V2 checkpoints (config S2S, no SST-anomaly conditioning):
#   vae c1 / pangu det : /net/spaces/monsoon/bing/checkpoints_UC-S2S_V2/loaded/{1_vae_c1,2_pangu_deterministic}
#   base : loaded/3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar
#   pp SI: loaded/4_postprocess_si/pp_si_ckpt_10800.tar
# Config: ../config/exp16_dsi_v2_infer.yaml (the V2 backup's exp16_nvidia_v3.yaml with DSI paths).
# Init dates: params.sel_dates = Mondays/Thursdays, May-July, one set per year (00 UTC), 45 daily
# steps, blend 1.0, uncorrected member fed back (--feedback base). All 16 variables are saved
# (~1.1 GB per member file) unless SAVE_VARS is set.
#
# Usage:  sbatch dsi_a100_2gpu_infer_v2.sh <smoke|Y2019|...|Y2024>
#   env:  NUM_MEMBERS   ensemble size (default 20)
#         MAX_DATES     only the first N init dates (smoke uses 1)
#         FILL_LAND_SST on|off  feed SST over land / skin temperature over ocean back as 270 K
#                       (default on; off = raw model output, the old behaviour)
#         FILL_VARS     variables filled with 270 K: skin_temperature (default) and/or sea_surface_temperature
#         SAVE_VARS     e.g. "2m_temperature total_precipitation_24hr geopotential" (default: all)
#         RUN_TAG       suffix for the run/output name (otherwise existing member files are skipped)
#         BASE_CKPT, PP_CKPT, PORT_OFFSET
# Output: results/S2S/pp_si_infer_v2_dsi_<year>/predictions/ (existing member files are skipped, so
#         resubmitting resumes an interrupted run)
set -o pipefail   # a crashed python fails the job instead of tee returning 0
MODE=${1:?mode: smoke|Y2019..Y2024}

export PATH=/net/spaces/monsoon/bing/myenv/bin:$PATH   # no conda on PATH; use the env directly
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NUM_GPUS=2
echo "host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=$SLURM_JOB_GPUS"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

cd /net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts || exit 1
CKPT=/net/spaces/monsoon/bing/checkpoints_UC-S2S_V2/loaded
BASE_CKPT=${BASE_CKPT:-$CKPT/3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar}
PP_CKPT=${PP_CKPT:-$CKPT/4_postprocess_si/pp_si_ckpt_10800.tar}
[[ -f "$BASE_CKPT" ]] || { echo "ABORT: base checkpoint missing: $BASE_CKPT"; exit 1; }
[[ -f "$PP_CKPT"   ]] || { echo "ABORT: pp checkpoint missing: $PP_CKPT"; exit 1; }
echo "base_ckpt=$BASE_CKPT"; echo "pp_ckpt=$PP_CKPT"

case $MODE in
  smoke)         YEARS=2019; RUN=pp_si_infer_v2_dsi_2019_smoke; EXTRA="--max_dates ${MAX_DATES:-1} --num_members ${NUM_MEMBERS:-2}" ;;
  Y20[0-9][0-9]) YEARS=${MODE#Y}; RUN=pp_si_infer_v2_dsi_$YEARS; EXTRA="--num_members ${NUM_MEMBERS:-20}"
                 [[ -n "$MAX_DATES" ]] && EXTRA="$EXTRA --max_dates $MAX_DATES" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
[[ -n "$SAVE_VARS" ]] && EXTRA="$EXTRA --save_vars $SAVE_VARS"
RUN=${RUN}${RUN_TAG:+_$RUN_TAG}   # RUN_TAG: separate output dir (e.g. to compare settings)

mkdir -p logs
log=logs/${RUN}_$(date +%Y%m%d_%H%M).log
echo "logging to $log"

python -m torch.distributed.launch --master_port=$((${PORT_OFFSET:-0} + 29900 + ${YEARS} - 2019)) --nproc_per_node=$NUM_GPUS \
    ../inference_postprocess_si.py \
    --yaml_config=../config/exp16_dsi_v2_infer.yaml --config=S2S \
    --run_num=$RUN \
    --base_ckpt=$BASE_CKPT --pp_ckpt=$PP_CKPT \
    --years $YEARS \
    --inference_steps 45 --blend 1.0 \
    --feedback base --base_latent si \
    --fill_land_sst ${FILL_LAND_SST:-on} --fill_vars ${FILL_VARS:-skin_temperature} \
    $EXTRA \
    2>&1 | tee $log
