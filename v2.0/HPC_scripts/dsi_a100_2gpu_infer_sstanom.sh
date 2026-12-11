#!/bin/bash -l

#SBATCH --job-name=sstanom_2g
#SBATCH --output=sstanom_2g_%x_%j.out
#SBATCH --error=sstanom_2g_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:2
#SBATCH --exclude=g002,h001,h002
#SBATCH --mail-user=gongbing@uchicago.edu
#SBATCH --mem=250G

# Ensemble inference with the SST-ANOMALY-conditioned model (S2S_SSTANOM, checkpoints_UC-S2S_V3):
#   base : loaded/3_base_full_state_rollout_finetuned_sstanom/rollout_ckpt_650.tar
#          (rollout-finetuned decoder + stage-1 latent-SI UNet on the persistent SST anomaly)
#   pp SI: loaded/4_postprocess_si/pp_si_ckpt_11400.tar
#   cond : persistent initial-condition SST-anomaly map held fixed over the 45 steps
#          (SST_MODE=evolving rebuilds it from the forecast SST every step).
# Init dates: all of ../ecmwf_hindcast_dates_2019-2021.txt (--init_date_set ecmwf_all; 53/52/49 dates for
# 2019/2020/2021), 20 members, 45 daily steps, blend 1.0, uncorrected member fed back (--feedback base).
# All 16 variables are saved: ~1.1 GB per member file.
#
# Usage:  sbatch dsi_a100_2gpu_infer_sstanom.sh <smoke|Y2019|Y2020|Y2021>
#   env:  QUARTER=1..4   only months 3Q-2..3Q of the year (split a year over 4 jobs)
#         DATE_PART=K/N  only chunk K of N of the (filtered) date list
#         NUM_MEMBERS    ensemble size (default 20; 40 adds members ens_20..ens_39, existing files are skipped), PORT_OFFSET, SST_MODE (persistent|evolving), BASE_CKPT, PP_CKPT
# Output: results/S2S_SSTANOM/pp_si_infer_sstanom_<year>/predictions/  (existing member files are skipped,
#         so resubmitting resumes an interrupted run)
set -o pipefail   # a crashed python fails the job instead of tee returning 0
MODE=${1:?mode: smoke|Y2019|Y2020|Y2021}

conda activate /net/spaces/monsoon/bing/myenv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NUM_GPUS=2
echo "host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=$SLURM_JOB_GPUS"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

cd /net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts || exit 1
CKPT=/net/spaces/monsoon/bing/checkpoints_UC-S2S_V3/loaded
BASE_CKPT=${BASE_CKPT:-$CKPT/3_base_full_state_rollout_finetuned_sstanom/rollout_ckpt_650.tar}
PP_CKPT=${PP_CKPT:-$CKPT/4_postprocess_si/pp_si_ckpt_11400.tar}
[[ -f "$BASE_CKPT" ]] || { echo "ABORT: base checkpoint missing: $BASE_CKPT"; exit 1; }
[[ -f "$PP_CKPT"   ]] || { echo "ABORT: pp checkpoint missing: $PP_CKPT"; exit 1; }
echo "base_ckpt=$BASE_CKPT"; echo "pp_ckpt=$PP_CKPT"

case $MODE in
  smoke)         YEARS=2019; RUN=pp_si_infer_sstanom_2019_smoke; EXTRA="--max_dates 1 --num_members 2" ;;
  Y20[0-9][0-9]) YEARS=${MODE#Y}; RUN=pp_si_infer_sstanom_$YEARS; EXTRA="--num_members ${NUM_MEMBERS:-20}" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac

PART=${DATE_PART:-1/1}
EXTRA="$EXTRA --date_part ${PART%/*} ${PART#*/}"
Q=${QUARTER:-0}
if (( Q > 0 )); then
  EXTRA="$EXTRA --months $(seq -s" " $((3*Q-2)) $((3*Q)))"
fi

mkdir -p logs
log=logs/${RUN}_p${PART%/*}_q${Q}_$(date +%Y%m%d_%H%M).log

# master_port 29800+ so it never collides with the multicond runs (29600+/29700+) on a shared node
python -m torch.distributed.launch --master_port=$((${PORT_OFFSET:-0} + 29800 + ${YEARS%% *} - 2019 + 10 * (${PART%/*} - 1) + 10 * (Q > 0 ? Q - 1 : 0))) --nproc_per_node=$NUM_GPUS \
    ../inference_postprocess_si.py \
    --yaml_config=../config/exp16_dsi_sstanom.yaml --config=S2S_SSTANOM \
    --run_num=$RUN \
    --base_ckpt=$BASE_CKPT --pp_ckpt=$PP_CKPT \
    --init_date_set ecmwf_all \
    --years $YEARS \
    --inference_steps 45 --blend 1.0 \
    --feedback base --base_latent si \
    --sst_cond_mode ${SST_MODE:-persistent} \
    $EXTRA \
    2>&1 | tee $log
