#!/bin/bash -l

#SBATCH --job-name=infer_tc1to20
#SBATCH --output=infer_pst_%x_%j.out
#SBATCH --error=infer_pst_%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:2
#SBATCH --exclude=g002,h001,h002
#SBATCH --mail-user=gongbing@uchicago.edu
#SBATCH --mem=250G

# UC-S2S V2 checkpoints (VAE, det, pp-SI) with the 1to20 time-cond rollout ckpt_200 as base, 2019 init dates (51).
# (--sst_mode predicted), skin temperature masked with 270 K over ocean (IC + feedback), SST not filled.
# One job per month: sbatch dsi_a100_2gpu_infer_v2_timecond1to20.sh <1..12>  (or: bash submit_timecond1to20_2019.sh)
# 15 members (NUM_MEMBERS), sharded over the 2 GPUs: about 36 min per init date, 4-5 dates per month.
#   env: NUM_MEMBERS (default 20), MAX_DATES, RUN_TAG, SAVE_VARS, FILL_VARS (default skin_temperature), PORT_OFFSET
# Output: results/S2S/pp_si_infer_v2_dsi_persistsst_2019_mMM/predictions/ (existing member files are
#         skipped, so resubmitting resumes an interrupted month)
set -o pipefail
MONTH=${1:?month 1..12}
MM=$(printf %02d $((10#$MONTH)))

DATES_2019="2019-01-07 2019-01-17 2019-01-21 2019-01-31 2019-02-07 2019-02-11 2019-02-21 2019-02-25
2019-03-07 2019-03-11 2019-03-21 2019-03-25 2019-04-01 2019-04-11 2019-04-15 2019-04-25 2019-04-29
2019-05-09 2019-05-13 2019-05-23 2019-05-27 2019-06-03 2019-06-13 2019-06-17 2019-06-27
2019-07-01 2019-07-11 2019-07-15 2019-07-25 2019-07-29 2019-08-05 2019-08-15 2019-08-19 2019-08-29
2019-09-05 2019-09-09 2019-09-19 2019-09-23 2019-10-03 2019-10-07 2019-10-17 2019-10-21 2019-10-31
2019-11-07 2019-11-11 2019-11-21 2019-11-25 2019-12-05 2019-12-09 2019-12-19 2019-12-23"
DATES=$(for d in $DATES_2019; do [[ $d == 2019-$MM-* ]] && echo -n "$d "; done)
[[ -n "$DATES" ]] || { echo "no dates for month $MM"; exit 1; }
echo "month=$MM dates=$DATES"

export PATH=/net/spaces/monsoon/bing/myenv/bin:$PATH   # no conda on PATH; use the env directly
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NUM_GPUS=2
echo "host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=$SLURM_JOB_GPUS"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

cd /net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts || exit 1
CKPT=/net/spaces/monsoon/bing/checkpoints_UC-S2S_V2/loaded
BASE_CKPT=${BASE_CKPT:-/net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts/results/S2S/rollout_finetune_finetune_rollout_timecond_1to20/training_checkpoints/rollout_ckpt_200.tar}
PP_CKPT=${PP_CKPT:-$CKPT/4_postprocess_si/pp_si_ckpt_10800.tar}
[[ -f "$BASE_CKPT" ]] || { echo "ABORT: base checkpoint missing: $BASE_CKPT"; exit 1; }
[[ -f "$PP_CKPT"   ]] || { echo "ABORT: pp checkpoint missing: $PP_CKPT"; exit 1; }
echo "base_ckpt=$BASE_CKPT"; echo "pp_ckpt=$PP_CKPT"

RUN=pp_si_infer_v2_dsi_timecond1to20_ck200_2019_m$MM${RUN_TAG:+_$RUN_TAG}
EXTRA="--num_members ${NUM_MEMBERS:-15} --time_cond_dim ${TIME_COND_DIM:-64}"
[[ -n "$MAX_DATES" ]] && EXTRA="$EXTRA --max_dates $MAX_DATES"
[[ -n "$SAVE_VARS" ]] && EXTRA="$EXTRA --save_vars $SAVE_VARS"

mkdir -p logs
log=logs/${RUN}_$(date +%Y%m%d_%H%M).log
echo "logging to $log"

python -m torch.distributed.launch --master_port=$((${PORT_OFFSET:-0} + 30300 + 10#$MM)) --nproc_per_node=$NUM_GPUS \
    ../inference_postprocess_si.py \
    --yaml_config=../config/exp16_dsi_v2_infer.yaml --config=S2S \
    --run_num=$RUN \
    --base_ckpt=$BASE_CKPT --pp_ckpt=$PP_CKPT \
    --init_dates $DATES \
    --inference_steps 45 --blend 1.0 \
    --feedback base --base_latent si \
    --sst_mode predicted \
    --fill_land_sst on --fill_vars ${FILL_VARS:-skin_temperature} \
    $EXTRA \
    2>&1 | tee $log
