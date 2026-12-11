# Running rollout inference with the time-cond 1to20 checkpoint

Checkpoint:
`/net/spaces/monsoon/bing/checkpoints_UC-S2S_V2_time_embedding/loaded/3b_base_full_state_rollout_finetuned_timecond_1to20/rollout_ckpt_200.tar`

This is the rollout-finetuned base model with time conditioning.

**Example run script:** `HPC_scripts/dsi_a100_2gpu_infer_v2_timecond1to20.sh` runs rollout inference with it. It is an *example* (2019 init dates, 2x A100, one job per month); copy and adapt it for other dates, years, GPUs or settings. `HPC_scripts/submit_timecond1to20_2019.sh` is an example launcher that submits it for all 12 months.

## Run one month of 2019

By default the script points at the training-output copy of the checkpoint, so override `BASE_CKPT` to use the one in `loaded/`:

```bash
cd /net/spaces/monsoon/bing/S2S/v2.0/HPC_scripts
BASE_CKPT=/net/spaces/monsoon/bing/checkpoints_UC-S2S_V2_time_embedding/loaded/3b_base_full_state_rollout_finetuned_timecond_1to20/rollout_ckpt_200.tar \
  sbatch --export=ALL dsi_a100_2gpu_infer_v2_timecond1to20.sh 3     # 3 = March
```

## Run all 12 months

```bash
export BASE_CKPT=/net/spaces/monsoon/bing/checkpoints_UC-S2S_V2_time_embedding/loaded/3b_base_full_state_rollout_finetuned_timecond_1to20/rollout_ckpt_200.tar
bash submit_timecond1to20_2019.sh    # submits 12 jobs, one per month
```

## What the script does

- 1 node, 2 A100 GPUs; about 36 min per init date, 4-5 dates per month.
- 45 inference steps, `--feedback base --base_latent si --sst_mode predicted`.
- Skin temperature over ocean filled with 270 K (`--fill_vars skin_temperature`).
- Post-processing checkpoint: `checkpoints_UC-S2S_V2/loaded/4_postprocess_si/pp_si_ckpt_10800.tar` (override with `PP_CKPT`).

## Optional environment variables

| Variable | Default | Purpose |
|---|---|---|
| `NUM_MEMBERS` | 15 | ensemble members |
| `MAX_DATES` | all | limit init dates (e.g. `MAX_DATES=1` for a quick test) |
| `SAVE_VARS` | script default | variables to save |
| `RUN_TAG` | none | suffix for the run name |
| `TIME_COND_DIM` | 64 | time-conditioning dimension |
| `PORT_OFFSET` | 0 | change when running jobs concurrently on one node |
| `FILL_VARS` | skin_temperature | variables to fill |

## Output

- Predictions: `HPC_scripts/results/S2S/pp_si_infer_v2_dsi_timecond1to20_ck200_2019_mMM/predictions/`
- Logs: `HPC_scripts/logs/`
- Existing member files are skipped, so resubmitting a month resumes an interrupted run.

## Other dates or years

Edit `DATES_2019` in the script, or copy it and change `--init_dates`.

## Smoke test

`HPC_scripts/infer_timecond_smoke.sh` is a quick check (not reviewed here).
