# Decimal-year time embedding in the Pangu-S2S decoder: implementation and 2019 bias experiments

## 1. Summary

**Problem.** The UC-S2S V2 forecasts for 2019 (persistent-SST inference, 51 start dates, 20 members) have a global-mean
cold bias against ERA5 that grows with lead: Z500 plateaus near −11 m after about day 14, 2 m temperature (T2m)
reaches about −0.17 K by day 42. SST is about 0 K by construction (held at the initial condition).
A check against the 1979–2018 climatology shows that the global-mean Z500 and T2m biases are consistent with the
model relaxing towards its (older, cooler) training climate. This does **not** explain the SST bias or the regional T2m pattern.

**Change.** A decimal-year (valid date) embedding is added to the decoder through zero-initialised FiLM layers and
trained with the CRPS rollout finetune (up to 20 daily steps). Inference was extended to supply the same
embedding.

**Result so far (checkpoint 200 of the restarted `1to20` chain, 46 starts × 15 members, predicted SST feedback, with postprocess SI,
compared with the old persistent-SST runs):**

| Lead | Variable | Persistent SST (old) | Time embedding, predicted SST (new) |
|---|---|---|---|
| day 28 | SST (K) | +0.00 | +0.02 |
| day 42 | SST (K) | +0.00 | −0.05 |
| day 28 | T2m (K) | −0.14 | −0.20 |
| day 42 | T2m (K) | −0.16 | −0.35 |
| day 28 | Z500 (m) | −10.6 | −16.4 |
| day 42 | Z500 (m) | −11.8 | −20.7 |
| day 28 | precipitation (mm/day) | +0.16 | +0.10 |
| day 42 | precipitation (mm/day) | +0.15 | +0.07 |

* With the model's **own SST fed back**, the new model keeps SST within about ±0.05 K for 42 days. The original
  checkpoint 1000 with predicted SST cools by −0.40 K (3-date test, section 6.5).
* The **Z500 cold bias is not removed**: the new run is worse than persistent SST (−21 m against −12 m at day 42) and about equal to the original
  checkpoint 1000 with predicted SST (−20 m).
* Later checkpoints of the first chain (200, 300, 450) change a lot from one to the next and the bias does not
  improve steadily with training (section 6.4). Checkpoints later than 200 of the restarted chain have not been evaluated yet.

## 2. Motivation and diagnosis

* Bias from the persistent-SST inference of 2019 (months 1–12), computed with `bias_2019/compute_bias.py` and
  `compute_perinit.py`: global-mean, area-weighted, ensemble mean minus ERA5.
* Climatology-offset test (`climo_test.py`): if the forecast relaxes to the training-period climate, the bias
  should be about −(2019 ERA5 anomaly with respect to 1979–2018). This holds for global-mean Z500 and T2m, but not for SST
  (persistent SST) or for the regional T2m pattern.
* This motivated giving the model the date, so it can learn a date-dependent offset.

## 3. Method

**Input.** For each predicted day, the valid time is `start + (step+1) days`. It is converted to a decimal year,
`year + (day_of_year − 1 + hour/24) / days_in_year`, and scaled as `(decimal_year − 2000) / 20`
(`utils/time_cond.py`, `PanguModel_Plasim.normalise_decimal_year`).
Training years 1979–2018 give inputs from −1.05 to 0.95. Every 2019 forecast gives more than 0.95, and forecasts crossing into 2020
give more than 1.0.

**Embedding.** `time_embed = Linear(1, 64) → SiLU → Linear(64, 64)` gives a 64-dimensional vector.

**FiLM.** Each `TimeFiLM` layer computes `y = x · (1 + γ(c)) + β(c)` with `[γ, β] = Linear(64, 2·dim)(c)`.
The weights and biases start at zero, so the model begins exactly as the original checkpoint. The layers sit:
* after the `UpSample` norm (`upsample.film`);
* after `norm1` and `norm2` in every `layer4` block (`film1`, `film2`).

Only the decoder (`upsample`, `layer4`) and the embedding network change. The VAE, the Pangu encoder and the latent SI are
unchanged. The embedding vector is held in a small shared holder object that is set before each decode and cleared after it.

**Known limitation.** One scalar carries both trend (year) and season (fraction of the year). The network has to learn
a yearly periodic pattern from a single number, and it must extrapolate to 2019+, outside the range seen in training.

## 4. Code changes

| File | Change |
|---|---|
| `networks/pangu.py` | New `TimeCondHolder`, `TimeFiLM`; `PanguModel_Plasim` builds `time_embed` and `time_holder` when `params.time_cond_dim > 0` and adds `normalise_decimal_year`, `set_time`, `clear_time`; `UpSample`, `EarthSpecificLayer`, `EarthSpecificBlock` take optional `time_holder`/`time_cond_dim` and apply FiLM after the norms. `time_cond_dim = 0` builds the original model, so old checkpoints still load strictly. |
| `utils/time_cond.py` (new) | `decimal_year(start_time, days_ahead)`: handles leap years and the hour. |
| `train_finetune_rollout.py` | `--time_cond_dim`, `--init_ckpt` (weights only; optimizer, epoch and iterations start fresh); `load_state_allow_time_keys` (fails unless the only missing keys are time/FiLM); sets the embedding before each decode and clears it after each step; `time_embed` joins the trainable decoder modules; logs peak memory. |
| `train_finetune_decoder.py` | Shared validation (`validate_crps_ssr`) stores each start time and sets the embedding before `prediction()`. |
| `inference_postprocess_si.py` | `--time_cond_dim`; `_base_step(step)` sets and clears the embedding; the start times come from the data loader; the det checkpoint may lack the time keys, but the base checkpoint must contain them or loading raises an error. |
| `HPC_scripts/dsi_h100_finetune_rollout_timecond.sh` | Training job (4×H100, 12 h, batch 2 per GPU, `--max_rollout_steps=20`, `--rollout_step_interval=200`, `--sst_weight=0.1 --sst_bias_weight=0.5`). |
| `HPC_scripts/infer_timecond_smoke.sh` | Inference job (2×A100): env `DATES`, `NO_CORR`, `TIME_COND_DIM`, `RUN_NAME`, `BASE_CKPT`. |
| `HPC_scripts/dsi_a100_2gpu_infer_v2_timecond1to20.sh` | Full per-month 2019 inference with the `1to20` checkpoint. |

Originals of the modified files are kept in the Claude scratchpad as `*.orig`. The original
`dsi_h100_finetune_rollout.sh` and `config/exp16_dsi_v2.yaml` are untouched.

## 5. Training runs

Both runs start from the V2 checkpoint `3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar` (weights only).
Time per iteration was about 2.0 min at 13 steps (peak 33.7 GiB per GPU at batch 2, 52 GiB during validation).

* **Chain 1** (`rollout_finetune_finetune_rollout_timecond_20d`): started at 13 rollout steps, plus one step every
  200 iterations. It reached checkpoint 450 (15 steps) before it was cancelled.
* **Chain 2** (`rollout_finetune_finetune_rollout_timecond_1to20`): restarted from the same weights at **1 rollout step**
  (`--initial_rollout_steps=1`, interval 200, so `steps = 1 + iterations // 200`, capped at 20). At the time of writing it is at about
  iteration 1300 with 7 rollout steps; the 20-step stage is reached only after about iteration 3800.
  Checkpoints are saved every 50 iterations.

Each 12-hour job segment logs to its own Weights & Biases run (project `Pangu-S2S`, entity `binggong`,
`https://forge.coreweave.com/wandb/binggong/Pangu-S2S/runs/<id>`):

| Chain | Slurm job | W&B run id | Iterations covered | Outcome |
|---|---|---|---|---|
| 1 (13 → 20 steps) | 2366752 | `9iriyew0` | 1–300 (fresh start from ckpt 1000 weights) | hit the 12 h limit |
| 1 | 2366753 | `927ehku9` | 301–about 500 (resumed from ckpt 300) | cancelled at 8 h 20 min; last checkpoint 450 |
| 2 (1 → 20 steps) | 2369833 | `6grmidmi` | 1–1050 (fresh start from ckpt 1000 weights) | hit the 12 h limit |
| 2 | 2369834 | `jduh0dqj` | 1051–running (resumed from ckpt 1050) | running |

Jobs 2369835 and 2369836 of chain 2 are queued; their runs will get new W&B ids.

## 6. Inference experiments

All experiments score the ensemble-mean global-mean bias against ERA5 for 2019 starts. Members share the same seeds across runs
for the same date, so the comparisons are paired. Plot and analysis scripts are in
`HPC_scripts/results/S2S/bias_2019/`. Values below are at lead days 7 / 14 / 28 / 42.

### 6.1 Smoke test (checkpoint 300, 2 starts, 4 members)
The time-embedding run (predicted SST, with postprocess) was worse than the old persistent-SST run, but the two differ in several ways
(SST feedback, training depth, postprocess), so this is **not** a clean test. It motivated the controls below.

### 6.2 Control with the same inference settings (12 starts × 4 members, with postprocess, predicted SST)

| Run | SST (K) | T2m (K) | Z500 (m) |
|---|---|---|---|
| Original ckpt 1000 (no time embedding) | −0.05 / −0.14 / −0.27 / −0.47 | −0.08 / −0.21 / −0.38 / −0.58 | −8.7 / −13.5 / −15.2 / −20.0 |
| Time embedding, chain 1 ckpt 300 | +0.14 / +0.17 / +0.15 / −0.00 | +0.42 / +0.39 / +0.16 / −0.20 | −13.8 / −29.4 / −36.9 / −44.2 |
| Old persistent SST (reference) | −0.02 / −0.01 / −0.01 / −0.02 | −0.06 / −0.09 / −0.16 / −0.14 | −8.2 / −12.6 / −10.5 / −13.7 |

Predicted SST feedback is the main reason the original checkpoint cools in SST and T2m; persistent SST avoids that by construction.

### 6.3 Effect of the postprocess SI (3 starts: 7 Jan, 11 Feb, 11 Mar; 4 members)

| Run | SST (K) | T2m (K) | Z500 (m) |
|---|---|---|---|
| Original ckpt 1000, with postprocess | −0.05 / −0.13 / −0.24 / −0.42 | −0.17 / −0.23 / −0.49 / −0.73 | −9.7 / −13.3 / −15.8 / −20.1 |
| Original ckpt 1000, no postprocess | −0.08 / −0.14 / −0.26 / −0.40 | −0.03 / −0.14 / −0.45 / −0.56 | −9.4 / −13.6 / −15.7 / −20.0 |
| Chain 1 ckpt 300, with postprocess | +0.12 / +0.16 / +0.14 / −0.11 | +0.36 / +0.56 / +0.14 / −0.51 | −15.1 / −26.6 / −36.7 / −45.4 |
| Chain 1 ckpt 300, no postprocess | +0.09 / +0.13 / +0.04 / −0.08 | +0.60 / +0.68 / +0.06 / −0.21 | −15.3 / −26.4 / −36.4 / −43.6 |

The postprocess SI changes the ensemble spread, not the mean bias: the lines with and without it nearly overlap for both decoders.
The Z500 drift of the time-embedding run is therefore a property of the decoder, not of the correction, so finetuning the postprocess SI
on the new checkpoint was **not** pursued.

### 6.4 Different checkpoints of chain 1 (3 starts, 4 members, no postprocess)

| Checkpoint (rollout steps) | SST (K) | T2m (K) | Z500 (m) |
|---|---|---|---|
| 200 (13) | +0.11 / +0.19 / +0.24 / +0.22 | +0.58 / +0.69 / +0.19 / +0.05 | −6.6 / −14.1 / −18.8 / −21.4 |
| 300 (14) | +0.09 / +0.13 / +0.04 / −0.08 | +0.60 / +0.68 / +0.06 / −0.21 | −15.3 / −26.4 / −36.4 / −43.6 |
| 450 (15) | +0.17 / +0.32 / +0.43 / +0.49 | +0.79 / +1.07 / +0.90 / +0.88 | −15.5 / −22.1 / −25.2 / −30.4 |

The bias does not shrink steadily with training. Z500 at day 42 goes −21, −44, −30 m for checkpoints 200, 300, 450,
and SST at day 42 goes +0.22, −0.08, +0.49 K. The checkpoints look unconverged.

### 6.5 Chain 2 checkpoint 200 against the original (3 starts, 4 members, no postprocess)

| Run | SST (K) | T2m (K) | Z500 (m) |
|---|---|---|---|
| Original ckpt 1000 | −0.08 / −0.14 / −0.26 / −0.40 | −0.03 / −0.14 / −0.45 / −0.56 | −9.4 / −13.6 / −15.7 / −20.0 |
| Chain 2 ckpt 200 (1-step rollouts) | +0.00 / +0.02 / +0.02 / −0.04 | +0.05 / +0.00 / −0.17 / −0.29 | −9.7 / −14.1 / −16.7 / −20.7 |

SST stays near zero for 42 days and T2m is about 0.25 K closer to zero after day 14. Z500 is unchanged. Single-member checks
(7 Jan start, members 0 and 1, `bias_member0_1_20190107.png`) show the same picture.

### 6.6 All 12 months (46 complete starts × 15 members, with postprocess, members 0–14 in both runs)
Chain 2 checkpoint 200 (predicted SST) against the old persistent-SST runs, including precipitation: see the summary table in section 1
(figure `bias_allmonths_new_vs_persist_final.png`). Precipitation (mm/day) is the bias of the 24-h accumulation: persistent
+0.06 / +0.15 / +0.16 / +0.15 and new +0.00 / +0.06 / +0.10 / +0.07, so the new run has the smaller wet bias. Both runs
show a spike at lead 1 that comes from the initial-condition step.

## 7. Conclusions and caveats

1. The time embedding gives a clear **SST** improvement when the model's own SST is fed back (chain 2 ckpt 200: within about ±0.05 K), and a smaller T2m
   and precipitation improvement relative to the original checkpoint with predicted SST.
2. It does **not** fix the Z500 cold bias in any checkpoint tested. The best case matches the original checkpoint (about −20 m at day 42), and
   persistent SST is still better for T2m and Z500.
3. Results are not monotonic in training (section 6.4), so conclusions from a single checkpoint are weak.
4. Comparisons with persistent SST also change the SST feedback; they are not a clean test of the time embedding.
5. The 3-start and 4-member tests are noisy: the 5–95% ranges across starts overlap for SST and T2m.
6. The model extrapolates in time to 2019, which is outside the training range (input above 0.95).
7. The postprocess SI was trained on the old decoder's output and was not retrained.

## 8. Suggested next steps

* Evaluate later chain-2 checkpoints (for example 1000, 1300 and later) with the same all-month inference. The 20-step stage is reached only after about iteration 3800.
* Replace the single decimal-year input by a **seasonal pair** (`sin`, `cos` of the day of year) plus a **capped year trend**, so 2019 stays
  inside the range seen in training.
* Validate on held-out recent years (for example 2016–2018) before 2019, to measure the extrapolation directly.
* Add a lead-averaged bias term for Z500 and T2m to the loss (as already exists for SST); CRPS barely penalises a bias shared by all members.
* If the postprocess SI is kept, retrain it on the new decoder.

## 9. Where things are

* Training scripts: `HPC_scripts/dsi_h100_finetune_rollout_timecond.sh`; checkpoints in
  `HPC_scripts/results/S2S/rollout_finetune_finetune_rollout_timecond_{20d,1to20}/training_checkpoints/`.
* Inference runs in `HPC_scripts/results/S2S/`: `pp_si_infer_v2_dsi_predsst_timecond_smoke_ck300`,
  `..._predsst_ck1000_control`, `..._predsst_timecond_nopp_ck{200,300,450}`, `..._predsst_ck1000_nopp`,
  `..._predsst_timecond1to20_nopp_ck200`, `pp_si_infer_v2_dsi_timecond1to20_ck200_2019_mXX`, and the persistent baseline `pp_si_infer_v2_dsi_persistsst_2019_mXX`.
* Analysis scripts and figures in `HPC_scripts/results/S2S/bias_2019/` (`compare_*.py`, `compute_*.py`, `*.png`).
