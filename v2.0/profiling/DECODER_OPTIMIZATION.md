# Decoder finetune: performance changes

Speed-ups to `train_finetune_decoder.py`, most important first.

**Baseline:** 4× H100, each rank training its own decoder (no gradient sync),
per-GPU batch 4 × 2 members, fp16-autocast eager sampling with FastGroupNorm
(`S2S_FAST_KERNELS=1`, the default). Report:
`profiling/reports/decoder_fast_4gpu_rank0.nsys-rep`, run with
`S2S_SI_BF16=0 S2S_COMPILE_SI=0` before the `DECODER_BATCH` option existed
(21.8 s per iteration with the stock kernels, in `PROFILING_REPORT.md`).
- A training iteration took 13.4 s, and 94 % of that (12.6 s of GPU time) was
  SI sampling.
- The one `validate_crps_ssr()` call took 293 s, 21 s of it loading data. It
  runs every 200 iterations by default: 4 initial conditions (ICs) × 4
  members × 10 days at batch 1, in fp32 with TF32 convolutions. Each rank
  runs it on its own ICs; only rank 0's result is logged.

## Data parallel across GPUs

- **What and where:** in `train_finetune_decoder.py`:
  - `_allreduce_decoder_grads()` averages the decoder gradients over ranks once
    per iteration, and `_broadcast_model_from_rank0()` starts every rank from
    the same weights. Both moved here from the rollout, which borrows them.
  - The training sampler gets `set_epoch()`, so the shuffle changes between
    epochs.
  - The logged losses are averaged over ranks.
  - A new per-GPU `--batch_size` option; rank 0 logs the global batch.

  `HPC_scripts/nvidia_brev_nsys_profile.sh` passes `--batch_size` from
  `DECODER_BATCH` (default 1), which keeps the global batch at 4 on 4 GPUs.
- **Why:** `diff_model` is not DDP-wrapped, so each rank trained its own decoder
  and only rank 0's copy was saved. 3 of the 4 GPUs' work was thrown away.
- **Performance** (bf16 + compile, global batch 4):
  - An update went from 6.7 s (4 ranks at batch 4, only rank 0's copy kept) to
    1.74 s on 4 GPUs at batch 1 (3.8×).
  - The decoder weights stay bit-identical across ranks; the all-reduce takes
    about 1 ms.
  - Peak GPU memory fell from about 62 to 19 GiB.
  - An epoch now has 4× as many updates, each still at global batch 4.
  - The precipitation RMSE and `source_sigma` are now computed per sample
    instead of over 4 samples; the CRPS terms are unaffected.

## bf16 + torch.compile SI sampling

- **What and where:** the decoder samples with the rollout's bf16 / compiled
  sampler.
  - `_sampling_unet()` moved from `train_finetune_rollout.py` to
    `train_finetune_decoder.py`; the rollout borrows it.
  - `crps_finetune_step()` in `networks/stochastic_interpolant.py` takes the
    sampler as `model_diff`.
  - `BF16SamplingUNet` (`networks/diffusion.py`) turns autocast off. The
    decoder samples inside an fp16 autocast region, which would otherwise
    recast the bf16 copy to fp16.
  - With bf16 + compile, the sampler's input is cast to fp32, so it compiles
    once instead of twice.
  - It is on via `si_sample_bf16` / `si_sample_compile` in
    `config/exp16_nvidia_v3_full.yaml`; `S2S_SI_BF16=0/1` and
    `S2S_COMPILE_SI=0/1` override them per run.
- **Why:** SI sampling was 94 % of an iteration, and the rollout's sampler
  already made it about 2× faster.
- **Performance** (rank 0, both runs back to back on GPUs 0–3):
  - A training iteration went from 13.4 to 6.7 s (2.0×).
  - SI sampling went from 12.6 to 5.9 s of GPU time.
  - Peak GPU memory (nvidia-smi) fell from about 68 to 62 GiB.
  - On average over 3 real batches, the CRPS terms change by at most 0.012×
    the seed-to-seed noise (eager bf16 against the fp16-autocast sampling).
  - `validate_crps_ssr()` was unchanged by this change (about 290 s); see
    Faster validation.

## Faster validation

- **What and where:** `validate_crps_ssr()` in `train_finetune_decoder.py` (the
  rollout borrows it):
  - The 4 ICs (samples 0, 4, 8, 12) are split across ranks, one per GPU on
    4 GPUs. Rank 0 gathers and logs all four; the log header names the SI
    sampler.
  - Each rank loads its IC once, without the 45 lead-time targets that
    validation never used, and keeps it.
  - SI sampling uses `_sampling_unet()`, through a new `model_diff` argument
    of `prediction()` in `networks/stochastic_interpolant.py`.
  - `_sampling_unet()` compiles with `dynamic=False`, so validation's batch
    size of 1 gets its own graph and the training graph stays static.
- **Why:** after data parallelism a call (about 290 s, every 200 iterations)
  was about 45 % of wall time. Every rank validated its own 4 ICs, but only
  rank 0's were logged.
- **Performance** (4 GPUs, batch 1 per GPU, rank 0 under nsys):
  - A call went from 288 s to about 33.5 s (8.6×). The first call in a run
    takes 41–59 s, because it also loads the ICs and compiles the batch-1
    graph.
  - Loading the ICs went from 18 s every call to 0.4 s once.
  - 200 iterations plus one validation went from about 637 to 384 s (1.7×).
  - All ranks finish together, so ranks 1–3 no longer wait 5–6 s for rank 0
    at the next iteration.
  - On average over 36 values (4 ICs × 3 variables × 3 leads), CRPS and SSR
    change by 0.008× and 0.012× the seed-to-seed noise (eager bf16 against
    fp32).
  - With bf16 and compile off, a call takes about 67 s instead of 290 s:
    splitting the ICs and loading them once give 4.3× on their own.
  - On 1 GPU, which runs all 4 ICs, a call takes about 134 s instead of 287 s
    (149 s for the first call).

**Combined:** at global batch 4, an update went from 13.4 s to 1.74 s (7.7×)
and a validation from 293 s to about 33.5 s (8.7×); 200 updates plus one
validation went from about 50 to about 6.4 minutes (7.8×).

**Reports** (`profiling/reports/`, rank 0): baseline `decoder_fast_4gpu_rank0`;
bf16 + compile only `decoder_fast_bf16_compile_4gpu_rank0`; all three changes
`decoder_fast_bf16_compile_4gpu_b1_rank0`; the same with bf16 and compile off
`decoder_fast_4gpu_b1_rank0`; 1 GPU at batch 4
`decoder_fast_bf16_compile_1gpu_b4_rank0`. A run overwrites the report with
the same name.
