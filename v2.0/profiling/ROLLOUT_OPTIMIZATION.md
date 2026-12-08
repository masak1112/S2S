# Rollout finetune: performance changes

Speed-ups to `train_finetune_rollout.py`

**Baseline:** 1× H100, batch 4 × 2 members, 5 rollout steps, fp32 eager
sampling. A rollout step took 13.44 s (67.7 s per training iteration), and 94 %
of that was SI sampling.

## Data parallel across GPUs

- **What and where:** in `train_finetune_rollout.py`, with the two helpers
  defined in `train_finetune_decoder.py` and shared by both finetunes:
  - `_allreduce_decoder_grads()` averages the decoder gradients over ranks once
    per iteration.
  - `_broadcast_model_from_rank0()` starts every rank from the same weights.
  - The logged losses are averaged over ranks.
  - A new per-GPU `--batch_size` option.

  `HPC_scripts/nvidia_brev_finetune_rollout_v6.sh` uses `--batch_size=1` on
  4 GPUs, which keeps the global batch at 4.
- **Why:** `diff_model` is not DDP-wrapped, so each rank trained its own decoder
  and only rank 0's copy was saved. 3 of the 4 GPUs' work was thrown away.
- **Performance** (bf16 + compile, 5 rollout steps, global batch 4):
  - A training iteration went from 34.1 s on 1 GPU at batch 4 to 8.9 s on 4 GPUs
    at batch 1 (3.9×).
  - The decoder weights stay bit-identical across ranks; the all-reduce takes
    about 1 ms.
  - Peak memory per GPU fell from 59 to 17 GiB.

## torch.compile SI sampling

- **What and where:** `_sampling_unet()` (in `train_finetune_decoder.py`,
  shared by both finetunes) wraps the sampling UNet in `torch.compile`, with
  Inductor's layout optimization off. It is on via `si_sample_compile: True` in
  `config/exp16_nvidia_v3_full.yaml`; `S2S_COMPILE_SI=0/1` overrides it per run.
- **Why:** about half of the sampling time went to separate elementwise passes
  (bias, GroupNorm, FiLM, SiLU, dropout), and compile fuses them. Inductor's
  layout optimization made GroupNorm slower than eager.
- **Performance:**
  - A rollout step went from 13.44 to 9.41 s (−30 %), and a training iteration
    from 67.7 to 47.7 s.
  - Results stay within 1.7e-5 relative.
  - It adds a one-time compile of about 45–75 s.

## bf16 SI sampling

- **What and where:** `BF16SamplingUNet` in `networks/diffusion.py`.
  - It is a bf16 copy of the frozen SI UNet, used only for sampling.
  - `x_t`, the time embedding and the GroupNorm statistics stay fp32.
  - `_sampling_unet()` builds it on the first rollout step, after the
    checkpoint has loaded. Checkpoints don't include it.
  - It is on via `si_sample_bf16: True` in `config/exp16_nvidia_v3_full.yaml`;
    `S2S_SI_BF16=0/1` overrides it per run.
- **Why:** sampling is memory-bound. bf16 halves the bytes moved and runs the
  convolutions on bf16 tensor cores.
- **Performance** (on top of compile):
  - A rollout step went from 9.41 to 6.74 s, and `si_sample` from 8.53 to 5.86 s.
  - Peak sampler memory fell from about 51 to about 30 GiB.
  - The CRPS terms of the loss change by at most 0.025× the seed-to-seed
    noise on real batches.

## Faster validation

- **What and where:** `validate_crps_ssr()`, in `train_finetune_decoder.py` and
  shared by both finetunes (details in `DECODER_OPTIMIZATION.md`). In the
  rollout it runs only with `--val_every N` (off by default); the decoder runs
  it every 200 iterations.
  - The 4 ICs (samples 0, 4, 8, 12) are split across ranks and loaded once,
    without the lead-time targets.
  - SI sampling uses the bf16 / compiled sampler from `_sampling_unet()`,
    which now compiles with `dynamic=False`.
- **Why:** a call took 277 s. Every rank validated its own 4 ICs with the fp32
  UNet, and only rank 0's were logged.
- **Performance** (4 GPUs, batch 1 per GPU, rank 0 under nsys):
  - A call went from 277 s to about 33.6 s (8.2×). The first call in a run
    takes about 42 s, because it also loads the ICs and compiles the batch-1
    graph.
  - The iteration that runs validation went from 286 s to 51 s (about 43 s
    after the first call), and ranks 1–3 no longer wait about 3 s for rank 0
    at the next one.
  - Training is unchanged: 8.77 s per iteration, against 8.79–8.81 s for the
    previous code (without nsys, same GPUs).
  - On average, CRPS and SSR change by 0.008× and 0.012× the seed-to-seed
    noise (eager bf16 against fp32, on the rollout checkpoint).

## Profiling script

- **What and where:** in `HPC_scripts/nvidia_brev_nsys_profile.sh`:
  - `CUDA_VISIBLE_DEVICES` and `NUM_TASKS_PER_NODE` can be overridden from the
    environment, for example to profile on 1 GPU.
  - The bf16/compile defaults come from the config, and the report name records
    the setup: `<target>_<fast|stock>[_bf16][_compile]_<N>gpu[_b<B>]_rank0.nsys-rep`.
  - `ROLLOUT_BATCH=N` passes `--batch_size N` to the rollout target only
    (default 1, a global batch of 4 on 4 GPUs).
- **Why:** to profile on any free GPUs and keep one report per variant, so runs
  can be compared with the reference reports.
- **Performance:** no effect; this only changes the profiling setup.

**Combined:** at a global batch of 4, a 5-step iteration went from 67.7 s to
8.9 s (7.6×), and a 20-step iteration from about 269 s to about 35 s. With
`--val_every`, a validation call takes about 34 s instead of 277 s.
