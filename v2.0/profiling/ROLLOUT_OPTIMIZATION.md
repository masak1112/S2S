# Rollout finetune: performance changes

Speed-ups to `train_finetune_rollout.py`, newest first.

The baseline was measured on 1× H100 with batch 4 × 2 members and 5 rollout
steps. A rollout step took 13.44 s, and 94 % of that was SI sampling.

## 2026-12-04 — Data parallel across GPUs (gradient all-reduce, `--batch_size`)

- **What and where:** in `train_finetune_rollout.py`:
  - `_allreduce_decoder_grads()` averages the decoder gradients over ranks once
    per iteration.
  - `_broadcast_model_from_rank0()` starts every rank from the same weights.
  - The logged losses are averaged over ranks.
  - A new per-GPU `--batch_size` option.

  `HPC_scripts/nvidia_brev_finetune_rollout_v6.sh` now uses `--batch_size=1` on
  4 GPUs, which keeps the global batch at 4.
- **Why:** `diff_model` is not DDP-wrapped, so each rank trained its own decoder
  and only rank 0's copy was saved. 3 of the 4 GPUs' work was thrown away.
- **Performance** (bf16 + compile, 5 rollout steps, global batch 4):
  - A training iteration went from 33.1 s on 1 GPU at batch 4 to 8.7 s on 4 GPUs
    at batch 1 (3.9×).
  - The decoder weights stay bit-identical across ranks.
  - Peak memory per GPU fell from 59 to 17 GiB.

## 2026-12-02 — bf16 SI sampling (on via `si_sample_bf16` in `exp16_nvidia_v3_full.yaml`; env `S2S_SI_BF16` overrides)

- **What and where:** `BF16SamplingUNet` in `networks/diffusion.py`.
  - It is a bf16 copy of the frozen SI UNet, used only for sampling.
  - `x_t`, the time embedding and the GroupNorm statistics stay fp32.
  - `RolloutFinetuner._sampling_unet()` in `train_finetune_rollout.py` builds
    it on the first rollout step, after the checkpoint has loaded.
  - Checkpoints don't include it.
- **Why:** sampling is memory-bound. bf16 halves the bytes moved and runs the
  convolutions on bf16 tensor cores.
- **Performance** (with compile):
  - A rollout step went from 9.41 to 6.74 s, and `si_sample` from 8.53 to 5.86 s.
  - Peak sampler memory fell from about 51 to about 30 GiB.
  - The CRPS terms of the loss change by at most 0.025× the seed-to-seed
    noise on real batches.

## 2026-12-02 — torch.compile SI sampling (on via `si_sample_compile` in `exp16_nvidia_v3_full.yaml`; env `S2S_COMPILE_SI` overrides)

- **What and where:** `_sampling_unet()` in `train_finetune_rollout.py` wraps
  the sampling UNet in `torch.compile`, with Inductor's layout optimization off.
- **Why:** about half of the sampling time went to separate elementwise passes
  (bias, GroupNorm, FiLM, SiLU, dropout), and compile fuses them. Inductor's
  layout optimization made GroupNorm slower than eager.
- **Performance:**
  - A rollout step went from 13.44 to 9.41 s (−30 %), and a training iteration
    from 67.7 to 47.7 s.
  - Results stay within 1.7e-5 relative.
  - It adds a one-time compile of about 45–75 s.

## 2026-12-01 — 1-GPU profiling

- **What and where:** in `HPC_scripts/nvidia_brev_nsys_profile.sh`:
  - `CUDA_VISIBLE_DEVICES` and `NUM_TASKS_PER_NODE` can be overridden from the
    environment.
  - `S2S_SI_BF16` adds `_bf16` to the report name and `S2S_COMPILE_SI` adds
    `_compile`; both default to the config's `si_sample_bf16` /
    `si_sample_compile`.
- **Why:** to profile on a single free GPU and keep one report per variant.
- **Performance:** no effect; this only changes the profiling setup.

**Combined:** at a global batch of 4, a 5-step iteration went from 67.7 s to
8.7 s (7.8×), and a 20-step iteration from about 269 s to about 35 s.
