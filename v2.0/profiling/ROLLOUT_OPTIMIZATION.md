# Rollout finetune: performance changes

Speed-ups to `train_finetune_rollout.py`, newest first.

The baseline was measured on 1× H100 with batch 4 × 2 members and 5 rollout
steps. A rollout step took 13.44 s, and 94 % of that was SI sampling.

## 2026-12-02 — bf16 SI sampling (`S2S_SI_BF16=1`, off by default)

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
    noise (`profiling/check_si_bf16.py`).

## 2026-12-02 — torch.compile SI sampling (`S2S_COMPILE_SI=1`, off by default)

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
  - `S2S_SI_BF16` (default 1 in this script) adds `_bf16` to the report name,
    and `S2S_COMPILE_SI` (default 0) adds `_compile`.
- **Why:** to profile on a single free GPU and keep one report per variant.
- **Performance:** no effect; this only changes the profiling setup.

**Combined:** bf16 + compile is 1.98× faster. A rollout step went from 13.44
to 6.74 s, and a 20-step iteration from about 269 to about 135 s.
