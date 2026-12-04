# Rollout finetune: performance changes

Speed-ups to `train_finetune_rollout.py`, most important first.

**Baseline:** 1× H100, batch 4 × 2 members, 5 rollout steps, fp32 eager
sampling. A rollout step took 13.44 s (67.7 s per training iteration), and 94 %
of that was SI sampling.

## Data parallel across GPUs

- **What and where:** in `train_finetune_rollout.py`:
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
  - A training iteration went from 33.1 s on 1 GPU at batch 4 to 8.7 s on 4 GPUs
    at batch 1 (3.9×).
  - The decoder weights stay bit-identical across ranks; the all-reduce takes
    about 1 ms.
  - Peak memory per GPU fell from 59 to 17 GiB.

## torch.compile SI sampling

- **What and where:** `RolloutFinetuner._sampling_unet()` in
  `train_finetune_rollout.py` wraps the sampling UNet in `torch.compile`, with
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

## Profiling script

- **What and where:** in `HPC_scripts/nvidia_brev_nsys_profile.sh`:
  - `CUDA_VISIBLE_DEVICES` and `NUM_TASKS_PER_NODE` can be overridden from the
    environment, for example to profile on 1 GPU.
  - The bf16/compile defaults come from the config, and the report name records
    the setup: `<target>_<fast|stock>[_bf16][_compile]_<N>gpu[_b<B>]_rank0.nsys-rep`.
  - `ROLLOUT_BATCH=N` passes `--batch_size N` to the rollout target only.
- **Why:** to profile on any free GPUs and keep one report per variant, so runs
  can be compared with the reference reports.
- **Performance:** no effect; this only changes the profiling setup.

**Combined:** at a global batch of 4, a 5-step iteration went from 67.7 s to
8.7 s (7.8×), and a 20-step iteration from about 269 s to about 35 s.
