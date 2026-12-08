# Inference: performance changes

Speed-ups to `inference_postprocess_si.py`, most important first.

**Baseline:** `HPC_scripts/nvidia_brev_nsys_profile.sh inference` (1 GPU) and
`inference4` (4 GPUs, one member per GPU), run with
`S2S_SI_BF16=0 S2S_COMPILE_SI=0`: latent SI + CRPS decoder + postprocess SI,
MC dropout off, 45 daily lead steps, fp32 sampling. Reports:
`profiling/reports/inference_fast_1gpu_rank0` and
`inference4gpu_fast_4gpu_rank0`.
- A member took 91 s on each GPU: 45 lead steps of 1.92 s, then 4.4 s writing
  the NetCDF. Loading the init date before it took another 3.3 s.
- A lead step: SI sampling 1.42 s (74 %), postprocess correction 0.31 s (the
  GPU idles for half of it), encode and decode 0.18 s.

## bf16 + torch.compile SI sampling

- **What and where:** `PostprocessInference` borrows `_sampling_unet()` from
  `train_finetune_decoder.py` and passes it to `prediction()` as `model_diff`.
  - It follows `si_sample_bf16` / `si_sample_compile` in
    `config/exp16_nvidia_v3_full.yaml`; `S2S_SI_BF16=0/1` and
    `S2S_COMPILE_SI=0/1` override them per run.
  - Each rank builds its own sampler, so it works on 1 or N GPUs.
  - The launcher's `inference` target now runs on the first GPU in
    `CUDA_VISIBLE_DEVICES` and names its report `_1gpu`.
- **Why:** SI sampling was 74 % of every lead step.
- **Performance** (rank 0, the four runs back to back on GPUs 0–3):
  - A lead step went from 1.92 to 1.10 s, and SI sampling from 1.42 to 0.65 s.
  - A member went from 91 to 54.5 s (1.7×), on 1 GPU and on each of 4 GPUs.
  - Peak GPU memory fell from about 10.4 to 7.6 GiB on 1 GPU, and from 12.2 to
    9.5 GiB per GPU on 4.
  - Accuracy (2 init dates, 1 member, eager bf16 against fp32 at the same
    seed): over days 1–5 the forecast moves 0.3–1.2 % as far from fp32 as a
    different seed does (about 8 % at day 10). RMSE against ERA5 for t2m and
    z500 stays within 0.001 of fp32 up to day 10. After about day 20 the
    trajectories separate, as any small perturbation does, and the RMSE
    differs from fp32 by about as much as a second fp32 seed does.

## Overlapped loading and saving

- **What and where:** `predict()` in `inference_postprocess_si.py`:
  - A one-worker `DataLoader` reads the next init date while the current one
    runs, with `load_targets=False`: inference never used the 45 lead-time
    targets.
  - Each member's output stays on the GPU, is converted to physical units
    there, and is copied to the CPU once per member instead of after every
    lead step.
  - A background thread writes the NetCDF file while the next member runs. At
    most one save is pending, and the last one finishes before the final
    barrier.
- **Why:** loading the init date (3–12 s, depending on the disk cache) and
  writing the 1.1 GB NetCDF (4–5 s) left the GPU idle, and every lead step
  waited for a copy to the CPU.
- **Performance:**
  - Without nsys (back to back on GPU 0, 3 dates), a date with one member went
    from 45.6 to 39.4 s (−14 %).
  - Under nsys the wait for the init date fell to 2 ms, the save no longer
    delays the next member, and the 45 per-step copies became one 0.75 s copy.
    A date with one member takes 39.9 s on 1 GPU and 39.3–40.0 s per rank on
    4 GPUs.
  - The files are unchanged in layout. Their values match the previous code as
    closely as two runs of the previous code match each other.

## bf16 + torch.compile postprocess SI

- **What and where:** `PostprocessInference._pp_unet()` in
  `inference_postprocess_si.py`, passed to `PostprocessSI.sample_residual()`
  in `networks/postprocess_si.py` through a new `unet` argument.
  - With the same switches as the latent SI, it samples with a bf16 copy of
    the postprocess UNet compiled with CUDA graphs (`mode="reduce-overhead"`).
- **Why:** each lead step runs the postprocess UNet 20 times at batch 1. The
  thousands of small kernels this launches left the GPU idle for half of the
  correction.
- **Performance** (GPU 0):
  - Without nsys, a member went from 62.5 to 56.9 s (−5.6 s), measured back to
    back. One postprocess draw went from 192 to 71 ms in a standalone
    benchmark.
  - Under nsys a lead step went from 1.10 to 0.89 s, and the member range from
    54.5 to 44.6 s. nsys adds overhead to every kernel launch, so it overstates
    the gain for the old, launch-bound correction.
  - nsys shows the correction as CUDA-graph launches (about 66 ms per lead
    step), not as individual kernels.
  - Compiling and capturing the graphs adds about 15 s to the first init date.
  - Accuracy: the drawn residual changes by 0.6 % of its size (another seed
    changes it by 139 %). Saved t2m and z500 differ from the fp32 run by
    0.004–0.007 K and 0.5–0.8 m²/s² RMS, 2–3 × 10⁻⁴ of the field's spatial
    std, and the difference does not grow with lead time because the
    correction does not feed back into the forecast.
  - With this change, runs are not bitwise reproducible in the corrected
    variables: two runs with the same seeds differ by about 1.5 × 10⁻³ K in
    t2m and 0.17 m²/s² in z500 (RMS). The forecast trajectory and the
    uncorrected variables are identical between runs.

**Combined:** under nsys, a date with one member went from 94.3 s to 39.9 s
(2.4×) on 1 GPU; on 4 GPUs each rank runs its own member in the same time.

**Reports** (`profiling/reports/`, rank 0): baseline `inference_fast_1gpu_rank0`
and `inference4gpu_fast_4gpu_rank0`; all three changes
`inference_fast_bf16_compile_1gpu_rank0` and
`inference4gpu_fast_bf16_compile_4gpu_rank0`. A run overwrites the report with
the same name.
