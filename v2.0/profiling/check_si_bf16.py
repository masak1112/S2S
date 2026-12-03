#!/usr/bin/env python
"""Acceptance test for S2S_SI_BF16 (bf16 SI sampling in the rollout finetune).

Builds the real RolloutFinetuner on one GPU, loads a rollout checkpoint
(trained SI UNet + decoder) and compares, on real training batches:

  A. one SI sample from identical inputs and identical noise: bf16 vs fp32,
     next to fp32 vs fp32 with another seed (the sampling-noise floor);
  B. the CRPS terms the training loss is made of, from the real
     _rollout_crps_step (forward + backward, --steps rollout steps):
     fp32 seed s, fp32 seed s+1, bf16 seed s.

bf16 passes when its change at the same seed is well below the seed-to-seed
change (ratio < 0.5 for every CRPS term). Runs eager (no torch.compile), so both
precisions draw the same noise and dropout masks. Nothing is saved except the
JSON summary.

    cd v2.0/profiling
    CUDA_VISIBLE_DEVICES=0 python check_si_bf16.py [--ckpt PATH] [--batches 2] [--steps 5]
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"),
             ("MASTER_ADDR", "localhost"), ("MASTER_PORT", "29781")):
    os.environ.setdefault(k, v)
os.environ["WANDB_MODE"] = "disabled"
os.environ["S2S_SI_BF16"] = "0"       # the samplers are chosen explicitly below
os.environ["S2S_COMPILE_SI"] = "0"

import torch  # noqa: E402

import train_finetune_rollout as tfr  # noqa: E402
from utils.YParams import YParams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--yaml_config", default=os.path.join(REPO, "config/exp16_nvidia_v3_full.yaml"))
ap.add_argument("--config", default="S2S")
ap.add_argument("--ckpt", default="/data/bing/checkpoints_UC-S2S_V2/loaded/"
                "3_base_full_state_rollout_finetuned/rollout_ckpt_1000.tar")
ap.add_argument("--batches", type=int, default=2)
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workdir", default=os.path.join(REPO, "profiling", "results", "check_si_bf16"))
args = ap.parse_args()

os.makedirs(os.path.join(args.workdir, "exp", "training_checkpoints"), exist_ok=True)
os.chdir(args.workdir)
dev = torch.device("cuda")
tfr.device = dev
torch.cuda.set_device(0)
torch.backends.cudnn.benchmark = True

params = YParams(os.path.abspath(args.yaml_config), args.config)
params["has_diagnostic"] = len(getattr(params, "diagnostic_variables", [])) > 0
if not hasattr(params, "num_ensemble_members"):
    params["num_ensemble_members"] = 1
exp = os.path.join(args.workdir, "exp")
for k, v in (("world_size", 1), ("local_rank", 0), ("experiment_dir", exp),
             ("checkpoint_path", os.path.join(exp, "training_checkpoints/ckpt.tar")),
             ("best_checkpoint_path", os.path.join(exp, "training_checkpoints/best_ckpt.tar")),
             ("resuming", False), ("run_iter", 1), ("val_every", 0), ("log_to_wandb", False)):
    params[k] = v

trainer = tfr.RolloutFinetuner(params, 0, max_rollout_steps=args.steps,
                               rollout_step_interval=1000, initial_rollout_steps=args.steps)
state = torch.load(args.ckpt, map_location="cuda:0", weights_only=False)["model_state"]
if any(k.startswith("module.") for k in state):
    state = OrderedDict((k[7:], v) for k, v in state.items())
trainer.diff_model.load_state_dict(state, strict=True)
unet = trainer.diff_model.unet
print(f"loaded {args.ckpt}; cross-attn gates: in={float(unet.cross_attn_in.gate):.3e} "
      f"mid={float(unet.cross_attn_mid.gate):.3e}; UNet training={unet.training}", flush=True)

fp32 = unet
bf16 = tfr.BF16SamplingUNet(unet)


def use(sampler):
    trainer._si_sampler = sampler
    trainer._si_bf16 = sampler if sampler is bf16 else None


M = int(getattr(params, "crps_ensemble_size", 2))
torch.manual_seed(args.seed)                       # fixes the loader's shuffle order
it = iter(trainer.train_data_loaders[0])
batches = [trainer._prepare_inputs_batch_rollout(next(it)) for _ in range(args.batches)]
print(f"{len(batches)} batches of {batches[0][0].shape[0]} ICs, {M} members, "
      f"{args.steps} rollout steps", flush=True)

# ---- A: one SI sample, identical inputs and noise ------------------------------------
surf, ua, tsf, tua, tdg, vbc = batches[0]
with torch.no_grad():
    sc = trainer.diff_model._prepare_surface(surf, trainer.constant_boundary_data, vbc[:, 0])
    z = trainer.diff_model._encode_vae(sc, ua)
    x, _skip = trainer.diff_model._encode_det(sc, ua, train=False)
    sigma = float(getattr(params, "source_sigma", x.std().item())) * 1.5


def sample(model, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = trainer.diff_model.generate(model_diff=model, z=z, x=x, num_samples=M,
                                          sample_shape=x.shape, device=dev,
                                          temperature=1.5, source_sigma=sigma)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def rel(a, b):
    return float((a - b).norm() / b.norm())


def spread(o):
    return float(o.view(-1, M, *o.shape[1:]).std(1).mean())


sample(fp32, 99)
sample(bf16, 99)                                   # warm-up (cudnn.benchmark)
ref, t32 = sample(fp32, args.seed)
alt, _ = sample(fp32, args.seed + 1)
out, t16 = sample(bf16, args.seed)
per_ch = [rel(out[:, c], ref[:, c]) for c in range(ref.shape[1])]
A = dict(time_fp32_s=t32, time_bf16_s=t16,
         rel_l2_bf16_vs_fp32=rel(out, ref), rel_l2_seed_vs_seed=rel(alt, ref),
         max_rel_l2_per_channel=max(per_ch), max_abs=float((out - ref).abs().max()),
         spread_ratio=spread(out) / spread(ref), finite=bool(torch.isfinite(out).all()))
print("A", json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in A.items()}),
      flush=True)
del ref, alt, out

# ---- B: CRPS terms of the training loss over the rollout ------------------------------
names = ("loss", "crps_sfc", "crps_ua", "crps_diag")
B = []
for bi, (surf, ua, tsf, tua, tdg, vbc) in enumerate(batches):
    row = {}
    for tag, model, seed in (("fp32", fp32, args.seed), ("fp32_seed2", fp32, args.seed + 1),
                             ("bf16", bf16, args.seed)):
        use(model)
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        r = trainer._rollout_crps_step(
            surface_in=surf, upper_air_in=ua, varying_boundary_data=vbc[:, :args.steps],
            target_surface_steps=tsf[:, :args.steps], target_upper_air_steps=tua[:, :args.steps],
            target_diagnostic_steps=None if tdg is None else tdg[:, :args.steps],
            num_rollout=args.steps, num_samples=M)
        torch.cuda.synchronize()
        row[tag] = dict(zip(names, r[:4]), time_s=time.perf_counter() - t0)
        print(f"B batch {bi} {tag:10}", {k: round(v, 5) for k, v in row[tag].items()}, flush=True)
    B.append(row)
    trainer.optimizer.zero_grad(set_to_none=True)

verdict = {}
for n in names[1:]:
    d_bf = sum(abs(r["bf16"][n] - r["fp32"][n]) for r in B) / len(B)
    d_seed = sum(abs(r["fp32_seed2"][n] - r["fp32"][n]) for r in B) / len(B)
    verdict[n] = dict(mean_abs_change_bf16=d_bf, mean_abs_change_seed=d_seed,
                      ratio=d_bf / d_seed if d_seed > 0 else float("inf"))
ok = A["finite"] and all(v["ratio"] < 0.5 for v in verdict.values())
print("\nCRPS change, bf16 (same seed) vs fp32-seed-to-seed:")
for n, v in verdict.items():
    print(f"  {n:10} bf16 {v['mean_abs_change_bf16']:.5f}   seed {v['mean_abs_change_seed']:.5f}"
          f"   ratio {v['ratio']:.3f}")
print("PASS" if ok else "FAIL", flush=True)
json.dump(dict(args=vars(args), A=A, B=B, verdict=verdict, passed=ok),
          open(os.path.join(args.workdir, "check_si_bf16.json"), "w"), indent=1)
os._exit(0 if ok else 1)
