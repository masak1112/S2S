"""One-step (24 h) fine-tune of the deterministic Pangu backbone with a selectable latitude
weighting of the L1 loss.

Continues the backbone's original training objective from a trained checkpoint,

    loss = 0.25 * (L1_surface + L1_diagnostic) + L1_upper_air,

each term a latitude-weighted mean absolute error in standardised units. --lat_weight chooses the
row weights (utils.losses.polar_latitude_weights): 'cos' is the original area weighting (the
control arm); 'floor' and 'boost' put more weight on high latitudes. Weights are normalised to
mean 1, and Adam is insensitive to the loss scale, so arms differ only in the relative weights.

One process per GPU. On one GPU, run one arm per GPU with CUDA_VISIBLE_DEVICES. On several GPUs,
launch with torch.distributed.run: --batch_size stays the GLOBAL batch, each rank takes
batch_size / n_gpus samples of the same shuffled order and the gradients are averaged across ranks
before the optimiser step, so the updates are those of the single-GPU run (up to round-off), only
faster. Validation, logging and checkpoints are done by rank 0. The same --seed gives every arm the
same sample order.

The forward pass is the one deterministic inference uses (StochasticInterpolant.prediction with
deterministic_latent=True), written out here because PanguModel_Plasim.forward prints on every
call. By default the model stays in eval mode (no dropout / drop-path), as in the decoder and
rollout fine-tunes, so the trained function is exactly the inference function.

Validation is one-step on fixed dates of the validation year: the original (cos-weighted)
objective, plus error and mean error by latitude band, so the cost outside the poles is visible.

Checkpoints have the layout of checkpoint_path_det ({'model_state', 'iters', 'epoch'}), so
inference_postprocess_si.py loads them through --det_ckpt.

Usage (from HPC_scripts/):
    CUDA_VISIBLE_DEVICES=0 python ../train_finetune_det_1step.py \\
        --yaml_config=../config/exp16_nvidia_v3_det_backbone.yaml --run_num=polar_floor05 \\
        --lat_weight=floor --lat_floor=0.5 --max_iters=3000
    CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --nproc_per_node=4 \\
        ../train_finetune_det_1step.py ...        # same arguments; --batch_size is still the global batch

--resume=<last_ckpt.tar> continues a finished run: model, Adam and GradScaler state and the iteration
count are restored, --max_iters is the new total, the sample order is re-seeded (seed + iteration)
and the learning rate warms up again over --warmup_iters.
"""

import argparse
import csv
import logging
import os
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.distributed as dist
from torch.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, RandomSampler, Sampler, Subset

from networks.pangu import PanguModel_Plasim
from utils import logging_utils
from utils.YParams import YParams
from utils.data_loader_multifiles import GetDataset
from utils.losses import latitude_weighting_factor_torch, polar_latitude_weights

G0 = 9.80665
DECODER_MODULES = ('upsample', 'layer4', 'patchrecovery2d', 'patchrecovery3d')
BANDS = [('90-80S', -90, -80), ('90-60S', -90, -60), ('60-30S', -60, -30), ('30S-30N', -30, 30),
         ('30-60N', 30, 60), ('60-90N', 60, 90), ('80-90N', 80, 90)]


class SharedShuffleSampler(Sampler):
    """One shuffled order shared by all ranks (same seed), of which rank r takes every world-th index.

    The permutation is drawn exactly as RandomSampler draws it, so with a per-rank batch of
    batch_size / world the union of the ranks' batches at each iteration is the batch a single
    process would draw with the same seed.
    """

    def __init__(self, n, seed, rank, world, global_batch):
        self.n, self.rank, self.world = n, rank, world
        self.keep = n - n % global_batch            # whole global batches only, the same count on every rank
        self.gen = torch.Generator().manual_seed(seed)

    def __iter__(self):
        perm = torch.randperm(self.n, generator=self.gen).tolist()[:self.keep]
        return iter(perm[self.rank::self.world])

    def __len__(self):
        return self.keep // self.world


def det_forward(model, surface_in, constant_boundary, varying_boundary, upper_air_in, encoder_grad=True,
                grad_checkpoint=False):
    """Deterministic 24 h step -> (surface, upper_air, diagnostic), all standardised.

    Same operations as StochasticInterpolant.prediction(deterministic_latent=True).
    encoder_grad=False runs everything up to the decoder without a graph (decoder-only training).
    grad_checkpoint=True recomputes each stage's activations in the backward pass instead of
    storing them (torch.utils.checkpoint, as the original training did with checkpointing: 2);
    the result is the same, at lower memory and more compute.
    """
    def run(fn, x):
        if grad_checkpoint and torch.is_grad_enabled():
            return checkpoint(fn, x, use_reentrant=False)
        return fn(x)

    with torch.set_grad_enabled(encoder_grad and torch.is_grad_enabled()):
        surface = torch.cat([surface_in, constant_boundary, varying_boundary], dim=1)
        x = torch.cat([model.patchembed3d(upper_air_in), model.patchembed2d(surface).unsqueeze(2)], dim=2)
        B, C, Pl, Lat, Lon = x.shape
        x = x.reshape(B, C, -1).transpose(1, 2)
        x = run(lambda t: model.layer1(t, False), x)
        skip = x
        x = model.downsample(x)
        x = run(lambda t: model.layer2(t, False), x)
        x = run(lambda t: model.layer3(t, False), x)
    x = run(model.upsample, x)
    x = run(lambda t: model.layer4(t, False), x)
    out = torch.cat([x, skip], dim=-1).transpose(1, 2).reshape(B, -1, Pl, Lat, Lon)
    out_2d = run(model.patchrecovery2d, out[:, :, -1])
    surface_out = out_2d[:, model.surface_prognostic_idxs]
    upper_air_out = run(model.patchrecovery3d, out[:, :, :-1])
    n_s, n_d = model.num_surface_vars, model.num_diagnostic_vars
    diagnostic_out = out_2d[:, n_s:n_s + n_d] if n_d > 0 else None
    return surface_out, upper_air_out, diagnostic_out


def row_mae(pred, target):
    """Mean |error| over every dimension except latitude (second to last) -> [n_lat], float32."""
    err = (pred.float() - target.float()).abs()
    return err.mean(dim=[d for d in range(err.dim()) if d != err.dim() - 2])


def composite_rows(pred, target):
    """Per-latitude composite of the training objective, before the latitude weighting -> [n_lat]."""
    (p_sfc, p_ua, p_diag), (t_sfc, t_ua, t_diag) = pred, target
    rows = 0.25 * row_mae(p_sfc, t_sfc) + row_mae(p_ua, t_ua)
    if p_diag is not None and t_diag is not None:
        rows = rows + 0.25 * row_mae(p_diag, t_diag)
    return rows


class Finetuner:
    def __init__(self, params, args):
        self.params, self.args = params, args
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        assert args.batch_size % self.world == 0, 'the global batch must divide evenly over the GPUs'
        self.device = torch.device('cuda')              # the current device; set per rank in __main__
        resume = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
        self.iters = self.start_iter = int(resume['iters']) if resume else 0

        # ---- data: (state at t, state at t + 24 h) pairs, 6-hourly start times ----
        params['forecast_lead_times'] = [1]          # train-mode samples need only t + 1 step
        self.train_set = GetDataset(params, params.data_dir, params.train_year_start,
                                    params.train_year_end, train=True)
        val_full = GetDataset(params, params.data_dir, params.val_year_start, params.val_year_end, train=True)
        # fixed validation starts: 00 UTC, evenly spaced through the validation year
        per_day = 24 // int(params.data_timedelta_hours)
        n_days = len(val_full) // per_day
        val_idx = [int(d) * per_day for d in np.linspace(0, n_days - 1, args.val_samples).astype(int)]
        self.val_set = Subset(val_full, val_idx)
        logging.info(f"train samples: {len(self.train_set)} ({params.train_year_start}-{params.train_year_end - 1}); "
                     f"validation: {len(val_idx)} fixed 00 UTC starts in {params.val_year_start}")

        seed = args.seed + self.start_iter                                 # a resumed run draws a new order
        if self.world > 1:
            sampler = SharedShuffleSampler(len(self.train_set), seed, self.rank, self.world, args.batch_size)
        else:
            sampler = RandomSampler(self.train_set, generator=torch.Generator().manual_seed(seed))
        self.train_loader = DataLoader(
            self.train_set, batch_size=args.batch_size // self.world, sampler=sampler,
            num_workers=args.num_workers, drop_last=True, pin_memory=True,
            persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers > 0 else None)
        self.val_loader = DataLoader(self.val_set, batch_size=args.batch_size, shuffle=False,
                                     num_workers=min(4, args.num_workers), drop_last=False, pin_memory=True)

        ds = self.train_set
        self.constant_boundary = ds.constant_boundary_data.unsqueeze(0).to(self.device)   # [1, C, H, W]
        self.has_diag = len(ds.diagnostic_variables) > 0

        # ---- latitude weights ----
        self.lat = torch.from_numpy(np.array(params.lat)).float().to(self.device)
        self.w_cos = latitude_weighting_factor_torch(self.lat)
        self.w = polar_latitude_weights(self.lat, mode=args.lat_weight, floor=args.lat_floor,
                                        boost=args.lat_boost, ramp=tuple(args.lat_ramp))
        self.cos = torch.cos(torch.deg2rad(self.lat))
        self.band_masks = {name: ((self.lat >= lo) & (self.lat < hi)) for name, lo, hi in BANDS}
        desc = ', '.join(f"{name} {float(self.w[m].mean()):.2f} (cos {float(self.w_cos[m].mean()):.2f})"
                         for name, m in self.band_masks.items())
        logging.info(f"latitude weights '{args.lat_weight}' (floor={args.lat_floor}, boost={args.lat_boost}, "
                     f"ramp={args.lat_ramp}); mean weight by band: {desc}")

        # physical-unit diagnostics: 2 m temperature (K) and 500 hPa height (m)
        self.t2m_idx = ds.surface_variables.index('2m_temperature')
        self.t2m_std = float(ds.surface_std.reshape(-1)[self.t2m_idx])
        self.z_var = ds.upper_air_variables.index('geopotential')
        self.z_lev = list(np.array(params.levels)).index(500)
        ua_std = ds.upper_air_std.reshape(len(ds.upper_air_variables), -1)
        self.z500_std_m = float(ua_std[self.z_var, self.z_lev]) / G0

        # ---- model ----
        self.model = PanguModel_Plasim(params, land_mask=None, mask_fill=params.mask_fill).to(self.device)
        assert getattr(self.model, 'time_holder', None) is None, "time conditioning is not supported here"
        src = args.resume if resume else args.init_ckpt
        ckpt = resume if resume else torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
        state = ckpt['model_state']
        if any(k.startswith('module.') for k in state):
            state = OrderedDict((k[7:], v) for k, v in state.items())
        self.model.load_state_dict(state, strict=True)
        logging.info(f"{'resumed' if resume else 'initialised'} from {src} "
                     f"(its epoch={ckpt.get('epoch')}, iters={ckpt.get('iters')})")
        del ckpt, state

        if args.trainable == 'decoder':
            for p in self.model.parameters():
                p.requires_grad = False
            for name in DECODER_MODULES:
                for p in getattr(self.model, name).parameters():
                    p.requires_grad = True
        train_params = [p for p in self.model.parameters() if p.requires_grad]
        if self.world > 1:
            logging.info(f"{self.world} GPUs: global batch {args.batch_size}, {args.batch_size // self.world} "
                         f"per rank, gradients averaged across ranks")
        logging.info(f"trainable='{args.trainable}': {sum(p.numel() for p in train_params) / 1e6:.2f} M of "
                     f"{sum(p.numel() for p in self.model.parameters()) / 1e6:.2f} M parameters; "
                     f"dropout/drop-path {'ON (train mode)' if args.dropout == 'on' else 'off (eval mode)'}")
        self.train_params = train_params
        self.optimizer = torch.optim.Adam(train_params, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0)
        self.scaler = GradScaler()
        if resume:
            self.optimizer.load_state_dict(resume['optimizer_state_dict'])
            self.scaler.load_state_dict(resume['scaler_state_dict'])
            logging.info(f"restored Adam and GradScaler state; continuing from iteration {self.start_iter} "
                         f"to {args.max_iters}")
        del resume

        self.exp_dir = params.experiment_dir
        self.val_csv = os.path.join(self.exp_dir, 'val_metrics.csv')
        self.wandb = None
        if args.wandb and self.rank == 0:
            import wandb
            wandb.init(config={**vars(args), 'checkpoint_path_det': params.checkpoint_path_det},
                       name=f'det1step_{args.run_num}',
                       entity=os.environ.get('WANDB_ENTITY') or getattr(params, 'entity', None),
                       group='det1step_polar_loss', project=getattr(params, 'project', None))
            self.wandb = wandb

    # ------------------------------------------------------------------
    def _to_device(self, data):
        data = [x.to(self.device, dtype=torch.float32, non_blocking=True) for x in data]
        if self.has_diag:
            s, ua, ts, tua, tdiag, vbc = data
        else:
            (s, ua, ts, tua, vbc), tdiag = data, None
        return s, ua, ts, tua, tdiag, vbc

    def _forward(self, s, ua, vbc):
        cb = self.constant_boundary.expand(s.shape[0], -1, -1, -1)
        with autocast(device_type='cuda', dtype=torch.float16):
            return det_forward(self.model, s, cb, vbc, ua, encoder_grad=self.args.trainable == 'all',
                               grad_checkpoint=self.args.grad_checkpoint == 'on')

    def _band_mean(self, rows, mask):
        """cos(lat)-weighted mean of a per-row quantity [n_lat] over a latitude band."""
        return float((rows[mask] * self.cos[mask]).sum() / self.cos[mask].sum())

    def _set_lr(self):
        """Linear warm-up, then cosine decay to lr * lr_final_frac (or constant), so the last
        checkpoint is not a sample of the constant-learning-rate noise."""
        a, it = self.args, self.iters - self.start_iter          # iterations since this run started
        warm = a.warmup_iters
        if it < warm:
            lr = a.lr * (it + 1) / warm
        elif a.lr_schedule == 'cosine':
            frac = min(1.0, (it - warm) / max(1, a.max_iters - self.start_iter - warm))
            lr = a.lr * (a.lr_final_frac + (1.0 - a.lr_final_frac) * 0.5 * (1.0 + np.cos(np.pi * frac)))
        else:
            lr = a.lr
        for g in self.optimizer.param_groups:
            g['lr'] = lr
        return lr

    @torch.no_grad()
    def _average_grads(self):
        """Replace each rank's gradients by their mean over the ranks (the global-batch gradient)."""
        ps = [p for p in self.train_params if p.grad is not None]
        flat = torch.cat([p.grad.reshape(-1) for p in ps])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= self.world
        o = 0
        for p in ps:
            n = p.numel()
            p.grad.copy_(flat[o:o + n].view_as(p))
            o += n

    @torch.no_grad()
    def _rank_spread(self):
        """Largest difference between ranks of a checksum of the weights (0 when they are in step)."""
        c = torch.stack([p.double().abs().sum() for p in self.train_params]).sum()
        t = torch.stack([c, -c])
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t[0] + t[1]) / max(float(t[0]), 1e-30)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        n = 0
        comp = torch.zeros_like(self.lat)
        acc = {k: torch.zeros_like(self.lat) for k in ('t2m_abs', 't2m_err', 'z500_abs', 'z500_err')}
        for data in self.val_loader:
            s, ua, ts, tua, tdiag, vbc = self._to_device(data)
            p_sfc, p_ua, p_diag = self._forward(s, ua, vbc)
            b = s.shape[0]
            comp += b * composite_rows((p_sfc, p_ua, p_diag), (ts, tua, tdiag))
            e_t = (p_sfc[:, self.t2m_idx].float() - ts[:, self.t2m_idx]) * self.t2m_std          # [B, H, W]
            e_z = (p_ua[:, self.z_var, self.z_lev].float() - tua[:, self.z_var, self.z_lev]) * self.z500_std_m
            acc['t2m_abs'] += e_t.abs().mean(dim=-1).sum(0)
            acc['t2m_err'] += e_t.mean(dim=-1).sum(0)
            acc['z500_abs'] += e_z.abs().mean(dim=-1).sum(0)
            acc['z500_err'] += e_z.mean(dim=-1).sum(0)
            n += b
        comp /= n
        out = {'iters': self.iters,
               'val/loss_cos': float((self.w_cos * comp).mean()),      # the original objective
               'val/loss_arm': float((self.w * comp).mean())}          # this arm's objective
        for name, m in self.band_masks.items():
            out[f'val/obj_{name}'] = self._band_mean(comp, m)
            for k, v in acc.items():
                out[f'val/{k}_{name}'] = self._band_mean(v / n, m)
        write_header = not os.path.isfile(self.val_csv)
        with open(self.val_csv, 'a', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(out))
            if write_header:
                wr.writeheader()
            wr.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in out.items()})
        logging.info(
            f"[val] iters={self.iters} loss_cos={out['val/loss_cos']:.5f} loss_arm={out['val/loss_arm']:.5f} | "
            f"objective 30S-30N {out['val/obj_30S-30N']:.4f}, 60-90N {out['val/obj_60-90N']:.4f}, "
            f"80-90N {out['val/obj_80-90N']:.4f}, 90-80S {out['val/obj_90-80S']:.4f} | "
            f"T2m mean error 60-90N {out['val/t2m_err_60-90N']:+.3f} K, 80-90N {out['val/t2m_err_80-90N']:+.3f} K | "
            f"Z500 mean error 60-90N {out['val/z500_err_60-90N']:+.2f} m, 80-90N {out['val/z500_err_80-90N']:+.2f} m")
        if self.wandb:
            self.wandb.log(out)
        return out

    # ------------------------------------------------------------------
    def save(self, name, with_optimizer=False):
        path = os.path.join(self.exp_dir, 'training_checkpoints', name)
        ckpt = {'model_state': self.model.state_dict(), 'iters': self.iters, 'epoch': 0,
                'args': vars(self.args)}
        if with_optimizer:
            ckpt['optimizer_state_dict'] = self.optimizer.state_dict()
            ckpt['scaler_state_dict'] = self.scaler.state_dict()
        torch.save(ckpt, path)
        logging.info(f"saved {path}")

    def train(self):
        a = self.args
        if self.rank == 0:
            self.validate()                               # before any update: the checkpoint as loaded
        run = {'loss': 0.0, 'loss_cos': 0.0, 'n': 0, 't_data': 0.0, 't_step': 0.0}
        t0 = time.time()
        while self.iters < a.max_iters:
            for data in self.train_loader:
                if self.iters >= a.max_iters:
                    break
                t1 = time.time()
                self.model.train(a.dropout == 'on')
                s, ua, ts, tua, tdiag, vbc = self._to_device(data)
                lr = self._set_lr()
                self.optimizer.zero_grad(set_to_none=True)
                pred = self._forward(s, ua, vbc)
                rows = composite_rows(pred, (ts, tua, tdiag))
                loss = (self.w * rows).mean()
                self.scaler.scale(loss).backward()
                loss_cos = (self.w_cos * rows.detach()).mean()
                if self.world > 1:
                    self._average_grads()
                    both = torch.stack([loss.detach(), loss_cos])        # log the global-batch loss
                    dist.all_reduce(both, op=dist.ReduceOp.SUM)
                    loss, loss_cos = both[0] / self.world, both[1] / self.world
                if a.clip_grad > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.train_params, a.clip_grad)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.iters += 1

                loss_v = loss.item()
                if not np.isfinite(loss_v):
                    raise RuntimeError(f"non-finite loss at iteration {self.iters}")
                run['loss'] += loss_v
                run['loss_cos'] += float(loss_cos)
                run['n'] += 1
                run['t_data'] += t1 - t0
                run['t_step'] += time.time() - t1

                if (self.iters % a.log_every == 0 or self.iters == 1) and self.rank == 0:
                    n = run['n']
                    log = {'iters': self.iters, 'train/loss_arm': run['loss'] / n,
                           'train/loss_cos': run['loss_cos'] / n, 'lr': lr}
                    logging.info(f"iters={self.iters} loss_arm={log['train/loss_arm']:.5f} "
                                 f"loss_cos={log['train/loss_cos']:.5f} lr={lr:.2e} "
                                 f"data={run['t_data'] / n:.2f}s step={run['t_step'] / n:.2f}s "
                                 f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
                    if self.wandb:
                        self.wandb.log(log)
                    run = {k: 0.0 if k != 'n' else 0 for k in run}
                if a.val_every > 0 and self.iters % a.val_every == 0:
                    if self.world > 1:
                        spread = self._rank_spread()
                        if self.rank == 0:
                            logging.info(f"iters={self.iters} relative spread of the weight checksum across "
                                         f"ranks: {spread:.1e}")
                    if self.rank == 0:
                        self.validate()
                if a.save_every > 0 and self.iters % a.save_every == 0 and self.rank == 0:
                    self.save(f'ckpt_{self.iters:06d}.tar')
                    self.save('last_ckpt.tar', with_optimizer=True)      # lets the run be resumed or extended
                t0 = time.time()
        if self.rank != 0:
            return
        if a.val_every <= 0 or self.iters % a.val_every != 0:
            self.validate()
        if a.save_every <= 0 or self.iters % a.save_every != 0:
            self.save(f'ckpt_{self.iters:06d}.tar')          # the final state, numbered like the others
        self.save('last_ckpt.tar', with_optimizer=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_num', required=True, type=str)
    parser.add_argument('--yaml_config', required=True, type=str)
    parser.add_argument('--config', default='S2S', type=str)
    parser.add_argument('--init_ckpt', default=None, type=str,
                        help='deterministic checkpoint to start from (default: checkpoint_path_det of the config)')
    parser.add_argument('--resume', default=None, type=str,
                        help='a last_ckpt.tar (with optimizer state) to continue from; --max_iters is the new total')
    parser.add_argument('--lat_weight', default='cos', choices=('cos', 'floor', 'boost'),
                        help="'cos' = original area weighting (control); see utils.losses.polar_latitude_weights")
    parser.add_argument('--lat_floor', default=0.5, type=float, help="'floor': weight = max(cos(lat), floor)")
    parser.add_argument('--lat_boost', default=2.0, type=float, help="'boost': cap multiplied by (1 + boost)")
    parser.add_argument('--lat_ramp', default=[50.0, 65.0], type=float, nargs=2,
                        help="'boost': |lat| range (degrees) over which the boost ramps in")
    parser.add_argument('--trainable', default='all', choices=('all', 'decoder'),
                        help="'decoder' trains upsample, layer4 and the patch-recovery heads only")
    parser.add_argument('--dropout', default='off', choices=('on', 'off'),
                        help="'off' (default) trains in eval mode, as deterministic inference runs")
    parser.add_argument('--grad_checkpoint', default='on', choices=('on', 'off'),
                        help="'on' (default) trades compute for memory in the backward pass; same gradients")
    parser.add_argument('--max_iters', default=3000, type=int)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--lr', default=1e-5, type=float)
    parser.add_argument('--warmup_iters', default=100, type=int)
    parser.add_argument('--lr_schedule', default='cosine', choices=('cosine', 'constant'))
    parser.add_argument('--lr_final_frac', default=0.01, type=float,
                        help='cosine schedule ends at lr * lr_final_frac')
    parser.add_argument('--clip_grad', default=0.0, type=float, help='max gradient norm (0 = no clipping)')
    parser.add_argument('--val_every', default=500, type=int)
    parser.add_argument('--val_samples', default=24, type=int)
    parser.add_argument('--save_every', default=1000, type=int)
    parser.add_argument('--log_every', default=50, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--wandb', action='store_true', help='log to Weights & Biases')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=None,
                        help='set by torch.distributed.run on some versions; the environment is used instead')
    args = parser.parse_args()

    # one process per GPU when launched with torch.distributed.run
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    if world_size > 1:
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
        dist.init_process_group(backend='nccl')

    params = YParams(os.path.abspath(args.yaml_config), args.config)
    params['has_diagnostic'] = bool(getattr(params, 'diagnostic_variables', None))
    if not hasattr(params, 'num_ensemble_members'):
        params['num_ensemble_members'] = 1
    params['batch_size'] = args.batch_size
    if args.init_ckpt is None:
        args.init_ckpt = params.checkpoint_path_det

    exp_dir = os.path.abspath(os.path.join(params.exp_dir, args.config, f'det1step_{args.run_num}'))
    os.makedirs(os.path.join(exp_dir, 'training_checkpoints'), exist_ok=True)
    params['experiment_dir'] = exp_dir
    if rank == 0:
        logging_utils.config_logger()
        logging_utils.log_to_file(logger_name=None, log_filename=os.path.join(exp_dir, 'train.log'))
    else:
        logging.basicConfig(level=logging.WARNING)       # other ranks: warnings and errors only
    logging.info(f"arguments: {vars(args)}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    Finetuner(params, args).train()
    logging.info('one-step fine-tune DONE')
    if world_size > 1:
        dist.destroy_process_group()
