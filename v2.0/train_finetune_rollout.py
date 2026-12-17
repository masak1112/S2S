"""Fine-tune the Pangu decoder with multi-step rollout CRPS loss.

The number of autoregressive rollout steps grows by 1 every `rollout_step_interval`
iterations (default 2000), starting from 1.  At each rollout step the CRPS is
computed and the loss is averaged uniformly over all lead times.

Only the decoder layers (upsample, layer4, patchrecovery2d, patchrecovery3d)
are trainable.  The SI UNet and all encoders stay frozen.

Usage:
    torchrun --nproc_per_node=<N> train_finetune_rollout.py \\
        --yaml_config config/PANGU_S2S.yaml --config S2S \\
        --epochs 10 --max_rollout_steps 10 --rollout_step_interval 2000
"""

import argparse
import csv
import logging
import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.distributed as dist
import wandb
from torch.amp import GradScaler, autocast
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap as ruamelDict

from networks.diffusion import BF16SamplingUNet
from networks.stochastic_interpolant import StochasticInterpolant
from train import Trainer
from train_finetune_decoder import DecoderFinetuner
from utils import logging_utils
from utils.YParams import YParams
from utils.losses import Latitude_weighted_CRPSLoss
from utils.time_cond import decimal_year
from utils.profiling import nvtx_range, nvtx_push, nvtx_pop, timed_iter, ProfileWindow

if not dist.is_initialized():
    dist.init_process_group(backend='nccl', init_method='env://')

world_rank = dist.get_rank()


def _is_new_time_key(k):
    return '.film' in k or k.startswith('film') or k.startswith('model_det.time_embed') or k.startswith('time_embed')


def load_state_allow_time_keys(module, state):
    """load_state_dict(strict=False), but fail unless the ONLY missing keys are the new
    time-conditioning ones (FiLM layers / time_embed) and nothing is unexpected."""
    res = module.load_state_dict(state, strict=False)
    bad_missing = [k for k in res.missing_keys if not _is_new_time_key(k)]
    if bad_missing or res.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: missing={bad_missing[:5]} unexpected={list(res.unexpected_keys)[:5]}")
    return [k for k in res.missing_keys if _is_new_time_key(k)]


class RolloutFinetuner(Trainer):
    # CRPS/SSR validation (4 ICs x 4 members x 1/5/10-day leads), shared with
    # the decoder finetune: both finetune the same Pangu decoder.
    validate_crps_ssr = DecoderFinetuner.validate_crps_ssr
    _crps_scores = DecoderFinetuner._crps_scores

    def __init__(self, params, world_rank, max_rollout_steps=10, rollout_step_interval=2000, initial_rollout_steps=1):
        super().__init__(params, world_rank)

        self.max_rollout_steps = max_rollout_steps
        # Run validate_crps_ssr() every N iterations (0 = never, as before).
        self.val_every = int(getattr(params, 'val_every', 0))
        # Validation leads (days); 20 and 42 give the long-lead SST drift (cf. FuXi/IFS bias plots).
        self.val_lead_days = [1, 5, 10, 20, 42]
        # Validation rollout also feeds the masked SST / skin temperature back as the 270 K fill.
        self.val_fill_land_sst = True
        self.rollout_step_interval = rollout_step_interval
        # Offset so the schedule starts at initial_rollout_steps from iteration 0.
        # current_rollout_steps = 1 + (iters + iters_offset) // interval
        self.iters_offset = (initial_rollout_steps - 1) * rollout_step_interval

        self.model_vae, self.model_det = self.get_model()
        self.mask_bool, self.land_mask = self.get_land_mask_bool()

        for p in self.model_vae.parameters():
            p.requires_grad = False

        self.diff_model = self._build_si_model()
        self._load_si_checkpoint()

        # Freeze SI UNet; decoder unfrozen below
        for p in self.diff_model.unet.parameters():
            p.requires_grad = False

        # UNet used for rollout SI sampling; built on the first rollout step by
        # _sampling_unet(), after --finetune_ckpt / _resume have loaded weights.
        self._si_sampler = None
        self._si_bf16 = None

        decoder_modules = [
            self.diff_model.model_det.upsample,
            self.diff_model.model_det.layer4,
            self.diff_model.model_det.patchrecovery2d,
            self.diff_model.model_det.patchrecovery3d,
        ]
        self.use_time_cond = getattr(self.diff_model.model_det, 'time_holder', None) is not None
        if self.use_time_cond:
            decoder_modules.append(self.diff_model.model_det.time_embed)   # FiLM layers sit inside upsample/layer4
            logging.info(f"Time conditioning ON (time_cond_dim={self.diff_model.model_det.time_cond_dim})")
        for mod in decoder_modules:
            for p in mod.parameters():
                p.requires_grad = True

        decoder_params = [p for mod in decoder_modules for p in mod.parameters()]
        self._decoder_params = decoder_params
        n_decoder = sum(p.numel() for p in decoder_params)
        n_total = sum(p.numel() for p in self.diff_model.parameters())
        print(f"Decoder params: {n_decoder:,} / {n_total:,} total")

        self.optimizer = torch.optim.Adam(
            decoder_params,
            lr=float(getattr(params, 'finetune_lr', params.lr)),
            weight_decay=params.weight_decay,
        )

        self.get_dataset_rollout()
        self.scaler = GradScaler()
        self.prof = ProfileWindow("finetune_rollout", world_rank)
        self.wandb_enabled = bool(getattr(params, 'log_to_wandb', False) and wandb.run is not None)
        if self.wandb_enabled and world_rank == 0:
            wandb.define_metric('iters')
            for key in ('train/crps_loss', 'train/crps_surface', 'train/crps_upper_air',
                        'train/crps_diagnostic', 'train/rmse_diagnostic', 'train/rollout_steps', 'train/sst_crps', 'train/sst_bias_abs', 'train/sst_bias_abs_K', 'lr'):
                wandb.define_metric(key, step_metric='iters')

        # Optional validation-size overrides (read by validate_crps_ssr; defaults 4 ICs x 4 members).
        for key in ('val_num_ic', 'val_num_ens'):
            if getattr(params, key, None):
                setattr(self, key, int(params[key]))
        if getattr(params, 'val_lead_days', None):
            self.val_lead_days = [int(d) for d in params['val_lead_days']]
        # Checkpoint every save_every iterations (was hard-coded to 50).
        self.save_every = int(getattr(params, 'save_every', 50) or 50)
        # Local logs (rank 0): train_loss.csv every iteration, valid_metrics.csv at each validation,
        # loss_curve.png (utils/plot_crps_finetune.py) every plot_every iterations and after validation.
        self.plot_every = int(getattr(params, 'plot_every', 0) or 0)
        self.train_csv = os.path.join(params.experiment_dir, 'train_loss.csv')
        self.valid_csv = os.path.join(params.experiment_dir, 'valid_metrics.csv')
        self._t_iter = time.time()

    TRAIN_CSV_HEADER = ['iter', 'epoch', 'rollout_steps', 'loss', 'crps_surface', 'crps_upper_air',
                        'crps_precip', 'precip_rmse', 'sst_crps', 'sst_bias_abs_K', 'lr', 'grad_scale',
                        'sec_per_iter', 'unix_time']
    VALID_CSV_HEADER = ['iter', 'var', 'lead_day', 'crps', 'skill', 'spread', 'ssr', 'n_ic', 'n_ens',
                        'sst_bias_K']

    def init_local_logs(self):
        """Rank 0: on a resume keep the CSV rows up to the resumed iteration; on a fresh start move
        any old CSVs aside (*.prev). Call after the checkpoint (if any) has set self.iters."""
        if world_rank != 0:
            return
        for p in (self.train_csv, self.valid_csv):
            if not os.path.exists(p):
                continue
            if self.iters > 0:
                with open(p) as f:
                    rows = list(csv.reader(f))
                keep = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= self.iters]
                with open(p, 'w', newline='') as f:
                    csv.writer(f).writerows(keep)
            else:
                os.replace(p, p + '.prev')

    @staticmethod
    def _append_csv(path, header, rows):
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            w.writerows(rows)

    def _plot_loss(self):
        if world_rank != 0:
            return
        try:
            from utils.plot_crps_finetune import plot_crps_finetune
            plot_crps_finetune(self.params.experiment_dir)
        except Exception as e:   # plotting must never stop training
            logging.warning(f"loss plot failed: {e!r}")

    def _validate_fixed_noise(self):
        """validate_crps_ssr with the same SI / dropout noise every time (seeded, RNG state restored),
        so successive validations differ only through the weights."""
        with torch.random.fork_rng(devices=[self.device]):
            torch.manual_seed(12345 + world_rank)
            return self.validate_crps_ssr()

    def _log_validation(self, results):
        if world_rank != 0 or not results:
            return
        sst = results.get('sst_bias', {})
        rows = []
        for label, by_lead in results.items():
            if label == 'sst_bias':
                continue
            for lead_day, recs in by_lead.items():
                if not recs:
                    continue
                rows.append([self.iters, label, lead_day,
                             f"{np.mean([r['crps'] for r in recs]):.6g}",
                             f"{np.mean([r['skill'] for r in recs]):.6g}",
                             f"{np.mean([r['spread'] for r in recs]):.6g}",
                             f"{np.mean([r['ssr'] for r in recs]):.6g}", len(recs),
                             int(getattr(self, 'val_num_ens', 4)), ''])
        for lead_day, b in sst.items():
            rows.append([self.iters, 'sst', lead_day, '', '', '', '', '', '', f"{b:.6g}"])
        self._append_csv(self.valid_csv, self.VALID_CSV_HEADER, rows)

    # ------------------------------------------------------------------
    # Current rollout horizon
    # ------------------------------------------------------------------

    @property
    def current_rollout_steps(self):
        """Steps increase by 1 every rollout_step_interval iterations, capped at max.
        iters_offset shifts the schedule so training begins at initial_rollout_steps."""
        n1 = int(getattr(self, 'one_step_iters', 0) or 0)
        if n1 > 0:
            # Phase 1: iterations 1..n1 train the 1-step decoder. Phase 2: 2 steps for the next
            # rollout_step_interval iterations, then +1 every rollout_step_interval up to max.
            if self.iters <= n1:
                return 1
            steps = 2 + (self.iters - n1 - 1) // self.rollout_step_interval
            return min(steps, self.max_rollout_steps)
        steps = 1 + (self.iters + self.iters_offset) // self.rollout_step_interval
        return min(steps, self.max_rollout_steps)

    # ------------------------------------------------------------------
    # UNet used for rollout SI sampling
    # ------------------------------------------------------------------

    def _sampling_unet(self):
        """UNet callable for rollout SI sampling, built on first use.

        si_sample_bf16 (YAML) / S2S_SI_BF16: sample with a bf16 copy of the frozen UNet
        (BF16SamplingUNet in networks/diffusion.py; x_t, the time embedding and GroupNorm statistics
        stay fp32). The copy is a snapshot, so it is built here, after
        --finetune_ckpt / _resume have loaded the weights.
        si_sample_compile (YAML) / S2S_COMPILE_SI: torch.compile it (batch 8, 14-step sample: fp32
        12.35 -> 8.48 s, bf16 8.64 -> 5.83 s). Inductor's layout optimization
        is off: it switches convs to channels_last, which makes the GroupNorm
        var_mean slow (13.58 s, slower than eager).
        The environment variable, when set (0/1), overrides the YAML key; both
        default to off.
        Neither is a submodule of diff_model, so checkpoints keep fp32 weights
        and their keys.
        """
        def _on(env, key):
            v = os.environ.get(env)
            return v == "1" if v is not None else bool(getattr(self.params, key, False))

        if self._si_sampler is None:
            sampler = self.diff_model.unet
            if _on("S2S_SI_BF16", "si_sample_bf16"):
                self._si_bf16 = sampler = BF16SamplingUNet(self.diff_model.unet)
                print("SI UNet sampling: bf16 copy (fp32 SDE state and GroupNorm stats)")
            if _on("S2S_COMPILE_SI", "si_sample_compile"):
                import torch._inductor.config as inductor_config
                inductor_config.layout_optimization = False
                sampler = torch.compile(sampler)
                print("SI UNet sampling: torch.compile (layout_optimization=False)")
            self._si_sampler = sampler
        if self._si_bf16 is not None:
            # follow the frozen UNet's train/eval mode (dropout), as the fp32 path does
            self._si_bf16.train(self.diff_model.unet.training)
        return self._si_sampler

    # ------------------------------------------------------------------
    # Dataset — use validate=True loaders so multi-step targets are returned
    # ------------------------------------------------------------------

    def get_dataset_rollout(self):
        """Build training loaders with validate=True so the dataset returns
        multi-step targets alongside the boundary conditions."""
        from utils.data_loader_multifiles import get_data_loader
        logging.info('rank %d, begin rollout data loader init' % self.world_rank)

        def _make_loader(year_start, year_end):
            # train=False + validate=True is required: when train=True the dataset
            # always sets self.validate=False, suppressing multi-step target output.
            # shuffle=True gives each DDP rank a disjoint shard and re-shuffles each epoch.
            return get_data_loader(
                self.params,
                self.params.data_dir,
                dist.is_initialized(),
                year_start=year_start,
                year_end=year_end,
                train=False,
                validate=True,
                shuffle=True,
            )

        # sel_dates restricts __len__ to fixed S2S init dates (inference use only).
        # Fine-tuning uses the full continuous date range for both train and val loaders.
        # The dataset holds a live reference to self.params so the flag must stay False.
        self.params['sel_dates'] = False
        # The dataset loads forecast_lead_times[-1] targets (+ boundaries) per
        # sample; the config's 45 is for inference. The rollout never uses more
        # than max_rollout_steps of them, and each extra target is a 26 MB read.
        # Validation's longer lead times are loaded only while it runs (see validate_crps_ssr),
        # so the training loader reads just 10 targets per sample.
        self.params['forecast_lead_times'] = [max(self.max_rollout_steps,
                                                  10 if self.val_every > 0 else 0)]

        if self.params.train_year_to_year:
            self.train_data_loaders, self.train_datasets, self.train_samplers = [], [], []
            for year_start in range(self.params.train_year_start, self.params.train_year_end):
                loader, dataset, sampler = _make_loader(year_start, year_start + 1)
                self.train_data_loaders.append(loader)
                self.train_datasets.append(dataset)
                self.train_samplers.append(sampler)
        else:
            loader, dataset, sampler = _make_loader(
                self.params.train_year_start, self.params.train_year_end)
            self.train_data_loaders = [loader]
            self.train_datasets    = [dataset]
            self.train_samplers    = [sampler]

        self.valid_data_loader, self.valid_dataset, _ = get_data_loader(
            self.params, self.params.data_dir, dist.is_initialized(),
            year_start=self.params.val_year_start,
            year_end=self.params.val_year_end,
            train=False,
            num_inferences=self.params.num_inferences,
            validate=True,
        )

    def _prepare_inputs_batch_rollout(self, data):
        """Unpack the validate+lead_times tuple from the dataloader.

        Dataloader returns (train=False, validate=True, lead_times set):
          with diagnostics:    (surf, ua, tgt_sfc, tgt_ua, tgt_diag, vbc, start_time)  — 7 items
          without diagnostics: (surf, ua, tgt_sfc, tgt_ua, vbc, start_time)             — 6 items
        Shapes after collation:
          surf:     (B, C_sfc, H, W)
          ua:       (B, C_ua, P, H, W)
          tgt_sfc:  (B, max_steps, C_sfc, H, W)
          tgt_ua:   (B, max_steps, C_ua, P, H, W)
          tgt_diag: (B, max_steps, C_diag, H, W)  — only when has_diagnostic
          vbc:      (B, max_steps+1, C_vbc, H, W)
          start_time dropped.
        """
        dev = self.device
        f32 = torch.float32

        if self.params.has_diagnostic:
            surf, ua, tgt_sfc, tgt_ua, tgt_diag, vbc, _t = data
            tgt_diag = tgt_diag.to(dev, dtype=f32, non_blocking=True)
        else:
            surf, ua, tgt_sfc, tgt_ua, vbc, _t = data
            tgt_diag = None
        self._last_start_time = _t   # (B, 4) [year, month, day, hour] of the initial condition

        surf    = surf.to(dev,    dtype=f32, non_blocking=True)
        ua      = ua.to(dev,      dtype=f32, non_blocking=True)
        tgt_sfc = tgt_sfc.to(dev, dtype=f32, non_blocking=True)
        tgt_ua  = tgt_ua.to(dev,  dtype=f32, non_blocking=True)
        vbc     = vbc.to(dev,     dtype=f32, non_blocking=True)

        return surf, ua, tgt_sfc, tgt_ua, tgt_diag, vbc

    # ------------------------------------------------------------------
    # Model construction / checkpoint helpers (same as DecoderFinetuner)
    # ------------------------------------------------------------------

    def _build_si_model(self):
        model = StochasticInterpolant(
            T=1000,
            VAEEncoder=self.model_vae.module,
            DETEncoder=self.model_det.module,
            params=self.params,
        ).to(device)
        return model

    def _load_si_checkpoint(self):
        def _load(path, module, allow_time_keys=False):
            ckpt = torch.load(path, map_location=f'cuda:{self.params.local_rank}', weights_only=False)
            state = ckpt['model_state']
            if any(k.startswith('module.') for k in state):
                state = OrderedDict((k[7:], v) for k, v in state.items())
            if allow_time_keys and int(getattr(self.params, 'time_cond_dim', 0) or 0) > 0:
                new = load_state_allow_time_keys(module, state)
                logging.info(f"{path}: loaded; {len(new)} new time-conditioning tensors left at init")
            else:
                module.load_state_dict(state, strict=True)

        _load(self.params.checkpoint_path_vae_c1, self.diff_model.encoder)
        _load(self.params.checkpoint_path_det, self.diff_model.model_det, allow_time_keys=True)

        si_ckpt_path = getattr(self.params, 'checkpoint_path_diff', None)
        if si_ckpt_path and os.path.isfile(si_ckpt_path):
            ckpt = torch.load(si_ckpt_path, map_location=f'cuda:{self.params.local_rank}', weights_only=False)
            state = ckpt['model_state']
            if any(k.startswith('module.') for k in state):
                state = OrderedDict((k[7:], v) for k, v in state.items())
            unet_state = {k: v for k, v in state.items() if k.startswith('unet.')}
            self.diff_model.load_state_dict(unet_state, strict=False)
            print(f"Loaded SI UNet weights from {si_ckpt_path}")
        else:
            print("No SI checkpoint found — using randomly initialised UNet")

        self.diff_model.freeze_encoder()
        self.diff_model._encoder_param_checksums = self.diff_model._snapshot_encoder_params()
        print("Encoders frozen for rollout CRPS fine-tuning")

    def _get_latitudes(self):
        return torch.from_numpy(np.array(self.params.lat)).float()

    def _sst_ocean_mask(self):
        """Bool mask [C_sfc, H, W] for the surface CRPS: False where a channel only holds the fill.

        SST is real over ocean only and skin_temperature over land only; elsewhere each holds the
        constant 270 K mask fill, so including those pixels only dilutes the real error.
        Returns None when disabled (params.sst_ocean_only False) or neither variable is predicted.
        Also builds self._fill_specs = [(channel, valid[H, W], fill_standardised)] for the
        next-step feedback (see _fill_masked_surface).
        """
        if getattr(self, '_sst_mask_built', False):
            return self._sst_mask
        self._sst_mask_built = True
        self._sst_mask = None
        self._sst_idx = None
        self._ocean = None
        self._fill_specs = []
        ds = self.train_datasets[0]
        surf_vars = list(ds.surface_variables)
        if not any(v in surf_vars for v in ('sea_surface_temperature', 'skin_temperature')):
            return None
        cb_names = list(getattr(self.params, 'constant_boundary_variables', []))
        lsm = self.constant_boundary_data[0, cb_names.index('land_sea_mask') if 'land_sea_mask' in cb_names else 0]
        # standardised land_sea_mask has two values; ocean = lower one
        ocean = lsm < 0.5 * (lsm.min() + lsm.max())                        # [H, W]
        if 'sea_surface_temperature' in surf_vars:
            self._sst_idx = surf_vars.index('sea_surface_temperature')
            self._ocean = ocean
        if not bool(getattr(self.params, 'sst_ocean_only', True)):
            return None
        mask = torch.ones(len(surf_vars), *ocean.shape, dtype=torch.bool, device=self.device)
        for var, valid in (('sea_surface_temperature', ocean), ('skin_temperature', ~ocean)):
            if var not in surf_vars:
                continue
            k = surf_vars.index(var)
            mask[k] = valid
            fill_K = float(self.params.mask_fill[var])
            fill = (fill_K - float(ds.surface_mean.reshape(-1)[k])) / float(ds.surface_std.reshape(-1)[k])
            self._fill_specs.append((k, valid, fill))
            print(f"{var} CRPS restricted to {'ocean' if var.startswith('sea') else 'land'} "
                  f"({int(valid.sum())}/{valid.numel()} pixels); fed back as {fill_K:.0f} K elsewhere")
        self._sst_mask = mask
        return mask

    def _fill_masked_surface(self, surf):
        """Set SST over land and skin_temperature over ocean to the 270 K mask fill (standardised).

        surf: [B, C_sfc, H, W] standardised surface state fed to the next rollout step.
        """
        self._sst_ocean_mask()
        if not self._fill_specs:
            return surf
        surf = surf.clone()
        for k, valid, fill in self._fill_specs:
            surf[:, k] = torch.where(valid.unsqueeze(0), surf[:, k], torch.full_like(surf[:, k], fill))
        return surf

    def _sst_std_K(self):
        """Std (K) of sea_surface_temperature used to standardise the data; 1.0 if SST is not predicted."""
        self._sst_ocean_mask()
        if self._sst_idx is None:
            return 1.0
        return float(self.train_datasets[0].surface_std.reshape(-1)[self._sst_idx])

    def _sst_extra_loss(self, pred_sfc, tgt_sfc_rep, latitudes, num_samples):
        """Optional extra SST terms (ocean only); returns (loss, crps_sst, bias_abs).

        sst_weight:       weight on a dedicated ocean-only CRPS of the SST channel.
        sst_bias_weight:  weight on |lat-weighted ocean-mean of (ensemble-mean SST - truth)|, in
                          standardised units. CRPS barely penalises a coherent offset; this does.
        Both default to 0 (no change to the loss).
        """
        zero = torch.zeros((), device=self.device)
        w_crps = float(getattr(self.params, 'sst_weight', 0.0))
        w_bias = float(getattr(self.params, 'sst_bias_weight', 0.0))
        self._sst_ocean_mask()
        if (w_crps == 0.0 and w_bias == 0.0) or self._sst_idx is None:
            return zero, zero, zero
        k = self._sst_idx
        ocean = self._ocean
        loss, crps_sst, bias_abs = zero, zero, zero
        if w_crps > 0.0:
            fn = Latitude_weighted_CRPSLoss(latitudes, num_ensemble_members=num_samples,
                                            mask=ocean.unsqueeze(0))
            crps_sst = fn(pred_sfc[:, k:k + 1], tgt_sfc_rep[:, k:k + 1])
            loss = loss + w_crps * crps_sst
        if w_bias > 0.01:
            lat_w = torch.cos(latitudes * math.pi / 180.0)
            w = (lat_w / lat_w.mean()).view(-1, 1) * ocean.float()           # [H, W]
            B = pred_sfc.shape[0] // num_samples
            ens_mean = pred_sfc[:, k].reshape(B, num_samples, *pred_sfc.shape[-2:]).mean(dim=1)
            truth = tgt_sfc_rep[:, k].reshape(B, num_samples, *pred_sfc.shape[-2:])[:, 0]
            bias = ((ens_mean - truth) * w).sum(dim=(-2, -1)) / w.sum()      # [B]
            bias_abs = bias.abs().mean()
            loss = loss + w_bias * bias_abs
        return loss, crps_sst, bias_abs

    # ------------------------------------------------------------------
    # Single rollout CRPS step (averaged over lead times)
    # ------------------------------------------------------------------

    def _rollout_crps_step(self, surface_in, upper_air_in, varying_boundary_data,
                           target_surface_steps, target_upper_air_steps,
                           target_diagnostic_steps, num_rollout, num_samples):
        """Run `num_rollout` autoregressive steps; backward per step to free activation memory.

        Gradients are accumulated via per-step scaled backward() calls so that each
        step's decoder activation graph is freed before the next step's SI sampling
        runs.  The caller must NOT call backward() or scaler.step() again — this
        method handles both.  Only Python float scalars are returned for logging.

        Args:
            surface_in:            (B, C_sfc, H, W)
            upper_air_in:          (B, C_ua, P, H, W)
            varying_boundary_data: (B, max_steps+1, C_vbc, H, W)
            target_surface_steps:  (B, max_steps, C_sfc, H, W)
            target_upper_air_steps:(B, max_steps, C_ua, P, H, W)
            target_diagnostic_steps: (B, max_steps, C_diag, H, W) or None
            num_rollout:           int — how many steps to unroll
            num_samples:           int — ensemble size for CRPS
        """
        latitudes = self._get_latitudes().to(self.device)
        crps_loss_fn = Latitude_weighted_CRPSLoss(latitudes, num_ensemble_members=num_samples)
        crps_sfc_fn = Latitude_weighted_CRPSLoss(
            latitudes, num_ensemble_members=num_samples, mask=self._sst_ocean_mask())

        s_cur = surface_in       # (B, C_sfc, H, W)
        ua_cur = upper_air_in    # (B, C_ua, P, H, W)

        self._sst_stats = {'crps_sst': 0.0, 'bias_abs': 0.0}
        total_crps_sfc  = 0.0
        total_crps_ua   = 0.0
        total_crps_diag = 0.0
        total_precip_rmse = 0.0
        total_loss = 0.0

        for step in range(num_rollout):
            nvtx_push("rollout_step")
            vbc_step = varying_boundary_data[:, step]   # (B, C_vbc, H, W)
            tgt_sfc  = target_surface_steps[:, step]    # (B, C_sfc, H, W)
            tgt_ua   = target_upper_air_steps[:, step]  # (B, C_ua, P, H, W)
            tgt_diag = target_diagnostic_steps[:, step] if target_diagnostic_steps is not None else None

            # Encode (frozen, no grad through SI)
            with torch.no_grad():
                nvtx_push("encode")
                surface_cat = self.diff_model._prepare_surface(
                    s_cur, self.constant_boundary_data, vbc_step)
                z = self.diff_model._encode_vae(surface_cat, ua_cur)
                x, skip = self.diff_model._encode_det(surface_cat, ua_cur, train=False)
                nvtx_pop()

                source_sigma = float(getattr(self.params, 'source_sigma', x.std().item())) * 1.5
                x_si = self.diff_model.generate(
                    model_diff=self._sampling_unet(),
                    z=z,
                    x=x,
                    num_samples=num_samples,
                    sample_shape=x.shape,
                    device=self.device,
                    temperature=1.5,
                    source_sigma=source_sigma,
                )  # (B*num_samples, Pl, seq, embed*scale)


            BS = x_si.shape[0]

            # Decoder — gradients flow here
            with nvtx_range("decode_and_loss"), autocast(device_type='cuda', dtype=torch.float16):
                if self.use_time_cond:
                    # valid time of the state being predicted = start + (step+1) days
                    t_valid = decimal_year(self._last_start_time, (step + 1) * self.params.timedelta_hours // 24)
                    t_norm = self.diff_model.model_det.normalise_decimal_year(t_valid).to(self.device)
                    self.diff_model.model_det.set_time(t_norm)
                Pl_est, Lat_est, Lon_est = self.diff_model.model_det.EST_input_resolution
                x_dec = x_si.reshape(BS, -1, 240 * self.params.updown_scale_factor)
                x_dec = self.diff_model.model_det.upsample(x_dec)
                x_dec = self.diff_model.model_det.layer4(x_dec, train=False)
                skip_expanded = skip.repeat_interleave(num_samples, dim=0)
                output = torch.cat([x_dec, skip_expanded], dim=-1)
                output = output.transpose(1, 2).reshape(BS, -1, Pl_est, Lat_est, Lon_est)

                output_surface  = output[:, :, -1, :, :]
                output_upper_air = output[:, :, :-1, :, :]
                output_2D = self.diff_model.model_det.patchrecovery2d(output_surface)
                pred_sfc  = output_2D[:, self.diff_model.surface_prognostic_idxs]
                pred_ua   = self.diff_model.model_det.patchrecovery3d(output_upper_air)
                pred_diag = output_2D[
                    :,
                    self.diff_model.num_surface_vars:
                    self.diff_model.num_surface_vars + self.diff_model.num_diagnostic_vars
                ].reshape(BS, -1, pred_sfc.shape[-2], pred_sfc.shape[-1])

                # CRPS targets repeated for ensemble dimension
                tgt_sfc_rep = tgt_sfc.repeat_interleave(num_samples, dim=0)
                tgt_ua_rep  = tgt_ua.repeat_interleave(num_samples, dim=0)

                crps_sfc = crps_sfc_fn(pred_sfc, tgt_sfc_rep)
                crps_ua  = crps_loss_fn(pred_ua,  tgt_ua_rep)
                # loss weights: --w_surface / --w_upper_air / --w_precip (defaults 0.2 / 0.2 / 0.8 as before)
                step_loss = (float(getattr(self.params, 'w_surface', 0.2)) * crps_sfc
                             + float(getattr(self.params, 'w_upper_air', 0.2)) * crps_ua)
                sst_loss, crps_sst, sst_bias_abs = self._sst_extra_loss(
                    pred_sfc, tgt_sfc_rep, latitudes, num_samples)
                step_loss = step_loss + sst_loss

                crps_diag    = torch.tensor(0.0, device=self.device)
                precip_rmse  = torch.tensor(0.0, device=self.device)

                precip_idxs = [i for i, v in enumerate(self.params.diagnostic_variables)
                                   if 'precipitation' in v]
                
                if tgt_diag is not None and self.diff_model.num_diagnostic_vars > 0:
                    tgt_diag_rep = tgt_diag.repeat_interleave(num_samples, dim=0)
                    #Before checkpoint 1000, we use the following 
                    #crps_diag = crps_loss_fn(pred_diag, tgt_diag_rep)
                    #step_loss = step_loss + 0.8 * crps_diag
                    #After checkpoitn 1000  only oprimtize the precpitaiton
                    crps_diag = crps_loss_fn(pred_diag[:, precip_idxs], tgt_diag_rep[:, precip_idxs])
                    
                    #step_loss = crps_diag
                    step_loss = step_loss + float(getattr(self.params, 'w_precip', 0.8)) * crps_diag


                    if precip_idxs:
                        import math
                        lat_w = torch.cos(torch.tensor(self.params.lat, dtype=torch.float32,
                                                       device=self.device) * math.pi / 180.0)
                        lat_w = (lat_w / lat_w.mean()).view(1, 1, -1, 1)
                        for m in range(num_samples):
                            pred_precip = pred_diag[m::num_samples][:, precip_idxs]
                            tgt_precip  = tgt_diag[:, precip_idxs]
                            precip_rmse = precip_rmse + torch.sqrt(
                                (lat_w * (pred_precip - tgt_precip) ** 2).mean())
                        #before checkpoint 1000
                        
                        #step_loss = step_loss + 0.1 * precip_rmse
                        #after checkpoit 1000
                        step_loss = step_loss

            # Scale and backward for this step; accumulate gradients across steps.
            # Dividing by num_rollout here matches the averaging done at the end.
            with nvtx_range("backward"):
                self.scaler.scale(step_loss / num_rollout).backward()

            # Accumulate scalar logging values only (no graph retained).
            nvtx_push("item_sync")
            total_crps_sfc    += crps_sfc.item()
            self._sst_stats['crps_sst'] += crps_sst.item() / num_rollout
            self._sst_stats['bias_abs'] += sst_bias_abs.item() / num_rollout
            total_crps_ua     += crps_ua.item()
            total_crps_diag   += crps_diag.item()
            total_precip_rmse += precip_rmse.item()
            total_loss        += step_loss.item()
            nvtx_pop()

            # Advance state: pick a random ensemble member as the next IC.
            # This preserves spread and avoids the mean-collapse that degrades
            # CRPS at longer lead times when the mean is fed back.
            # Cast to float32 because the encode path (_encode_det, _encode_vae)
            # runs outside autocast and expects float32 inputs.
            with torch.no_grad():
                rand_member = torch.randint(0, num_samples, (1,)).item()
                pred_sfc_sel = pred_sfc.reshape(
                    -1, num_samples, *pred_sfc.shape[1:])[:, rand_member]
                pred_ua_sel  = pred_ua.reshape(
                    -1, num_samples, *pred_ua.shape[1:])[:, rand_member]
            s_cur  = pred_sfc_sel.detach().float()
            # SST over land and skin temperature over ocean carry no loss (see _sst_ocean_mask),
            # so feed them back as the 270 K fill instead of the unconstrained decoder output.
            s_cur = self._fill_masked_surface(s_cur)
            ua_cur = pred_ua_sel.detach().float()

            # Free this step's decoder graph before next step's SI sampling.
            del x_si, x_dec, skip, skip_expanded, output, output_surface, output_upper_air
            del output_2D, pred_sfc, pred_ua, pred_diag, step_loss, crps_sfc, crps_ua
            del crps_diag, precip_rmse
            if self.use_time_cond:
                self.diff_model.model_det.clear_time()   # drop this step's embedding graph
            # No torch.cuda.empty_cache() here: with expandable_segments every
            # call unmapped the cached memory and the next step mapped it back
            # (~1 s per call, two calls per rollout step).
            nvtx_pop()  # rollout_step

        return (total_loss        / num_rollout,
                total_crps_sfc    / num_rollout,
                total_crps_ua     / num_rollout,
                total_crps_diag   / num_rollout,
                total_precip_rmse / num_rollout)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train_one_epoch_rollout(self):
        self.epoch += 1
        num_samples = int(getattr(self.params, 'crps_ensemble_size', 2))
        loss_val = 0.0

        for year_idx, loader in enumerate(self.train_data_loaders):
            if self._reached_max_iters():
                break
            sampler = self.train_samplers[year_idx]
            if sampler is not None:
                sampler.set_epoch(self.epoch)
            for i, data in enumerate(timed_iter(loader)):
                self.prof.step()
                if self.params.mode == 'test' and i >= self.params.test_iterations:
                    break
                if self._reached_max_iters():
                    break

                self.iters += 1
                num_rollout = self.current_rollout_steps

                # Unpack: vbc (B, max_steps+1, C, H, W), targets (B, max_steps, C, ...)
                with nvtx_range("h2d"):
                    input_surface, input_upper_air, target_surface, target_upper_air, \
                        target_diagnostic, varying_boundary_data = self._prepare_inputs_batch_rollout(data)

                # Slice to current rollout horizon
                target_surface   = target_surface[:, :num_rollout]
                target_upper_air = target_upper_air[:, :num_rollout]
                if target_diagnostic is not None:
                    target_diagnostic = target_diagnostic[:, :num_rollout]
                # vbc step i is the boundary valid at the start of step i
                vbc = varying_boundary_data[:, :num_rollout]

                self.optimizer.zero_grad()

                # _rollout_crps_step calls scaler.scale(step_loss).backward() per
                # step to free each step's activation graph before the next SI
                # sampling run.  It returns Python floats, not tensors.
                loss_val, crps_sfc, crps_ua, crps_diag, precip_rmse = self._rollout_crps_step(
                    surface_in=input_surface,
                    upper_air_in=input_upper_air,
                    varying_boundary_data=vbc,
                    target_surface_steps=target_surface,
                    target_upper_air_steps=target_upper_air,
                    target_diagnostic_steps=target_diagnostic,
                    num_rollout=num_rollout,
                    num_samples=num_samples,
                )

                with nvtx_range("grad_allreduce"):
                    self._allreduce_decoder_grads()

                with nvtx_range("optimizer"):
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.diff_model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                if dist.is_initialized() and dist.get_world_size() > 1:
                    logged = torch.tensor([loss_val, crps_sfc, crps_ua, crps_diag, precip_rmse,
                                           self._sst_stats['crps_sst'], self._sst_stats['bias_abs']],
                                          device=self.device)
                    dist.all_reduce(logged)
                    (loss_val, crps_sfc, crps_ua, crps_diag, precip_rmse,
                     self._sst_stats['crps_sst'], self._sst_stats['bias_abs']) = (
                        logged / dist.get_world_size()).tolist()
                if world_rank == 0:
                    now = time.time()
                    self._append_csv(self.train_csv, self.TRAIN_CSV_HEADER, [[
                        self.iters, self.epoch, num_rollout, f"{loss_val:.6g}", f"{crps_sfc:.6g}",
                        f"{crps_ua:.6g}", f"{crps_diag:.6g}", f"{precip_rmse:.6g}",
                        f"{self._sst_stats['crps_sst']:.6g}",
                        f"{self._sst_stats['bias_abs'] * self._sst_std_K():.6g}",
                        self.optimizer.param_groups[0]['lr'], self.scaler.get_scale(),
                        f"{now - self._t_iter:.2f}", f"{now:.1f}"]])
                    self._t_iter = now
                    if self.plot_every and self.iters % self.plot_every == 0:
                        self._plot_loss()
                if i % 100 == 0 or self.params.mode == 'test':
                    logging.info(
                        f"[rollout-finetune] epoch={self.epoch} iter={self.iters} "
                        f"rollout_steps={num_rollout} loss={loss_val:.4f} "
                        f"peak_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB"
                    )

                if self.wandb_enabled and world_rank == 0:
                    wandb.log({
                        'train/crps_loss':        loss_val,
                        'train/crps_surface':     crps_sfc,
                        'train/crps_upper_air':   crps_ua,
                        'train/crps_diagnostic':  crps_diag,
                        'train/rmse_diagnostic':  precip_rmse,
                        'train/rollout_steps':    num_rollout,
                        'train/sst_crps':         self._sst_stats['crps_sst'],
                        'train/sst_bias_abs':     self._sst_stats['bias_abs'],
                        # bias is a difference, so the mean cancels: K = standardised * SST std
                        'train/sst_bias_abs_K':   self._sst_stats['bias_abs'] * self._sst_std_K(),
                        'lr': self.optimizer.param_groups[0]['lr'],
                    }, step=self.iters)

                if self.iters % self.save_every == 0 or self._reached_max_iters():
                    with nvtx_range("checkpoint_save"):
                        self._save(f"rollout_ckpt_{self.iters}.tar")

                if self.val_every > 0 and self.iters % self.val_every == 0:
                    with nvtx_range("validate_crps_ssr"):
                        t_val = time.time()
                        results = self._validate_fixed_noise()
                        logging.info(f"validation took {time.time() - t_val:.0f} s")
                    self._log_validation(results)
                    self._plot_loss()
                    self._t_iter = time.time()   # keep validation time out of sec_per_iter

        return {'train_crps_loss': loss_val, 'epoch': self.epoch}

    # ------------------------------------------------------------------
    # Data parallel: diff_model is not DDP-wrapped, so ranks are kept in
    # step by hand (one broadcast at start, one gradient all-reduce per
    # iteration). Without this each rank trained its own decoder and only
    # rank 0's copy was saved.
    # ------------------------------------------------------------------

    def _broadcast_model_from_rank0(self):
        """Start every rank from rank 0's weights (frozen UNet included: without an
        SI checkpoint it is randomly initialised with a per-rank seed)."""
        if dist.is_initialized() and dist.get_world_size() > 1:
            for t in self.diff_model.state_dict().values():
                dist.broadcast(t, src=0)

    def _allreduce_decoder_grads(self):
        """Average the (GradScaler-scaled) decoder gradients over ranks with one
        flat all-reduce. A non-finite grad on any rank reaches all ranks, so they
        all skip the same scaler step."""
        if not (dist.is_initialized() and dist.get_world_size() > 1):
            return
        for p in self._decoder_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        grads = [p.grad for p in self._decoder_params]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(s)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _save(self, name):
        if world_rank != 0:
            return
        out_dir = os.path.join(self.params.experiment_dir, 'training_checkpoints')
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, name)
        torch.save({
            'model_state': self.diff_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.epoch,
            'iters': self.iters,
        }, path)
        logging.info(f"Saved rollout checkpoint: {path}")

    def _resume(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=f'cuda:{self.params.local_rank}', weights_only=False)
        state = ckpt['model_state']
        if any(k.startswith('module.') for k in state):
            state = OrderedDict((k[7:], v) for k, v in state.items())
        self.diff_model.load_state_dict(state, strict=True)
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        self.epoch = ckpt['epoch']
        self.iters = ckpt['iters']
        logging.info(f"Resumed from {ckpt_path} (epoch={self.epoch}, iters={self.iters}, "
                     f"rollout_steps={self.current_rollout_steps})")

    max_iters = 0   # >0: stop training once this many iterations are done (set from --max_iters)

    def _reached_max_iters(self):
        return self.max_iters > 0 and self.iters >= self.max_iters

    def run(self, epochs=10):
        self._broadcast_model_from_rank0()
        if getattr(self.params, 'val_at_start', False) and self.iters == 0 and self.val_every > 0:
            # baseline: the starting weights, scored like every later validation
            t_val = time.time()
            results = self._validate_fixed_noise()
            logging.info(f"validation (start) took {time.time() - t_val:.0f} s")
            self._log_validation(results)
            self._t_iter = time.time()
        while self.epoch < epochs and not self._reached_max_iters():
            logs = self.train_one_epoch_rollout()
            if self.wandb_enabled and world_rank == 0:
                wandb.log(logs, step=self.epoch)
            self._save('rollout_last.tar')
        self._plot_loss()


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parser = argparse.ArgumentParser()
    parser.add_argument('--run_num',              default='0300', type=str)
    parser.add_argument('--yaml_config',          default='v2.0/config/PANGU_S2S.yaml', type=str)
    parser.add_argument('--config',               default='S2S', type=str)
    parser.add_argument('--epochs',               default=10, type=int)
    parser.add_argument('--run_iter',             default=1, type=int)
    parser.add_argument('--local-rank',           type=int)
    parser.add_argument('--max_rollout_steps',    default=10, type=int,
                        help='Maximum number of autoregressive rollout steps')
    parser.add_argument('--rollout_step_interval', default=1000, type=int,
                        help='Increase rollout steps by 1 every N iterations')
    parser.add_argument('--initial_rollout_steps', default=1, type=int,
                        help='Rollout step count to start from (default 1)')
    parser.add_argument('--time_cond_dim',        default=0, type=int,
                        help='>0 adds zero-init time (decimal year) FiLM conditioning to the decoder (upsample + layer4)')
    parser.add_argument('--max_iters',            default=0, type=int,
                        help='stop once the (resumed) iteration counter reaches this value (0 = no limit)')
    parser.add_argument('--init_ckpt',            default=None, type=str,
                        help='start from this checkpoint\'s MODEL weights only (no optimizer/epoch/iters; new '
                             'time-conditioning keys may be missing). Use instead of --finetune_ckpt when the '
                             'architecture gained parameters.')
    parser.add_argument('--init_decoder_ckpt',    default=None, type=str,
                        help='take ONLY the decoder (model_det upsample / layer4 / patchrecovery2d / '
                             'patchrecovery3d / time_embed) from this checkpoint; encoders and SI UNet stay as '
                             'loaded from the config (checkpoint_path_det / checkpoint_path_diff). Fresh '
                             'optimizer, iters 0.')
    parser.add_argument('--finetune_ckpt',        default=None, type=str,
                        help='Path to a rollout checkpoint to resume from')
    parser.add_argument('--one_step_iters',       default=0, type=int,
                        help='>0: train 1-step CRPS for this many iterations, then 2 rollout steps, '
                             '+1 every rollout_step_interval (initial_rollout_steps is then ignored)')
    parser.add_argument('--save_every',           default=50, type=int,
                        help='save rollout_ckpt_<iter>.tar every N iterations')
    parser.add_argument('--plot_every',           default=0, type=int,
                        help='redraw loss_curve.png every N iterations (0 = only after validation)')
    parser.add_argument('--val_at_start',         action='store_true',
                        help='run validation once before the first iteration (fresh runs only)')
    parser.add_argument('--val_lead_days',        default=None, type=int, nargs='+',
                        help='validation lead days (default 1 5 10 20 42)')
    parser.add_argument('--val_num_ic',           default=0, type=int, help='validation ICs per rank (default 4)')
    parser.add_argument('--val_num_ens',          default=0, type=int, help='validation members (default 4)')
    parser.add_argument('--val_every',            default=0, type=int,
                        help='Run CRPS/SSR validation every N iterations (0 = never)')
    parser.add_argument('--sst_weight',           default=0.0, type=float,
                        help='Weight on an extra ocean-only CRPS term for SST (0 = off)')
    parser.add_argument('--w_surface',            default=0.2, type=float,
                        help='weight on the surface CRPS (masked SST / skin temperature) per rollout step')
    parser.add_argument('--w_upper_air',          default=0.2, type=float,
                        help='weight on the upper-air CRPS per rollout step')
    parser.add_argument('--w_precip',             default=0.8, type=float,
                        help='weight on the precipitation CRPS per rollout step')
    parser.add_argument('--sst_bias_weight',      default=0.0, type=float,
                        help='Weight on |ocean-mean SST bias of the ensemble mean| (0 = off)')
    parser.add_argument('--batch_size',           default=None, type=int,
                        help='Per-GPU batch size (overrides the YAML batch_size); '
                             'global batch = batch_size x number of GPUs')
    args = parser.parse_args()

    params = YParams(os.path.abspath(args.yaml_config), args.config)
    if args.batch_size:
        params['batch_size'] = args.batch_size

    if hasattr(params, 'diagnostic_variables') and len(params.diagnostic_variables) > 0:
        params['has_diagnostic'] = True
    else:
        params['has_diagnostic'] = False

    if not hasattr(params, 'num_ensemble_members'):
        params['num_ensemble_members'] = 1

    # Dataset must return multi-step targets: set forecast_lead_times accordingly
    if not hasattr(params, 'forecast_lead_times') or params.forecast_lead_times is None:
        params['forecast_lead_times'] = list(range(1, args.max_rollout_steps + 1))

    if getattr(params, 'wandb_offline', False):
        os.environ['WANDB_MODE'] = 'offline'

    if 'WORLD_SIZE' in os.environ:
        params['world_size'] = int(os.environ['WORLD_SIZE'])
    else:
        params['world_size'] = torch.cuda.device_count()

    if params['world_size'] > 1:
        local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank or 0))
    else:
        world_rank = 0
        local_rank = 0

    torch.manual_seed(world_rank)
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = True
    params['local_rank'] = local_rank

    expDir = os.path.join(params.exp_dir, args.config, f"rollout_finetune_{args.run_num}")
    if world_rank == 0:
        os.makedirs(expDir, exist_ok=True)
        os.makedirs(os.path.join(expDir, 'training_checkpoints'), exist_ok=True)
        logging_utils.log_to_file(logger_name=None,
                                   log_filename=os.path.join(expDir, 'rollout_finetune.log'))
        logging_utils.log_versions()
        params.log()

    params['experiment_dir']        = os.path.abspath(expDir)
    params['checkpoint_path']       = os.path.join(expDir, 'training_checkpoints/ckpt.tar')
    params['best_checkpoint_path']  = os.path.join(expDir, 'training_checkpoints/best_ckpt.tar')
    params['resuming']              = False
    params['run_iter']              = args.run_iter
    params['val_every']             = args.val_every
    params['time_cond_dim']         = args.time_cond_dim
    params['sst_weight']            = args.sst_weight
    params['sst_bias_weight']       = args.sst_bias_weight
    params['w_surface']             = args.w_surface
    params['w_upper_air']           = args.w_upper_air
    params['w_precip']              = args.w_precip
    params['save_every']            = args.save_every
    params['plot_every']            = args.plot_every
    params['val_at_start']          = args.val_at_start
    if args.val_lead_days:
        params['val_lead_days']     = args.val_lead_days
    if args.val_num_ic:
        params['val_num_ic']        = args.val_num_ic
    if args.val_num_ens:
        params['val_num_ens']       = args.val_num_ens
    params['log_to_wandb']         = (world_rank == 0) and params['log_to_wandb']

    if params['log_to_wandb']:
        wandb.init(config=params.params if hasattr(params, 'params') else dict(params),
                   name=f'rollout_finetune_{args.run_num}',
                   entity=getattr(params, 'entity', None), group=getattr(params, 'group', None),
                   project=getattr(params, 'project', None), resume='allow')

    trainer = RolloutFinetuner(
        params, world_rank,
        max_rollout_steps=args.max_rollout_steps,
        rollout_step_interval=args.rollout_step_interval,
        initial_rollout_steps=args.initial_rollout_steps,
    )
    if args.one_step_iters:
        trainer.one_step_iters = args.one_step_iters
        logging.info(f"schedule: 1 rollout step for iterations 1..{args.one_step_iters}, then 2, "
                     f"+1 every {args.rollout_step_interval} up to {args.max_rollout_steps}")
    if args.init_decoder_ckpt:
        assert not (args.finetune_ckpt or args.init_ckpt), \
            "--init_decoder_ckpt starts a fresh run: not with --finetune_ckpt / --init_ckpt"
        ckpt = torch.load(args.init_decoder_ckpt, map_location=f'cuda:{params.local_rank}', weights_only=False)
        state = ckpt['model_state']
        if any(k.startswith('module.') for k in state):
            state = OrderedDict((k[7:], v) for k, v in state.items())
        dec_prefixes = tuple(f'model_det.{m}.' for m in
                             ('upsample', 'layer4', 'patchrecovery2d', 'patchrecovery3d', 'time_embed'))
        own = trainer.diff_model.state_dict()
        want = [k for k in own if k.startswith(dec_prefixes)]
        missing = [k for k in want if k not in state]
        bad_shape = [k for k in want if k in state and state[k].shape != own[k].shape]
        extra = [k for k in state if k.startswith(dec_prefixes) and k not in own]
        if missing or bad_shape or extra:
            raise RuntimeError(f"--init_decoder_ckpt mismatch (check --time_cond_dim): missing={missing[:5]} "
                               f"shape={bad_shape[:5]} unexpected={extra[:5]}")
        with torch.no_grad():
            for k in want:
                own[k].copy_(state[k])
        trainer.diff_model._encoder_param_checksums = trainer.diff_model._snapshot_encoder_params()
        logging.info(f"Decoder ({len(want)} tensors: upsample/layer4/patchrecovery2d/3d/time_embed) from "
                     f"{args.init_decoder_ckpt} (its iters={ckpt.get('iters')}); encoders from checkpoint_path_det, "
                     f"SI UNet from checkpoint_path_diff; fresh optimizer, iters 0")
        del ckpt, state
    if args.init_ckpt:
        assert not args.finetune_ckpt, "use either --init_ckpt or --finetune_ckpt"
        ckpt = torch.load(args.init_ckpt, map_location=f'cuda:{params.local_rank}', weights_only=False)
        state = ckpt['model_state']
        if any(k.startswith('module.') for k in state):
            state = OrderedDict((k[7:], v) for k, v in state.items())
        new_keys = load_state_allow_time_keys(trainer.diff_model, state)
        trainer.diff_model._encoder_param_checksums = trainer.diff_model._snapshot_encoder_params()
        logging.info(f"Initialised model weights from {args.init_ckpt} (its epoch={ckpt.get('epoch')}, "
                     f"iters={ckpt.get('iters')}); optimizer/epoch/iters start fresh; {len(new_keys)} new tensors at init")
    if args.finetune_ckpt:
        ckpt = torch.load(args.finetune_ckpt, map_location=f'cuda:{params.local_rank}', weights_only=False)
        state = ckpt['model_state']
        if any(k.startswith('module.') for k in state):
            state = OrderedDict((k[7:], v) for k, v in state.items())
        trainer.diff_model.load_state_dict(state, strict=True)
        trainer.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        target_lr = float(getattr(params, 'finetune_lr', params.lr))
        for pg in trainer.optimizer.param_groups:
            pg['lr'] = target_lr
        trainer.epoch = ckpt.get('epoch', 0)
        trainer.iters = ckpt.get('iters', 0)
        logging.info(f"Resumed from {args.finetune_ckpt} "
                     f"(epoch={trainer.epoch}, iters={trainer.iters}, lr={target_lr})")
    logging.info(f"loss per rollout step = {args.w_surface}*CRPS_surface + {args.w_upper_air}*CRPS_upper_air + "
                 f"{args.w_precip}*CRPS_precip + {args.sst_weight}*CRPS_SST(ocean) + {args.sst_bias_weight}*|SST bias|")
    trainer.init_local_logs()
    trainer.max_iters = int(args.max_iters)
    if trainer.max_iters:
        logging.info(f"max_iters={trainer.max_iters} (currently at iteration {trainer.iters})")
    trainer.run(epochs=trainer.epoch + args.epochs)
    logging.info('Rollout fine-tuning DONE — rank %d' % world_rank)
