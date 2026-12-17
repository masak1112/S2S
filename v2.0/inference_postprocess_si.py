"""Ensemble inference with output-space postprocess-SI spread correction.

Runs the frozen base model autoregressively to produce ensemble members, then
adds a draw from the trained postprocess SI (see networks/postprocess_si.py and
train_postprocess_si.py) to each member at each lead time:

    corrected_member = member + blend * residual,   residual ~ p(ERA5 - member)

The correction is applied in *normalised* space -- the same space the SI was
trained in -- and only then inverse-transformed to physical units, so the saved
NetCDF files are directly comparable to plain inference output.

Prognostic feedback
-------------------
By default the corrected fields are written out but the *uncorrected* member is
fed back as the next step's initial condition (``--feedback base``). The SI is
trained as a single-step error model, so feeding its output back would compound
a correction it was never trained to iterate on. ``--feedback corrected``
enables the alternative if you want the perturbation to influence the
trajectory.

Ablation: postprocess SI only
-----------------------------
``--base_latent deterministic`` bypasses the base model's latent-space SI
(no noise is drawn around the Pangu latent) and, unless ``--mc_dropout on``
is given, also disables MC dropout. Every member then starts from the same
deterministic base trajectory and *all* ensemble spread comes from the
postprocess SI draws. Because that trajectory is identical for every member
(with ``--feedback base``), it is rolled out once per init date and shared,
so the run costs roughly one member's worth of base-model work per date.

Compare three runs to isolate the contributions:
    latent SI + postprocess SI   (default)
    latent SI only               (--no_correction)
    postprocess SI only          (--base_latent deterministic)
    latent SI w/o SST cond. + postprocess SI   (--latent_cond off)

``--latent_cond off`` keeps the latent-space SI sampling but zeroes the VAE
encoding of the SST component that its UNet cross-attends to, so the latent
perturbation is no longer informed by SST.

Trend shift
-----------
``--trend_shift <file>`` runs the rollout in the model's training climate: the linear ERA5
trend offset of the start year is removed from the initial condition, the model is rolled out
on that state, and the offset of each valid time is added back to everything that is corrected
and saved. The model then has no warming to forget, so the part of the bias that grows with the
distance of the start year from the training window is removed at every lead; the model's own
drift is untouched. The file comes from ``python -m utils.trend_shift`` (ERA5 only, no
forecasts) and covers every output variable. The diagnostic fields (precipitation, OLR) are
never fed back, so their offset is only added to the output.

Usage:
    python inference_postprocess_si.py \
        --yaml_config config/exp16_nvidia_v3.yaml --config S2S \
        --run_num pp_si_infer_v1 \
        --pp_ckpt results/S2S/postprocess_si_pp_si_v1/training_checkpoints/pp_si_last.tar \
        --num_members 40 --inference_steps 45 --blend 1.0

Output layout matches inference.py so the CRPS/SSR benchmark's format_b loader
reads it unchanged:
    {experiment_dir}/predictions/{nettype}_{run_num}_{dt}h_{steps}step_{YYYYMMDDHH}_ens_{N}.nc
"""

import argparse
import logging
import os
import shutil
import time
from collections import OrderedDict
from datetime import datetime, timedelta

import cf_xarray  # noqa: F401  (registers the .cf accessor used below)
import numpy as np
import torch
import torch.distributed as dist
import xarray as xr

from networks.postprocess_si import PostprocessSI
from networks.stochastic_interpolant import StochasticInterpolant
from train import Trainer
from utils import logging_utils
from utils.YParams import YParams
from utils.profiling import nvtx_range, nvtx_push, nvtx_pop, ProfileWindow
from utils.time_cond import decimal_year
from utils.trend_shift import TrendShift

if not dist.is_initialized():
    dist.init_process_group(backend='nccl', init_method='env://', timeout=timedelta(hours=3))

world_rank = dist.get_rank()
world_size = dist.get_world_size()


def _is_new_time_key(k):
    return '.film' in k or k.startswith('film') or 'time_embed' in k


class PostprocessInference(Trainer):
    """Base-model ensemble inference with postprocess-SI spread correction."""

    def __init__(self, params, world_rank, pp_ckpt: str,
                 num_members: int = 40, blend: float = 1.0,
                 feedback: str = 'base', apply_correction: bool = True,
                 years: list | None = None, max_dates: int | None = None,
                 save_vars: list | None = None, save_levels: list | None = None, overwrite: bool = False,
                 base_latent: str = 'si', mc_dropout: bool | None = None,
                 latent_cond: str = 'sst', fill_land_sst: bool = True,
                 fill_vars: tuple = ('skin_temperature',),
                 sst_mode: str = 'predicted', init_dates: list | None = None,
                 trend_file: str | None = None, trend_vars: list | None = None,
                 trend_date: str = 'centre', seed_offset: int = 0):
        super().__init__(params, world_rank)
        # Feed SST over land back as the mask_fill (270 K) value, matching rollout fine-tuning.
        self.fill_land_sst = bool(fill_land_sst)
        # Decimal-year conditioning of the decoder (needs a checkpoint trained with --time_cond_dim).
        self.use_time_cond = int(getattr(params, 'time_cond_dim', 0) or 0) > 0
        self._start_t = None
        # Which variables get the 270 K fill in the fed-back state / IC (default: skin temperature only).
        self.fill_vars = tuple(fill_vars)
        # 'persistent': SST is held at its initial-condition value for every lead (both fed back
        # and saved), so the atmosphere/land see persistent SST and the model's own SST
        # prediction is discarded. 'predicted' (default): SST is forecast like any other field.
        if sst_mode not in ('predicted', 'persistent'):
            raise ValueError(f"sst_mode must be 'predicted' or 'persistent', got {sst_mode!r}")
        self.sst_mode = sst_mode
        # Explicit init dates (YYYY-MM-DD, 00 UTC); replaces the config's sel_dates list.
        self.init_dates = list(init_dates) if init_dates else None
        # Added to the date index in the member seed, so a job given a slice of a date list draws the
        # same noise for each (date, member) as a job given the whole list (--seed_offset).
        self.seed_offset = int(seed_offset)

        self.num_members = int(num_members)
        self.blend = float(blend)
        self.feedback = feedback
        self.apply_correction = bool(apply_correction)

        # How the base model produces its latent: 'si' samples the trained
        # latent-space SI (normal operation); 'deterministic' passes the Pangu
        # latent through untouched (ablation: postprocess SI is the only source
        # of spread). MC dropout follows the config for 'si' and is off for
        # 'deterministic' unless explicitly requested.
        if base_latent not in ('si', 'deterministic'):
            raise ValueError(f"base_latent must be 'si' or 'deterministic', got {base_latent!r}")
        self.base_latent = base_latent
        if mc_dropout is None:
            mc_dropout = (bool(getattr(params, 'infer_mc_dropout', True))
                          if base_latent == 'si' else False)
        self.mc_dropout = bool(mc_dropout)
        # Conditioning of the latent SI UNet: 'sst' (VAE encoding of the SST
        # component, as trained) or 'off' (zeroed — ablation of the SST
        # conditioning while the latent SI itself stays on). Ignored when
        # base_latent == 'deterministic' since the SI is not run at all.
        if latent_cond not in ('sst', 'off'):
            raise ValueError(f"latent_cond must be 'sst' or 'off', got {latent_cond!r}")
        self.latent_cond = latent_cond
        self.base_temperature = float(getattr(params, 'base_temperature', 1.5))
        # With no latent noise and no dropout the base step is a pure function
        # of its input, so with --feedback base every member shares one base
        # trajectory and it only needs to be rolled out once per init date.
        self.share_base = (self.base_latent == 'deterministic'
                           and not self.mc_dropout and self.feedback == 'base')
        if world_rank == 0:
            logging.info(
                f"Base model: latent={self.base_latent}, latent_cond={self.latent_cond}, "
                f"mc_dropout={self.mc_dropout}, "
                f"temperature={self.base_temperature}, feedback={self.feedback}"
                + (", shared base trajectory across members" if self.share_base else ""))
            if self.base_latent == 'deterministic' and not self.apply_correction:
                logging.warning("--base_latent deterministic with --no_correction: "
                                "all members will be identical.")
        self.years = set(years) if years else None
        self.max_dates = max_dates
        # Variables written to disk. All 16 variables at 45 steps is ~1.1 GB
        # per member-file, so a full sel_dates x 40-member run would need
        # several TB; restricting to the scored variables keeps it tractable.
        self.save_vars = set(save_vars) if save_vars else None
        # Pressure levels (hPa) kept in the written files; None => every level.
        self.save_levels = [float(l) for l in save_levels] if save_levels else None
        # When False, members whose output file already exists are skipped.
        self.overwrite = bool(overwrite)
        # Trainer does not define this (inference.py's Stepper does), so set it
        # here for the output-array allocation below.
        self.num_diagnostic_vars = (len(self.params.diagnostic_variables)
                                    if self.params.has_diagnostic else 0)

        self.model_vae, self.model_det = self.get_model()
        self.mask_bool, self.land_mask = self.get_land_mask_bool()

        self.diff_model = self._build_si_model()
        self._load_base_checkpoint()
        for p in self.diff_model.parameters():
            p.requires_grad = False
        self.diff_model.eval()

        self.get_dataset()
        self._setup_field_spec()

        # Trend shift (utils/trend_shift.py): roll out in the training climate, add the ERA5
        # trend offset of each valid time back to the output. None = off, code path unchanged.
        self.trend = None
        self.trend_date = trend_date
        if trend_file:
            if not os.path.isfile(trend_file):
                raise FileNotFoundError(f"--trend_shift file not found: {trend_file}")
            self.trend = TrendShift(trend_file, self.valid_dataset, list(self.params.levels),
                                    self.device, variables=trend_vars)
            if world_rank == 0:
                logging.info(f"Trend shift ON: {trend_file} (centre year {self.trend.centre_year}); "
                             f"shifted: {self.trend.used}; not shifted: {self.trend.skipped}")
                if self.use_time_cond:
                    logging.info(f"Trend shift with a date-conditioned decoder: date input = {trend_date} year")

        self.pp_model = None
        if self.apply_correction:
            self._load_pp_checkpoint(pp_ckpt)

    # ------------------------------------------------------------------
    # Model / checkpoint setup (mirrors train_postprocess_si.py)
    # ------------------------------------------------------------------

    def _build_si_model(self):
        return StochasticInterpolant(
            T=1000,
            VAEEncoder=self.model_vae.module,
            DETEncoder=self.model_det.module,
            params=self.params,
        ).to(self.device)

    def _load_base_checkpoint(self):
        def _load(path, module):
            ckpt = torch.load(path, map_location=f'cuda:{self.params.local_rank}',
                              weights_only=False)
            state = ckpt['model_state']
            if any(k.startswith('module.') for k in state):
                state = OrderedDict((k[7:], v) for k, v in state.items())
            if module is self.diff_model.model_det and self.use_time_cond:
                # det checkpoint predates the time-conditioning layers; they come from --base_ckpt below
                res = module.load_state_dict(state, strict=False)
                bad = [k for k in res.missing_keys if not _is_new_time_key(k)]
                if bad or res.unexpected_keys:
                    raise RuntimeError(f"det checkpoint mismatch: {bad[:5]} {list(res.unexpected_keys)[:5]}")
            else:
                module.load_state_dict(state, strict=True)

        _load(self.params.checkpoint_path_vae_c1, self.diff_model.encoder)
        _load(self.params.checkpoint_path_det, self.diff_model.model_det)

        base_ckpt = (getattr(self.params, 'checkpoint_path_finetuned', None)
                     or getattr(self.params, 'checkpoint_path_diff', None))
        if base_ckpt and os.path.isfile(base_ckpt):
            ckpt = torch.load(base_ckpt, map_location=f'cuda:{self.params.local_rank}',
                              weights_only=False)
            state = ckpt['model_state']
            if any(k.startswith('module.') for k in state):
                state = OrderedDict((k[7:], v) for k, v in state.items())
            res = self.diff_model.load_state_dict(state, strict=False)
            if self.use_time_cond:
                miss = [k for k in res.missing_keys if _is_new_time_key(k)]
                if miss:
                    raise RuntimeError(f"time_cond_dim={self.params.time_cond_dim} but base ckpt lacks "
                                       f"{len(miss)} time-conditioning tensors, e.g. {miss[:3]}")
            if world_rank == 0:
                logging.info(f"Base model loaded from {base_ckpt} "
                             f"(epoch={ckpt.get('epoch')}, iters={ckpt.get('iters')})")
        elif world_rank == 0:
            logging.warning("No base checkpoint found — base model is randomly "
                            "initialised. Set checkpoint_path_finetuned.")
        self.diff_model.freeze_encoder()

    def _load_pp_checkpoint(self, pp_ckpt: str):
        if not pp_ckpt or not os.path.isfile(pp_ckpt):
            raise FileNotFoundError(
                f"Postprocess-SI checkpoint not found: {pp_ckpt}. Pass --pp_ckpt, "
                f"or --no_correction to run plain base-model inference.")

        ckpt = torch.load(pp_ckpt, map_location=f'cuda:{self.params.local_rank}',
                          weights_only=False)

        # The checkpoint records the field list it was trained on; the current
        # config must resolve to the same channels or the residuals would be
        # added to the wrong variables.
        ckpt_fields = ckpt.get('field_names')
        if ckpt_fields is not None and list(ckpt_fields) != list(self.field_names):
            raise ValueError(
                f"Field mismatch: checkpoint has {len(ckpt_fields)} fields, config "
                f"resolves {len(self.field_names)}. First difference at "
                f"{next((i for i, (a, b) in enumerate(zip(ckpt_fields, self.field_names)) if a != b), 'end')}. "
                f"Set pp_fields to match the training run.")

        self.pp_model = PostprocessSI(
            n_fields=self.n_fields,
            base_channels=int(getattr(self.params, 'pp_base_channels', 64)),
            c_mults=tuple(getattr(self.params, 'pp_c_mults', (1, 2, 4))),
            scale=tuple(getattr(self.params, 'pp_scale', (2, 2))),
            gamma_type=str(getattr(self.params, 'pp_gamma_type', 'brownian')),
            dropout=float(getattr(self.params, 'pp_dropout', 0.1)),
        ).to(self.device)
        self.pp_model.load_state_dict(ckpt['model_state'], strict=True)
        self.pp_model.eval()
        for p in self.pp_model.parameters():
            p.requires_grad = False

        # Lead normalisation must match training, else the lead conditioning
        # plane means something different at inference than it did in training.
        self.max_lead_steps = int(ckpt.get('max_lead_steps', 10))

        if world_rank == 0:
            logging.info(
                f"Postprocess SI loaded from {pp_ckpt} "
                f"(iters={ckpt.get('iters')}, {self.n_fields} fields, "
                f"max_lead_steps={self.max_lead_steps}, blend={self.blend})")
            std = self.pp_model.residual_std.flatten()
            logging.info(f"  residual_std range: {std.min():.4g} .. {std.max():.4g}")

    # ------------------------------------------------------------------
    # Field spec (must match the training run)
    # ------------------------------------------------------------------

    def _setup_field_spec(self):
        surf_vars = list(self.valid_dataset.surface_variables)
        diag_vars = (list(self.valid_dataset.diagnostic_variables)
                     if self.params.has_diagnostic else [])
        ua_vars = list(self.valid_dataset.upper_air_variables)
        levels = list(self.params.levels)

        requested = getattr(self.params, 'pp_fields', 'all')
        if isinstance(requested, str):
            requested = [requested]
        requested = list(requested)

        spec = []
        if len(requested) == 1 and str(requested[0]).lower() == 'all':
            for i, v in enumerate(surf_vars):
                spec.append((v, 'surface', i))
            for i, v in enumerate(diag_vars):
                spec.append((v, 'diagnostic', i))
            for vi, v in enumerate(ua_vars):
                for li, lev in enumerate(levels):
                    spec.append((f'{v}_{lev}', 'upper_air', (vi, li)))
        else:
            for name in requested:
                name = str(name)
                if name in surf_vars:
                    spec.append((name, 'surface', surf_vars.index(name)))
                elif name in diag_vars:
                    spec.append((name, 'diagnostic', diag_vars.index(name)))
                elif name in ua_vars:
                    vi = ua_vars.index(name)
                    for li, lev in enumerate(levels):
                        spec.append((f'{name}_{lev}', 'upper_air', (vi, li)))
                elif '_' in name and name.rsplit('_', 1)[0] in ua_vars:
                    base, lev_s = name.rsplit('_', 1)
                    try:
                        lev = int(lev_s)
                    except ValueError:
                        continue
                    if lev in levels:
                        spec.append((name, 'upper_air',
                                     (ua_vars.index(base), levels.index(lev))))

        if not spec:
            raise ValueError("No valid pp_fields resolved; check params.pp_fields.")

        self.field_spec = spec
        self.field_names = [s[0] for s in spec]
        self.n_fields = len(spec)

    # ------------------------------------------------------------------
    # Correction: gather -> SI residual -> scatter back
    # ------------------------------------------------------------------

    def _gather_fields(self, sfc, ua, diag) -> torch.Tensor:
        planes = []
        for name, source, idx in self.field_spec:
            if source == 'surface':
                planes.append(sfc[:, idx])
            elif source == 'diagnostic':
                if diag is None:
                    raise ValueError(f"field '{name}' is diagnostic but none supplied")
                planes.append(diag[:, idx])
            else:
                vi, li = idx
                planes.append(ua[:, vi, li])
        return torch.stack(planes, dim=1)

    def _scatter_fields(self, corrected: torch.Tensor, sfc, ua, diag):
        """Write corrected planes back into clones of the model outputs."""
        sfc_out = sfc.clone()
        ua_out = ua.clone()
        diag_out = diag.clone() if diag is not None else None

        for ci, (name, source, idx) in enumerate(self.field_spec):
            plane = corrected[:, ci]
            if source == 'surface':
                sfc_out[:, idx] = plane
            elif source == 'diagnostic':
                if diag_out is not None:
                    diag_out[:, idx] = plane
            else:
                vi, li = idx
                ua_out[:, vi, li] = plane
        return sfc_out, ua_out, diag_out

    @torch.no_grad()
    def _apply_correction(self, sfc, ua, diag, step: int):
        """Add one SI residual draw to each member, in normalised space."""
        if self.pp_model is None:
            return sfc, ua, diag

        nvtx_push("pp_correction")
        member = self._gather_fields(sfc, ua, diag)
        lead_frac = torch.full((member.shape[0],),
                               (step + 1) / self.max_lead_steps,
                               device=member.device, dtype=member.dtype)
        residual = self.pp_model.sample_residual(
            member, lead_frac=lead_frac, num_samples=1,
            n_steps=int(getattr(self.params, 'pp_sample_steps', 20)),
        )
        corrected = member + self.blend * residual
        out = self._scatter_fields(corrected, sfc, ua, diag)
        nvtx_pop()
        return out

    # ------------------------------------------------------------------
    # Date selection
    # ------------------------------------------------------------------

    def _inference_date_indices(self):
        """Indices into valid_dataset covering every init date to forecast.

        With `sel_dates` on, the dataset's `__len__` is `len(dates_all)` --
        Mondays/Thursdays, May-July, for 2019 onward -- and `ds[i]` maps
        straight to `dates_all[i]`. All of them are run unless restricted by
        --years or --max_dates.
        """
        ds = self.valid_dataset
        if self.init_dates:
            import pandas as pd
            # ds[i] maps to dates_all[i] when sel_dates is on, so swapping the list is enough
            ds.dates_all = [pd.Timestamp(d) for d in self.init_dates]
        n = len(ds)
        idxs = list(range(n))

        dates_all = getattr(ds, 'dates_all', None)
        if dates_all is None:
            if world_rank == 0:
                logging.info(f"sel_dates off — running all {n} dataset samples.")
            return idxs

        # Restrict to requested years, and skip inits that save_prediction
        # would discard anyway (it only writes 00UTC).
        keep = []
        skipped_hour = 0
        for i in idxs:
            d = dates_all[i]
            if self.years and d.year not in self.years:
                continue
            if getattr(d, 'hour', 0) != 0:
                skipped_hour += 1
                continue
            keep.append(i)

        if self.max_dates is not None:
            keep = keep[:self.max_dates]

        if world_rank == 0:
            yrs = sorted({dates_all[i].year for i in keep})
            logging.info(
                f"Running {len(keep)} init dates from {len(dates_all)} sel_dates "
                f"(years {yrs}"
                + (f", {skipped_hour} non-00UTC skipped" if skipped_hour else "") + ")")
            if keep:
                logging.info(f"  first: {dates_all[keep[0]]}   "
                             f"last: {dates_all[keep[-1]]}")
        return keep

    # ------------------------------------------------------------------
    # Base model step
    # ------------------------------------------------------------------

    def _persist_sst(self, sfc, ref):
        """sst_mode='persistent': overwrite the SST channel of `sfc` with the initial condition's.

        sfc, ref: [B, C_sfc, H, W] standardised surface fields (ref = in_sfc0).
        """
        if self.sst_mode != 'persistent':
            return sfc
        k = list(self.valid_dataset.surface_variables).index('sea_surface_temperature')
        sfc = sfc.clone()
        sfc[:, k] = ref[:, k].to(sfc.device, sfc.dtype)
        return sfc

    def _fill_land_sst(self, sfc):
        """Next-step input: SST over land and skin_temperature over ocean set to the 270 K mask fill.

        sfc: [B, C_sfc, H, W] standardised surface state. Only the state fed back is changed;
        the saved prediction keeps the raw model output. No-op if disabled or neither is present.
        """
        if not self.fill_land_sst:
            return sfc
        if not hasattr(self, '_fill_specs'):
            self._fill_specs = []
            surf_vars = list(self.valid_dataset.surface_variables)
            cb_names = list(getattr(self.params, 'constant_boundary_variables', []))
            lsm = self.constant_boundary_data[0, cb_names.index('land_sea_mask')
                                              if 'land_sea_mask' in cb_names else 0]
            # standardised land_sea_mask: land fraction, ocean = lower half
            ocean = (lsm < 0.5 * (lsm.min() + lsm.max())).to(self.device)   # [H, W]
            for var, valid in (('sea_surface_temperature', ocean), ('skin_temperature', ~ocean)):
                if var not in surf_vars or var not in self.fill_vars:
                    continue
                k = surf_vars.index(var)
                fill_K = float(self.params.mask_fill[var])
                mean = float(self.valid_dataset.surface_mean.reshape(-1)[k])
                std = float(self.valid_dataset.surface_std.reshape(-1)[k])
                self._fill_specs.append((k, valid, (fill_K - mean) / std))
                logging.info(f"rank {world_rank}: {var} fed back as {fill_K:.0f} K over "
                             f"{'land' if var.startswith('sea') else 'ocean'} "
                             f"({int((~valid).sum())} pixels)")
        if not self._fill_specs:
            return sfc
        sfc = sfc.clone()
        for k, valid, fill in self._fill_specs:
            sfc[:, k] = torch.where(valid.unsqueeze(0), sfc[:, k], torch.full_like(sfc[:, k], fill))
        return sfc

    def _valid_times(self, start_times, lead):
        """Python datetimes of start + lead steps, one per sample."""
        return [datetime(st.year, st.month, st.day, st.hour)
                + timedelta(hours=lead * self.params['timedelta_hours']) for st in start_times]

    def _to_model_frame(self, sfc, ua, start_times, lead):
        """Real state at `lead` -> the state the model is run on (trend offset removed). No-op if off."""
        if self.trend is None:
            return sfc, ua
        return self.trend.to_model(sfc, ua, self._valid_times(start_times, lead))

    def _to_real_frame(self, sfc, ua, start_times, lead):
        """Model output at `lead` -> real state (trend offset of the valid time added). No-op if off."""
        if self.trend is None:
            return sfc, ua
        return self.trend.to_real(sfc, ua, self._valid_times(start_times, lead))

    def _diag_to_real_frame(self, diag, start_times, lead):
        """Diagnostic output at `lead` -> real frame (trend offset of the valid time added). No-op if off."""
        if self.trend is None:
            return diag
        return self.trend.diag_to_real(diag, self._valid_times(start_times, lead))

    @torch.no_grad()
    def _base_step(self, s_cur, ua_cur, cb, vbc_step, step=0):
        """One base-model step in normalised space -> (sfc, ua, diag)."""
        det = self.diff_model.model_det
        if self.use_time_cond:
            # valid time of the state being predicted = start + (step+1) days (as in training)
            t_valid = decimal_year(self._start_t, (step + 1) * self.params.timedelta_hours // 24)
            if self.trend is not None and self.trend_date == 'centre':
                # the state is in the training climate: keep the time of year, give the centre year
                t_valid = t_valid - torch.floor(t_valid) + float(np.floor(self.trend.centre_year))
            det.set_time(det.normalise_decimal_year(t_valid).to(self.device))
        try:
            return self._base_step_inner(s_cur, ua_cur, cb, vbc_step)
        finally:
            det.clear_time()

    @torch.no_grad()
    def _base_step_inner(self, s_cur, ua_cur, cb, vbc_step):
        return self.diff_model.prediction(
            surface_in=s_cur,
            constant_boundary=cb,
            varying_boundary=vbc_step,
            upper_air_in=ua_cur,
            num_samples=1,
            device=self.device,
            temperature=self.base_temperature,
            mc_dropout=self.mc_dropout,
            deterministic_latent=(self.base_latent == 'deterministic'),
            latent_cond=self.latent_cond,
        )

    @torch.no_grad()
    def _rollout_base(self, in_sfc0, in_ua0, cb, vbc, steps):
        """Full deterministic base rollout, one (sfc, ua, diag) tuple per step.

        Only valid when self.share_base: the trajectory is then identical for
        every member, so it is computed once per init date. With --trend_shift
        the initial condition passed in, and the trajectory returned, are in
        the model frame (trend offset removed). Tensors are parked
        on the CPU so 45 steps of upper-air fields do not sit on the GPU for the
        whole member loop.
        """
        traj = []
        s_cur, ua_cur = self._fill_land_sst(in_sfc0), in_ua0   # IC masked too: 2019+ files have real skin T over ocean
        for step in range(steps):
            p_sfc, p_ua, p_diag = self._base_step(s_cur, ua_cur, cb, vbc[:, step], step)
            p_sfc = self._persist_sst(p_sfc, in_sfc0)
            traj.append((p_sfc.cpu(), p_ua.cpu(),
                         p_diag.cpu() if p_diag is not None else None))
            s_cur, ua_cur = self._fill_land_sst(p_sfc), p_ua
        logging.info(f"rank {world_rank}: shared base trajectory computed "
                     f"({steps} steps)")
        return traj

    # ------------------------------------------------------------------
    # Inference loop
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self):
        steps = int(self.params['inference_steps'])
        # The loader only fetches boundary conditions out to
        # forecast_lead_times[-1] steps, so a longer rollout would index past
        # the end of `vbc`.
        max_avail = int(self.params.forecast_lead_times[-1])
        if steps > max_avail:
            if world_rank == 0:
                logging.warning(
                    f"inference_steps={steps} exceeds forecast_lead_times[-1]="
                    f"{max_avail}; clipping. Extend forecast_lead_times to go further.")
            steps = max_avail
        # Keep params in sync — save_prediction uses it for the filename and
        # the valid-time range.
        self.params['inference_steps'] = steps

        nonneg_vars = {'total_precipitation_24hr', 'total_precipitation_6hr',
                       'mean_top_net_long_wave_radiation_flux'}

        # Every rank walks the FULL date list and shards only the ensemble
        # members. Iterating valid_data_loader instead would apply
        # DistributedSampler on top of the member split -- each rank would then
        # cover only its own dates AND its own members, so most (date, member)
        # pairs would never be computed. Its drop_last=True would also silently
        # discard the tail of the date list.
        my_members = list(range(world_rank, self.num_members, world_size))
        date_idxs = self._inference_date_indices()
        logging.info(f"rank {world_rank}: {len(date_idxs)} init dates x "
                     f"{len(my_members)} members {my_members}")

        from torch.utils.data import default_collate

        t0 = time.time()
        prof = ProfileWindow("inference_postprocess_si", world_rank)
        for batch_idx in date_idxs:
            prof.step()
            with nvtx_range("load_date_sample"):
                data = default_collate([self.valid_dataset[batch_idx]])
            if self.params.has_diagnostic:
                in_sfc0, in_ua0, _ts, _tu, _td, vbc, times = data
            else:
                in_sfc0, in_ua0, _ts, _tu, vbc, times = data
            in_sfc0, in_ua0, vbc = (
                x.to(self.device, dtype=torch.float32, non_blocking=True)
                for x in (in_sfc0, in_ua0, vbc))

            start_times = [
                self.valid_dataset.datetime_class(
                    times[i, 0].item(), times[i, 1].item(), times[i, 2].item(),
                    hour=times[i, 3].item())
                for i in range(times.shape[0])
            ]

            self._start_t = times[:, :4].float()   # [year, month, day, hour] of each start
            B = in_sfc0.shape[0]
            cb = self.constant_boundary_data[:B]
            base_traj = None  # filled lazily when self.share_base
            # Trend shift: the rollout runs on the state with the offset of its date removed
            # (model frame); in_sfc0 / in_ua0 stay the real initial condition. Same tensors if off.
            in_sfc0_m, in_ua0_m = self._to_model_frame(in_sfc0, in_ua0, start_times, 0)
            if self.trend is not None and world_rank == 0:
                k = list(self.valid_dataset.surface_variables).index('2m_temperature')
                d = (in_sfc0[:, k] - in_sfc0_m[:, k]) * float(self.valid_dataset.surface_std.reshape(-1)[k])
                w = torch.cos(torch.deg2rad(torch.as_tensor(self.params.lat, device=d.device,
                                                            dtype=d.dtype))).reshape(1, -1, 1)
                logging.info(f"trend offset removed at start {start_times[0]}: 2m_temperature area mean "
                             f"{float((d * w).sum() / (w.sum() * d.shape[-1] * d.shape[0])):+.3f} K, "
                             f"max |offset| {float(d.abs().max()):.2f} K")

            for ens_id in my_members:
                nvtx_push("member")
                # Resume support: a member already written by an earlier run is
                # skipped before any GPU work, so an interrupted job can be
                # relaunched with the same --run_num and will only fill gaps.
                # save_prediction only writes samples whose init hour is 00, so
                # a date is complete when every 00UTC sample has its file.
                if not self.overwrite:
                    done = [self._prediction_path(st, ens_id)
                            for st in start_times if st.strftime('%H') == '00']
                    if done and all(os.path.exists(f) for f in done):
                        logging.info(
                            f"rank {world_rank}: skipping existing "
                            f"{os.path.basename(done[0])}")
                        nvtx_pop()
                        continue

                # Seed per (init date, member) so members differ, runs are
                # reproducible, and no two pairs collide.
                seed = 100_000 * (batch_idx + self.seed_offset) + ens_id
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

                out_sfc = np.zeros((B, steps + 1, in_sfc0.shape[1],
                                    in_sfc0.shape[2], in_sfc0.shape[3]), np.float32)
                out_ua = np.zeros((B, steps + 1, in_ua0.shape[1], in_ua0.shape[2],
                                   in_ua0.shape[3], in_ua0.shape[4]), np.float32)
                out_diag = (np.zeros((B, steps + 1, self.num_diagnostic_vars,
                                      in_sfc0.shape[2], in_sfc0.shape[3]), np.float32)
                            if self.params.has_diagnostic else None)

                out_sfc[:, 0] = self.valid_dataset.surface_inv_transform(
                    in_sfc0.cpu()).numpy()
                out_ua[:, 0] = self.valid_dataset.upper_air_inv_transform(
                    in_ua0.cpu()).numpy()

                s_cur, ua_cur = self._fill_land_sst(in_sfc0_m), in_ua0_m   # IC masked too: 2019+ files have real skin T over ocean

                for step in range(steps):
                    nvtx_push("lead_step")
                    if self.share_base:
                        # Deterministic base: roll out once per date, reuse
                        # for every member. The per-member seed above still
                        # governs the postprocess-SI draws below.
                        if base_traj is None:
                            base_traj = self._rollout_base(in_sfc0_m, in_ua0_m, cb, vbc, steps)
                        m_sfc, m_ua, p_diag = (
                            t.to(self.device, non_blocking=True) if t is not None else None
                            for t in base_traj[step])
                    else:
                        with nvtx_range("base_step"):
                            m_sfc, m_ua, p_diag = self._base_step(
                                s_cur, ua_cur, cb, vbc[:, step], step)

                    # m_*: model frame (what is fed back). p_*: real frame (corrected and saved).
                    m_sfc = self._persist_sst(m_sfc, in_sfc0_m)
                    p_sfc, p_ua = self._to_real_frame(m_sfc, m_ua, start_times, step + 1)
                    p_sfc = self._persist_sst(p_sfc, in_sfc0)
                    p_diag = self._diag_to_real_frame(p_diag, start_times, step + 1)
                    # Correct in normalised space, before inv_transform.
                    c_sfc, c_ua, c_diag = self._apply_correction(
                        p_sfc, p_ua, p_diag, step)
                    c_sfc = self._persist_sst(c_sfc, in_sfc0)

                    # Saved output is the corrected field; the trajectory
                    # continues from whichever `--feedback` selects.
                    nvtx_push("d2h_inv_transform")
                    out_sfc[:, step + 1] = self.valid_dataset.surface_inv_transform(
                        c_sfc.cpu()).numpy()
                    out_ua[:, step + 1] = self.valid_dataset.upper_air_inv_transform(
                        c_ua.cpu()).numpy()
                    if out_diag is not None and c_diag is not None:
                        diag_phys = self.valid_dataset.diagnostic_inv_transform(
                            c_diag.cpu()).numpy()
                        for vi, vname in enumerate(self.valid_dataset.diagnostic_variables):
                            if vname in nonneg_vars:
                                diag_phys[:, vi] = np.clip(diag_phys[:, vi], 0.0, None)
                        out_diag[:, step + 1] = diag_phys
                    nvtx_pop()

                    if self.feedback == 'corrected':
                        f_sfc, f_ua = self._to_model_frame(c_sfc, c_ua, start_times, step + 1)
                        s_cur, ua_cur = self._fill_land_sst(f_sfc), f_ua
                    else:
                        s_cur, ua_cur = self._fill_land_sst(m_sfc), m_ua
                    nvtx_pop()  # lead_step

                with nvtx_range("save_prediction"):
                    self.save_prediction(out_sfc, out_ua, start_times,
                                         diagnostic_prediction=out_diag, ens_id=ens_id)
                nvtx_pop()  # member

            logging.info(f"rank {world_rank}: batch {batch_idx} done "
                         f"({time.time() - t0:.0f}s elapsed)")

        # No barrier: every rank writes its own member files and torchrun waits for all of them. With a
        # barrier, the ranks that finished first timed out after NCCL's 10-minute default (train.py opens
        # the process group without a timeout) and aborted a slower rank that was still writing.
        logging.info(f"rank {world_rank}: all its members written in {time.time() - t0:.0f}s")

    # ------------------------------------------------------------------
    # Saving (format matches inference.py / benchmark format_b loader)
    # ------------------------------------------------------------------

    def _prediction_path(self, start_time, ens_id):
        """Output path for one (init date, member), matching save_prediction.

        Kept in sync with the filename built in save_prediction below; both
        depend only on values known before the rollout starts, which is what
        makes the existence check in predict() possible.
        """
        savedir = os.path.join(self.params['experiment_dir'], 'predictions')
        filename = '%s_%s_%dh_%dstep_%s_ens_%s.nc' % (
            self.params.nettype, self.params.run_num,
            self.params['timedelta_hours'], self.params['inference_steps'],
            start_time.strftime('%Y%m%d%H'), ens_id)
        return os.path.join(savedir, filename)

    def save_prediction(self, surface_prediction, upper_air_prediction, start_times,
                        diagnostic_prediction=None, ens_id=None):
        savedir = os.path.join(self.params['experiment_dir'], 'predictions')
        os.makedirs(savedir, exist_ok=True)

        cfg_src = getattr(self.params, 'config_filepath', None)
        if cfg_src and os.path.isfile(cfg_src):
            dst = os.path.join(self.params['experiment_dir'], os.path.basename(cfg_src))
            if not os.path.exists(dst):
                shutil.copy(cfg_src, dst)

        dt_h = self.params['timedelta_hours']
        steps = self.params['inference_steps']

        for sample in range(surface_prediction.shape[0]):
            if start_times[sample].strftime('%H') != '00':
                continue

            # Valid times run from the init time out to init + steps*dt.
            # (inference.py adds a `dt_h * sample` offset here, which is only
            # correct when consecutive samples in a batch are consecutive init
            # times; this script collates one init date at a time.)
            time_range = xr.cftime_range(
                start_times[sample],
                start_times[sample] + timedelta(hours=dt_h * steps),
                freq="%dh" % dt_h, inclusive="both")

            coordinates = {'time': time_range,
                           'level': self.params.levels,
                           'latitude': self.params.lat,
                           'longitude': self.params.lon}

            filename = '%s_%s_%dh_%dstep_%s_ens_%s.nc' % (
                self.params.nettype, self.params.run_num, dt_h, steps,
                start_times[sample].strftime('%Y%m%d%H'), ens_id)

            tag = 'postprocess-SI corrected' if self.pp_model is not None else 'base only'
            dataset = xr.Dataset(
                data_vars=dict(), coords=coordinates,
                attrs=dict(description=(
                    f"Prediction from {self.params.nettype} run {self.params.run_num} "
                    f"({tag}, blend={self.blend}, feedback={self.feedback}, "
                    f"base_latent={self.base_latent}, latent_cond={self.latent_cond}, "
                    f"mc_dropout={self.mc_dropout}, "
                    f"trend_shift={os.path.basename(self.trend.path) if self.trend is not None else 'off'})")))
            dataset["level"].attrs['axis'] = 'Z'
            dataset['latitude'].attrs['axis'] = 'Y'
            dataset['longitude'].attrs['axis'] = 'X'
            dataset["level"].attrs['positive'] = 'down'
            dataset = dataset.cf.guess_coord_axis()

            keep = self.save_vars  # None => write everything

            for idx, var in enumerate(self.valid_dataset.surface_variables):
                if keep is not None and var not in keep:
                    continue
                dataset[var] = xr.DataArray(
                    data=surface_prediction[sample, :, idx],
                    dims=["time", "latitude", "longitude"],
                    coords={'time': time_range,
                            'latitude': dataset.latitude.values,
                            'longitude': dataset.longitude.values})
            for idx, var in enumerate(self.valid_dataset.upper_air_variables):
                if keep is not None and var not in keep:
                    continue
                dataset[var] = xr.DataArray(
                    data=upper_air_prediction[sample, :, idx],
                    dims=["time", "level", "latitude", "longitude"],
                    coords=coordinates)
            if self.params.has_diagnostic and diagnostic_prediction is not None:
                for idx, var in enumerate(self.valid_dataset.diagnostic_variables):
                    if keep is not None and var not in keep:
                        continue
                    dataset[var] = xr.DataArray(
                        data=diagnostic_prediction[sample, :, idx],
                        dims=["time", "latitude", "longitude"],
                        coords={'time': time_range,
                                'latitude': dataset.latitude.values,
                                'longitude': dataset.longitude.values})

            dataset["latitude"] = dataset["latitude"].astype('float32').assign_attrs(
                {'long_name': 'Latitude', 'unit': 'degrees_north'})
            dataset["longitude"] = dataset["longitude"].astype('float32').assign_attrs(
                {'long_name': 'Longitude', 'unit': 'degrees_east'})
            dataset["time"] = dataset["time"].assign_attrs(
                {'long_name': "Forecast Valid Time"})
            dataset["level"] = dataset["level"].astype('float32').assign_attrs(
                {'long_name': 'Level', 'unit': 'hPa'})
            if self.save_levels is not None:
                dataset = dataset.sel(level=self.save_levels)
            dataset = dataset.chunk({'time': 1, "level": 1})
            with nvtx_range("to_netcdf"):
                dataset.to_netcdf(os.path.join(savedir, filename), 'w')
            logging.info(f"saved {filename}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_num', default='pp_si_infer', type=str)
    parser.add_argument('--yaml_config', default='config/exp16_nvidia_v3.yaml', type=str)
    parser.add_argument('--config', default='S2S', type=str)
    parser.add_argument('--run_iter', default=1, type=int)
    parser.add_argument('--local-rank', type=int)
    parser.add_argument('--pp_ckpt', default=None, type=str,
                        help='Trained postprocess-SI checkpoint.')
    parser.add_argument('--base_ckpt', default=None, type=str,
                        help='Full-state base-model checkpoint (encoder + decoder + latent-SI '
                             'UNet), e.g. a rollout_ckpt_*.tar from train_finetune_rollout.py. '
                             'Overrides params.checkpoint_path_finetuned, which otherwise selects '
                             'the base model. Loaded last with strict=False, so its UNet and '
                             'decoder win over checkpoint_path_det.')
    parser.add_argument('--num_members', default=40, type=int,
                        help='Ensemble size; sharded across ranks.')
    parser.add_argument('--inference_steps', default=None, type=int,
                        help='Override params.inference_steps.')
    parser.add_argument('--blend', default=None, type=float,
                        help='Residual weight. Defaults to params.pp_blend. Use the '
                             'best_blend reported by validation.')
    parser.add_argument('--feedback', default='base', choices=('base', 'corrected'),
                        help="Which field continues the rollout. 'base' (default) "
                             "keeps the SI as a pure diagnostic postprocess.")
    parser.add_argument('--fill_land_sst', default='on', choices=('on', 'off'),
                        help="'on' (default) feeds SST over land and skin temperature over ocean "
                             "back as the 270 K mask fill for the next step (as in rollout fine-tuning); 'off' feeds the "
                             "raw model output back (old behaviour). Saved fields are unaffected.")
    parser.add_argument('--fill_vars', default=['skin_temperature'], nargs='+',
                        choices=('skin_temperature', 'sea_surface_temperature'),
                        help="Variables that get the 270 K fill (skin_temperature over ocean, "
                             "sea_surface_temperature over land) when --fill_land_sst is on. "
                             "Default: skin_temperature only.")
    parser.add_argument('--sst_mode', default='predicted', choices=('predicted', 'persistent'),
                        help="'persistent' holds SST at the initial condition for all leads (fed "
                             "back and saved); 'predicted' (default) forecasts it.")
    parser.add_argument('--init_dates', default=None, nargs='+',
                        help='Explicit init dates (YYYY-MM-DD, 00 UTC) instead of the config sel_dates.')
    parser.add_argument('--trend_shift', default=None, type=str,
                        help='Trend file from `python -m utils.trend_shift`. Rolls the model out in its '
                             'training climate and adds the ERA5 trend offset of each valid time back to '
                             'the output. Default: off.')
    parser.add_argument('--seed_offset', default=0, type=int,
                        help='Added to the date index in the per-member seed (100000 * index + member). Set it '
                             'to the position of the first --init_dates entry in a longer list to reproduce '
                             'that run\'s draws when the list is split over several jobs. Default 0.')
    parser.add_argument('--trend_vars', default=None, nargs='+',
                        help='Only shift these variables (default: every variable in the file).')
    parser.add_argument('--trend_date', default='centre', choices=('centre', 'actual'),
                        help="With --trend_shift and a date-conditioned decoder: 'centre' (default) gives the "
                             "decoder the centre year of the training window with the true time of year, "
                             "matching the shifted state; 'actual' gives the true date.")
    parser.add_argument('--time_cond_dim', default=0, type=int,
                        help='Decimal-year decoder conditioning width; must equal the value the '
                             '--base_ckpt was trained with (0 = off, original model).')
    parser.add_argument('--det_ckpt', default=None, type=str,
                        help='Deterministic Pangu checkpoint to load instead of the config\'s '
                             'checkpoint_path_det (e.g. a train_finetune_det_1step.py checkpoint).')
    parser.add_argument('--vae_ckpt', default=None, type=str,
                        help='VAE (c1) checkpoint to load instead of the config\'s checkpoint_path_vae_c1.')
    parser.add_argument('--no_correction', action='store_true',
                        help='Run base-model inference only — the control run to '
                             'compare corrected output against.')
    parser.add_argument('--base_latent', default='si', choices=('si', 'deterministic'),
                        help="'si' (default) samples the latent-space SI in the base "
                             "model. 'deterministic' bypasses it (Pangu latent passed "
                             "through unperturbed) so the postprocess SI is the only "
                             "source of spread — the ablation run.")
    parser.add_argument('--latent_cond', default='sst', choices=('sst', 'off'),
                        help="Conditioning of the latent-space SI UNet. 'sst' "
                             "(default) cross-attends to the VAE encoding of the "
                             "SST component as in training. 'off' zeroes that "
                             "encoding so the latent SI runs without SST "
                             "information — the SST-conditioning ablation. Only "
                             "meaningful with --base_latent si.")
    parser.add_argument('--mc_dropout', default=None, choices=('on', 'off'),
                        help='Force MC dropout in the base model on or off. Default: '
                             "params.infer_mc_dropout for --base_latent si, off for "
                             "--base_latent deterministic.")
    parser.add_argument('--base_temperature', default=None, type=float,
                        help='Override params.base_temperature, the SI sampling temperature '
                             '(the CRPS decoder fine-tune samples the SI at 1.5).')
    parser.add_argument('--years', default=None, type=int, nargs='+',
                        help='Restrict sel_dates to these init years (default: all).')
    parser.add_argument('--max_dates', default=None, type=int,
                        help='Cap the number of init dates (default: all).')
    parser.add_argument('--overwrite', action='store_true',
                        help='Regenerate members whose output file already '
                             'exists. Default is to skip them, so an '
                             'interrupted run can be resumed by relaunching '
                             'with the same --run_num.')
    parser.add_argument('--save_vars', default=None, type=str, nargs='+',
                        help='Only write these variables. All 16 vars is ~1.1 GB '
                             'per member-file, so a full 156-date x 40-member run '
                             'needs ~7 TB. The benchmark scores only '
                             '2m_temperature, geopotential and '
                             'total_precipitation_24hr.')
    parser.add_argument('--save_levels', default=None, type=float, nargs='+',
                        help='Only write these pressure levels (hPa) of the upper-air variables. '
                             'Default: every level.')
    args = parser.parse_args()

    params = YParams(os.path.abspath(args.yaml_config), args.config)
    params['config_filepath'] = os.path.abspath(args.yaml_config)

    params['has_diagnostic'] = bool(
        hasattr(params, 'diagnostic_variables') and len(params.diagnostic_variables) > 0)
    if not hasattr(params, 'num_ensemble_members'):
        params['num_ensemble_members'] = 1
    params['log_to_wandb'] = False

    params['time_cond_dim'] = args.time_cond_dim
    if args.vae_ckpt:
        if not os.path.isfile(args.vae_ckpt):
            raise FileNotFoundError(f"--vae_ckpt not found: {args.vae_ckpt}")
        params['checkpoint_path_vae_c1'] = os.path.abspath(args.vae_ckpt)
    if args.det_ckpt:
        if not os.path.isfile(args.det_ckpt):
            raise FileNotFoundError(f"--det_ckpt not found: {args.det_ckpt}")
        params['checkpoint_path_det'] = os.path.abspath(args.det_ckpt)
    if args.base_ckpt:
        if not os.path.isfile(args.base_ckpt):
            raise FileNotFoundError(f"--base_ckpt not found: {args.base_ckpt}")
        params['checkpoint_path_finetuned'] = os.path.abspath(args.base_ckpt)

    if args.base_temperature is not None:
        params['base_temperature'] = args.base_temperature

    if args.inference_steps is not None:
        params['inference_steps'] = args.inference_steps
    elif 'inference_steps' not in params:
        params['inference_steps'] = 45

    params['world_size'] = int(os.environ.get('WORLD_SIZE', torch.cuda.device_count()))
    if params['world_size'] > 1:
        local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank or 0))
    else:
        world_rank = 0
        local_rank = 0

    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = True
    params['local_rank'] = local_rank
    params['run_num'] = args.run_num

    expDir = os.path.join(params.exp_dir, args.config, args.run_num)
    if world_rank == 0:
        os.makedirs(expDir, exist_ok=True)
        os.makedirs(os.path.join(expDir, 'predictions'), exist_ok=True)
        logging_utils.log_to_file(
            logger_name=None,
            log_filename=os.path.join(expDir, 'inference_postprocess_si.log'))
        logging_utils.log_versions()
        params.log()

    params['experiment_dir'] = os.path.abspath(expDir)
    params['resuming'] = False
    params['run_iter'] = args.run_iter

    blend = args.blend if args.blend is not None else float(
        getattr(params, 'pp_blend', 1.0))

    runner = PostprocessInference(
        params, world_rank,
        pp_ckpt=args.pp_ckpt,
        num_members=args.num_members,
        blend=blend,
        feedback=args.feedback,
        apply_correction=not args.no_correction,
        years=args.years,
        max_dates=args.max_dates,
        save_vars=args.save_vars,
        save_levels=args.save_levels,
        overwrite=args.overwrite,
        base_latent=args.base_latent,
        mc_dropout=(None if args.mc_dropout is None else args.mc_dropout == 'on'),
        latent_cond=args.latent_cond,
        fill_land_sst=(args.fill_land_sst == 'on'),
        fill_vars=tuple(args.fill_vars),
        sst_mode=args.sst_mode,
        init_dates=args.init_dates,
        trend_file=args.trend_shift,
        trend_vars=args.trend_vars,
        trend_date=args.trend_date,
        seed_offset=args.seed_offset,
    )
    runner.predict()
    logging.info('Postprocess-SI inference DONE — rank %d' % world_rank)
