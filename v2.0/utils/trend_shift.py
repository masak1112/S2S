"""Trend shift: run the model in the climate it was trained on.

The model has no notion of the year, so in a rollout it relaxes towards its 1979-2018 training
climate and the forecast gradually loses the warming of the start year. Instead of correcting
that lead by lead, the warming is kept outside the model:

    model-frame state  = real state  - offset(valid time)      (before the rollout)
    real forecast      = model state + offset(valid time)      (at every lead)

    offset(t) = slope(calendar day of t) * (time of t in years from the middle of the training window)

`slope` is the linear ERA5 trend over the training years at every grid point, for every model
output variable (surface, upper air on the model levels, diagnostics), estimated separately for
each calendar month (00 UTC fields only, 3-month running window) and interpolated linearly in
time between month centres. The line through each month's yearly values passes through the
training-period mean at the middle of the window, so a state minus its offset sits in the
training climate. Nothing here is fitted to forecasts. Diagnostic variables (precipitation,
OLR) are output only: their offset is added to the model output and nothing is removed first.

Build the trend file (CPU only, reads one 00 UTC file per training day):
    cd v2.0 && python -m utils.trend_shift --yaml_config config/<cfg>.yaml --config S2S \
        --out <path>/era5_trend_1979-2018.nc

Use it:  inference_postprocess_si.py --trend_shift <path>/era5_trend_1979-2018.nc
"""
import argparse
import calendar
import datetime as dt
import os

import numpy as np

# variables that cannot go below zero in physical units; clamped after the offset is removed
NON_NEGATIVE = ('specific_humidity', 'volumetric_soil_water_layer_1',
                'total_precipitation_24hr', 'total_precipitation_6hr')


# --------------------------------------------------------------------------------------------
# Building the trend file
# --------------------------------------------------------------------------------------------

def _monthly_means_one_year(task):
    """Monthly means of the `hour` UTC fields of one year: [12, n_fields, lat, lon] float32."""
    year, data_dir, names, hour, step_hours = task
    import h5py
    acc, cnt = None, np.zeros(12)
    day = dt.date(year, 1, 1)
    while day.year == year:
        idx = (day.timetuple().tm_yday - 1) * (24 // step_hours) + hour // step_hours
        with h5py.File(os.path.join(data_dir, f'{year}_{idx:04d}.h5'), 'r') as f:
            g = f['input']
            if acc is None:
                acc = np.zeros((12, len(names)) + g[names[0]].shape, np.float64)
            for k, n in enumerate(names):
                acc[day.month - 1, k] += g[n][:]
        cnt[day.month - 1] += 1
        day += dt.timedelta(days=1)
    return year, (acc / cnt[:, None, None, None]).astype(np.float32)


def build(yaml_config, config, out, year_start, year_end, hour=0, workers=16, window=3, append=False):
    """Least-squares slope per calendar month over year_start..year_end (inclusive).

    Covers every model output: surface (with land and ocean) variables, upper-air variables on
    the model levels, and the diagnostic variables. append=True adds the variables that an
    existing file built with the same settings does not have yet; nothing in it is recomputed.
    """
    from multiprocessing import Pool
    import xarray as xr
    from utils.YParams import YParams

    params = YParams(os.path.abspath(yaml_config), config)
    surface = (list(params.surface_variables) + list(getattr(params, 'land_variables', []) or [])
               + list(getattr(params, 'ocean_variables', []) or [])
               + list(getattr(params, 'diagnostic_variables', []) or []))
    surface = list(dict.fromkeys(surface))      # 2-D fields, each once
    upper, levels = list(params.upper_air_variables), [int(l) for l in params.levels]
    if append:
        with xr.open_dataset(out) as old:
            settings = tuple(int(old.attrs[k]) for k in ('year_start', 'year_end', 'hour_utc', 'month_window'))
            if settings != (year_start, year_end, hour, window):
                raise SystemExit(f'{out} was built with (year_start, year_end, hour, window) = {settings}, '
                                 f'not {(year_start, year_end, hour, window)}; not appending')
            have = set(old.data_vars)
        surface = [v for v in surface if v not in have]
        upper = [v for v in upper if v not in have]
        if not surface and not upper:
            print(f'{out} already has every variable; nothing to add')
            return
        print('adding to', out, ':', surface + upper)
    names = surface + [f'{v}_{l}.0' for v in upper for l in levels]
    years = list(range(year_start, year_end + 1))
    centre = float(np.mean(years))
    sxx = float(np.sum((np.array(years) - centre) ** 2))
    tasks = [(y, params.data_dir, names, hour, int(params.data_timedelta_hours)) for y in years]
    print(f'{len(names)} fields, years {year_start}-{year_end} (centre {centre}), {hour:02d} UTC, {workers} workers')

    slope = mean = None
    with Pool(workers) as pool:
        for n_done, (year, m) in enumerate(pool.imap_unordered(_monthly_means_one_year, tasks), 1):
            if slope is None:
                slope, mean = np.zeros(m.shape, np.float64), np.zeros(m.shape, np.float64)
            slope += (year - centre) * m
            mean += m / len(years)
            print(f'  {year} done ({n_done}/{len(years)})', flush=True)
    slope /= sxx

    # masked cells (SST over land, land fields over ocean) are NaN in the data: no offset there
    masked = ~np.isfinite(slope)
    assert (masked.all(0) == masked.any(0)).all(), 'the NaN mask changes with the month'
    slope[masked] = 0.0
    if window > 1:   # running mean over calendar months, circular
        half = window // 2
        slope = np.mean([np.roll(slope, s, axis=0) for s in range(-half, half + 1)], axis=0)

    lat, lon = np.asarray(params.lat, np.float32), np.asarray(params.lon, np.float32)
    coords = dict(month=np.arange(1, 13), level=np.asarray(levels, np.float32), latitude=lat, longitude=lon)
    ds = xr.Dataset(coords=coords, attrs=dict(
        description='Linear ERA5 trend per calendar month, units of each variable per year. '
                    'offset(t) = slope(calendar day) * (decimal year of t - centre_year - 0.5).',
        centre_year=centre, year_start=year_start, year_end=year_end, hour_utc=hour,
        month_window=window, data_dir=str(params.data_dir)))
    n_s, n_l = len(surface), len(levels)
    for k, v in enumerate(surface):
        ds[v] = (('month', 'latitude', 'longitude'), slope[:, k].astype(np.float32))
        ds[v + '_mean'] = (('month', 'latitude', 'longitude'), mean[:, k].astype(np.float32))
    for i, v in enumerate(upper):
        sl = slice(n_s + i * n_l, n_s + (i + 1) * n_l)
        ds[v] = (('month', 'level', 'latitude', 'longitude'), slope[:, sl].astype(np.float32))
        ds[v + '_mean'] = (('month', 'level', 'latitude', 'longitude'), mean[:, sl].astype(np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ds.to_netcdf(out, mode='a' if append else 'w')
    print('added to' if append else 'wrote', out)


# --------------------------------------------------------------------------------------------
# Using it in a rollout
# --------------------------------------------------------------------------------------------

def month_weights(t):
    """Linear interpolation between month centres: ((i0, w0), (i1, w1)), month indices 0..11."""
    x = (t.month - 1) + (t.day - 0.5) / calendar.monthrange(t.year, t.month)[1] - 0.5
    i0 = int(np.floor(x))
    w1 = float(x - i0)
    return (i0 % 12, 1.0 - w1), ((i0 + 1) % 12, w1)


def years_from_centre(t, centre_year):
    """Time of `t` in years from the middle of the trend window, continuous through New Year.

    centre_year is the mean of the window's year labels (1998.5 for 1979-2018), i.e. the middle
    of the window is the decimal year centre_year + 0.5.
    """
    n_days = 366 if calendar.isleap(t.year) else 365
    return t.year + (t.timetuple().tm_yday - 0.5) / n_days - (centre_year + 0.5)


class TrendShift:
    """Offsets in the model's normalised units for a dataset's surface / upper-air / diagnostic layout.

    Surface and upper-air fields are the model state: the offset is removed before the rollout
    (to_model) and added back to its output (to_real). Diagnostic fields are output only: the
    offset is added to what the model produces (diag_to_real).
    """

    def __init__(self, path, dataset, levels, device, variables=None):
        import torch
        import xarray as xr
        self.torch = torch
        self.path = path
        ds = xr.open_dataset(path)
        self.centre_year = float(ds.attrs['centre_year'])
        sfc_vars, ua_vars = list(dataset.surface_variables), list(dataset.upper_air_variables)
        keep = set(variables) if variables else None
        self.used, self.skipped = [], []

        def take(v):
            ok = v in ds and (keep is None or v in keep)
            (self.used if ok else self.skipped).append(v)
            return ok

        H, W = ds.sizes['latitude'], ds.sizes['longitude']
        sfc = np.zeros((12, len(sfc_vars), H, W), np.float32)
        for k, v in enumerate(sfc_vars):
            if take(v):
                sfc[:, k] = ds[v].values
        ua = np.zeros((12, len(ua_vars), len(levels), H, W), np.float32)
        for k, v in enumerate(ua_vars):
            if take(v):
                ua[:, k] = ds[v].sel(level=[float(l) for l in levels]).values
        diag_vars = list(getattr(dataset, 'diagnostic_variables', []) or [])
        diag = np.zeros((12, len(diag_vars), H, W), np.float32)
        for k, v in enumerate(diag_vars):
            if take(v):
                diag[:, k] = ds[v].values
        ds.close()

        self.diag, self.diag_floor = None, []
        if diag_vars:
            d_mean, d_std = dataset.diagnostic_mean.reshape(-1), dataset.diagnostic_std.reshape(-1)
            self.diag = torch.from_numpy(diag / d_std.reshape(1, -1, 1, 1).numpy()).to(device)   # [12, C, H, W]
            self.diag_floor = [(k, float(-d_mean[k] / d_std[k]))
                               for k, v in enumerate(diag_vars) if v in NON_NEGATIVE and v in self.used]

        s_std = dataset.surface_std.reshape(1, -1, 1, 1).numpy()
        u_std = dataset.upper_air_std.reshape(1, len(ua_vars), -1, 1, 1).numpy()
        self.sfc = torch.from_numpy(sfc / s_std).to(device)       # [12, C, H, W], normalised units per year
        self.ua = torch.from_numpy(ua / u_std).to(device)         # [12, C, L, H, W]

        # physical zero in normalised units, for the variables that cannot be negative
        s_mean = dataset.surface_mean.reshape(-1)
        u_mean = dataset.upper_air_mean.reshape(len(ua_vars), -1)
        self.sfc_floor = [(k, float(-s_mean[k] / dataset.surface_std.reshape(-1)[k]))
                          for k, v in enumerate(sfc_vars) if v in NON_NEGATIVE and v in self.used]
        self.ua_floor = [(k, (-u_mean[k] / dataset.upper_air_std.reshape(len(ua_vars), -1)[k])
                          .reshape(-1, 1, 1).to(device))
                         for k, v in enumerate(ua_vars) if v in NON_NEGATIVE and v in self.used]

    def offset(self, times):
        """times: list of datetimes (one per sample). Returns (sfc [B,C,H,W], ua [B,C,L,H,W])."""
        sfc, ua = [], []
        for t in times:
            (i0, w0), (i1, w1) = month_weights(t)
            years = years_from_centre(t, self.centre_year)
            sfc.append((w0 * self.sfc[i0] + w1 * self.sfc[i1]) * years)
            ua.append((w0 * self.ua[i0] + w1 * self.ua[i1]) * years)
        return self.torch.stack(sfc), self.torch.stack(ua)

    def to_model(self, sfc, ua, times):
        """Real state -> training-climate frame (offset removed, non-negative variables clamped)."""
        o_sfc, o_ua = self.offset(times)
        sfc, ua = sfc - o_sfc.to(sfc.dtype), ua - o_ua.to(ua.dtype)
        for k, floor in self.sfc_floor:
            sfc[:, k] = sfc[:, k].clamp(min=floor)
        for k, floor in self.ua_floor:
            ua[:, k] = self.torch.maximum(ua[:, k], floor.to(ua.dtype))
        return sfc, ua

    def to_real(self, sfc, ua, times):
        """Training-climate frame -> real state (offset of the valid time added back)."""
        o_sfc, o_ua = self.offset(times)
        return sfc + o_sfc.to(sfc.dtype), ua + o_ua.to(ua.dtype)

    def diag_to_real(self, diag, times):
        """Diagnostic output of the model [B,C,H,W] -> real frame (offset of the valid time added)."""
        if diag is None or self.diag is None:
            return diag
        off = []
        for t in times:
            (i0, w0), (i1, w1) = month_weights(t)
            off.append((w0 * self.diag[i0] + w1 * self.diag[i1]) * years_from_centre(t, self.centre_year))
        diag = diag + self.torch.stack(off).to(diag.device, diag.dtype)
        for k, floor in self.diag_floor:
            diag[:, k] = diag[:, k].clamp(min=floor)
        return diag


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--yaml_config', required=True)
    ap.add_argument('--config', default='S2S')
    ap.add_argument('--out', required=True)
    ap.add_argument('--year_start', type=int, default=1979)
    ap.add_argument('--year_end', type=int, default=2018, help='last year used (inclusive)')
    ap.add_argument('--hour', type=int, default=0, help='UTC hour of the fields (the model state hour)')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--window', type=int, default=3, help='running mean over calendar months (odd; 1 = none)')
    ap.add_argument('--append', action='store_true',
                    help='add the variables missing from an existing --out (same settings); nothing in it is recomputed')
    a = ap.parse_args()
    if os.path.exists(a.out) and not a.append:
        raise SystemExit(f'{a.out} exists; choose another --out, or --append to add missing variables')
    if a.append and not os.path.exists(a.out):
        raise SystemExit(f'--append: {a.out} does not exist')
    build(a.yaml_config, a.config, a.out, a.year_start, a.year_end, a.hour, a.workers, a.window, a.append)
