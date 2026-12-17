"""Plot the curves that train_finetune_rollout.py writes into a run directory.

    <run_dir>/train_loss.csv     one row per iteration: iter, epoch, rollout_steps, loss (CRPS loss
                                 averaged over the rollout steps, mean over GPUs), its parts, lr, ...
    <run_dir>/valid_metrics.csv  one row per validation x variable x lead day: CRPS (vs ERA5, standardised
                                 units), its skill / spread parts, SSR, n_ic; plus SST bias rows (K)

Writes <run_dir>/loss_curve.png. The trainer calls plot_crps_finetune() every --plot_every iterations
and after each validation; it also runs on its own:

    python utils/plot_crps_finetune.py HPC_scripts/results/<config>/rollout_finetune_<run_num>
"""

import csv
import os
import sys

import numpy as np

TRAIN_CSV = 'train_loss.csv'
VALID_CSV = 'valid_metrics.csv'

# Static light-mode figure. Training: categorical slot 1 (blue). Lead days are ordered, so they use an
# ordinal one-hue ramp (blue steps 250 -> 700 of the reference palette; on light, start no lighter
# than step 250). Text and grid in neutral inks.
_BLUE = '#257de0'
_LEAD_RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0e3d7e']
_TEXT, _TEXT2, _GRID, _REF = '#191919', '#666666', '#e6e6e6', '#9c9c9c'
_VARS = [('t2m', 'T2m'), ('z500', 'Z500'), ('precip', 'Precip (24 h)')]


def _read_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def _running_mean(y, window):
    c = np.cumsum(np.insert(y, 0, 0.0))
    n = np.arange(1, len(y) + 1)
    lo = np.maximum(n - window, 0)
    return (c[n] - c[lo]) / (n - lo)


def _style(a):
    a.grid(True, color=_GRID, lw=0.6)
    a.set_axisbelow(True)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        a.spines[sp].set_color('#bdbdbd')
    a.tick_params(colors=_TEXT2, labelsize=8)


def plot_crps_finetune(run_dir, out_name='loss_curve.png', window=None, title=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tr = _read_rows(os.path.join(run_dir, TRAIN_CSV))
    va = _read_rows(os.path.join(run_dir, VALID_CSV))
    if not tr and not va:
        return None

    fig = plt.figure(figsize=(13, 11), dpi=130)
    fig.patch.set_facecolor('white')
    outer = fig.add_gridspec(3, 1, height_ratios=[2.05, 1.0, 1.0], hspace=0.42)
    top = outer[0].subgridspec(2, 1, height_ratios=[1.5, 0.55], hspace=0.28)
    gs = outer[1:].subgridspec(2, 4, hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(top[0])
    axs = fig.add_subplot(top[1], sharex=ax)
    if title is None:
        title = os.path.basename(os.path.normpath(run_dir))
    fig.suptitle(title, x=0.01, ha='left', color=_TEXT, fontsize=12, fontweight='bold')

    # -- training loss and rollout horizon --------------------------------------------------------
    xmax = 1
    if tr:
        it = np.array([_f(r['iter']) for r in tr])
        loss = np.array([_f(r['loss']) for r in tr])
        steps = np.array([_f(r['rollout_steps']) for r in tr])
        ok = np.isfinite(loss)
        n_bad = int((~ok).sum())
        it_ok, loss_ok = it[ok], loss[ok]
        if len(it_ok):
            if window is None:
                window = int(min(200, max(10, len(it_ok) // 30)))
            smooth = _running_mean(loss_ok, window)
            ax.plot(it_ok, loss_ok, color=_BLUE, alpha=0.2, lw=0.6, zorder=1)
            ax.plot(it_ok, smooth, color=_BLUE, lw=2.0, zorder=3)
            lo, hi = np.nanpercentile(loss_ok, 1), np.nanpercentile(loss_ok, 99)
            lo, hi = min(lo, smooth.min()), max(hi, smooth.max())
            pad = 0.05 * (hi - lo) if hi > lo else 0.05 * abs(hi) + 1e-12
            ax.set_ylim(lo - pad, hi + pad)
            sub = (f'Training CRPS loss (averaged over the rollout steps, mean over GPUs): each iteration '
                   f'(faint) and mean of the last {window} (bold). Last iter {int(it_ok[-1])}: {smooth[-1]:.4g}.\n'
                   f'The loss grows with the rollout horizon (later steps are harder), so compare it within '
                   f'one horizon. y-axis clipped to the 1st-99th percentile.')
            if n_bad:
                sub += f' {n_bad} non-finite iteration(s) left out.'
            ax.set_title(sub, color=_TEXT2, fontsize=8.5, loc='left')
        axs.step(it, steps, where='post', color=_TEXT2, lw=1.5)
        axs.set_ylim(0, max(2, np.nanmax(steps)) + 1)
        axs.set_title(f'Rollout steps (days) per training sample. Now: {int(steps[-1])}',
                      color=_TEXT2, fontsize=8.5, loc='left')
        xmax = max(xmax, it[-1])
    ax.set_ylabel('CRPS loss', color=_TEXT2)
    axs.set_ylabel('steps', color=_TEXT2)
    axs.set_xlabel('iteration', color=_TEXT2)
    plt.setp(ax.get_xticklabels(), visible=False)

    # -- validation: CRPS change vs the first validation, SSR, SST bias, per lead day -------------
    leads = sorted({int(_f(r['lead_day'])) for r in va}) if va else []
    color = {d: _LEAD_RAMP[min(len(_LEAD_RAMP) - 1, round(i * (len(_LEAD_RAMP) - 1) / max(1, len(leads) - 1)))]
             for i, d in enumerate(leads)}
    if va:
        xmax = max(xmax, max(_f(r['iter']) for r in va))

    def series(var, col, lead):
        pts = sorted((_f(r['iter']), _f(r[col])) for r in va
                     if r['var'] == var and int(_f(r['lead_day'])) == lead and np.isfinite(_f(r[col])))
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    line_kw = dict(lw=2.0, marker='o', ms=4.5, markeredgecolor='white', markeredgewidth=1.0)
    n_ic = next((int(_f(r['n_ic'])) for r in va if np.isfinite(_f(r.get('n_ic')))), None) if va else None
    n_ens = next((int(_f(r['n_ens'])) for r in va if np.isfinite(_f(r.get('n_ens')))), None) if va else None
    for j, (var, name) in enumerate(_VARS):
        a1 = fig.add_subplot(gs[0, j])
        a2 = fig.add_subplot(gs[1, j], sharex=a1)
        for d in leads:
            x, y = series(var, 'crps', d)
            if len(x):
                a1.plot(x, 100 * (y - y[0]) / y[0], color=color[d], **line_kw)
            x, y = series(var, 'ssr', d)
            if len(x):
                a2.plot(x, y, color=color[d], **line_kw)
        a1.axhline(0, color=_REF, lw=1.0, ls='--', zorder=0)
        a2.axhline(1, color=_REF, lw=1.0, ls='--', zorder=0)
        a1.set_title(f'{name}: CRPS change vs first validation (%)', color=_TEXT2, fontsize=8.5, loc='left')
        a2.set_title(f'{name}: spread-skill ratio (1 = calibrated)', color=_TEXT2, fontsize=8.5, loc='left')
        a2.set_xlabel('iteration', color=_TEXT2)
        for a in (a1, a2):
            _style(a)
            a.set_xlim(-0.01 * xmax, xmax * 1.02 + 1)
    a3 = fig.add_subplot(gs[0, 3])
    for d in leads:
        x, y = series('sst', 'sst_bias_K', d)
        if len(x):
            a3.plot(x, y, color=color[d], **line_kw)
    a3.axhline(0, color=_REF, lw=1.0, ls='--', zorder=0)
    a3.set_title('SST bias of the ensemble mean (K, ocean)', color=_TEXT2, fontsize=8.5, loc='left')
    a3.set_xlabel('iteration', color=_TEXT2)
    _style(a3)
    a3.set_xlim(-0.01 * xmax, xmax * 1.02 + 1)

    # legend + notes in the free slot
    al = fig.add_subplot(gs[1, 3])
    al.axis('off')
    if leads:
        handles = [Line2D([], [], color=color[d], **line_kw) for d in leads]
        al.legend(handles, [f'lead {d} d' for d in leads], loc='upper left', frameon=False,
                  fontsize=8.5, labelcolor=_TEXT, title='Validation lead', title_fontsize=8.5)
        note = (f'Validation: {n_ic or "?"} ICs x {n_ens or "?"} members, fixed noise\n'
                'draws, scored against ERA5 in standardised\nunits. Same ICs every time.')
    else:
        note = 'No validation yet.'
    al.text(0.0, 0.0, note, transform=al.transAxes, fontsize=8, color=_TEXT2, va='bottom')

    for a in (ax, axs):
        _style(a)
        a.set_xlim(-0.01 * xmax, xmax * 1.02 + 1)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.92, bottom=0.06)

    out = os.path.join(run_dir, out_name)
    tmp = out + '.tmp.png'
    fig.savefig(tmp, facecolor='white')
    plt.close(fig)
    os.replace(tmp, out)
    return out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(plot_crps_finetune(sys.argv[1], window=int(sys.argv[2]) if len(sys.argv) > 2 else None)
          or 'nothing to plot yet')
