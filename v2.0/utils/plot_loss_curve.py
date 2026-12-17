"""Plot the loss curves that train_diffusion.py writes into a run directory.

    <run_dir>/train_loss.csv   one row per iteration: iter, epoch, loss, lr, grad_scale, overflow, ...
    <run_dir>/valid_loss.csv   one row per validation: iter, epoch, valid_loss, n_batches (= samples,
                               summed over GPUs)

Writes <run_dir>/loss_curve.png. The trainer calls plot_loss_curve() every --plot_every iterations;
it also runs on its own, e.g. while a run is going:

    python utils/plot_loss_curve.py HPC_scripts/results/S2S_SI_DET1STEP/<run_num>

The per-iteration SI loss is noisy (random interpolation time and noise draw per sample), so it
is drawn faint with its running mean on top. Iterations whose fp16 step overflowed (inf/NaN loss,
skipped by the GradScaler) are left out.
"""

import csv
import math
import os
import sys

import numpy as np

TRAIN_CSV = 'train_loss.csv'
VALID_CSV = 'valid_loss.csv'

# Static light-mode figure: categorical slots 1 (blue) and 2 (orange) of the reference palette,
# text and grid in neutral inks.
_BLUE, _ORANGE = '#257de0', '#f47230'
_TEXT, _TEXT2, _GRID = '#191919', '#666666', '#e6e6e6'


def _read_csv(path):
    if not os.path.isfile(path):
        return {}
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for key in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[key]))
            except (TypeError, ValueError):
                vals.append(float('nan'))
        out[key] = np.asarray(vals)
    return out


def _running_mean(y, window):
    """Trailing mean over the last `window` points (fewer at the start)."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    n = np.arange(1, len(y) + 1)
    lo = np.maximum(n - window, 0)
    return (c[n] - c[lo]) / (n - lo)


def plot_loss_curve(run_dir, out_name='loss_curve.png', window=None, title=None):
    """Draw train (raw + running mean) and validation loss against iteration. Returns the
    PNG path, or None if there is nothing to plot yet."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tr = _read_csv(os.path.join(run_dir, TRAIN_CSV))
    va = _read_csv(os.path.join(run_dir, VALID_CSV))
    if not tr or len(tr.get('iter', [])) == 0:
        return None

    it, loss = tr['iter'], tr['loss']
    ok = np.isfinite(loss)
    it, loss = it[ok], loss[ok]
    if len(it) == 0:
        return None
    if window is None:
        window = int(min(500, max(20, len(it) // 50)))
    smooth = _running_mean(loss, window)

    has_val = bool(va) and len(va.get('iter', [])) > 0 and np.isfinite(va['valid_loss']).any()
    if has_val:
        fig, (ax, axv) = plt.subplots(2, 1, figsize=(9, 7.2), dpi=150, sharex=True,
                                      gridspec_kw={'height_ratios': [1.6, 1.0], 'hspace': 0.3})
    else:
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
        axv = None
    fig.patch.set_facecolor('white')

    skipped = ~np.isfinite(tr['loss'])
    if 'overflow' in tr:
        skipped |= tr['overflow'] > 0
    n_over = int(skipped.sum())
    if title is None:
        title = os.path.basename(os.path.normpath(run_dir))
    fig.suptitle(title, x=0.01, ha='left', color=_TEXT, fontsize=12, fontweight='bold')

    # -- training: every iteration (faint) and its running mean ------------------------------
    ax.plot(it, loss, color=_BLUE, alpha=0.18, lw=0.6, zorder=1)
    ax.plot(it, smooth, color=_BLUE, lw=2.0, zorder=3)
    # The per-iteration SI loss has a long upper tail (random t and noise per sample): clip the
    # axis to the 1st-99th percentile so the running mean is readable.
    lo, hi = np.nanpercentile(loss, 1), np.nanpercentile(loss, 99)
    lo, hi = min(lo, np.nanmin(smooth)), max(hi, np.nanmax(smooth))
    pad = 0.04 * (hi - lo) if hi > lo else 0.05 * abs(hi) + 1e-12
    ax.set_ylim(lo - pad, hi + pad)
    sub = (f'Training loss, mean over GPUs: each iteration (faint) and mean of the last {window} '
           f'(bold). Last iter {int(it[-1])}: mean {smooth[-1]:.4g}')
    if n_over:
        sub += f'\n{n_over} iteration{"s" if n_over > 1 else ""} with fp16 overflow (optimizer step skipped). '
    else:
        sub += '\n'
    sub += 'y-axis clipped to the 1st-99th percentile of per-iteration values.'
    ax.set_title(sub, color=_TEXT2, fontsize=8.5, loc='left')
    ax.set_ylabel('SI loss', color=_TEXT2)

    # -- validation: fixed samples and draws, so changes are the model's ----------------------
    if axv is not None:
        vok = np.isfinite(va['valid_loss'])
        vi, vl = va['iter'][vok], va['valid_loss'][vok]
        start = vl[vi == 0][0] if (vi == 0).any() else None
        axv.plot(vi, vl, color=_ORANGE, lw=2.0, marker='o', ms=5, markeredgecolor='white',
                 markeredgewidth=1.2, zorder=4)
        n_val = int(va['n_batches'][vok][-1]) if 'n_batches' in va else None
        which = f'first {n_val} S2S init dates (Mon/Thu, Jan-Apr, from 2019)' if n_val else 'S2S init dates'
        vt = (f'Validation loss: {which}, fixed noise draws. '
              f'Last iter {int(vi[-1])}: {vl[-1]:.4g}')
        if start is not None:
            axv.axhline(start, color='#9c9c9c', lw=1.0, ls='--', zorder=2)
            axv.annotate('iteration 0: original SI on the new backbone', xy=(1.0, start),
                         xycoords=('axes fraction', 'data'), xytext=(-4, 4), textcoords='offset points',
                         ha='right', va='bottom', fontsize=8, color=_TEXT2)
            vt += f' ({100 * (vl[-1] - start) / start:+.2f}% vs iteration 0)'
        axv.set_title(vt, color=_TEXT2, fontsize=8.5, loc='left')
        vlo, vhi = vl.min(), vl.max()
        vpad = 0.15 * (vhi - vlo) if vhi > vlo else 0.01 * abs(vhi) + 1e-12
        axv.set_ylim(vlo - vpad, vhi + 2 * vpad)
        axv.set_ylabel('SI loss', color=_TEXT2)

    axes = [ax] + ([axv] if axv is not None else [])
    axes[-1].set_xlabel('iteration', color=_TEXT2)
    xmax = max(it[-1], va['iter'].max() if has_val else 0)
    for a in axes:
        a.set_xlim(0, xmax * 1.01 + 1)
        a.grid(True, color=_GRID, lw=0.6)
        a.set_axisbelow(True)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            a.spines[sp].set_color('#bdbdbd')
        a.tick_params(colors=_TEXT2, labelsize=8.5)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88 if axv is None else 0.9, bottom=0.08)

    out = os.path.join(run_dir, out_name)
    tmp = out + '.tmp.png'
    fig.savefig(tmp, facecolor='white')
    plt.close(fig)
    os.replace(tmp, out)            # never leave a half-written PNG behind
    return out


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = plot_loss_curve(sys.argv[1], window=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(path or 'no train_loss.csv rows yet')
