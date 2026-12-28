"""Figures comparing two finished lvm-dap-conf runs of one frame (A = Python reference, B = Rust).

Usage: dap_compare_figures.py DIR_A DIR_B LABEL OUTDIR

Reads DIR/LABEL.dap.fits.gz and DIR/LABEL.model.fits.gz; no fit is rerun. Writes PNG figures, figures.json
(file, group, caption, stats) and line_table.json / line_table.html to OUTDIR. Every number shown is computed here
from the two products.
"""
import html
import json
import os
import re
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402

warnings.simplefilter('ignore')

LINES = {
    '[OII] 3726,3729': ['[OII]_3726.03', '[OII]_3728.82'],
    'Hbeta': ['Hbeta_4861.36'],
    '[OIII] 5007': ['[OIII]_5006.84'],
    'Halpha': ['Halpha_6562.85'],
    '[NII] 6583': ['[NII]_6583.45'],
    '[SII] 6716,6731': ['[SII]_6716.44', '[SII]_6730.82'],
    '[SIII] 9069,9531': ['[SIII]_9068.60', '[SIII]_9530.98'],
}
LINE_Q = [('flux', 'as stored'), ('vel', 'km s$^{-1}$'), ('disp', 'as stored'), ('EW', 'Angstrom')]
STELLAR = [('sys_vel', None, 'velocity (km s$^{-1}$)'), ('disp', 'e_disp', 'dispersion (as stored)'),
           ('Teff', 'e_Teff', 'Teff (K), in place of age'), ('Fe', 'e_Fe', '[Fe/H] (dex)'), ('Av', 'e_Av', 'Av (mag)')]
BEST_HDU = re.compile(r'BEST_ELINES_[BRI]_\d+_C01')


def same(a, b):
    """Per-element bit equality, NaN equal to NaN."""
    return (a == b) | (np.isnan(a) & np.isnan(b))


def max_abs(a, b):
    d = np.abs(b - a)
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0


def load(d, label):
    dap = fits.open(os.path.join(d, f'{label}.dap.fits.gz'))
    pt = dap['PT'].data
    ids = [str(x).strip() for x in pt['id']]
    best = {}
    for h in dap:
        if BEST_HDU.fullmatch(h.name):
            row = {str(x).strip(): i for i, x in enumerate(h.data['id'])}
            take = np.array([row.get(i, -1) for i in ids])
            for n in h.columns.names:
                if n in best or n == 'id':
                    continue
                v = np.asarray(h.data[n])
                if v.dtype.kind not in 'fiu':
                    continue
                out = np.full(len(ids), np.nan)
                ok = take >= 0
                out[ok] = v[take[ok]].astype(float)
                best[n] = out
    rsp = dap['RSP'].data
    row = {str(x).strip(): i for i, x in enumerate(rsp['id'])}
    take = np.array([row.get(i, -1) for i in ids])
    stellar = {}
    for n in rsp.columns.names:
        v = np.asarray(rsp[n])
        if v.dtype.kind in 'fiu':
            out = np.full(len(ids), np.nan)
            ok = take >= 0
            out[ok] = v[take[ok]].astype(float)
            stellar[n] = out
    mod = fits.open(os.path.join(d, f'{label}.model.fits.gz'))
    h0 = mod[0].header
    names = {h0[k]: int(k[4:]) for k in h0 if k.startswith('NAME') and k[4:].isdigit()}
    cube = mod[0].data.astype(float)
    nw = cube.shape[-1]
    wave = h0['CRVAL1'] + h0['CDELT1'] * (np.arange(nw) + 1 - h0['CRPIX1'])
    bad = mod['MASK'].data != 0
    # total model: stellar model_spec plus the BEST gas models of both components (NaN counted as 0)
    model = cube[names['model_spec']].copy()
    for gas in ('gas_model_best_C01', 'gas_model_best_C02'):
        if gas in names:
            model = model + np.nan_to_num(cube[names[gas]])
    return dict(ra=np.asarray(pt['ra'], float), dec=np.asarray(pt['dec'], float), ids=ids, best=best,
                stellar=stellar, obs=cube[names['org_spec']], model=model, wave=wave, bad=bad)


def col(r, key, q):
    v = r['best'].get(f'{q}_{key}_best_C01')
    e = r['best'].get(f'e_{q}_{key}_best_C01')
    n = len(r['ids'])
    return (v if v is not None else np.full(n, np.nan)), (e if e is not None else np.full(n, np.nan))


def map3(path, title, ra, dec, a, b, unit):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    both = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
    vmin, vmax = (np.percentile(both, [2, 98]) if both.size else (0, 1))
    if vmin == vmax:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    d = b - a
    lim = np.nanmax(np.abs(d)) if np.isfinite(d).any() else 0.0
    lim = lim if lim > 0 else 1e-30
    for k, (v, lab, cm, lo, hi) in enumerate([(a, 'Python', 'viridis', vmin, vmax), (b, 'Rust', 'viridis', vmin, vmax),
                                               (d, 'Rust - Python', 'RdBu_r', -lim, lim)]):
        nan = ~np.isfinite(v)
        ax[k].scatter(ra[nan], dec[nan], s=40, facecolors='none', edgecolors='0.8', linewidths=0.6)
        sc = ax[k].scatter(ra[~nan], dec[~nan], c=v[~nan], s=40, cmap=cm, vmin=lo, vmax=hi)
        ax[k].invert_xaxis()
        ax[k].set_xlabel('RA (deg)')
        ax[k].set_ylabel('Dec (deg)')
        ax[k].set_title(lab)
        ax[k].set_aspect(1 / np.cos(np.deg2rad(np.nanmedian(dec))))
        fig.colorbar(sc, ax=ax[k], label=unit, shrink=0.85)
    n_same = int(same(a, b).sum())
    fig.suptitle(f'{title}   identical {n_same}/{len(a)} fibres, max|Rust-Python| = {max_abs(a, b):.3g}')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return dict(identical=n_same, n=len(a), max_abs=max_abs(a, b))


def scatter(path, title, panels):
    fig, ax = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.4), constrained_layout=True, squeeze=False)
    stats = {}
    for k, (name, a, ea, b, eb, unit) in enumerate(panels):
        x = ax[0, k]
        ok = np.isfinite(a) & np.isfinite(b)
        x.errorbar(a[ok], b[ok], xerr=np.where(np.isfinite(ea[ok]), np.abs(ea[ok]), 0) if ea is not None else None,
                   yerr=np.where(np.isfinite(eb[ok]), np.abs(eb[ok]), 0) if eb is not None else None,
                   fmt='o', ms=3, lw=0.6, elinewidth=0.6, alpha=0.8)
        if ok.any():
            lo, hi = min(a[ok].min(), b[ok].min()), max(a[ok].max(), b[ok].max())
            pad = 0.05 * (hi - lo) if hi > lo else 1.0
            x.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k--', lw=0.8, label='1:1')
        n_same = int(same(a, b).sum())
        m = max_abs(a, b)
        stats[name] = dict(n_finite=int(ok.sum()), identical=n_same, max_abs=m)
        x.set_title(name)
        x.set_xlabel(f'Python ({unit})')
        x.set_ylabel(f'Rust ({unit})')
        x.text(0.03, 0.97, f'N={int(ok.sum())}\nidentical={n_same}/{len(a)}\nmax|B-A|={m:.3g}', transform=x.transAxes,
               va='top', fontsize=9, bbox=dict(fc='white', alpha=0.7, lw=0))
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return stats


def log_ratio(num, den):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where((num > 0) & (den > 0), np.log10(num / den), np.nan)


def bpt(path, title, xa, ya, xb, yb):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    xk = np.linspace(-2.0, 0.04, 200)
    xw = np.linspace(-2.0, 0.46, 200)
    for k, (x, y, lab) in enumerate([(xa, ya, 'Python'), (xb, yb, 'Rust')]):
        ok = np.isfinite(x) & np.isfinite(y)
        ax[k].plot(x[ok], y[ok], 'o', ms=3)
        ax[k].plot(xk, 0.61 / (xk - 0.05) + 1.3, 'k-', lw=0.8, label='Kauffmann+03')
        ax[k].plot(xw, 0.61 / (xw - 0.47) + 1.19, 'k--', lw=0.8, label='Kewley+01')
        ax[k].set_xlim(-2, 1)
        ax[k].set_ylim(-1.5, 1.5)
        ax[k].set_xlabel('log [NII]6583/Halpha')
        ax[k].set_ylabel('log [OIII]5007/Hbeta')
        ax[k].set_title(f'{lab} (N={int(ok.sum())})')
        ax[k].legend(fontsize=8, loc='lower left')
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def spectrum(path, title, A, B, i):
    fig, ax = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True, constrained_layout=True)
    w = A['wave']
    oa = np.where(A['bad'][i], np.nan, A['obs'][i])
    ma = np.where(A['bad'][i], np.nan, A['model'][i])
    mb = np.where(B['bad'][i], np.nan, B['model'][i])
    ob = np.where(B['bad'][i], np.nan, B['obs'][i])
    ax[0].plot(w, oa, lw=0.5, color='k', label='observed')
    ax[0].plot(w, ma, lw=0.6, color='C0', label='model Python')
    ax[0].plot(w, mb, lw=0.6, color='C3', ls='--', label='model Rust')
    ax[0].set_ylabel('flux (as stored)')
    fin = oa[np.isfinite(oa)]
    if fin.size:
        lo, hi = np.percentile(fin, [0.5, 99.5])
        ax[0].set_ylim(lo - 0.3 * (hi - lo), hi + 0.6 * (hi - lo))
    ax[0].legend(fontsize=8)
    ax[1].plot(w, oa - ma, lw=0.5, color='C0', label='residual Python')
    ax[1].plot(w, ob - mb, lw=0.5, color='C3', ls='--', label='residual Rust')
    ax[1].plot(w, mb - ma, lw=0.8, color='C2', label='model Rust - model Python')
    rr = (oa - ma)[np.isfinite(oa - ma)]
    if rr.size:
        lo, hi = np.percentile(rr, [0.5, 99.5])
        ax[1].set_ylim(lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
    ax[1].set_xlabel('wavelength (Angstrom)')
    ax[1].set_ylabel('residual')
    ax[1].legend(fontsize=8)
    n_same = int(same(ma, mb).sum())
    fig.suptitle(f'{title}   model identical in {n_same}/{len(w)} pixels, max|Rust-Python| = {max_abs(ma, mb):.3g}')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return dict(identical_pixels=n_same, n_pixels=len(w), max_abs=max_abs(ma, mb))


def main(argv):
    da, db, label, out = argv[1:5]
    os.makedirs(out, exist_ok=True)
    A, B = load(da, label), load(db, label)
    if A['ids'] != B['ids']:
        raise SystemExit('PT fibre ids differ between the two runs')
    ra, dec = A['ra'], A['dec']
    figs, table = [], []

    def add(f, group, caption, stats=None):
        figs.append(dict(file=f, group=group, caption=caption, stats=stats))

    for group, keys in LINES.items():
        for key in keys:
            tag = re.sub(r'[^A-Za-z0-9.]+', '_', key).strip('_')
            panels, row = [], dict(group=group, line=key)
            for q, unit in LINE_Q:
                a, ea = col(A, key, q)
                b, eb = col(B, key, q)
                f = f'map_{tag}_{q}.png'
                st = map3(os.path.join(out, f), f'{label}  {key} {q} (BEST, C01)', ra, dec, a, b, unit)
                add(f, group, f'{key} {q} map of the BEST C01 fit: Python, Rust (same colour scale) and Rust minus '
                              f'Python; grey outlines mark fibres without a value.', st)
                panels.append((q, a, ea, b, eb, unit))
                row[f'max_abs_{q}'] = max_abs(a, b)
            f = f'scatter_{tag}.png'
            st = scatter(os.path.join(out, f), f'{label}  {key} (BEST, C01): Rust against Python', panels)
            add(f, group, f'{key}: Rust against Python for flux, velocity, dispersion and EW, with the error bars '
                          f'of each run and the 1:1 line.', st)
            fa, efa = col(A, key, 'flux')
            fb, _ = col(B, key, 'flux')
            allsame = np.ones(len(fa), bool)
            for q, _u in LINE_Q:
                allsame &= same(col(A, key, q)[0], col(B, key, q)[0])
            fin = np.isfinite(fa)
            sn = fa[fin & (efa > 0)] / efa[fin & (efa > 0)]
            row.update(n_fibres=int((np.isfinite(fa) | np.isfinite(fb)).sum()), identical=int(allsame.sum()),
                       median_flux=float(np.median(fa[fin])) if fin.any() else None,
                       median_sn=float(np.median(sn)) if sn.size else None)
            table.append(row)

    panels = []
    for name, ename, unit in STELLAR:
        a, b = A['stellar'][name], B['stellar'][name]
        ea = A['stellar'][ename] if ename else None
        eb = B['stellar'][ename] if ename else None
        f = f'map_stellar_{name}.png'
        st = map3(os.path.join(out, f), f'{label}  stellar {unit} (RSP)', ra, dec, a, b, unit)
        add(f, 'Stellar', f'Stellar {unit} map from the RSP table: Python, Rust (same colour scale) and Rust minus '
                          f'Python.', st)
        panels.append((name, a, ea, b, eb, unit))
    f = 'scatter_stellar.png'
    st = scatter(os.path.join(out, f), f'{label}  stellar quantities: Rust against Python', panels)
    add(f, 'Stellar', 'Stellar velocity, dispersion, Teff (the DESI stellar templates have no age), [Fe/H] and Av: '
                      'Rust against Python with error bars and the 1:1 line.', st)

    def fl(r, key):
        return col(r, key, 'flux')[0]
    ratios = [('NII_Ha', 'log [NII]6583/Halpha', '[NII]_6583.45', ['Halpha_6562.85']),
              ('OIII_Hb', 'log [OIII]5007/Hbeta', '[OIII]_5006.84', ['Hbeta_4861.36']),
              ('SII_Ha', 'log ([SII]6716+6731)/Halpha', None, ['Halpha_6562.85'])]
    rv = {}
    for tag, title, num, den in ratios:
        res = []
        for r in (A, B):
            n = fl(r, '[SII]_6716.44') + fl(r, '[SII]_6730.82') if num is None else fl(r, num)
            res.append(log_ratio(n, fl(r, den[0])))
        rv[tag] = res
        f = f'map_ratio_{tag}.png'
        st = map3(os.path.join(out, f), f'{label}  {title}', ra, dec, res[0], res[1], 'dex')
        add(f, 'Line ratios', f'{title} map (fibres where both fluxes are positive): Python, Rust and Rust minus '
                              f'Python.', st)
    f = 'bpt.png'
    bpt(os.path.join(out, f), f'{label}  BPT diagram (BEST, C01)', rv['NII_Ha'][0], rv['OIII_Hb'][0], rv['NII_Ha'][1],
        rv['OIII_Hb'][1])
    add(f, 'Line ratios', 'BPT diagram of [OIII]5007/Hbeta against [NII]6583/Halpha for Python and Rust, with the '
                          'Kauffmann et al. (2003) and Kewley et al. (2001) demarcation curves.')

    with np.errstate(all='ignore'):
        med = np.array([np.nanmedian(np.where(A['bad'][i], np.nan, A['obs'][i])) for i in range(len(A['ids']))])
    pos = np.where(np.isfinite(med) & (med > 0))[0]
    for which, i in (('bright', int(pos[np.argmax(med[pos])])), ('faint', int(pos[np.argmin(med[pos])]))):
        f = f'spectrum_{which}.png'
        st = spectrum(os.path.join(out, f), f'{label}  {which} fibre {A["ids"][i]} (median flux {med[i]:.3g})', A, B, i)
        add(f, 'Spectra', f'Observed spectrum of the {which}est fibre with the Python and Rust total models (stellar plus BEST '
                          f'gas, both components; top) and the residuals of both runs and the model difference '
                          f'(bottom); masked pixels removed, y range clipped to the 0.5-99.5 percentiles.', st)

    with open(os.path.join(out, 'figures.json'), 'w') as fh:
        json.dump(dict(label=label, figures=figs), fh, indent=1)
    with open(os.path.join(out, 'line_table.json'), 'w') as fh:
        json.dump(table, fh, indent=1)
    e = html.escape
    fmt = (lambda v: '' if v is None else f'{v:.4g}')
    rows = ''.join(f"<tr><td>{e(r['line'])}</td><td>{r['n_fibres']}</td><td>{r['identical']}</td>"
                   f"<td>{fmt(r['max_abs_flux'])}</td><td>{fmt(r['max_abs_vel'])}</td><td>{fmt(r['max_abs_disp'])}</td>"
                   f"<td>{fmt(r['max_abs_EW'])}</td><td>{fmt(r['median_flux'])}</td><td>{fmt(r['median_sn'])}</td></tr>"
                   for r in table)
    with open(os.path.join(out, 'line_table.html'), 'w') as fh:
        fh.write('<table><tr><th>Line</th><th>Fibres</th><th>Identical (flux, vel, disp, EW)</th><th>max|d flux|</th>'
                 '<th>max|d vel|</th><th>max|d disp|</th><th>max|d EW|</th><th>Median flux</th><th>Median S/N</th></tr>'
                 f'{rows}</table>')
    print(f'{len(figs)} figures, {len(table)} lines -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
