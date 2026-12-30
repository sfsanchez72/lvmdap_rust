"""IC 1613 (exposure 3489, Rust-binned frame): Local Volume star cleaning, guess (Python fac00ed) vs template (3.2.0).

Inputs: the Rust 3.2.1 runs `guess` and `template` (same YAML and seed as the Python control run, so both share the
same first pass) and the Python runs `control` (fac00ed, guess) and `control2` (ab624ab, template fit).
Writes the counts, the per-aperture agreement and the figure to analysis/lvstar_3489_results/.

usage: python lvstar_3489_compare.py RUST_DIR PYTHON_DIR INPUT_FRAME OUT_DIR
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

LABEL = 'dap-rsp342-sn5-00003489'


def load(path):
    """PT flags, the guess fraction, Halpha and Hbeta NP fluxes and the cleaned spectra of one run."""
    dap = fits.open(path / f'{LABEL}.dap.fits.gz')
    pt = dap['PT'].data
    out = {name: np.asarray(pt[name]) for name in ('id', 'fiberid', 'ra', 'dec', 'gaia_mw_star', 'cleaned',
                                                   'gaia_clean_warning', 'gaia_frac')}
    for line, band in (('Halpha_6562.85', 'R'), ('Hbeta_4861.36', 'B')):
        for ext in dap:
            if ext.name.startswith(f'NP_ELINES_{band}_') and ext.name.endswith('_C01') \
                    and f'flux_{line}_C01' in ext.columns.names:
                out[line] = np.asarray(ext.data[f'flux_{line}_C01'], float)
                break
    out['method'] = np.asarray(pt['gaia_clean_method']) if 'gaia_clean_method' in pt.columns.names else None
    out['mwerr'] = next((ext.header.get('MWERR') for ext in dap if 'MWERR' in ext.header), None)
    clean = fits.open(path / f'{LABEL}.clean.fits.gz')
    out['clean'] = np.asarray(clean['FLUX'].data, float)
    out['wave'] = np.asarray(clean['WAVE'].data, float)
    out['clean_id'] = np.asarray(clean['SLITMAP'].data['fiberid'])
    return out


def counts(r):
    star = r['gaia_mw_star'].astype(bool)
    cleaned = r['cleaned'].astype(bool)
    warn = r['gaia_clean_warning'] != 0
    faint = star & ~cleaned & ~warn
    fallback = int((r['method'] == 2).sum()) if r['method'] is not None else 0
    return dict(star=int(star.sum()), cleaned=int(cleaned.sum()), faint=int(faint.sum()), warning=int(warn.sum()),
                template=fallback)


def main(rust, python, frame, out):
    rust, python, out = Path(rust), Path(python), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {'Rust guess': load(rust / 'guess'), 'Rust template': load(rust / 'template'),
            'Python control (fac00ed)': load(python / 'control' / '3489'),
            'Python control2 (ab624ab)': load(python / 'control2' / '3489')}
    lines = ['# IC 1613 (3489, Rust-binned frame, 97 apertures): LV star cleaning',
             '# run | with star | subtracted | of them by the template fallback | faint (<= 0.1, left as observed) | '
             'not cleaned (warning) | MWERR']
    for name, r in runs.items():
        c = counts(r)
        lines.append(f"{name} | {c['star']} | {c['cleaned']} | {c['template']} | {c['faint']} | {c['warning']} | {r['mwerr']}")

    g, t, p = runs['Rust guess'], runs['Rust template'], runs['Python control (fac00ed)']
    order = {k: i for i, k in enumerate(p['id'])}
    j = np.array([order[k] for k in g['id']])
    same = {n: int((np.asarray(g[n]) == np.asarray(p[n])[j]).sum()) for n in ('gaia_mw_star', 'cleaned', 'gaia_clean_warning')}
    star = g['gaia_mw_star'].astype(bool)
    d = np.abs(g['gaia_frac'] - p['gaia_frac'][j])[star]
    lines += ['', '# Rust guess vs Python control (same YAML and seed, independent runs)',
              f"equal flags of {len(g['id'])}: " + ', '.join(f'{k} {v}' for k, v in same.items()),
              f'gaia_frac in the star apertures: median |diff| {np.nanmedian(d):.3g}, max {np.nanmax(d):.3g}']
    for line in ('Halpha_6562.85', 'Hbeta_4861.36'):
        rel = (g[line] / p[line][j] - 1)[star]
        lines.append(f'{line} NP flux in the star apertures, Rust/Python - 1: median {np.nanmedian(rel):+.4f}, '
                     f'rms {np.sqrt(np.nanmean(rel ** 2)):.4f}')

    ok = g['cleaned'].astype(bool) | t['cleaned'].astype(bool)
    lines += ['', '# Rust guess vs Rust template (same first pass): star apertures cleaned by either rule']
    for line in ('Halpha_6562.85', 'Hbeta_4861.36'):
        rel = (g[line] / t[line] - 1)[ok]
        lines.append(f'{line} NP flux, guess/template - 1: median {np.nanmedian(rel):+.4f}, '
                     f'16-84% {np.nanpercentile(rel, 16):+.4f} {np.nanpercentile(rel, 84):+.4f}, n {np.isfinite(rel).sum()}')
    rest = ~star
    for line in ('Halpha_6562.85',):
        rel = (g[line] / t[line] - 1)[rest]
        lines.append(f'{line} NP flux in the apertures without a star, guess/template - 1: max |.| {np.nanmax(np.abs(rel)):.2e}')
    (out / 'counts.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # Figure: (a) aperture map of the guess fraction and flags, (b) spectra of the aperture with the brightest
    # subtracted star, (c) Halpha guess/template vs the guess fraction.
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1, 1.6, 1]))
    cleaned, warn = g['cleaned'].astype(bool), g['gaia_clean_warning'] != 0
    faint = star & ~cleaned & ~warn
    a = ax[0]
    a.scatter(g['ra'][~star], g['dec'][~star], s=60, c='0.85', edgecolors='0.6', label='no Gaia star')
    sc = a.scatter(g['ra'][cleaned], g['dec'][cleaned], s=90, c=np.clip(g['gaia_frac'][cleaned], 0, 1),
                   cmap='viridis', vmin=0, vmax=1, edgecolors='k', label='subtracted')
    a.scatter(g['ra'][faint], g['dec'][faint], s=90, facecolors='none', edgecolors='tab:orange', lw=1.5,
              label=r'$f_\star \leq 0.1$ (kept)')
    a.scatter(g['ra'][warn], g['dec'][warn], s=90, marker='x', c='tab:red', label='not cleaned')
    if g['method'] is not None and (g['method'] == 2).any():
        tm = g['method'] == 2
        a.scatter(g['ra'][tm], g['dec'][tm], s=150, facecolors='none', edgecolors='tab:blue', lw=1.5,
                  label='template fallback')
    a.invert_xaxis()
    a.set_xlabel('RA [deg]')
    a.set_ylabel('Dec [deg]')
    a.legend(fontsize=7, loc='best')
    fig.colorbar(sc, ax=a, label=r'guess fraction $f_\star$ (clipped at 1)')

    # the aperture with the brightest subtracted star: largest median of observed minus guess-cleaned flux
    with fits.open(frame) as h:
        slit_fib = np.asarray(h['SLITMAP'].data['fiberid'])
        frame_flux = np.asarray(h['FLUX'].data, float)
        wave = np.asarray(h['WAVE'].data, float)
    star_flux = [np.nanmedian(frame_flux[np.flatnonzero(slit_fib == g['fiberid'][k])[0]]
                              - g['clean'][np.flatnonzero(g['clean_id'] == g['fiberid'][k])[0]]) for k in np.flatnonzero(cleaned)]
    i = np.flatnonzero(cleaned)[int(np.nanargmax(star_flux))]
    fib = g['fiberid'][i]
    observed = frame_flux[np.flatnonzero(slit_fib == fib)[0]]
    ci = lambda r: np.flatnonzero(r['clean_id'] == fib)[0]

    def binned(w, f, width=10.0):
        # display only: median in 10 Å bins
        edges = np.arange(w[0], w[-1] + width, width)
        k = np.digitize(w, edges)
        centre = np.array([w[k == b].mean() for b in np.unique(k)])
        value = np.array([np.nanmedian(f[k == b]) if np.isfinite(f[k == b]).any() else np.nan for b in np.unique(k)])
        return centre, value
    a = ax[1]
    a.plot(*binned(wave, observed), c='0.5', lw=0.8, label='observed')
    a.plot(*binned(g['wave'], t['clean'][ci(t)]), c='tab:blue', lw=0.8, label='cleaned, template (3.2.0)')
    a.plot(*binned(g['wave'], g['clean'][ci(g)]), c='tab:red', lw=0.8, label='cleaned, guess (fac00ed)')
    observed = binned(wave, observed)[1]
    a.set_xlim(3650, 9500)
    lo, hi = np.nanpercentile(np.r_[observed, binned(g['wave'], g['clean'][ci(g)])[1]], [0.5, 99.5])
    a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.2 * (hi - lo))
    a.set_xlabel(r'wavelength [\AA]' if plt.rcParams['text.usetex'] else 'wavelength [Å]')
    a.set_ylabel('flux density [frame units]')
    a.set_title(f"fiber {fib} (brightest subtracted star): $f_\\star$ = {g['gaia_frac'][i]:.2f}; 10 Å median bins", fontsize=9)
    a.legend(fontsize=7)

    a = ax[2]
    rel = g['Halpha_6562.85'] / t['Halpha_6562.85'] - 1
    a.axhline(0, c='0.5', lw=0.8)
    a.scatter(np.clip(g['gaia_frac'][cleaned], 0, 1.5), rel[cleaned], c='k', s=20, label='subtracted (guess)')
    a.scatter(np.zeros(faint.sum()), rel[faint], facecolors='none', edgecolors='tab:orange', s=30, label='kept (guess)')
    a.scatter(np.zeros(warn.sum()), rel[warn], marker='x', c='tab:red', s=30, label='not cleaned (guess)')
    a.set_xlabel(r'guess fraction $f_\star$ (clipped at 1.5)')
    a.set_ylabel(r'H$\alpha$ flux, guess / template $-$ 1')
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'lvstar_3489.png', dpi=150)
    fig.savefig(out / 'lvstar_3489.pdf')


if __name__ == '__main__':
    main(*sys.argv[1:5])
