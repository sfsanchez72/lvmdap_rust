#!/usr/bin/env python3
"""Figures of the DR20 Helix tutorial for LVM-DAP products, Python against Rust.

Script version of sdss/dr20_tutorials: lvm_dr20_helix_nebula_DAP_tutorial.ipynb.
It draws every figure of the notebook for a Python product and for a Rust product, with the
same limits and colours, and puts them side by side. The plotted values are compared too.

    python lvmdap_helix_figures.py py/LABEL.dap.fits.gz rs/LABEL.dap.fits.gz --out figs_6109
    python lvmdap_helix_figures.py one.dap.fits.gz --out figs            (one product only)
    ... --helix                     limits and centre of the notebook (frame 4297 only)
    ... --center RA DEC             centre of the radial profiles, in degrees
    ... --rsp desi-...-cl-342.fits  also draw the stellar PDFs, if that file has PDF_* images

Output: OUT/python, OUT/rust, OUT/compare (PNG), OUT/lines_*.ecsv, OUT/summary.csv and
OUT/index.html. Reads DAP 2.x products (compact or full) and the DR20 1.2.0 format.
Needs numpy, astropy, matplotlib and pillow. It only reads the input files.

Differences from the notebook:
 - Compact 2.1.6 products have no first parametric pass (`pe`): BEST is used instead.
 - RGB: red, green and blue are the lines named in the labels. The notebook draws the first
   and third lines with their colours exchanged.
 - Without --helix, the limits come from the first product, so that any field can be seen.
 - Distances in RA include cos(Dec).
"""
import argparse
import html
import os
import re
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection
from matplotlib.colors import PowerNorm, Normalize
from astropy.io import fits
from astropy.table import Table
from PIL import Image

warnings.simplefilter('ignore')
plt.rcParams.update({
    'font.family': 'serif', 'mathtext.fontset': 'stix', 'font.size': 14, 'axes.linewidth': 1.5,
    'xtick.major.size': 6, 'ytick.major.size': 6, 'legend.frameon': False,
    'figure.facecolor': 'w', 'axes.facecolor': 'w', 'savefig.dpi': 100})

FLUX13 = r'Flux [10$^{-13}$ erg s$^{-1}$ cm$^{-2}$]'
HA, HB, HG, HE = 6562.85, 4861.36, 4340.49, 3970.07
N2, N2A, O3, O3A, O1 = 6583.45, 5754.59, 5006.84, 4363.21, 6300.30
S2A, S2B, O2A, O2B, S3 = 6716.44, 6730.82, 3726.03, 3728.82, 9530.98
METHODS = {'': 'np', '_pm': 'pm', '_pek': 'pek', '_best': 'best'}
LINE = re.compile(r'(e_flux|flux|e_vel|vel|e_disp|disp|sigma_kms|e_EW|EW)_(.+)_(\d+(?:\.\d+)?)'
                  r'(_pm|_pek|_best)?(?:_C(\d\d))?$', re.I)
LEGACY = re.compile(r'(flux|vel|disp|sigma_kms)_(pe|pek)_(\d+(?:\.\d+)?)$')


def floats(column):
    """Column as float array, masked values as NaN."""
    return np.ma.asarray(column).astype(float).filled(np.nan)


def text(column):
    """Column as stripped text."""
    array = np.asarray(column)
    if array.dtype.kind == 'S':
        array = np.char.decode(array, 'utf-8')
    return np.char.strip(array.astype(str))


class Product:
    """Per-fibre measurements of one DAP file, in the order of its PT table."""

    def __init__(self, path):
        self.path, self.lines, self.names = path, {}, {}
        with fits.open(path) as hdus:
            header = hdus[0].header
            self.bin = int(header.get('BINNED', 1) or 1)
            pt = Table(hdus['PT'].data)
            self.id = text(pt['id'])
            self.ra, self.dec = floats(pt['ra']), floats(pt['dec'])
            self.rsp = {}
            rsp = Table(hdus['RSP'].data)
            order = self._order(rsp)
            for name in rsp.colnames:
                if rsp[name].dtype.kind in 'fiu':
                    self.rsp[name] = self._take(floats(rsp[name]), order)
            self.coeffs = Table(hdus['COEFFS'].data) if 'COEFFS' in hdus else None
            for hdu in hdus[1:]:
                if re.match(r'(NP|PM|PEK|BEST)_ELINES_[BRI]|ELINES_SIGMA_CHI$', hdu.name):
                    self._wide(Table(hdu.data))
                elif hdu.name in ('PM_ELINES', 'PM_KEL'):
                    self._long(Table(hdu.data), 'pm' if hdu.name == 'PM_ELINES' else 'pek')

    def _order(self, table):
        index = {key: i for i, key in enumerate(text(table['id']))}
        return np.array([index.get(key, -1) for key in self.id])

    @staticmethod
    def _take(values, order):
        return np.where(order >= 0, values[order], np.nan)

    def _add(self, quantity, method, wave, name, values):
        self.lines[(quantity.lower(), method, round(float(wave), 2))] = values
        if method == 'np' or round(float(wave), 2) not in self.names:
            self.names[round(float(wave), 2)] = name

    def _wide(self, table):
        if not len(table):
            return
        order = self._order(table)
        for column in table.colnames:
            legacy = LEGACY.match(column)
            match = None if legacy else LINE.match(column)
            if legacy:
                self._add(legacy[1], 'pek' if legacy[2] == 'pek' else 'pm', legacy[3], '',
                          self._take(floats(table[column]), order))
            elif match and (match[5] or '01') == '01' and match[2] not in ('w',):
                self._add(match[1], METHODS[(match[4] or '').lower()], match[3], match[2],
                          self._take(floats(table[column]), order))

    def _long(self, table, method):
        table = table[text(table['model']) == 'eline']
        waves = floats(table['wl'])
        for wave in np.unique(waves[waves > 0]):
            rows = table[waves == wave]
            order = self._order(rows)
            for quantity in ('flux', 'e_flux', 'vel', 'disp'):
                self._add(quantity, method, wave, '', self._take(floats(rows[quantity]), order))

    def get(self, quantity, wave, *methods):
        """Values of the line nearest to ``wave`` (1.5 A) for the first available method."""
        for method in methods or ('np',):
            waves = [w for q, m, w in self.lines
                     if q == quantity.lower() and m == method and abs(w - wave) <= 1.5]
            if waves:
                best = min(waves, key=lambda w: abs(w - wave))
                return self.lines[(quantity.lower(), method, best)]
        raise KeyError(f'{quantity} of line {wave} ({"/".join(methods or ("np",))})')

    def stellar_sn(self):
        flux, error = self.rsp['med_flux'], self.rsp['e_med_flux']
        return np.divide(flux, error, out=np.full(len(flux), np.nan), where=error > 0)

    def catalogue(self):
        """Integrated flux of every non-parametric line, sorted by flux."""
        rows = []
        for quantity, method, wave in self.lines:
            if quantity == 'flux' and method == 'np':
                flux, error = self.lines[('flux', 'np', wave)], self.lines.get(('e_flux', 'np', wave))
                total = np.nansum(flux)
                sigma = np.sqrt(np.nansum(error**2)) if error is not None else np.nan
                rows.append((self.names[wave], wave, total, sigma,
                             total / sigma if sigma > 0 else np.nan))
        table = Table(rows=rows, names=('line', 'wave', 'flux', 'e_flux', 'SN'))
        table.sort('flux', reverse=True)
        return table


def pretty(name, wave):
    for greek in ('alpha', 'beta', 'gamma', 'delta', 'epsilon'):
        name = re.sub(rf'^H{greek}$', rf'H$\\{greek}$', name)
    return f'{name} {wave:.0f}'


def ratio(a, b):
    with np.errstate(all='ignore'):
        return np.where((a > 0) & (b > 0), a / b, np.nan)


def limits(values, low=2, high=98):
    good = values[np.isfinite(values)]
    if not good.size:
        return 0., 1.
    a, b = np.percentile(good, [low, high])
    return (a, b) if b > a else (a - 0.5, a + 0.5)


class Figures:
    """All the figures. Limits are fixed by the first product and kept for the second one."""

    def __init__(self, args):
        self.args, self.fixed, self.plotted, self.cat = args, {}, [], None

    def fix(self, key, function):
        if key not in self.fixed:
            self.fixed[key] = function()
        return self.fixed[key]

    def note(self, label, values):
        """Remember plotted values, to compare both products."""
        self.plotted.append((label, np.array(values, dtype=float)))
        return values

    # ---- maps -------------------------------------------------------------------------
    def sky(self, ax, p, xlabel=True, ylabel=True):
        dec0 = np.nanmedian(p.dec)
        cos = np.cos(np.radians(dec0))
        good = np.isfinite(p.ra) & np.isfinite(p.dec)
        x, y = p.ra[good] * cos, p.dec[good]
        diameter = 35.6 / 3600
        if p.bin > 1 and len(x) > 1:         # binned: the circles touch their neighbours
            distance = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
            distance[distance < 1e-6] = np.inf
            diameter = np.median(distance.min(axis=1))
        ax.set_aspect(1 / cos)
        ax.set_xlim(p.ra[good].max() + diameter / cos, p.ra[good].min() - diameter / cos)
        ax.set_ylim(y.min() - diameter, y.max() + diameter)
        ax.locator_params(axis='both', nbins=4)
        ax.ticklabel_format(useOffset=False)
        ax.set_xlabel('RA [deg]') if xlabel else ax.set_xticklabels([])
        ax.set_ylabel('Dec [deg]') if ylabel else ax.set_yticklabels([])
        return diameter, cos

    def circles(self, ax, p, use, diameter, cos, **kw):
        collection = EllipseCollection(
            np.full(use.sum(), diameter / cos), np.full(use.sum(), diameter), np.zeros(use.sum()),
            units='xy', offsets=np.c_[p.ra[use], p.dec[use]], offset_transform=ax.transData,
            linewidths=0, **kw)
        ax.add_collection(collection)
        return collection

    def map(self, ax, p, values, label, cmap, vmin, vmax, gamma=1., title='', bar='', **axes):
        self.note(label, values)
        diameter, cos = self.sky(ax, p, **axes)
        norm = Normalize(vmin, vmax) if gamma == 1 else PowerNorm(gamma, vmin, vmax)
        sky = np.isfinite(p.ra) & np.isfinite(p.dec)
        self.circles(ax, p, sky & ~np.isfinite(values), diameter, cos, facecolors='0.88')
        use = sky & np.isfinite(values)
        drawn = self.circles(ax, p, use, diameter, cos, array=np.clip(values[use], vmin, vmax),
                             cmap=cmap, norm=norm)
        ax.text(0.03, 0.97, title, transform=ax.transAxes, va='top',
                bbox=dict(facecolor='w', alpha=0.6, edgecolor='0.6'))
        if bar:
            ax.figure.colorbar(drawn, ax=ax, fraction=0.046, pad=0.03, label=bar)
        return drawn

    def rgb(self, p, key, waves, titles, methods, notebook=None):
        """RGB map; returns the colours of each fibre."""
        channels = [self.note(t, p.get('flux', w, *methods)) for w, t in zip(waves, titles)]
        if self.args.helix and notebook:
            scale, vmin, vmax = notebook
            low, high, gamma = vmin * p.bin, np.array([vmax * p.bin / s for s in scale]), 0.25
            low = np.array([low / s for s in scale])
        else:
            low, gamma = np.zeros(3), 0.5
            high = self.fix(key, lambda: np.array([
                max(limits(c[c > 0], 2, 99)[1], 1e-30) if np.any(c > 0) else 1. for c in channels]))
        colour = np.stack([np.where(np.isfinite(c), c, 0) for c in channels], axis=1)
        colour = np.clip((colour - low) / (high - low), 0, 1)**gamma
        fig, ax = plt.subplots(figsize=(6.6, 6.2), layout='constrained')
        diameter, cos = self.sky(ax, p)
        use = np.isfinite(p.ra) & np.isfinite(p.dec)
        self.circles(ax, p, use, diameter, cos, facecolors=colour[use])
        for i, (t, c) in enumerate(zip(titles, ('tomato', 'forestgreen', 'steelblue'))):
            ax.text(0.02, 0.98 - 0.055 * i, t, color=c, transform=ax.transAxes, va='top',
                    weight='bold')
        if not (self.args.helix and notebook):
            ax.set_title('each line scaled to its own 99th percentile', fontsize=10)
        return fig, colour

    def fig_01_rgb_best(self, p):
        """RGB, best parametric fit: [NII] 6583, Halpha, [OIII] 5007"""
        return self.rgb(p, 'rgb1', (N2, HA, O3), ('[NII]', r'H$\alpha$', '[OIII]'),
                        ('best', 'pm'), ((1, 1, 1), -1000, 50000))[0]

    def fig_02_rgb_pek(self, p):
        """RGB, second parametric pass (PEK): [NII] 6583, Halpha, [OIII] 5007"""
        return self.rgb(p, 'rgb2', (N2, HA, O3), ('[NII]', r'H$\alpha$', '[OIII]'), ('pek',),
                        ((1, 1, 1), -1000, 50000))[0]

    def fig_03_rgb_np(self, p):
        """RGB, non-parametric: [NII] 6583, Halpha, [OIII] 5007"""
        return self.rgb(p, 'rgb3', (N2, HA, O3), ('[NII]6583', r'H$\alpha$', '[OIII]5007'),
                        ('np',), ((1, 1, 1), -1000, 50000))[0]

    def fig_04_rgb_faint(self, p):
        """RGB of faint lines: [NII] 5755, Hepsilon, [OIII] 4363"""
        return self.rgb(p, 'rgb4', (N2A, HE, O3A), ('[NII]5755', r'H$\epsilon$', '[OIII]4363'),
                        ('np',), ((1, 0.1, 1), -10, 500))[0]

    def fig_05_rgb_siii(self, p):
        """RGB: [SIII] 9531, Halpha, [OIII] 5007"""
        return self.rgb(p, 'rgb5', (S3, HA, O3), ('[SIII]9531', r'H$\alpha$', '[OIII]5007'),
                        ('np',), ((3, 0.5, 0.15), -100, 20000))[0]

    # ---- diagnostic diagrams ----------------------------------------------------------
    def bpt(self, p, third):
        f = lambda w: p.get('flux', w)
        ha, hb, o3 = f(HA), f(HB), f(O3)
        strong = (ha > 100) & (ha > 50 * p.get('e_flux', HA))
        fig0, colour = self.rgb(p, 'rgb3', (N2, HA, O3), ('', '', ''), ('np',),
                                ((1, 1, 1), -1000, 50000))
        plt.close(fig0)
        self.plotted.clear()
        y = np.log10(ratio(o3, hb))
        axes_data = [(np.log10(ratio(f(N2), ha)), r'log([NII]/H$\alpha$)'),
                     (np.log10(ratio(f(S2A) + f(S2B), ha)), r'log([SII]/H$\alpha$)')]
        axes_data.append((np.log10(ratio(f(O2A) + f(O2B), hb)), r'log([OII]/H$\beta$)')
                         if third == 'OII' else
                         (np.log10(ratio(f(O1), ha)), r'log([OI]/H$\alpha$)'))
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True, layout='constrained')
        curves = [[(0.61, 0.05, 1.3, '-.', 'grey'), (0.61, 0.47, 1.19, '-', 'k')],
                  [(0.61, 0.3, 1.3, '-', 'k')],
                  [(0.73, 0.3, 1.33, '-', 'k') if third == 'OII' else (0.73, -0.59, 1.33, '-', 'k')]]
        for ax, (x, label), lines, k in zip(axes, axes_data, curves, range(3)):
            self.note(label, np.where(strong, x, np.nan))
            good = strong & np.isfinite(x) & np.isfinite(y)
            ax.scatter(x[good], y[good], c=colour[good], s=34, edgecolor='0.35', linewidth=0.3)
            for a, x0, c, style, col in lines:
                grid = np.linspace(-4, x0 - 0.05, 300)
                ax.plot(grid, a / (grid - x0) + c, style, color=col)
            ax.set_xlabel(label)
            lo, hi = self.fix(f'bpt{third}{k}', lambda: limits(x[good], 0, 100))
            ax.set_xlim(min(lo - 0.3, -1.4), max(hi + 0.3, 0.6))
        self.note('log([OIII]/Hb)', np.where(strong, y, np.nan))
        lo, hi = self.fix('bpty', lambda: limits(y[strong], 0, 100))
        axes[0].set_ylim(min(lo - 0.2, -1.3), max(hi + 0.2, 1.1))
        axes[0].set_ylabel(r'log([OIII]/H$\beta$)')
        axes[0].set_title(f'{strong.sum()} fibres; colours of the RGB map', fontsize=11, loc='left')
        return fig

    def fig_06_bpt_oii(self, p):
        """Diagnostic diagrams: [NII], [SII] and [OII]"""
        return self.bpt(p, 'OII')

    def fig_07_bpt_oi(self, p):
        """Diagnostic diagrams: [NII], [SII] and [OI]"""
        return self.bpt(p, 'OI')

    # ---- Halpha ---------------------------------------------------------------------
    def fig_08_halpha_np_pek(self, p):
        """Halpha flux: non-parametric map, and comparison with PEK"""
        a, b = p.get('flux', HA) / 1e3, p.get('flux', HA, 'pek', 'best') / 1e3
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout='constrained')
        lo, hi = self.fix('ha', lambda: limits(a[a > 0], 5, 99))
        self.map(axes[0], p, a, 'Halpha NP', 'Spectral_r', lo, hi, 0.7, r'H$\alpha$ flux (NP)', FLUX13)
        self.note('Halpha PEK', b)
        good = (a > 0) & (b > 0)
        axes[1].plot(a[good], b[good], 'o', ms=5, alpha=0.7, mec='none')
        ends = self.fix('ha2', lambda: (0.8 * np.min(np.r_[a[good], b[good]]),
                                       1.25 * np.max(np.r_[a[good], b[good]])) if good.any() else (.1, 1))
        axes[1].plot(ends, ends, 'k--', lw=1.5)
        axes[1].set(xscale='log', yscale='log', xlim=ends, ylim=ends, xlabel='NP ' + FLUX13,
                    ylabel='PEK ' + FLUX13, title=r'H$\alpha$: NP against PEK')
        return fig

    def fig_09_kinematics(self, p):
        """Halpha velocity and velocity dispersion (PEK)"""
        vel = p.get('vel', HA, 'pek', 'best')
        centre = self.fix('vel0', lambda: float(np.nanmedian(vel)))
        sigma = p.get('sigma_kms', HA, 'pek', 'np')
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout='constrained')
        span = 49 if self.args.helix else self.fix(
            'vspan', lambda: max(np.nanpercentile(np.abs(vel - centre), 98), 1.))
        self.map(axes[0], p, vel - centre, 'velocity', 'coolwarm', -span, span,
                 title=r'v$_{H\alpha}$ $-$ ' + f'({centre:.1f})', bar='km/s')
        lo, hi = (0, 59) if self.args.helix else self.fix('sig', lambda: limits(sigma))
        self.map(axes[1], p, sigma, 'sigma', 'Reds', lo, hi, title=r'$\sigma_{H\alpha}$', bar='km/s')
        return fig

    # ---- galleries ------------------------------------------------------------------
    def gallery(self, p, rows):
        nx = 4
        ny = int(np.ceil(len(rows) / nx))
        cos = np.cos(np.radians(np.nanmedian(p.dec)))
        fig, axes = plt.subplots(ny, nx, figsize=(4.4 * nx, 4.1 * ny), layout='constrained',
                                 squeeze=False)
        for k, ax in enumerate(axes.ravel()):
            if k >= len(rows):
                ax.set_axis_off()
                continue
            name, wave = rows[k]
            flux = p.lines.get(('flux', 'np', wave), np.full(len(p.id), np.nan)) / 1e3
            lo, hi = self.fix(f'gal{wave}', lambda: (0, max(limits(flux[flux > 0], 2, 99)[1], 1e-30)
                                                     if np.any(flux > 0) else 1.))
            self.map(ax, p, flux, f'{name} {wave}', 'gist_earth_r', lo, hi, 0.5, pretty(name, wave),
                     ' ', xlabel=k + nx >= len(rows), ylabel=k % nx == 0)
        fig.suptitle(FLUX13 + ', one scale per line', fontsize=14)
        return fig

    def lines_of(self, p):
        if self.cat is None:
            table = p.catalogue()
            keep = (table['flux'] > 0) & (table['SN'] > 10)
            self.cat = [(str(r['line']), float(r['wave'])) for r in table[keep]]
        return self.cat

    def fig_10_brightest(self, p):
        """The 20 brightest lines"""
        return self.gallery(p, self.lines_of(p)[:20])

    def fig_11_good_lines(self, p):
        """All the other non-parametric lines with integrated S/N above 10"""
        rows = self.lines_of(p)[20:]
        return [self.gallery(p, rows[i:i + 20]) for i in range(0, len(rows), 20)] or None

    # ---- stars ----------------------------------------------------------------------
    def stars(self, p, cut=5):
        with np.errstate(all='ignore'):
            return p.stellar_sn() > cut

    def star_plot(self, p, x, y, xlabel, ylabel):
        star = self.stars(p)
        a, b = p.rsp[x], p.rsp[y]
        self.note(x, np.where(star, a, np.nan)), self.note(y, np.where(star, b, np.nan))
        fig, ax = plt.subplots(figsize=(6.4, 5), layout='constrained')
        ax.scatter(a[star], b[star], s=28, c='k', alpha=0.5)
        for axis, key, v in ((ax.set_xlim, x, a[star]), (ax.set_ylim, y, b[star])):
            lo, hi = self.fix('st' + key, lambda: limits(v, 0, 100))
            axis(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(f'{star.sum()} fibres with stellar S/N > 5', fontsize=12)
        return fig

    def fig_12_fe_alpha(self, p):
        """Stars: [alpha/Fe] against [Fe/H]"""
        return self.star_plot(p, 'Fe', 'alpha', '[Fe/H]', r'[$\alpha$/Fe]')

    def fig_13_teff_logg(self, p):
        """Stars: log(g) against Teff"""
        return self.star_plot(p, 'Teff', 'Log_g', 'Teff [K]', 'log(g)')

    def fig_14_velocity_stars(self, p):
        """Halpha velocity, with the fibres that have stars"""
        vel = p.get('vel', HA, 'pek', 'best')
        lo, hi = (-50, 10) if self.args.helix else self.fix('v14', lambda: limits(vel))
        fig, ax = plt.subplots(figsize=(7.4, 6.2), layout='constrained')
        self.map(ax, p, vel, 'velocity', 'Spectral_r', lo, hi, title=r'v$_{H\alpha}$ and stars', bar='km/s')
        star = self.stars(p)
        ax.scatter(p.ra[star], p.dec[star], s=90, marker='*', c='k', alpha=0.7)
        return fig

    def fig_15_flux_stars(self, p):
        """Halpha flux, with the stars scaled by their S/N"""
        flux = p.get('flux', HA, 'pek', 'best') / 1e3
        lo, hi = (0, 25 * p.bin) if self.args.helix else self.fix('f15', lambda: (0, limits(flux)[1]))
        fig, ax = plt.subplots(figsize=(7.4, 6.2), layout='constrained')
        self.map(ax, p, flux, 'Halpha', 'turbo', lo, hi, 0.65, r'H$\alpha$ flux + stars', FLUX13)
        star, sn = self.stars(p), self.note('stellar S/N', p.stellar_sn())
        ax.scatter(p.ra[star], p.dec[star], s=np.clip(10 * sn[star], 20, 400), marker='*', c='k', alpha=0.7)
        return fig

    # ---- ratios ---------------------------------------------------------------------
    def scatter(self, p, x, y, use, xlabel, ylabel, key, box=None):
        self.note(xlabel, np.where(use, x, np.nan)), self.note(ylabel, np.where(use, y, np.nan))
        good = use & np.isfinite(x) & np.isfinite(y)
        fig, ax = plt.subplots(figsize=(6.8, 5.4), layout='constrained')
        ax.scatter(x[good], y[good], s=16, c='k', alpha=0.55)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ends = box if self.args.helix and box else self.fix(
            key, lambda: [(a - 0.1 * (b - a), b + 0.1 * (b - a))
                          for a, b in (limits(x[good], 1, 99), limits(y[good], 1, 99))])
        ax.set_xlim(ends[0]), ax.set_ylim(ends[1])
        ax.set_title(f'{good.sum()} fibres', fontsize=12)
        return fig

    def sn(self, p, *methods):
        flux, error = p.get('flux', HA, *methods), p.get('e_flux', HA, *methods)
        with np.errstate(all='ignore'):
            return flux / error

    def fig_16_balmer(self, p):
        """Balmer ratios: Halpha/Hbeta against Hbeta/Hgamma"""
        ha, hb, hg = (p.get('flux', w) for w in (HA, HB, HG))
        return self.scatter(p, ratio(ha, hb), ratio(hb, hg), self.sn(p, 'pek', 'best') > 30,
                            r'H$\alpha$/H$\beta$', r'H$\beta$/H$\gamma$', 'balmer', [(2, 3.3), (2, 3.3)])

    def fig_17_sii_sigma(self, p):
        """Density: [SII] 6716/6731 against the width of Halpha"""
        return self.scatter(p, p.get('sigma_kms', HA, 'pek', 'np'),
                            ratio(p.get('flux', S2A), p.get('flux', S2B)), self.sn(p, 'best', 'pm') > 3,
                            r'$\sigma_{H\alpha}$ [km/s]', '[SII] 6716/6731', 'sii', [(0, 50), (0, 2.5)])

    def fig_18_nii_sigma(self, p):
        """[NII]/Halpha against the width of Halpha"""
        y = np.log10(ratio(p.get('flux', N2, 'pek', 'best'), p.get('flux', HA, 'pek', 'best')))
        return self.scatter(p, p.get('sigma_kms', HA, 'pek', 'np'), y, self.sn(p, 'best', 'pm') > 3,
                            r'$\sigma_{H\alpha}$ [km/s]', r'log([NII]/H$\alpha$)', 'nii')

    # ---- radial profiles --------------------------------------------------------------
    def radial(self, p, relative):
        centre = self.fix('centre', lambda: self.args.center or (
            (337.40479, -20.83775) if self.args.helix
            else (float(np.nanmedian(p.ra)), float(np.nanmedian(p.dec)))))
        cos = np.cos(np.radians(centre[1]))
        r = 60 * np.hypot((p.ra - centre[0]) * cos, p.dec - centre[1])
        step = 0.5 if p.bin == 1 else 2.0      # arcmin; binned apertures are about 2-3 arcmin apart
        edges = np.arange(0, np.nanmax(r) + step, step)
        middle = 0.5 * (edges[1:] + edges[:-1])

        def profile(wave):
            flux = p.get('flux', wave)
            mean, spread = np.full(len(middle), np.nan), np.full(len(middle), np.nan)
            for i in range(len(middle)):
                ring = flux[(r >= edges[i]) & (r < edges[i + 1])]
                ring = ring[np.isfinite(ring)]
                if ring.size:                  # same band as the notebook
                    mean[i], spread[i] = ring.mean(), np.sqrt(np.sum(ring**2)) / ring.size
            return mean, spread

        waves = (3728.82, 4685.68, HG, HB, O3, HA, N2, 6678.15, S2B, 7135.80, 9068.60, S3)
        reference = profile(HB)[0] if relative else np.ones(len(middle))
        fig, ax = plt.subplots(figsize=(10.5, 6.8), layout='constrained')
        colours, tops = plt.cm.turbo(np.linspace(0, 1, len(waves))), []
        for k, wave in enumerate(waves):
            try:
                mean, spread = profile(wave)
            except KeyError:
                continue
            known = min(p.names, key=lambda w: abs(w - wave))
            with np.errstate(all='ignore'):
                centre_line = np.where(mean > 0, mean / reference, np.nan)
                low = np.log10(np.maximum(mean - spread / 2, 0.05 * mean) / reference)
                high = np.log10((mean + spread / 2) / reference)
            self.note(f'profile {wave}', centre_line)
            ax.fill_between(middle, low, high, color=colours[k], alpha=0.5,
                            hatch=['', '////', '\\\\\\', '||||', 'xx'][k % 5],
                            label=pretty(p.names[known], known))
            tops.extend(np.log10(centre_line[np.isfinite(centre_line)]))
        ax.legend(fontsize=11, ncol=4, loc='upper right')
        lo, hi = self.fix(f'rad{relative}', lambda: limits(np.array(tops), 1, 100))
        ax.set_ylim(lo - 0.3, hi + 0.35 * (hi - lo) + 0.3)
        ax.set(xlabel=f'Radius [arcmin] from RA {centre[0]:.4f}, Dec {centre[1]:.4f}',
               ylabel=r'log(F/F$_{H\beta}$)' if relative else r'log Flux [10$^{-16}$ erg s$^{-1}$ cm$^{-2}$]')
        return fig

    def fig_19_radial(self, p):
        """Radial profiles of the line fluxes"""
        return self.radial(p, False)

    def fig_20_radial_hbeta(self, p):
        """Radial profiles relative to Hbeta"""
        return self.radial(p, True)

    # ---- stellar PDFs ---------------------------------------------------------------
    def fig_21_stellar_pdf(self, p):
        """Stellar parameter distributions of the fibre with the brightest star"""
        if not self.args.rsp or p.coeffs is None:
            return None
        panels = (('PDF_TEFF_LOGG', 'Teff', 'Log_g', r'log(T$_{eff}$)', 'log(g)'),
                  ('PDF_MET_LOGG', 'Fe', 'Log_g', '[Fe/H]', 'log(g)'),
                  ('PDF_TEFF_ALPHAM', 'Teff', 'alpha', r'log(T$_{eff}$)', r'[$\alpha$/Fe]'),
                  ('PDF_MET_ALPHAM', 'Fe', 'alpha', '[Fe/H]', r'[$\alpha$/Fe]'))
        with fits.open(self.args.rsp) as hdus:
            if any(name not in hdus for name, *_ in panels):
                print('  the template file has no PDF_* images: stellar PDFs skipped')
                return None
            best = self.fix('pdf', lambda: str(p.id[int(np.nanargmax(p.stellar_sn()))]))
            row = int(np.flatnonzero(p.id == best)[0])
            table = p.coeffs[text(p.coeffs['id']) == best]
            table.sort('rsp')
            weights = self.note('weights', floats(table['COEFF']))
            fig, axes = plt.subplots(2, 2, figsize=(9, 7.4), layout='constrained')
            for ax, (name, x, y, xlabel, ylabel) in zip(axes.ravel(), panels):
                h, cube = hdus[name].header, hdus[name].data
                nz, ny, nx = cube.shape
                x0 = h['CRVAL1'] - 0.5 * h['CDELT1']
                y0 = h['CRVAL2'] - 0.5 * h['CDELT2']
                extent = (x0, x0 + nx * h['CDELT1'], y0, y0 + ny * h['CDELT2'])
                ax.imshow(cube.mean(axis=0), extent=extent, cmap='Greys', origin='lower', aspect='auto')
                if len(weights) == nz and np.nansum(weights) > 0:
                    fitted = np.average(cube, weights=np.nan_to_num(weights), axis=0)
                    fitted = fitted / fitted.max()
                    ax.contourf(fitted, [0.05, 0.4, 1.01], colors='tomato', alpha=0.35,
                                origin='lower', extent=extent)
                px, py = p.rsp[x][row], p.rsp[y][row]
                ax.plot(np.log10(px) if x == 'Teff' else px, py, '*', ms=15, c='deepskyblue', mec='b')
                ax.set(xlabel=xlabel, ylabel=ylabel)
            fig.suptitle(f'Fibre {best}')
        return fig


def compare(first, second):
    """Identical values, number of values and largest relative difference."""
    same = total = 0
    worst, where = 0., ''
    for (label, a), (_, b) in zip(first, second):
        if a.shape != b.shape:
            return 0, max(a.size, b.size), np.inf, label + ' (different size)'
        equal = (a == b) | (np.isnan(a) & np.isnan(b))
        same, total = same + int(equal.sum()), total + a.size
        if not equal.all():
            with np.errstate(all='ignore'):
                rel = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
            rel = np.where(np.isnan(a) != np.isnan(b), np.inf, np.where(equal, 0, rel))
            if np.nanmax(rel) > worst:
                worst, where = float(np.nanmax(rel)), label
    return same, total, worst, where


def side_by_side(paths, names, verdict, good, output):
    """Python and Rust images in one PNG, one above the other when they are wide."""
    images = [Image.open(path).convert('RGB') for path in paths]
    head, vertical = 46, images[0].width > 1.6 * images[0].height
    width = max(i.width for i in images) if vertical else sum(i.width for i in images)
    height = (sum(i.height + head for i in images) if vertical
              else max(i.height for i in images) + head) + head
    page = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    page.text(0.5, 1 - 0.5 * head / height, verdict, ha='center', va='center', fontsize=15,
              color='darkgreen' if good else 'crimson', weight='bold')
    x, y = 0, head
    for image, name in zip(images, names):
        page.text((x + image.width / 2) / width, 1 - (y + head / 2) / height, name, ha='center',
                  va='center', fontsize=17)
        page.figimage(np.asarray(image), x, height - y - head - image.height)
        if vertical:
            y += image.height + head
        else:
            x += image.width
    page.savefig(output, dpi=100)
    plt.close(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('products', nargs='+', help='Python .dap.fits[.gz], then the Rust one')
    parser.add_argument('--out', default='helix_figures')
    parser.add_argument('--names', nargs=2, default=['Python', 'Rust'])
    parser.add_argument('--helix', action='store_true', help='limits of the notebook (frame 4297)')
    parser.add_argument('--center', nargs=2, type=float, metavar=('RA', 'DEC'))
    parser.add_argument('--rsp', help='template file with PDF_* images')
    args = parser.parse_args()
    if len(args.products) > 2:
        parser.error('one or two products')

    products = [Product(path) for path in args.products]
    names = args.names[:len(products)]
    folders = [os.path.join(args.out, name.lower()) for name in names]
    for folder in folders + [os.path.join(args.out, 'compare')] * (len(products) > 1):
        os.makedirs(folder, exist_ok=True)
    for name, p in zip(names, products):
        star = np.sum(p.stellar_sn() > 5)
        print(f'{name}: {p.path}\n  {len(p.id)} fibres, BINNED={p.bin}, {star} with stellar S/N > 5')
        p.catalogue().write(os.path.join(args.out, f'lines_{name.lower()}.ecsv'),
                            format='ascii.ecsv', overwrite=True)
    if len(products) > 1 and not np.array_equal(products[0].id, products[1].id):
        sys.exit('The two products do not have the same fibres in the same order.')

    figures, summary, cards = Figures(args), [], []
    for method in sorted(m for m in dir(figures) if m.startswith('fig_')):
        draw = getattr(figures, method)
        title, made, values, problem = draw.__doc__.strip(), [], [], ''
        for folder, p in zip(folders, products):
            figures.plotted = []
            try:
                result = draw(p)
            except KeyError as error:
                result, problem = None, f'not available: {error.args[0]}'
            except Exception as error:         # one bad figure must not stop the others
                result, problem = None, f'FAILED: {type(error).__name__}: {error}'
            pages = result if isinstance(result, list) else [result] if result is not None else []
            paths = []
            for k, fig in enumerate(pages):
                suffix = f'_{k + 1}' if len(pages) > 1 else ''
                paths.append(os.path.join(folder, f'{method[4:]}{suffix}.png'))
                fig.savefig(paths[-1])
            plt.close('all')
            made.append(paths)
            values.append(figures.plotted)
        if not all(made):
            print(f'- {method[4:]}: skipped. {problem}')
            summary.append((method[4:], title, 0, 0, np.nan, problem or 'skipped'))
            continue
        shown = made[0]
        verdict = ''
        if len(products) > 1:
            same, total, worst, where = compare(*values)
            good = same == total
            verdict = (f'Identical: {same}/{total} values' if good else
                       f'{total - same} of {total} values differ, max. relative {worst:.2g} ({where})')
            shown = []
            for a, b in zip(*made):
                shown.append(os.path.join(args.out, 'compare', os.path.basename(a)))
                side_by_side((a, b), names, verdict, good, shown[-1])
            summary.append((method[4:], title, same, total, worst, 'identical' if good else where))
        print(f'- {method[4:]}: {verdict or "done"}')
        for path in shown:
            cards.append(f'<h2>{html.escape(title)}</h2><p>{html.escape(verdict)}</p>'
                         f'<img loading="lazy" src="{os.path.relpath(path, args.out)}">')

    if len(products) > 1:
        Table(rows=summary, names=('figure', 'title', 'identical', 'values', 'max_rel_diff', 'result')).write(
            os.path.join(args.out, 'summary.csv'), format='ascii.csv', overwrite=True)
    with open(os.path.join(args.out, 'index.html'), 'w', encoding='utf-8') as page:
        page.write('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                   '<title>LVM-DAP figures</title><style>body{font:16px sans-serif;margin:16px}'
                   'img{max-width:100%}p{color:#555}</style><h1>LVM-DAP figures: '
                   f'{html.escape(os.path.basename(args.products[0]))}</h1>' + ''.join(cards))
    print(f'Open {os.path.join(args.out, "index.html")}')


if __name__ == '__main__':
    main()
