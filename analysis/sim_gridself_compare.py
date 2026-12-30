"""Fiber-by-fiber comparison of a Python and a Rust DAP product of the grid_self simulations (note of 2026-12-30).

usage: sim_gridself_compare.py PYTHON.dap.fits.gz RUST.dap.fits.gz [RUST_LOG]

For the directly fitted fibres (finite ccf_peak in either product) it prints, per quantity (v* = z c, sigma* =
disp, A_V = Av, their errors and the Balmer BEST C01 fluxes), the number of fibres compared, the number that are
identical, the median and the maximum absolute difference. With RUST_LOG it also counts the GRID_SELF lines
(narrow grid used / failed, first loop kept).
"""
import sys

import numpy as np
from astropy.io import fits

C = 299792.458
LINES = ('Halpha_6562.85', 'Hbeta_4861.36', 'Hgamma_4340.49', 'Hdelta_4101.77')


def table(h, name):
    return {str(i).strip(): k for k, i in enumerate(h[name].data['id'])}, h[name].data


def compare(label, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    d = np.abs(a - b)[both]
    med = np.median(d) if d.size else np.nan
    mx = d.max() if d.size else np.nan
    print(f'{label:28s} n {a.size:4d}  identical {same.sum():4d}  finite in one only {(np.isfinite(a) ^ np.isfinite(b)).sum():3d}'
          f'  median |d| {med:.4g}  max |d| {mx:.4g}')


def main():
    hp, hr = fits.open(sys.argv[1]), fits.open(sys.argv[2])
    ip, rp = table(hp, 'RSP')
    ir, rr = table(hr, 'RSP')
    ids = [i for i in ip if i in ir]
    direct = [i for i in ids if np.isfinite(float(rp['ccf_peak'][ip[i]])) or np.isfinite(float(rr['ccf_peak'][ir[i]]))]
    print(f'# fibres: Python {len(ip)}, Rust {len(ir)}, common {len(ids)}, directly fitted {len(direct)}')
    kp = [ip[i] for i in direct]
    kr = [ir[i] for i in direct]
    for col, scale, label in (('z', C, 'v* (km/s)'), ('e_z', C, 'e_v* (km/s)'), ('disp', 1, 'sigma* (km/s)'),
                              ('e_disp', 1, 'e_sigma* (km/s)'), ('Av', 1, 'A_V (mag)'), ('e_Av', 1, 'e_A_V (mag)')):
        if col in rp.columns.names and col in rr.columns.names:
            compare(label, np.asarray(rp[col], float)[kp] * scale, np.asarray(rr[col], float)[kr] * scale)
    for line in LINES:
        col = f'flux_{line}_best_C01'
        ep = [x for x in hp if x.name.startswith('BEST_ELINES') and x.name.endswith('_C01') and col in x.columns.names]
        er = [x for x in hr if x.name.startswith('BEST_ELINES') and x.name.endswith('_C01') and col in x.columns.names]
        if not (ep and er):
            continue
        jp = {str(i).strip(): k for k, i in enumerate(ep[0].data['id'])}
        jr = {str(i).strip(): k for k, i in enumerate(er[0].data['id'])}
        common = [i for i in jp if i in jr]
        compare(f'{line} flux (all fibres)', np.asarray(ep[0].data[col], float)[[jp[i] for i in common]],
                np.asarray(er[0].data[col], float)[[jr[i] for i in common]])
    if len(sys.argv) > 3:
        text = open(sys.argv[3], errors='replace').read().splitlines()
        used = sum(1 for t in text if t.startswith('# Stellar GRID_SELF fiber') and 'failed' not in t)
        failed = sum(1 for t in text if t.startswith('# Stellar GRID_SELF fiber') and 'failed' in t)
        summary = [t for t in text if t.startswith('# Stellar GRID_SELF summary')]
        print(f'# Rust log: GRID_SELF narrow grid used {used}, failed {failed}')
        for t in summary:
            print(t)


if __name__ == '__main__':
    main()
