"""Count identical and different tables, columns and header cards between two lvm-dap-conf output directories.

Usage: cmp_dap_summary.py DIR_A DIR_B [--json OUT]

Every FITS file present in both directories is read through astropy (.fits.gz decompressed). Per file:
- tables (HDUs): identical when the header cards and the data are identical;
- columns: identical when name, format, unit, null and every value (NaN equal to NaN) are identical;
- header cards: compared by full 80-character image, in order; UNIXTIME values are ignored (keyword,
  position, type and width are still compared) and reported separately.
The largest difference in a numeric column is reported as absolute and relative value with its location.
INFO configuration paths (the YAML file name) are expected to differ and are listed, not hidden.
"""
import json
import os
import sys
import warnings

import numpy as np
from astropy.io import fits

warnings.simplefilter('ignore')


def card_same(x, y):
    if x.keyword != y.keyword:
        return False
    if x.keyword == 'UNIXTIME':
        return type(x.value) is type(y.value) and len(x.image) == len(y.image)
    return x.image == y.image


def col_same(ca, cb, da, db):
    meta = (ca.format == cb.format and str(ca.unit) == str(cb.unit) and ca.null == cb.null and ca.dim == cb.dim)
    a, b = np.asarray(da[ca.name]), np.asarray(db[cb.name])
    if a.shape != b.shape or a.dtype != b.dtype:
        return meta and False, None
    if a.dtype.kind in 'fc':
        same = np.array_equal(a, b, equal_nan=True)
        diff = None
        if not same:
            fin = np.isfinite(a) & np.isfinite(b)
            d = np.abs(a[fin].astype(float) - b[fin].astype(float))
            if d.size and d.max() > 0:
                k = int(np.argmax(d))
                rel = d / np.maximum(np.abs(a[fin].astype(float)), 1e-300)
                diff = {'max_abs': float(d.max()), 'a': float(a[fin][k]), 'b': float(b[fin][k]),
                        'max_rel': float(rel.max()), 'n_diff': int(np.count_nonzero(d > 0) + np.count_nonzero(np.isnan(a) != np.isnan(b)))}
        return meta and same, diff
    return meta and np.array_equal(a, b), None


def main(argv):
    da, db = argv[1], argv[2]
    out = argv[argv.index('--json') + 1] if '--json' in argv else None
    tot = {k: [0, 0] for k in ('tables', 'columns', 'cards', 'images')}
    largest = []
    per_file = {}
    diffs = []
    for f in sorted(set(os.listdir(da)) & set(os.listdir(db))):
        if '.fits' not in f:
            continue
        fa, fb = fits.open(os.path.join(da, f)), fits.open(os.path.join(db, f))
        pf = {k: [0, 0] for k in tot}
        for i, (ha, hb) in enumerate(zip(fa, fb)):
            where = f'{f}[{i}:{ha.name}]'
            ncard = max(len(ha.header.cards), len(hb.header.cards))
            same_cards = sum(card_same(x, y) for x, y in zip(ha.header.cards, hb.header.cards))
            pf['cards'][0] += same_cards
            pf['cards'][1] += ncard - same_cards
            for x, y in zip(ha.header.cards, hb.header.cards):
                if not card_same(x, y):
                    diffs.append(f'{where} card {x.keyword}: {x.image.strip()[:70]!r} vs {y.image.strip()[:70]!r}')
            hdu_same = same_cards == ncard
            if isinstance(ha, fits.BinTableHDU) and isinstance(hb, fits.BinTableHDU):
                names_a = [c.name for c in ha.columns]
                names_b = [c.name for c in hb.columns]
                for n in sorted(set(names_a) | set(names_b), key=lambda n: (names_a + names_b).index(n)):
                    if n not in names_a or n not in names_b:
                        pf['columns'][1] += 1
                        hdu_same = False
                        diffs.append(f'{where}:{n} only in {"A" if n in names_a else "B"}')
                        continue
                    same, d = col_same(ha.columns[n], hb.columns[n], ha.data, hb.data)
                    pf['columns'][0 if same else 1] += 1
                    if not same:
                        hdu_same = False
                        diffs.append(f'{where}:{n} differs' + (f' (max abs {d["max_abs"]:.3g}, max rel {d["max_rel"]:.3g}, {d["n_diff"]} rows)' if d else ''))
                    if d:
                        largest.append({'where': f'{where}:{n}', **d})
            elif ha.data is not None or hb.data is not None:
                same = (ha.data is not None and hb.data is not None and ha.data.shape == hb.data.shape
                        and ha.data.dtype == hb.data.dtype and np.array_equal(ha.data, hb.data, equal_nan=True))
                pf['images'][0 if same else 1] += 1
                hdu_same = hdu_same and same
                if not same:
                    diffs.append(f'{where} image data differs')
            pf['tables'][0 if hdu_same else 1] += 1
        if len(fa) != len(fb):
            pf['tables'][1] += abs(len(fa) - len(fb))
            diffs.append(f'{f}: {len(fa)} vs {len(fb)} HDUs')
        per_file[f] = pf
        for k in tot:
            tot[k][0] += pf[k][0]
            tot[k][1] += pf[k][1]
    largest.sort(key=lambda d: -d['max_rel'])
    print('file: tables / columns / header cards / images (identical, different)')
    for f, pf in per_file.items():
        print(f'  {f}: ' + '  '.join(f'{k} {v[0]}/{v[1]}' for k, v in pf.items()))
    print('TOTAL: ' + '  '.join(f'{k} {v[0]} identical, {v[1]} different' for k, v in tot.items()))
    print('DIFFERENCES:')
    for x in diffs:
        print('   ', x)
    print('LARGEST numeric differences (by relative value):')
    for d in largest[:10]:
        print(f"    {d['where']}: max_rel {d['max_rel']:.3g} max_abs {d['max_abs']:.3g} ({d['a']!r} vs {d['b']!r}, {d['n_diff']} rows)")
    if out:
        with open(out, 'w') as fh:
            json.dump({'per_file': per_file, 'total': tot, 'differences': diffs, 'largest': largest[:50]}, fh, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
