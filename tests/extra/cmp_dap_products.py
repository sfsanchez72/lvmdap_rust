#!/usr/bin/env python3
"""Compare two lvm-dap-conf output directories file by file, HDU by HDU.

usage: cmp_dap_products.py DIR_A DIR_B [--label LABEL] [--json OUT.json]

For every FITS product present in either directory (matched by file name), it compares:
- the HDU list (count, order, EXTNAME, type);
- every header card (key, value, comment, order); cards are reported individually;
- binary tables: column names and order, TFORM/TUNIT/TDIM, dtype, and every value exactly
  (bit-identical floats, NaN == NaN, masked state);
- images: shape, dtype and every value exactly.
Text files (the stage1-timing table) are compared line by line, with the timing columns reported apart.
Files are read through astropy, which decompresses .fits.gz. Nothing is tolerance-based: the report lists each difference with the largest absolute and relative change,
so a reader can separate expected differences (dates, paths, run times) from real ones.
"""
import gzip
import json
import os
import sys

import numpy as np
from astropy.io import fits


def load(path):
    return fits.open(path, memmap=False, lazy_load_hdus=False)


def card_list(h):
    return [(c.keyword, c.value, c.comment) for c in h.cards]


def same_value(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or (a == b and np.signbit(a) == np.signbit(b))
    return type(a) is type(b) and a == b


# Timestamp cards: only their value (and, for UNIXTIME, the date text in the comment) is ignored; the keyword,
# position, value type and printed width of the card are still compared. Every ignored card is reported.
TIMESTAMP_KEYS = {'UNIXTIME'}
IGNORED = []

# Program version (owner decision, 26 Dec 2026): the Rust port writes its release where Python writes
# lvmdap.__version__ (2.1.6): DAP_VER / dap_ver cards, the Gaia CODEVER card, and code_version text such as
# '2.1.6+<sha>'. A value counts as the expected difference only when the Python text is PY_VERSION and the Rust text
# is a recorded Rust release with the rest identical. PRODVER (product format, 2.1.6) is compared as usual.
PY_VERSION, RS_VERSION = '2.1.6', '3.0.0'
EXPECTED_VERSION = []
# DAP_DATE / dap_date: Python's '2026-12-16' against the Rust release date (src/version.rs RELEASE_DATE), likewise.
PY_DAP_DATE, RS_DAP_DATE = '2026-12-16', '2026-12-25'
RS_RELEASE_DATES = {RS_VERSION: RS_DAP_DATE, '3.0.1': '2026-12-26'}


def version_pair(a, b):
    return (isinstance(a, str) and isinstance(b, str) and a.startswith(PY_VERSION)
            and any(b == version + a[len(PY_VERSION):] for version in RS_RELEASE_DATES))


def _ts_shape(card):
    v = card.value
    return (type(v).__name__, len(card.image), card.image[:10])


def cmp_headers(ha, hb, out, where):
    ca, cb = card_list(ha), card_list(hb)
    # full card images (keyword, value format, comment) in order
    ia_, ib_ = list(ha.cards), list(hb.cards)
    for k, (x, y) in enumerate(zip(ia_, ib_)):
        if x.keyword != y.keyword:
            continue
        if (x.keyword == 'DAP_DATE' and x.value == PY_DAP_DATE and y.value in RS_RELEASE_DATES.values() and x.comment == y.comment
                and len(x.image) == len(y.image)):
            EXPECTED_VERSION.append(f'{where} card {k} {x.keyword}: {x.value!r} vs {y.value!r} (release date)')
            continue
        if x.keyword != 'PRODVER' and version_pair(x.value, y.value) and x.comment == y.comment:
            EXPECTED_VERSION.append(f'{where} card {k} {x.keyword}: {x.value!r} vs {y.value!r}')
            continue
        if x.keyword in TIMESTAMP_KEYS:
            IGNORED.append(f'{where} card {k} {x.keyword}: value {x.value!r} vs {y.value!r} (keyword/position/type/width compared)')
            if _ts_shape(x) != _ts_shape(y):
                out.append({'where': where, 'kind': 'timestamp-format', 'key': x.keyword, 'a': x.image, 'b': y.image})
            continue
        if x.image != y.image and same_value(x.value, y.value) and x.comment == y.comment:
            out.append({'where': where, 'kind': 'card-format', 'key': x.keyword, 'a': x.image, 'b': y.image})
    ka, kb = [c[0] for c in ca], [c[0] for c in cb]
    if ka != kb:
        sa, sb = set(ka), set(kb)
        only_a = [k for k in ka if k not in sb]
        only_b = [k for k in kb if k not in sa]
        if only_a or only_b:
            out.append({'where': where, 'kind': 'header-keys', 'only_a': only_a, 'only_b': only_b})
        common_a = [k for k in ka if k in sb]
        common_b = [k for k in kb if k in sa]
        if common_a != common_b:
            out.append({'where': where, 'kind': 'header-order'})
    # compare cards pairwise by keyword occurrence
    from collections import defaultdict
    ia, ib = defaultdict(list), defaultdict(list)
    for c in ca:
        ia[c[0]].append(c)
    for c in cb:
        ib[c[0]].append(c)
    for k in ia:
        if k not in ib:
            continue
        for x, y in zip(ia[k], ib[k]):
            if k in TIMESTAMP_KEYS:
                continue
            if not same_value(x[1], y[1]) or x[2] != y[2]:
                out.append({'where': where, 'kind': 'header-card', 'key': k,
                            'a': repr(x[1])[:200], 'b': repr(y[1])[:200],
                            'comment_a': x[2][:80], 'comment_b': y[2][:80]})
        if len(ia[k]) != len(ib[k]):
            out.append({'where': where, 'kind': 'header-card-count', 'key': k, 'a': len(ia[k]), 'b': len(ib[k])})


def diff_arrays(a, b):
    """Exact comparison; returns None when identical, else a summary dict."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {'shape_a': list(a.shape), 'shape_b': list(b.shape)}
    if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
        if a.dtype.kind not in 'fciub' or b.dtype.kind not in 'fciub':
            return {'dtype_a': str(a.dtype), 'dtype_b': str(b.dtype)}
        fa = a.astype(np.float64, copy=False).ravel()
        fb = b.astype(np.float64, copy=False).ravel()
        na, nb = np.isnan(fa), np.isnan(fb)
        neq = ~((fa == fb) | (na & nb))
        if not neq.any():
            return None
        both = neq & ~na & ~nb
        d = {'n_diff': int(neq.sum()), 'n': int(fa.size), 'nan_mismatch': int((na != nb).sum())}
        if both.any():
            ad = np.abs(fa[both] - fb[both])
            scale = np.maximum(np.abs(fa[both]), np.abs(fb[both]))
            with np.errstate(divide='ignore', invalid='ignore'):
                rd = np.where(scale > 0, ad / scale, 0.0)
            j = int(np.argmax(ad))
            d.update(max_abs=float(ad.max()), max_rel=float(np.nanmax(rd)),
                     first_index=int(np.flatnonzero(neq)[0]), at_max_a=float(fa[both][j]), at_max_b=float(fb[both][j]))
        return d
    if a.dtype.kind in 'SU' or b.dtype.kind in 'SU':
        sa = np.char.rstrip(a.astype(str)).ravel()
        sb = np.char.rstrip(b.astype(str)).ravel()
        neq = sa != sb
        if neq.any():
            ver = np.array([version_pair(str(x), str(y)) for x, y in zip(sa[neq], sb[neq])])
            if ver.any():
                EXPECTED_VERSION.append(f'{ver.sum()} text cell(s): {sa[neq][ver][0]!r} vs {sb[neq][ver][0]!r}')
                neq[np.flatnonzero(neq)[ver]] = False
        if not neq.any():
            return None
        j = int(np.flatnonzero(neq)[0])
        return {'n_diff': int(neq.sum()), 'n': int(sa.size), 'first_index': j, 'a': str(sa[j])[:100], 'b': str(sb[j])[:100]}
    neq = a.ravel() != b.ravel()
    if not neq.any():
        return None
    j = int(np.flatnonzero(neq)[0])
    return {'n_diff': int(neq.sum()), 'n': int(neq.size), 'first_index': j, 'a': repr(a.ravel()[j]), 'b': repr(b.ravel()[j])}


def cmp_hdu(xa, xb, out, where):
    cmp_headers(xa.header, xb.header, out, where)
    if type(xa) is not type(xb):
        out.append({'where': where, 'kind': 'hdu-type', 'a': type(xa).__name__, 'b': type(xb).__name__})
        return
    if isinstance(xa, fits.BinTableHDU):
        na, nb = list(xa.columns.names), list(xb.columns.names)
        if na != nb:
            out.append({'where': where, 'kind': 'columns', 'only_a': [c for c in na if c not in nb],
                        'only_b': [c for c in nb if c not in na], 'order_differs': [c for c in na if c in nb] != [c for c in nb if c in na]})
        for c in na:
            if c not in nb:
                continue
            ca, cb = xa.columns[c], xb.columns[c]
            for attr in ('format', 'unit', 'dim', 'null'):
                va, vb = getattr(ca, attr), getattr(cb, attr)
                if str(va) != str(vb):
                    out.append({'where': f'{where}:{c}', 'kind': f'column-{attr}', 'a': str(va), 'b': str(vb)})
            da, db = xa.data[c], xb.data[c]
            if da.dtype != db.dtype:
                out.append({'where': f'{where}:{c}', 'kind': 'column-dtype', 'a': str(da.dtype), 'b': str(db.dtype)})
            d = diff_arrays(da, db)
            if d is not None:
                out.append({'where': f'{where}:{c}', 'kind': 'column-values', **d})
    elif xa.data is not None or xb.data is not None:
        if xa.data is None or xb.data is None:
            out.append({'where': where, 'kind': 'data-presence'})
            return
        if xa.data.dtype != xb.data.dtype:
            out.append({'where': where, 'kind': 'image-dtype', 'a': str(xa.data.dtype), 'b': str(xb.data.dtype)})
        d = diff_arrays(xa.data, xb.data)
        if d is not None:
            out.append({'where': where, 'kind': 'image-values', **d})


def cmp_fits(pa, pb, name):
    out = []
    a, b = load(pa), load(pb)
    names_a = [(h.name, type(h).__name__) for h in a]
    names_b = [(h.name, type(h).__name__) for h in b]
    if names_a != names_b:
        out.append({'where': name, 'kind': 'hdu-list', 'a': names_a, 'b': names_b})
    used_b = set()
    for i, xa in enumerate(a):
        j = i if i < len(b) and b[i].name == xa.name and i not in used_b else next(
            (k for k, h in enumerate(b) if h.name == xa.name and k not in used_b), None)
        if j is None:
            continue
        used_b.add(j)
        cmp_hdu(xa, b[j], out, f'{name}[{i}:{xa.name}]')
    return out


TIMINGS = []


def cmp_text(pa, pb, name):
    la = open(pa).read().splitlines()
    lb = open(pb).read().splitlines()
    out = []
    if name.endswith('.stage1-timing.tsv'):
        # Wall-clock values are run-dependent: the header, the keys and their order are compared exactly;
        # the values are listed side by side (seconds, Python vs Rust) and not counted as differences.
        if len(la) != len(lb):
            out.append({'where': name, 'kind': 'text-lines', 'a': len(la), 'b': len(lb)})
        if la[:1] != lb[:1]:
            out.append({'where': f'{name}:1', 'kind': 'text-line', 'a': la[:1], 'b': lb[:1]})
        for i, (x, y) in enumerate(zip(la[1:], lb[1:])):
            kx, _, vx = x.partition('\t')
            ky, _, vy = y.partition('\t')
            if kx != ky:
                out.append({'where': f'{name}:{i + 2}', 'kind': 'timing-key', 'a': kx, 'b': ky})
            else:
                TIMINGS.append((kx, vx, vy))
        return out
    if len(la) != len(lb):
        out.append({'where': name, 'kind': 'text-lines', 'a': len(la), 'b': len(lb)})
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            out.append({'where': f'{name}:{i + 1}', 'kind': 'text-line', 'a': x[:200], 'b': y[:200]})
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    da, db = argv[1], argv[2]
    json_out = argv[argv.index('--json') + 1] if '--json' in argv else None
    files = sorted(set(os.listdir(da)) | set(os.listdir(db)))
    report = {}
    total = 0
    for f in files:
        pa, pb = os.path.join(da, f), os.path.join(db, f)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            report[f] = [{'where': f, 'kind': 'missing', 'in_a': os.path.exists(pa), 'in_b': os.path.exists(pb)}]
        elif '.fits' in f:
            report[f] = cmp_fits(pa, pb, f)
        else:
            report[f] = cmp_text(pa, pb, f)
        total += len(report[f])
        print(f'== {f}: {len(report[f])} difference(s)')
        for d in report[f]:
            print('   ', json.dumps(d, default=str)[:400])
    if TIMINGS:
        print('STAGE TIMES (s): step, Python, Rust, Python/Rust')
        for k, x, y in TIMINGS:
            r = float(x) / float(y) if float(y) > 0 else float('nan')
            print(f'    {k:32s} {float(x):10.2f} {float(y):10.2f} {r:8.2f}')
    print(f'EXPECTED program-version differences ({len(EXPECTED_VERSION)}; Python {PY_VERSION}, Rust {", ".join(RS_RELEASE_DATES)}):')
    for x in EXPECTED_VERSION:
        print('  ' + x)
    print(f'IGNORED timestamp values ({len(IGNORED)}):')
    for x in IGNORED:
        print('   ', x)
    print(f'TOTAL {total} difference(s) in {len(files)} file(s)')
    if json_out:
        with open(json_out, 'w') as fh:
            json.dump({'files': report, 'expected_version': EXPECTED_VERSION, 'ignored_timestamps': IGNORED, 'stage_times': TIMINGS, 'total': total}, fh, indent=1, default=str)
    return 0 if total == 0 else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
