"""Export the Python BEST masked-blend reference (degen_mask_ref, Python e6ffeb2) to raw arrays for the Rust replay,
and compare the Rust output with best_after.npz.

usage: degen_mask_ref_export.py export REF_DIR OUT_DIR
       degen_mask_ref_export.py compare REF_DIR OUT_DIR
"""
import sys
import numpy as np

mode, ref, out = sys.argv[1:4]
a = np.load(f'{ref}/inputs.npz')
if mode == 'export':
    gas = a['gas']
    nrow, nw = gas.shape
    np.asarray([nrow, nw, a['sigma_limits'][0], a['sigma_limits'][1], a['n_resolution'], a['n_width'], a['n_sigma']],
               '<f8').tofile(f'{out}/params.f64')
    for k in ('wave', 'gas', 'error', 'anchor'):
        np.asarray(a[k], '<f8').tofile(f'{out}/{k}.f64')
    np.asarray(a['lsf'], '<f8').tofile(f'{out}/lsf.f64')          # float32 -> float64 exactly, as np.interp does
    np.asarray(a['bad'], '<f8').tofile(f'{out}/bad.f64')
    open(f'{out}/keys.txt', 'w').write('\n'.join(str(k) for k in a['keys']) + '\n')
    b = np.load(f'{ref}/best_before.npz')
    open(f'{out}/before_names.txt', 'w').write('\n'.join(b.files) + '\n')
    np.concatenate([np.asarray(b[k], '<f8') for k in b.files]).tofile(f'{out}/before.f64')
else:
    after = np.load(f'{ref}/best_after.npz')
    names = open(f'{out}/rust_after_names.txt').read().split('\n')[:-1]
    data = np.fromfile(f'{out}/rust_after.f64', '<f8').reshape(len(names), -1)
    rust = dict(zip(names, data))
    missing = [k for k in after.files if k not in rust]
    extra = [k for k in rust if k not in after.files]
    differ = []
    for k in after.files:
        if k in rust:
            p, r = np.asarray(after[k], float), rust[k]
            same = (p == r) | (np.isnan(p) & np.isnan(r))
            if not same.all():
                differ.append((k, int((~same).sum()), float(np.nanmax(np.abs(p - r)))))
    print(f'columns: python {len(after.files)}, rust {len(rust)}, missing {len(missing)}, extra {len(extra)}')
    print(f'columns not bit-identical: {len(differ)}')
    for d in differ[:20]:
        print('  ', d)
    for row, key in ((2, 'Hbeta_4861.36'), (37, 'HeI_4471.48')):
        print(row, key, *(repr(rust[f'{f}_{key}_best'][row]) for f in ('flux', 'e_flux', 'degen')))
