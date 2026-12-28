"""Replay of lvmdap/pek_tools_PM_dependent.py::_table_value against src/pek_tools.rs::table_value.

The PM-dependent copy inlines _measurement_column (AST-identical lookup: direct key, then the unique
`^field_prefix_(\\d+(?:\\.\\d+)?)suffix$` match within 0.004 A) and moves `tab[key]` inside the try. On astropy
Tables `tab[key]` of an existing key never raises ValueError/TypeError/IndexError, so the two functions coincide.
Shown by (1) the whole check_pek_helpers real-measurement sweep (4 real SFrames, flux_elines tables, masked/float32/
text/bool/int columns, renamed columns, negative and out-of-range indices) with the pinned PM-dependent function
substituted for pek_tools._table_value, and (2) the batch-17 adversarial column-name sets built from the shipped DAP
output's NP_ELINES columns (suffixes starting with digits such as '5' and '1.5', 0.0039/0.0041 A offsets, trailing
'\\n' names, ambiguous candidates, non-numeric and underscore-free keys, None/NaN/inf values)."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pek_helpers as H
from check_wls import native_driver, reference


def pm_namespace(ref):
    g = H._orig_namespace(ref)
    reference(ref, "lvmdap/pek_tools_PM_dependent.py", {"_table_value"}, g)  # overrides pek_tools._table_value
    return g


def adversarial(ref):
    g = pm_namespace(ref)
    rng = np.random.default_rng(1717)
    with fits.open(Path(ref) / "_examples/output_dap/dap-4-00006109.dap.fits.gz") as h:
        cols = [c for e in ("NP_ELINES_B", "NP_ELINES_R", "NP_ELINES_I") for c in h[e].columns.names if c != "id"]
    fields = sorted({c.split("_", 1)[0] for c in cols if "_" in c}); lines = sorted({c.split("_", 1)[1] for c in cols if "_" in c})
    stream, want, texts, n = [], [], [], 0
    for k in range(240):
        field = fields[k % len(fields)]; line = lines[(k * 7) % len(lines)]; prefix, w = line.rsplit("_", 1)
        suffix = ["", "_sec", "_best", "_C01", "5", "1.5", "0"][k % 7]
        names = [f"{f}_{l}{suffix}" for f in fields for l in lines]
        if k % 3 == 0: names = [x for x in names if x != f"{field}_{line}{suffix}"]
        dw = [0.0, 0.003, -0.0039, 0.0041, 0.01][k % 5]
        linekey = f"{prefix}_{float(w) + dw:.3f}" if k % 6 else line
        if k % 10 == 4: names.append(f"{field}_{prefix}_{float(w) + 0.002:.2f}{suffix}")
        if k % 10 == 7: names.append(f"{field}_{prefix}_{float(w):.2f}{suffix}\n")
        if k % 15 == 11: linekey = "nounderscore"
        if k % 15 == 13: linekey = f"{prefix}_abc"
        names = list(dict.fromkeys(names))
        nrow = 3
        t = Table()
        for x in names:
            v = rng.normal(10, 5, nrow); r = rng.random(nrow); v[r < 0.1] = np.nan; v[(r >= 0.1) & (r < 0.15)] = np.inf
            t[x] = MaskedColumn(v, mask=rng.random(nrow) < 0.1) if k % 2 else v
        stream += [2, *H.enc_table(t)]
        for i in (0, 2, -1, 3):
            stream += [4, i, *H.text(field), *H.text(linekey), *H.text(suffix)]
            try:
                v = g["_table_value"](t, i, field, linekey, suffix, default=-999.5); want += [0.0, v]; n += 1
            except ValueError as ex:
                want.append(1.0); texts.append(str(ex))
    return stream, want, texts, n


def main():
    ref, root = sys.argv[1], sys.argv[2]
    H._orig_namespace = H.namespace
    H.namespace = pm_namespace
    H.main()  # full real-measurement sweep with the PM-dependent _table_value
    stream, want, texts, n = adversarial(ref)
    with native_driver(None, H.DRIVER) as run:
        raw = run(np.asarray(stream, float).tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float); want = np.array(want, float)
    if got_texts != texts or got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        print("MISMATCH", len(got_texts), len(texts), got.size, want.size); sys.exit(1)
    print(f"PM_dependent _table_value: adversarial name sets {n} values + {len(texts)} ValueErrors identical ({want.size} values)")


if __name__ == "__main__":
    main()
