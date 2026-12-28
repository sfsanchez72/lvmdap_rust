"""Replay of Claude's port of lvmdap.dap_tools.read_DAP_file_v120 (src/get_dap_tab.rs::read_dap_file_v120).

Input: a real legacy DAP 1.2 product (PT/RSP/COEFFS/PM_ELINES/NP_ELINES_B/R/I/PM_KEL/ELINES_SIGMA_CHI, read-only).
Each case is one scratch FITS file read by both sides:
- the whole product, verbose off and on;
- a 300-fibre subset with fibres missing from SIGMA_CHI and KEL (masked joins), verbose on;
- without PM_KEL, without ELINES_SIGMA_CHI, and without both (the bare-except messages);
- errors: no RSP extension (KeyError), RSP without Av (rename KeyError).
Compared: every column (name, order, dtype, mask, unit, description, data bits) and stdout, or the exception text.

usage: python3 check_read_dap_file_v120.py REF PRODUCT.dap.fits.gz
"""
import ast
import contextlib
import io
import math
import sys
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, join
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402
from check_read_dap_file import canon  # noqa: E402
import check_get_dap_tab as cg  # noqa: E402

DRIVER = cg.DRIVER.replace(
    """        let t: Vec<Option<lvmdap_rs::read_dap::ATable>> = names.iter().map(|n| lvmdap_rs::get_dap_tab::fits_table(p, n).ok()).collect();
        let g = |i: usize| t[i].clone().unwrap();
        let r = lvmdap_rs::get_dap_tab::get_dap_tab(&g(0), &g(1), &g(2), &g(3), &g(4), &g(5), &g(6), t[7].as_ref(), a[1].parse().unwrap(), a[2] == "1");""",
    """        let _ = names;
        let r = lvmdap_rs::get_dap_tab::read_dap_file_v120(p, a[2] == "1");""")
assert "read_dap_file_v120" in DRIVER

EXTS = ("PT", "RSP", "COEFFS", "PM_ELINES", "NP_ELINES_B", "NP_ELINES_R", "NP_ELINES_I", "PM_KEL", "ELINES_SIGMA_CHI")


def make_cases(product, tmp):
    with fits.open(product) as h:
        src = {n: Table(h[n].data) for n in EXTS}
    cases = []

    def save(label, tabs, verbose=False):
        p = Path(tmp) / f"{label}.fits"
        fits.HDUList([fits.PrimaryHDU()] + [fits.BinTableHDU(t, name=n) for n, t in tabs.items() if t is not None]).writeto(p)
        cases.append((label, p, verbose))

    keep = {str(x).strip() for x in src["PT"]["id"][:300]}

    def sub(t, drop_every=0, offset=0):
        rows = [i for i, x in enumerate(t["id"]) if str(x).strip() in keep]
        if drop_every:
            idset = sorted({str(t["id"][i]).strip() for i in rows})
            gone = set(idset[offset::drop_every])
            rows = [i for i in rows if str(t["id"][i]).strip() not in gone]
        return t[rows]

    save("full", src)
    save("full-verbose", src, verbose=True)
    s = {n: sub(t) for n, t in src.items()}
    s["ELINES_SIGMA_CHI"] = sub(src["ELINES_SIGMA_CHI"], 5, 2)
    s["PM_KEL"] = sub(src["PM_KEL"], 4, 1)
    save("subset-verbose", s, verbose=True)
    save("no-kel", dict(s, PM_KEL=None), verbose=True)
    save("no-sigma", dict(s, ELINES_SIGMA_CHI=None), verbose=True)
    save("no-kel-no-sigma", dict(s, PM_KEL=None, ELINES_SIGMA_CHI=None))
    save("err-no-rsp", dict(s, RSP=None))
    save("err-rsp-noAv", dict(s, RSP=s["RSP"][[c for c in s["RSP"].colnames if c != "Av"]]))
    return cases


def main():
    ref, product = sys.argv[1], sys.argv[2]
    src = Path(ref, "lvmdap/dap_tools.py").read_text()
    nodes = [n for n in ast.parse(src).body if getattr(n, "name", "") in ("read_DAP_file_v120", "list_columns")]
    ns = {"np": np, "join": join, "math": math, "fits": fits, "Table": Table}
    exec(compile(ast.Module(nodes, []), "dap_tools.py", "exec"), ns)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        cases = make_cases(product, tmp)
        dumps = [str(Path(tmp) / f"rs{i}.tsv") for i in range(len(cases))]
        with native_driver(None, DRIVER) as run:
            got = run("".join(f"{p}\t0\t{int(v)}\t{d}\n" for (_, p, v), d in zip(cases, dumps)).encode()).decode().split("\n")[:-1]
        for (label, path, verbose), g, dump in zip(cases, got, dumps):
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    tab = ns["read_DAP_file_v120"](str(path), verbose=verbose)
                want = "OK\x1e" + out.getvalue().replace("\n", "\\n")
            except Exception as e:  # noqa: BLE001
                tab, want = None, f"ERR\x1e{type(e).__name__}: {e}"
            ok = g == want
            if ok and tab is not None:
                with open(dump) as f:
                    rl = f.read().splitlines()
                pl = list(canon(tab))
                if pl != rl:
                    ok = False
                    k = next((i for i, (a, b) in enumerate(zip(pl, rl)) if a != b), min(len(pl), len(rl)))
                    print(f"    column {k} differs: py {pl[k][:200] if k < len(pl) else None!r}\n                      rs {rl[k][:200] if k < len(rl) else None!r} (counts {len(pl)} {len(rl)})")
            bad += not ok
            desc = want.split("\x1e")[1][:110] if tab is None else f"{len(tab)} rows x {len(tab.colnames)} cols, {sum(hasattr(tab[c], 'mask') for c in tab.colnames)} masked"
            print(f"  {label} verbose={verbose}: {'ok' if ok else 'MISMATCH'} {desc}")
            if not ok and g != want:
                print("    py", want[:300], "\n    rs", g[:300])
    print(f"read_DAP_file_v120: {len(cases)} cases ({Path(product).name}); tables, masks, dtypes, stdout or exception text; mismatches {bad}")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
