"""Replay of Claude's port of lvmdap.dap_tools.get_DAP_tab (src/get_dap_tab.rs).

Inputs come from a real legacy DAP product (DAP 1.2, PT/RSP/COEFFS/PM_ELINES/NP_ELINES_B/R/I/PM_KEL, read-only).
Each case is written as one scratch FITS file. Python and Rust read the same file with `Table(hdu.data)`, and
both call get_DAP_tab on those tables. Cases:
- the whole product, kel_ext 0 and 1, verbose off and on;
- 300-fibre subsets with fibres missing from RSP, NP bands, PE lines, KEL and COEFFS (masked joins), plus NaN,
  zero and negative wl rows and non-eline models;
- error paths: missing columns in RSP/PE/COEFFS, an existing target name, no positive wl (UnboundLocalError),
  kel_ext 1 without a KEL table.
Compared: every column (name, order, dtype, mask, unit, description, data bits) and stdout, or the exception text.

usage: python3 check_get_dap_tab.py REF PRODUCT.dap.fits.gz
"""
import ast
import contextlib
import io
import sys
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, join
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402
from check_read_dap_file import canon  # noqa: E402

NAMES = ("PT", "RSP", "COEFFS", "PE", "NPE_B", "NPE_R", "NPE_I", "KEL")
DRIVER = r'''
use std::io::{BufRead, Write};
use lvmdap_rs::pt_tables::GCol;
fn main() {
    let names = ["PT", "RSP", "COEFFS", "PE", "NPE_B", "NPE_R", "NPE_I", "KEL"];
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let p = std::path::Path::new(a[0]);
        let t: Vec<Option<lvmdap_rs::read_dap::ATable>> = names.iter().map(|n| lvmdap_rs::get_dap_tab::fits_table(p, n).ok()).collect();
        let g = |i: usize| t[i].clone().unwrap();
        let r = lvmdap_rs::get_dap_tab::get_dap_tab(&g(0), &g(1), &g(2), &g(3), &g(4), &g(5), &g(6), t[7].as_ref(), a[1].parse().unwrap(), a[2] == "1");
        match r {
            Ok((tab, out)) => {
                let mut f = std::io::BufWriter::new(std::fs::File::create(a[3]).unwrap());
                for (name, c) in &tab {
                    let m = c.mask.as_ref();
                    let masked = |i: usize| m.is_some_and(|m| m[i]);
                    let vals: Vec<String> = match &c.data {
                        GCol::Int(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { x.to_string() }).collect(),
                        GCol::Bool(v) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { (*x as u8).to_string() }).collect(),
                        GCol::F32(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { format!("{:08x}", x.to_bits()) }).collect(),
                        GCol::F64(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { format!("{:016x}", x.to_bits()) }).collect(),
                        GCol::Str(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { x.clone() }).collect(),
                    };
                    let ms = match m { None => "None".to_string(), Some(m) => m.iter().map(|&b| if b { '1' } else { '0' }).collect() };
                    writeln!(f, "{name}\t{}\t{ms}\t{}\t{}\t{}", c.data.dtype(), c.unit.clone().unwrap_or("None".into()),
                             c.description.clone().unwrap_or("None".into()), vals.join("\x1f")).unwrap();
                }
                println!("OK\x1e{}", out.replace('\n', "\\n"));
            }
            Err(e) => println!("ERR\x1e{}", e.replace('\n', " ")),
        }
    }
}
'''


def load(path):
    with fits.open(path) as h:
        return {n: (Table(h[n].data) if n in h else None) for n in NAMES}


def make_cases(product, tmp):
    with fits.open(product) as h:
        src = {"PT": Table(h["PT"].data), "RSP": Table(h["RSP"].data), "COEFFS": Table(h["COEFFS"].data),
               "PE": Table(h["PM_ELINES"].data), "NPE_B": Table(h["NP_ELINES_B"].data), "NPE_R": Table(h["NP_ELINES_R"].data),
               "NPE_I": Table(h["NP_ELINES_I"].data), "KEL": Table(h["PM_KEL"].data)}
    cases = []

    def save(label, tabs, kel_ext=0, verbose=False):
        p = Path(tmp) / f"{label}.fits"
        hl = fits.HDUList([fits.PrimaryHDU()] + [fits.BinTableHDU(t, name=n) for n, t in tabs.items() if t is not None])
        hl.writeto(p, overwrite=True)
        cases.append((label, p, kel_ext, verbose))

    ids = [str(x).strip() for x in src["PT"]["id"]]
    keep = set(ids[:300])

    def sub(t, drop_every=0, offset=0):
        rows = [i for i, x in enumerate(t["id"]) if str(x).strip() in keep]
        if drop_every:
            idset = sorted({str(t["id"][i]).strip() for i in rows})
            gone = set(idset[offset::drop_every])
            rows = [i for i in rows if str(t["id"][i]).strip() not in gone]
        return t[rows]

    save("full", src)
    save("full-kel-verbose", src, kel_ext=1, verbose=True)
    s = {"PT": sub(src["PT"]), "RSP": sub(src["RSP"], 7), "COEFFS": sub(src["COEFFS"], 11, 3), "PE": sub(src["PE"], 9, 1),
         "NPE_B": sub(src["NPE_B"], 5), "NPE_R": sub(src["NPE_R"], 6, 2), "NPE_I": sub(src["NPE_I"]), "KEL": sub(src["KEL"], 4, 1)}
    save("subset", s)
    save("subset-kel-verbose", s, kel_ext=1, verbose=True)
    pe = s["PE"].copy()
    pe["wl"][0:3] = [np.nan, 0.0, -5.0]
    pe["model"][3] = "cont"
    wl = pe["wl"].copy()
    # one line missing for every third fibre
    lines = np.unique(np.asarray(wl)[np.isfinite(wl) & (np.asarray(wl) > 0)])
    drop = [i for i, x in enumerate(pe["id"]) if i % 3 == 0 and pe["wl"][i] == lines[2]]
    pe.remove_rows(drop)
    save("pe-odd-wl", dict(s, PE=pe), kel_ext=1)
    save("err-rsp-noAv", dict(s, RSP=s["RSP"][[c for c in s["RSP"].colnames if c != "Av"]]))
    r2 = s["RSP"].copy()
    r2["Av_st"] = 1.0
    save("err-rsp-exists", dict(s, RSP=r2))
    save("err-pe-noevel", dict(s, PE=s["PE"][[c for c in s["PE"].colnames if c != "e_vel"]]))
    save("err-coeffs-noteff", dict(s, COEFFS=s["COEFFS"][[c for c in s["COEFFS"].colnames if c != "TEFF"]]))
    pe3 = s["PE"].copy()
    pe3["wl"][:] = -1.0
    save("err-pe-nowl", dict(s, PE=pe3))
    pe4 = s["PE"].copy()
    pe4["model"][:] = "cont"
    save("err-pe-nomodel", dict(s, PE=pe4))
    save("err-kel-missing", dict(s, KEL=None), kel_ext=1)
    save("kel-ignored", dict(s, KEL=None), kel_ext=0, verbose=True)
    return cases


def main():
    ref, product = sys.argv[1], sys.argv[2]
    src = Path(ref, "lvmdap/dap_tools.py").read_text()
    nodes = [n for n in ast.parse(src).body if getattr(n, "name", "") in ("get_DAP_tab", "list_columns")]
    import math
    ns = {"np": np, "join": join, "math": math}
    exec(compile(ast.Module(nodes, []), "dap_tools.py", "exec"), ns)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        cases = make_cases(product, tmp)
        dumps = [str(Path(tmp) / f"rs{i}.tsv") for i in range(len(cases))]
        with native_driver(None, DRIVER) as run:
            got = run("".join(f"{p}\t{k}\t{int(v)}\t{d}\n" for (_, p, k, v), d in zip(cases, dumps)).encode()).decode().split("\n")[:-1]
        for (label, path, kel_ext, verbose), g, dump in zip(cases, got, dumps):
            t = load(path)
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    tab = ns["get_DAP_tab"](t["PT"], t["RSP"], t["COEFFS"], t["PE"], t["NPE_B"], t["NPE_R"], t["NPE_I"],
                                            t["KEL"], kel_ext=kel_ext, verbose=verbose)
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
            print(f"  {label} kel_ext={kel_ext} verbose={verbose}: {'ok' if ok else 'MISMATCH'} {desc}")
            if not ok and g != want:
                print("    py", want[:300], "\n    rs", g[:300])
    print(f"get_DAP_tab: {len(cases)} cases ({Path(product).name}); tables, masks, dtypes, stdout or exception text; mismatches {bad}")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
