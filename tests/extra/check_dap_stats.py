"""Replay dap_core.build_average_measurement_statistics_table and add_average_xsq_statistics on statistics derived
from the real m_lvmSCFrame-00006109 fibres (masked, integer, text, 2-D and None tables; COEFFS rsp groups; PT
coordinates crossing 0/360). Rows are compared bit for bit (strings exactly)."""
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def lit(x):
    x = float(x)
    if math.isnan(x):
        return "f64::NAN"
    if math.isinf(x):
        return "f64::INFINITY" if x > 0 else "f64::NEG_INFINITY"
    return repr(x) if ("." in repr(x) or "e" in repr(x)) else repr(x) + ".0"


def rs_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '".to_string()'


def rs_col(c):
    if c.ndim != 1:
        return "TabCol::Other"
    if c.dtype.kind in "US":
        return "TabCol::Text(vec![" + ",".join(rs_str(str(x)) for x in c) + "])"
    mask = getattr(c, "mask", None)
    if c.dtype.kind in "iu":
        m = "Some(vec![" + ",".join("true" if b else "false" for b in mask) + "])" if isinstance(c, MaskedColumn) else "None"
        return "TabCol::Int(vec![" + ",".join(str(int(x)) for x in np.asarray(c.data if hasattr(c, "data") else c)) + "], " + m + ")"
    data = np.asarray(c, dtype=float)
    m = "Some(vec![" + ",".join("true" if b else "false" for b in np.asarray(mask)) + "])" if isinstance(c, MaskedColumn) else "None"
    return "TabCol::Num(vec![" + ",".join(lit(x) for x in np.asarray(c.data if hasattr(c, "data") else c, dtype=float)) + "], " + m + ")"


def rs_tab(t):
    if t is None:
        return "None"
    return ("Some(Tab{names:vec![" + ",".join(rs_str(n) for n in t.colnames) + "], cols:vec![" +
            ",".join(rs_col(t[n]) for n in t.colnames) + f"], len:{len(t)}}})")


def main():
    ref = sys.argv[1]
    g = {"np": np, "Table": Table}
    reference(ref, "lvmdap/dap_core.py", {"build_average_measurement_statistics_table", "add_average_xsq_statistics"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    nf = F.shape[0]
    with np.errstate(all="ignore"):
        med = np.nanmedian(F, axis=1); emed = np.nanmedian(E, axis=1) / np.sqrt(F.shape[1])
        mx = np.nanmax(F, axis=1); emx = np.nanmax(E, axis=1)
    rng = np.random.default_rng(1222)
    cases = []
    for n_use in (nf, 1, 2):
        sl = slice(0, n_use)
        rsp_tab = Table()
        rsp_tab["id"] = np.arange(n_use)
        rsp_tab["med_flux"] = med[sl]; rsp_tab["e_med_flux"] = emed[sl]
        av = MaskedColumn(mx[sl] / 100.0, mask=rng.random(n_use) < 0.2)
        rsp_tab["Av"] = av; rsp_tab["e_Av"] = MaskedColumn(emx[sl] / 100.0 * np.where(rng.random(n_use) < 0.2, -1, 1))
        rsp_tab["nval"] = (np.arange(n_use) % 7).astype(np.int64); rsp_tab["e_nval"] = np.ones(n_use, dtype=np.int64)
        rsp_tab["txt"] = np.array([repr(float(x)) for x in med[sl]]); rsp_tab["e_txt"] = np.array([" 1_0.5 "] * n_use)
        rsp_tab["name"] = np.array(["f%d" % i for i in range(n_use)]); rsp_tab["e_name"] = np.ones(n_use)
        rsp_tab["e_only"] = np.ones(n_use)
        rsp_tab["spec"] = np.vstack([F[i % nf, :4] for i in range(n_use)]); rsp_tab["e_spec"] = np.vstack([E[i % nf, :4] for i in range(n_use)])
        rsp_tab["X_sq"] = np.where(rng.random(n_use) < 0.1, np.nan, np.abs(med[sl]) / 7.0)
        rsp_tab["X_sq_PM"] = MaskedColumn(np.abs(mx[sl]) / 50.0, mask=rng.random(n_use) < 0.3)
        rsp_tab["X_sq_txt"] = np.array(["nan"] * n_use)
        rsp_tab["X_sqfoo"] = np.ones(n_use)
        co = Table()
        co["id"] = np.repeat(np.arange(n_use), 3)
        co["rsp"] = np.tile([2, 0, 5], n_use).astype(float) + 0.7
        co["W"] = np.repeat(med[sl], 3) * np.tile([0.2, 0.3, 0.5], n_use)
        co["e_W"] = np.repeat(emed[sl], 3)
        pm = Table({"vel_Ha": F[sl, 100] * 3.0, "e_vel_Ha": np.where(np.arange(n_use) % 4 == 0, np.nan, E[sl, 100]),
                    "flux_Ha": np.where(np.arange(n_use) % 5 == 0, np.inf, F[sl, 200]), "e_flux_Ha": E[sl, 200]})
        tables = {"RSP": rsp_tab, "NONE": None, "COEFFS": co, "PM_LONG_SOURCE_NAME_X": pm}
        ra = np.r_[359.9, 0.05, -0.2, 721.3, np.nan, 10.0 + rng.random(max(n_use - 5, 0)) * 0.01][:n_use]
        dec = np.r_[-12.3, -12.31, np.nan, -12.29, -12.3, -12.28 + rng.random(max(n_use - 5, 0)) * 0.01][:n_use]
        pt = Table({"ra": MaskedColumn(ra, mask=np.r_[False, True, np.zeros(max(n_use - 2, 0), bool)][:n_use]), "dec": dec})
        for expnum in (6109, -1, None):
            cases.append((pt, tables, expnum))
    cases.append((Table({"ra": [180.0, 0.0], "dec": [1.0, 2.0]}), {"X": None}, "12"))
    cases.append((Table({"ra": [10.0, 190.0], "dec": [1.0, 2.0]}), {}, 0))
    want_s, want_v, calls = [], [], []
    for pt, tables, expnum in cases:
        res = g["build_average_measurement_statistics_table"](pt, tables, expnum)
        g["add_average_xsq_statistics"](res, tables)
        for r in res:
            want_s.append(f"{r['source']}|{r['parameter']}|{r['N_fibers']}|{r['N_error']}")
            want_v.extend([r["mean"], r["std"], r["error"]])
        want_s.append("--")
        ra = np.ma.asarray(pt["ra"], dtype=float).filled(np.nan)
        dec = np.ma.asarray(pt["dec"], dtype=float).filled(np.nan)
        tl = "vec![" + ",".join(f"({rs_str(k)}, {rs_tab(v)})" for k, v in tables.items()) + "]"
        ex = "None" if expnum is None else f"Some({int(expnum)})"
        calls.append(f"""{{ let tl:Vec<(String,Option<Tab>)>={tl};
  let mut rows=build_average_measurement_statistics_table(&[{",".join(lit(x) for x in ra)}],&[{",".join(lit(x) for x in dec)}],{len(pt)},&tl,{ex}).unwrap();
  rows.extend(add_average_xsq_statistics(&tl)); emit(&rows, &mut o); }}""")
    code = """use lvmdap_rs::dap_models::*;
fn emit(rows:&[StatRow], o:&mut Vec<f64>){ for r in rows { println!("{}|{}|{}|{}", r.0, r.1, r.2, r.3); o.extend([r.4,r.5,r.6]); } println!("--"); }
fn main(){ let mut o:Vec<f64>=Vec::new();
""" + "\n".join(calls) + """
 let b:Vec<u8>=o.iter().flat_map(|x| x.to_ne_bytes()).collect(); std::fs::write(std::env::var("OUT").unwrap(), b).unwrap(); }
"""
    import os, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OUT"] = str(Path(tmp) / "o.bin")
        with native_driver(None, code) as run:
            sout = run(b"").decode()
        got = np.fromfile(Path(tmp) / "o.bin")
    w = np.asarray(want_v, float)
    assert sout.splitlines() == want_s, next(((a, b) for a, b in zip(sout.splitlines(), want_s) if a != b), "length")
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k] if k is not None else ''!r} rs {got[k] if k is not None else ''!r} row {want_s[[i for i, s in enumerate(want_s) if s != '--'][k // 3]] if k is not None else ''}")
    print(f"build_average_measurement_statistics_table + add_average_xsq_statistics: {len(cases)} cases from real fibres, "
          f"{sum(s != '--' for s in want_s)} rows (strings, counts) and {w.size} values identical")


if __name__ == "__main__":
    main()
