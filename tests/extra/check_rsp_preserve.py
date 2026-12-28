"""Replay dap_core.preserve_rsp_coeffs_samples (string/int/float IDs, with and without a source id column, masked
cells and every error path) on RSP/COEFFS values derived from the real m_lvmSCFrame-00006109 fibres, and
_stellar_sigma_fallback on mixed settings. Table contents compared exactly."""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit, rs_str, rs_tab


def dump_py(t, out_s, out_v):
    out_s.append("T " + ",".join(t.colnames))
    for c in t.colnames:
        col = t[c]
        if col.dtype.kind in "US":
            out_s.append(c + "=" + "|".join(str(x) for x in col))
        else:
            out_v.extend(np.asarray(col.data if hasattr(col, "data") else col, dtype=float).tolist())
            m = getattr(col, "mask", None)
            out_v.extend(np.asarray(m, dtype=float).tolist() if isinstance(col, MaskedColumn) else [])


def main():
    ref = sys.argv[1]
    g = {"np": np}
    stp = {"np": np}
    reference(ref, "lvmdap/dap_core.py", {"_stellar_search_parameters"}, stp)
    g["_stellar_search_parameters"] = stp["_stellar_search_parameters"]
    reference(ref, "lvmdap/dap_core.py", {"preserve_rsp_coeffs_samples", "_stellar_sigma_fallback"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    rng = np.random.default_rng(3)
    meds = [np.nanmedian(F[i % 2, 400 * k:400 * k + 400]) for k in range(20) for i in range(2)]
    want_s, want_v, rs = [], [], []

    def tables(idkind, nt=8, ns=3, with_id=True, n_rsp=3):
        ids = {"str": [f"S{i:02d}" for i in range(nt)], "int": list(range(100, 100 + nt)), "float": [float(i) + 0.5 for i in range(nt)]}[idkind]
        pt = Table({"id": np.array(ids)})
        sample = [1, 4, 6][:ns]
        pt_st = Table({"id": np.array([ids[i] for i in sample])})
        rsp_st = Table()
        if with_id:
            rsp_st["id"] = np.array([ids[i] for i in sample])
        rsp_st["id_fib"] = np.array([10 + k for k in range(ns)])
        rsp_st["med_flux"] = np.array(meds[:ns]); rsp_st["Av"] = MaskedColumn(np.array(meds[5:5 + ns]) / 10, mask=[False, True, False][:ns])
        rsp_st["only_src"] = np.ones(ns)
        rsp_i = Table({"id": np.array(ids), "id_fib": np.arange(nt), "med_flux": np.array(meds[10:10 + nt]),
                       "Av": MaskedColumn(np.zeros(nt), mask=np.zeros(nt, bool))})
        co_st = Table({"id_fib": np.repeat(rsp_st["id_fib"], n_rsp), "rsp": np.tile(np.arange(n_rsp), ns),
                       "W": rng.random(ns * n_rsp) * meds[2], "e_W": rng.random(ns * n_rsp)})
        co_i = Table({"id_fib": np.repeat(np.arange(nt), 3), "rsp": np.tile(np.arange(3), nt).astype(float),
                      "W": np.zeros(3 * nt), "e_W": np.full(3 * nt, np.nan)})
        return pt_st, rsp_st, co_st, pt, rsp_i, co_i

    cases = []
    for idk in ("str", "int", "float"):
        for wid in (True, False):
            cases.append((idk, tables(idk, with_id=wid)))
    a = tables("str"); cases.append(("missing_template", (a[0], a[1], tables("str", n_rsp=4)[2], a[3], a[4], a[5])))
    a = tables("str"); pt_dup = a[3].copy(); pt_dup["id"][2] = pt_dup["id"][3]; cases.append(("dup", (a[0], a[1], a[2], pt_dup, a[4], a[5])))
    a = tables("str"); cases.append(("rows", (a[0], a[1], a[2], a[3][:-1], a[4], a[5])))
    a = tables("str", with_id=False); cases.append(("align", (a[0][:2], a[1], a[2], a[3], a[4], a[5])))
    a = tables("str"); st = a[0].copy(); st["id"][0] = "ZZ"; cases.append(("unaligned", (st, a[1], a[2], a[3], a[4], a[5])))
    for name, args in cases:
        try:
            r1, r2 = g["preserve_rsp_coeffs_samples"](*args)
            dump_py(r1, want_s, want_v); dump_py(r2, want_s, want_v)
        except ValueError as exc:
            want_s.append(f"ERR {exc}")
        rs.append("{ " + "".join(f"let t{k}={rs_tab(t)}.unwrap(); " for k, t in enumerate(args)) +
                  "match preserve_rsp_coeffs_samples(&t0,&t1,&t2,&t3,&t4,&t5) { Ok((a,b))=>{ dump(&a,&mut o); dump(&b,&mut o); }, "
                  "Err(ModelError::Value(m))|Err(ModelError::Key(m))=>println!(\"ERR {}\", m) } }")
    fb = []
    for sv in ([10.0, 2.0, 5.0, 40.0], [np.nan, 2.0, 5.0, 40.0], [100.0, -1.0, 5.0, 40.0], [3.0, 1.0, 40.0, 5.0], [None, "2.5", "4", "8"],
               [-3.0, 1.0, np.nan, 9.0], ["x", True, 0.0, 0.0], [20.0], [], [7.0, 1.0, 1.0, 1.0, 99.0]):
        r = g["_stellar_sigma_fallback"](sv)
        want_v.extend([float(x) for x in r])
        lit_s = lambda x: "Setting::None" if x is None else (f"Setting::Bool({'true' if x else 'false'})" if isinstance(x, bool)
                 else (f"Setting::Text({rs_str(x)})" if isinstance(x, str) else f"Setting::Num({lit(x)})"))
        rs.append(f"{{ let r=stellar_sigma_fallback(&[{','.join(lit_s(x) for x in sv)}]); o.extend([r.0,r.1,r.2,r.3]); }}")
    code = """use lvmdap_rs::dap_models::*;
fn dump(t:&Tab,o:&mut Vec<f64>){ println!("T {}", t.names.join(","));
  for (n,c) in t.names.iter().zip(&t.cols) { match c {
    TabCol::Text(v)=>println!("{}={}", n, v.join("|")),
    TabCol::Num(v,m)=>{ o.extend(v.iter().copied()); if let Some(m)=m { o.extend(m.iter().map(|&b| if b {1.0} else {0.0})); } },
    TabCol::Int(v,m)=>{ o.extend(v.iter().map(|&x| x as f64)); if let Some(m)=m { o.extend(m.iter().map(|&b| if b {1.0} else {0.0})); } },
    TabCol::Other=>{} } } }
fn main(){ let mut o:Vec<f64>=Vec::new();
""" + "\n".join(rs) + """
 let b:Vec<u8>=o.iter().flat_map(|x| x.to_ne_bytes()).collect(); std::fs::write(std::env::var("OUT").unwrap(), b).unwrap(); }
"""
    import os, tempfile
    tmp = Path(tempfile.mkdtemp()); os.environ["OUT"] = str(tmp / "o.bin")
    with native_driver(None, code) as run:
        sout = run(b"").decode().splitlines()
    got = np.fromfile(tmp / "o.bin"); w = np.asarray(want_v, float)
    if sout != want_s:
        raise SystemExit(f"STRING MISMATCH {next(((a_, b_) for a_, b_ in zip(sout, want_s) if a_ != b_), (len(sout), len(want_s)))}")
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}")
    print(f"preserve_rsp_coeffs_samples ({len(cases)} cases incl. {sum(s.startswith('ERR') for s in want_s)} error paths) and "
          f"_stellar_sigma_fallback (10 settings): {len(want_s)} records and {w.size} values identical")


if __name__ == "__main__":
    main()
