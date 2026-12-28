"""Replay dap_core.select_best_emission_lines and add_emission_fit_quality on real m_lvmSCFrame-00006109 fibres
(gas = flux - running-median continuum, real errors; the two fibres are also rescaled with noise from
their real errors to give six rows). NP/PM/PEK tables carry per-line parameters near the
observed lines with method-specific perturbations, NaN entries, flux-bound flags, an approximate-wavelength
column, clusters, excluded lines, method limits and retain_partial. Every BEST column, the in-place X_sq updates
and the fit-quality columns are compared bit for bit; error paths must agree."""
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit, rs_str, rs_tab

LINES = [("Halpha", 6562.85), ("[NII]", 6583.45), ("[NII]", 6548.05), ("[SII]", 6716.44), ("[SII]", 6730.82),
         ("Hbeta", 4861.36), ("[OIII]", 5006.84), ("[OIII]", 4958.91)]
FIELDS = ("flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW", "sigma_kms", "X_sq")


def make_tables(gas, err, wl, rng):
    nf = gas.shape[0]
    tabs = {}
    for m, suffix, dv in (("NP", "", 0.0), ("PM", "_pm", 6.0), ("PEK", "_pek", -9.0)):
        t = Table()
        t["id"] = np.array([f"f{i}" for i in range(nf)])
        t["id_fib"] = np.arange(nf) + (0 if m == "NP" else 100)
        for name, w in LINES:
            key = f"{name}_{w:.2f}"
            win = np.abs(wl - w * (1 - 22.0 / 299792.458)) < 4.0
            flux = np.nansum(gas[:, win], axis=1) * 0.5 * (1.0 + {"NP": 0.0, "PM": 0.03, "PEK": -0.05}[m])
            vals = {"flux": flux, "e_flux": np.sqrt(np.nansum(err[:, win] ** 2, axis=1)) * 0.5,
                    "vel": -22.0 + dv + rng.standard_normal(nf) * 4.0, "e_vel": np.abs(rng.standard_normal(nf)) + 0.5,
                    "disp": 1.3 + 0.2 * rng.random(nf) + {"NP": 0.0, "PM": 0.05, "PEK": -0.07}[m],
                    "e_disp": 0.1 * rng.random(nf), "EW": -flux / 50.0, "e_EW": 0.1 + rng.random(nf),
                    "sigma_kms": 40.0 + rng.random(nf), "X_sq": rng.random(nf)}
            if m == "NP" and name == "[OIII]":
                vals["flux"][1] = np.nan
            if name == "[NII]" and w < 6560:
                vals["disp"][2] = np.nan            # whole cluster invalid in fibre 2 for every method
            if m == "PEK" and name == "Hbeta":
                vals["disp"][3] = -1.0
            colkey = key if not (m == "PM" and name == "[SII]" and w > 6730) else f"{name}_{w + 0.003:.3f}"
            for f in FIELDS:
                if m == "PEK" and f == "X_sq" and name == "Hbeta":
                    continue
                t[f"{f}_{colkey}{suffix}"] = vals[f]
            if m == "PM":
                t[f"fbound_{key}_pm"] = (np.arange(nf) % 3 - 1).astype(np.int8)
        tabs[m] = t
    return tabs


def rs_lines(lines):
    return "vec![" + ",".join(f"LineRef{{id:{rs_str(i)}, wl:{lit(w)}}}" for i, w in lines) + "]"


def rs_opt_tab(t):
    return rs_tab(t)


def emit_py(best, tabs, out_s, out_v):
    out_s.append("@@BEST " + ",".join(best.colnames))
    for c in best.colnames:
        col = best[c]
        if col.dtype.kind in "US":
            out_s.append(c + "=" + "|".join(str(x) for x in col))
        else:
            out_v.extend(np.asarray(col, dtype=float).tolist())
    for m in ("NP", "PM", "PEK"):
        t = tabs.get(m)
        if t is None:
            continue
        xs = [c for c in t.colnames if c.startswith("X_sq")]
        out_s.append(f"@@T {m} " + ",".join(xs))
        for c in xs:
            out_v.extend(np.asarray(t[c], dtype=float).tolist())


def main():
    ref = sys.argv[1]
    g0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, g0)
    g = {"np": np, "re": re, "Table": Table, "eline": g0["eline"]}
    reference(ref, "lvmdap/dap_core.py", {"select_best_emission_lines", "add_emission_fit_quality"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    nf = 6
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rng = np.random.default_rng(31)
    # the frame has two fibres: rows 2-5 rescale them and add noise drawn from their real errors
    rows = [F[i % 2] * (1.0 + 0.15 * (i // 2)) + (E[i % 2] * rng.standard_normal(F.shape[1]) if i >= 2 else 0.0) for i in range(nf)]
    gas = np.vstack([r - median_filter(np.nan_to_num(r), 151, mode="nearest") for r in rows])
    err = np.vstack([E[i % 2] * (1.0 + 0.15 * (i // 2)) for i in range(nf)])
    bad = ~np.isfinite(gas) | (rng.random(gas.shape) < 0.02)
    keys = [f"{n}_{w:.2f}" for n, w in LINES]
    excluded = np.zeros((nf, len(LINES)), bool); excluded[4, 0] = True; excluded[5, 3] = True
    limits = {("PM", keys[0]): np.arange(nf) == 1, ("NP", keys[6]): np.arange(nf) == 0}
    clusters = [[LINES[0], LINES[1], LINES[2], ("Foo", 7000.0)], [LINES[3], LINES[4]], [LINES[1]]]
    cases = [
        dict(tabs=("NP", "PM", "PEK"), bad=True, clusters=True, excluded=True, limits=True, retain=True, fib=slice(0, nf)),
        dict(tabs=("NP", "PM"), bad=False, clusters=False, excluded=False, limits=False, retain=False, fib=slice(0, nf)),
        dict(tabs=("PM", "PEK"), bad=True, clusters=True, excluded=False, limits=True, retain=True, fib=slice(0, nf)),
        dict(tabs=("NP",), bad=True, clusters=False, excluded=False, limits=False, retain=True, fib=slice(2, 3)),
    ]
    want_s, want_v, calls = [], [], []
    np.r_[gas.ravel(), err.ravel(), bad.ravel().astype(float)].tofile(Path(os.environ.setdefault("BEST_TMP", tempfile.mkdtemp())) / "spec.bin")
    for ci, c in enumerate(cases):
        base = make_tables(gas, err, wl, np.random.default_rng(100 + ci))
        fib = c["fib"]
        tabs = {m: base[m][fib] for m in c["tabs"]}
        g_ = gas[fib]; e_ = err[fib]; b_ = bad[fib] if c["bad"] else None
        ex_ = excluded[fib] if c["excluded"] else None
        lim_ = {k: v[fib] for k, v in limits.items()} if c["limits"] else None
        args = dict(wl=wl, gas_spectrum=g_[0] if g_.shape[0] == 1 else g_, error_spectrum=e_[0] if e_.shape[0] == 1 else e_,
                    bad_pixel_mask=None if b_ is None else (b_[0] if b_.shape[0] == 1 else b_),
                    el_clusters=[Table({"id": [n for n, _ in cl], "wl": [w for _, w in cl]}) for cl in clusters] if c["clusters"] else None, excluded_lines=ex_, method_limits=lim_, retain_partial=c["retain"])
        rs_tabs = "[" + ",".join(rs_tab(tabs.get(m)) for m in ("NP", "PM", "PEK")) + "]"
        best = g["select_best_emission_lines"](Table({"id": [n for n, _ in LINES], "wl": [w for _, w in LINES]}),
                                              tabs.get("NP"), tabs.get("PM"), tabs.get("PEK"), **args)
        emit_py(best, tabs, want_s, want_v)
        # fit quality on each method table, with the BEST-selected method's model
        for m, suffix in (("NP", ""), ("PM", "_pm"), ("PEK", "_pek")):
            if m not in tabs:
                continue
            model = np.zeros_like(g_)
            for name, w in LINES:
                key = f"{name}_{w:.2f}"
                for i in range(g_.shape[0]):
                    fl, ve, di = (best[f"{f}_{key}_best"][i] for f in ("flux", "vel", "disp"))
                    if np.isfinite(fl) and np.isfinite(ve) and np.isfinite(di) and di > 0:
                        model[i] += g0["eline"](wl, w, fl, di, ve, dap_fwhm=1.0)
            q = tabs[m].copy()
            g["add_emission_fit_quality"](q, wl, g_, model, e_, b_, suffix)
            want_s.append(f"@@Q {m} " + ",".join(q.colnames))
            for cn in q.colnames:
                if q[cn].dtype.kind not in "US":
                    want_v.extend(np.asarray(q[cn], dtype=float).tolist())
        lim_rs = "vec![]" if lim_ is None else "vec![" + ",".join(
            f"(({rs_str(k[0])},{rs_str(k[1])}), vec![{','.join('true' if b else 'false' for b in v)}])" for k, v in lim_.items()) + "]"
        ex_rs = "None" if ex_ is None else "Some(&[" + ",".join("vec![" + ",".join("true" if b else "false" for b in r) + "]" for r in ex_) + "][..])"
        cl_rs = "None" if not c["clusters"] else "Some(&[" + ",".join(rs_lines(cl) for cl in clusters) + "][..])"
        calls.append(f"""{{ let r0={fib.start}usize; let r1={fib.stop}usize;
  let g_:Vec<Vec<f64>>=gas[r0..r1].to_vec(); let e_:Vec<Vec<f64>>=err[r0..r1].to_vec(); let b_:Vec<Vec<bool>>=bad[r0..r1].to_vec();
  let mut tabs:[Option<Tab>;3]={rs_tabs};
  let lim:Vec<((String,String),Vec<bool>)>={lim_rs};
  let a=BestArgs{{wl:&wl, gas:&g_, err:&e_, bad:{'Some(&b_[..])' if c['bad'] else 'None'}, clusters:{cl_rs}, excluded:{ex_rs}, limits:&lim, retain_partial:{'true' if c['retain'] else 'false'}}};
  let best=select_best_emission_lines(&lines,&mut tabs,&a).unwrap(); emit_best(&best,&tabs,&mut o);
  for (k,suffix) in [(0usize,""),(1,"_pm"),(2,"_pek")] {{ let Some(t0)=&tabs[k] else {{ continue }};
    let mut model=vec![vec![0.0f64; wl.len()]; g_.len()];
    for l in &lines {{ let key=format!("{{}}_{{:.2}}", l.id, l.wl);
      for i in 0..g_.len() {{ let (fl,ve,di)=(bf(&best,&format!("flux_{{key}}_best"),i),bf(&best,&format!("vel_{{key}}_best"),i),bf(&best,&format!("disp_{{key}}_best"),i));
        if fl.is_finite()&&ve.is_finite()&&di.is_finite()&&di>0.0 {{ lvmdap_rs::elines::eline_add(&mut model[i],&wl,l.wl,fl,di,ve,1.0); }} }} }}
    let mut q=t0.clone(); add_emission_fit_quality(&mut q,&wl,&g_,&model,&e_,{'Some(&b_[..])' if c['bad'] else 'None'},suffix).unwrap();
    println!("@@Q {{}} {{}}", ["NP","PM","PEK"][k], q.names.join(","));
    for c in &q.cols {{ match c {{ TabCol::Num(v,_)=>o.extend(v.iter().copied()), TabCol::Int(v,_)=>o.extend(v.iter().map(|&x| x as f64)), _=>{{}} }} }} }} }}""")
    # error paths (Python then Rust)
    base = make_tables(gas, err, wl, np.random.default_rng(7))
    amb = base["PM"].copy(); amb["flux_[SII]_6730.819_pm"] = amb["flux_[SII]_6730.823_pm"]
    el = Table({"id": [n for n, _ in LINES], "wl": [w for _, w in LINES]})
    errs = []
    for kind in ("amb", "count", "none", "wl", "qkey", "qsuffix"):
        try:
            if kind == "amb":
                g["select_best_emission_lines"](el, None, amb, None, wl=wl, gas_spectrum=gas, error_spectrum=err)
            elif kind == "count":
                g["select_best_emission_lines"](el, base["NP"][:3], None, None, wl=wl, gas_spectrum=gas, error_spectrum=err)
            elif kind == "none":
                g["select_best_emission_lines"](el, None, None, None, wl=wl, gas_spectrum=gas, error_spectrum=err)
            elif kind == "wl":
                g["select_best_emission_lines"](el, base["NP"], None, None, wl=wl[::-1], gas_spectrum=gas, error_spectrum=err)
            elif kind == "qkey":
                q = base["NP"].copy(); q.remove_column("vel_Hbeta_4861.36")
                g["add_emission_fit_quality"](q, wl, gas, gas * 0, err, None, "")
            else:
                g["add_emission_fit_quality"](base["NP"].copy(), wl, gas, gas * 0, err, None, "_x")
            errs.append("ok")
        except (ValueError, KeyError) as exc:
            errs.append(type(exc).__name__)
    want_s.append("@@ERR " + ",".join(errs))
    tmp = Path(os.environ["BEST_TMP"])
    code = f"""use lvmdap_rs::dap_models::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn bf(b:&BestTable,n:&str,i:usize)->f64{{ match &b.cols[b.names.iter().position(|x| x==n).unwrap()] {{ BestCol::F(v)=>v[i], _=>panic!() }} }}
fn emit_best(b:&BestTable,tabs:&[Option<Tab>;3],o:&mut Vec<f64>){{
  println!("@@BEST {{}}", b.names.join(","));
  for (n,c) in b.names.iter().zip(&b.cols) {{ match c {{
     BestCol::S(s)|BestCol::CopyText(s)=>println!("{{}}={{}}", n, s.join("|")),
     BestCol::F(v)=>o.extend(v.iter().copied()), BestCol::Copy(v,_)=>o.extend(v.iter().copied()),
     BestCol::I8(v)=>o.extend(v.iter().map(|&x| x as f64)), BestCol::B(v)=>o.extend(v.iter().map(|&x| if x {{1.0}} else {{0.0}})) }} }}
  for (k,m) in ["NP","PM","PEK"].iter().enumerate() {{ let Some(t)=&tabs[k] else {{ continue }};
     let xs:Vec<usize>=(0..t.names.len()).filter(|&j| t.names[j].starts_with("X_sq")).collect();
     println!("@@T {{}} {{}}", m, xs.iter().map(|&j| t.names[j].clone()).collect::<Vec<_>>().join(","));
     for &j in &xs {{ if let TabCol::Num(v,_)=&t.cols[j] {{ o.extend(v.iter().copied()); }} }} }} }}
fn main(){{ let mut o:Vec<f64>=Vec::new();
 let wl:Vec<f64>=(0..{len(wl)}).map(|i| 3600.0+0.5*(i as f64)).collect(); let nw=wl.len();
 let s=rd("{tmp}/spec.bin"); let nf={nf};
 let gas:Vec<Vec<f64>>=(0..nf).map(|i| s[i*nw..(i+1)*nw].to_vec()).collect();
 let err:Vec<Vec<f64>>=(0..nf).map(|i| s[(nf+i)*nw..(nf+i+1)*nw].to_vec()).collect();
 let bad:Vec<Vec<bool>>=(0..nf).map(|i| s[(2*nf+i)*nw..(2*nf+i+1)*nw].iter().map(|&x| x!=0.0).collect()).collect();
 let lines:Vec<LineRef>={rs_lines(LINES)};
""" + "\n".join(calls) + f"""
 let base:[Option<Tab>;3]=[{rs_tab(base['NP'])},{rs_tab(base['PM'])},None]; let amb={rs_tab(amb)};
 let a=BestArgs{{wl:&wl, gas:&gas, err:&err, bad:None, clusters:None, excluded:None, limits:&[], retain_partial:false}};
 let mut e=Vec::new();
 let k=|r:Result<BestTable,ModelError>| match r {{ Ok(_)=>"ok", Err(ModelError::Value(_))=>"ValueError", Err(ModelError::Key(_))=>"KeyError" }};
 e.push(k(select_best_emission_lines(&lines,&mut [None,amb.clone(),None],&a)));
 let mut np3=base[0].clone().unwrap(); np3.len=3; for c in np3.cols.iter_mut() {{ match c {{ TabCol::Num(v,_)=>v.truncate(3), TabCol::Text(v)=>v.truncate(3), _=>{{}} }} }}
 e.push(k(select_best_emission_lines(&lines,&mut [Some(np3),None,None],&a)));
 e.push(k(select_best_emission_lines(&lines,&mut [None,None,None],&a)));
 let wr:Vec<f64>=wl.iter().rev().copied().collect(); let a2=BestArgs{{wl:&wr, ..a}};
 e.push(k(select_best_emission_lines(&lines,&mut [base[0].clone(),None,None],&a2)));
 let zero:Vec<Vec<f64>>=gas.iter().map(|r| r.iter().map(|x| x*0.0).collect()).collect();
 let kq=|r:Result<(),ModelError>| match r {{ Ok(_)=>"ok", Err(ModelError::Value(_))=>"ValueError", Err(ModelError::Key(_))=>"KeyError" }};
 let mut q=base[0].clone().unwrap(); let j=q.names.iter().position(|n| n=="vel_Hbeta_4861.36").unwrap(); q.names.remove(j); q.cols.remove(j);
 e.push(kq(add_emission_fit_quality(&mut q,&wl,&gas,&zero,&err,None,"")));
 e.push(kq(add_emission_fit_quality(&mut base[0].clone().unwrap(),&wl,&gas,&zero,&err,None,"_x")));
 println!("@@ERR {{}}", e.join(","));
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        sout = run(b"").decode()
    got = np.fromfile(tmp / "o.bin")
    lines_rs = sout.splitlines()
    if lines_rs != want_s:
        bad_l = next(((a, b) for a, b in zip(lines_rs, want_s) if a != b), ("len", len(lines_rs), len(want_s)))
        raise SystemExit(f"STRING MISMATCH {str(bad_l)[:1500]}")
    w = np.asarray(want_v, float)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k-3:k+3] if k else ''} rs {got[k-3:k+3] if k else ''}")
    meth = [x for r in want_s if r.startswith("best_method_") for x in r.split("=", 1)[1].split("|")]
    cov = {m: meth.count(m) for m in ("NP", "PM", "PEK", "")}
    nlim = sum(1 for r in want_s if r.startswith("@@BEST") for c in r.split(",") if c.startswith("limit_"))
    print(f"coverage: chosen methods {cov}; limit columns {nlim}")
    print(f"select_best_emission_lines + add_emission_fit_quality on {nf} real fibres: {len(cases)} cases "
          f"(clusters, exclusions, limits, retain_partial, flux flags, approximate columns, single spectrum), "
          f"{len(want_s)} name/string records and {w.size} values identical; error paths {errs} identical")


if __name__ == "__main__":
    main()
