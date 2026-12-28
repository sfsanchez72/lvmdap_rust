"""Replay the pinned dap_core MODEL-plane helpers on real LVM fibres: create_best_emission_model,
add_best_global_quality, adopt_best_model_planes (8 and 9 planes, float32 and float64, with and without a
secondary model), include_secondary_model, append_primary_model and describe_model_gas_subtraction.
Values are compared bit for bit."""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

NAMES = {"build_average_emission_quality_table", "add_gas_sigma_kms", "create_best_emission_model", "add_best_global_quality", "adopt_best_model_planes",
         "include_secondary_model", "append_primary_model", "describe_model_gas_subtraction"}


class Header(dict):
    def add_comment(self, text):
        self.setdefault("COMMENT", []).append(text)


def main():
    ref = sys.argv[1]
    g0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, g0)
    g = {"np": np, "Table": Table, "eline": g0["eline"]}
    reference(ref, "lvmdap/dap_core.py", NAMES, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    nw = F.shape[1]
    wl = 3600.0 + 0.5 * np.arange(nw)
    rng = np.random.default_rng(20261222)
    lines = [("Halpha_6562.85", 6562.85), ("NII_6583.45", 6583.45), ("Hbeta_4861.36", 4861.36), ("OIII_5006.84", 5006.84)]
    # BEST table for the two fibres (NaN, non-positive dispersion and a negative flux exercise the masks)
    cols = {"id": np.array([0, 1])}
    for k, (name, w) in enumerate(lines):
        cols[f"flux_{name}_best"] = np.array([120.3 + 7.1 * k, (np.nan, -4.2, 33.3, 0.0)[k]])
        cols[f"vel_{name}_best"] = np.array([-21.999 + 3.3 * k, 30.9998 - k])
        cols[f"disp_{name}_best"] = np.array([(2.1, 0.0, 1.7, -1.0)[k], 1.35 + 0.2 * k])
        cols[f"best_method_{name}_best"] = np.array(["pek" if k % 2 else "", "fe"]) if k < 3 else np.array(["", ""])
    tab = Table(cols)
    float_cols = [c for c in tab.colnames if not c.startswith("best_method_")]
    want, got_code = [], []

    def put(a):
        want.append(np.asarray(a, float).ravel())

    best = g["create_best_emission_model"](wl, tab)
    assert best.dtype == np.float32
    put(best)
    # missing vel_ column -> KeyError
    tab_k = tab.copy(); tab_k.remove_column("vel_NII_6583.45_best")
    try:
        g["create_best_emission_model"](wl, tab_k); key_err = 0.0
    except KeyError:
        key_err = 1.0
    put([key_err])
    # BEST quality (gas float64 real flux, model float32, errors float32/float64, bad = non-finite or random)
    gas = np.nan_to_num(F[:2], nan=np.nan)
    bad = ~np.isfinite(F[:2]) | (rng.random(F[:2].shape) < 0.05)
    for err in (E[:2].astype(np.float32), E[:2]):
        t2 = tab.copy()
        g["add_best_global_quality"](t2, wl, gas, best, err, bad)
        put(t2["X_sq_BEST"]); put(t2["RMS_BEST"])
    try:
        g["add_best_global_quality"](tab.copy(), wl, gas, best[:1], E[:2], bad); q_err = 0.0
    except ValueError:
        q_err = 1.0
    put([q_err])
    # MODEL planes from real spectra: 8- and 9-plane, float32 and float64, with/without secondary
    sec = (best[0] * np.float32(0.37)).astype(np.float32)
    sec[::5] = 0.0
    cases = []
    for dt in (np.float32, np.float64):
        for npl in (8, 9):
            planes = np.stack([F[0], 0.83 * F[0] + 0.1 * E[0], F[1], E[0], -E[1], 0.5 * F[1], 0.25 * F[0], 0.125 * E[1]]
                              + ([1.7 * E[0]] if npl == 9 else [])).astype(dt)
            for s_ in (None, sec):
                cases.append((dt, npl, s_ is not None))
                out = g["adopt_best_model_planes"](planes.copy(), best[0], secondary=s_)
                assert out.dtype == dt
                put(out)
                h = Header()
                app = g["append_primary_model"](out, h)
                put(app); put([float(list(h)[0][4:])])
    # include_secondary_model alone (float64 planes, float32 secondary; float32 planes, float32 secondary)
    for dt in (np.float64, np.float32):
        d9 = np.stack([F[1], 0.9 * F[1], F[0], E[1], E[0], F[0], E[0], E[1], 0.3 * F[0]]).astype(dt)
        g["include_secondary_model"](d9, sec)
        put(d9)
    h = Header(); g["describe_model_gas_subtraction"](h)
    comment = h["COMMENT"][0]
    # add_gas_sigma_kms: 7 rows, all suffixes, 1-D and per-row LSF, skipped names and the ValueError paths
    nr = 7
    sc = {"id": np.arange(nr)}
    spec_ = [("Halpha_6562.85", 6562.85, ""), ("6583.45", 6583.45, ""), ("NII_6548.05_pm", 6548.05, "_pm"),
             ("X_pek", None, "_pek"), ("Hb_4861.36_pek", 4861.36, "_pek"), ("OI_6300.3", 6300.3, ""), ("far_9e9", 9e9, "")]
    for k, (key, w0, suf) in enumerate(spec_):
        sc[f"disp_{key}"] = np.r_[rng.random(nr - 2) * 2.4 + 0.05, np.nan, -0.3]
        sc[f"vel_{key}"] = np.r_[rng.standard_normal(nr - 1) * 120.0, np.inf]
    sc["disp_novel_5006.84"] = np.full(nr, 1.1)
    stab = Table(sc)
    lsf1 = 0.45 + 0.1 * np.abs(np.sin(wl / 37.0))
    lsf2 = np.vstack([lsf1 * (1.0 + 0.05 * r) for r in range(nr)])
    lsf2[3, ::4] = 0.0; lsf2[4, ::3] = np.nan
    sig_lines = []
    for suf in ("", "_pm", "_pek"):
        for L_ in (lsf1, lsf2):
            t3 = g["add_gas_sigma_kms"](stab.copy(), wl, L_, suffix=suf)
            new_ = [c for c in t3.colnames if c.startswith("sigma_kms_")]
            sig_lines.append("@@SIG " + ",".join(new_))
            for c in new_:
                assert t3[c].dtype == np.float32
                put(t3[c])
    errs = []
    for args in ((wl, lsf1, "_x"), (wl[::-1], lsf1, ""), (wl, lsf1[:-1], "")):
        try:
            g["add_gas_sigma_kms"](stab.copy(), args[0], args[1], suffix=args[2]); errs.append(0.0)
        except ValueError:
            errs.append(1.0)
    put(errs)
    # build_average_emission_quality_table on the real fibres (gas = flux - stellar model)
    gq = F[:2] - (0.83 * F[:2] + 0.1 * E[:2])
    mods = {"np": gq * 0.9 + 0.01 * E[:2], "pm": (gq * 1.05).astype(np.float32), "best": gq - 0.02 * E[:2]}
    mods_b = {k: v for k, v in mods.items()}; mods_b["pek"] = gq * 0.97
    el_tab = Table({"id": np.array(["Halpha", "NII", " Hbeta ", "OIII", "nofit"]), "wl": np.array([6562.85, 6583.45, 4861.36, 5006.84, 7000.1])})
    refc = {}
    for nm_, w_ in (("Halpha", 6562.85), ("NII", 6583.45), ("Hbeta", 4861.36), ("OIII", 5006.84)):
        refc[f"vel_{nm_}_{w_:.2f}_pm"] = [-21.99 + w_ * 1e-4]
        refc[f"disp_{nm_}_{w_:.2f}_pm"] = [(1.7, 2.2, 0.0, 1.1)[len(refc) // 2 - 1]]
    ref1 = Table(refc)
    ref2 = Table({k: v * 2 for k, v in refc.items()})
    q_lines = []
    for mm, rr in ((mods, ref1), (mods_b, ref1), (mods, ref2)):
        tq = g["build_average_emission_quality_table"](wl, gq, E[:2], bad, mm, el_tab, rr)
        q_lines.append("@@Q " + ",".join(tq.colnames) + "|" + ",".join(str(x) for x in tq["line"]))
        for c in tq.colnames[1:]:
            put(tq[c])
    qerr = []
    for args in ((gq[0], E[0], bad[0]), (gq, E[:1], bad)):
        try:
            g["build_average_emission_quality_table"](wl, args[0], args[1], args[2], mods, el_tab, ref1); qerr.append(0.0)
        except ValueError:
            qerr.append(1.0)
    put(qerr)
    sig_float = [c for c in stab.colnames]
    stab_cols = np.array([stab[c].astype(float) for c in sig_float])

    import tempfile, os, json
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.r_[wl, F[0], F[1], E[0], E[1]].tofile(tmp / "in.bin")
        bad.astype(np.float64).tofile(tmp / "bad.bin")
        names = [c for c in float_cols]
        tcols = np.array([tab[c].astype(float) for c in names])
        tcols.tofile(tmp / "tab.bin")
        meth = [[str(x) for x in tab[c]] for c in tab.colnames if c.startswith("best_method_")]
        stab_cols.tofile(tmp / "stab.bin"); lsf2.tofile(tmp / "lsf2.bin")
        mods["pm"].astype(np.float64).tofile(tmp / "pm.bin")
        code = r"""
use lvmdap_rs::dap_models::*;
fn rd(p:&str)->Vec<f64>{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}
fn main(){
 let d=std::env::var("D").unwrap(); let v=rd(&format!("{d}/in.bin")); let nw=v.len()/5;
 let wl=&v[..nw]; let f0=&v[nw..2*nw]; let f1=&v[2*nw..3*nw]; let e0=&v[3*nw..4*nw]; let e1=&v[4*nw..5*nw];
 let badv=rd(&format!("{d}/bad.bin")); let bad:Vec<Vec<bool>>=vec![badv[..nw].iter().map(|&x| x!=0.0).collect(), badv[nw..].iter().map(|&x| x!=0.0).collect()];
 let names:Vec<String>=serde_names(); let tc=rd(&format!("{d}/tab.bin")); let cols:Vec<Vec<f64>>=tc.chunks(2).map(|c| c.to_vec()).collect();
 let meth:Vec<Vec<String>>=METH;
 let mut o:Vec<f64>=Vec::new();
 let best=create_best_emission_model(wl,&names,&cols,2).unwrap(); for r in &best { o.extend(r.iter().map(|&x| x as f64)); }
 let mut nk=names.clone(); let kk=nk.iter().position(|n| n=="vel_NII_6583.45_best").unwrap(); nk.remove(kk); let mut ck=cols.clone(); ck.remove(kk);
 o.push(match create_best_emission_model(wl,&nk,&ck,2) { Err(ModelError::Key(_))=>1.0, _=>0.0 });
 let gas=vec![f0.to_vec(), f1.to_vec()];
 let e32:Vec<Vec<f32>>=vec![e0.iter().map(|&x| x as f32).collect(), e1.iter().map(|&x| x as f32).collect()];
 let e64=vec![e0.to_vec(), e1.to_vec()];
 let (c,r)=add_best_global_quality(&meth,2,&gas,&best,&e32,&bad).unwrap(); o.extend(c); o.extend(r);
 let (c,r)=add_best_global_quality(&meth,2,&gas,&best,&e64,&bad).unwrap(); o.extend(c); o.extend(r);
 o.push(if add_best_global_quality(&meth,2,&gas,&best[..1],&e64,&bad).is_err() {1.0} else {0.0});
 let mut sec:Vec<f32>=best[0].iter().map(|&x| x*0.37f32).collect(); for k in (0..sec.len()).step_by(5) { sec[k]=0.0; }
 fn planes64(f0:&[f64],f1:&[f64],e0:&[f64],e1:&[f64],n:usize)->Vec<Vec<f64>>{ let mut p=vec![f0.to_vec(), f0.iter().zip(e0).map(|(a,b)| 0.83*a+0.1*b).collect(), f1.to_vec(), e0.to_vec(), e1.iter().map(|x| -x).collect(), f1.iter().map(|x| 0.5*x).collect(), f0.iter().map(|x| 0.25*x).collect(), e1.iter().map(|x| 0.125*x).collect()]; if n==9 { p.push(e0.iter().map(|x| 1.7*x).collect()); } p }
 macro_rules! run { ($t:ty) => { for n in [8usize,9] { let p:Vec<Vec<$t>>=planes64(f0,f1,e0,e1,n).iter().map(|r| r.iter().map(|&x| x as $t).collect()).collect();
   for s in [None, Some(&sec[..])] { let out=adopt_best_model_planes(&p,&best[0],s).unwrap(); for r in &out { o.extend(r.iter().map(|&x| x as f64)); }
     let (app,(k,_))=append_primary_model(&out); for r in &app { o.extend(r.iter().map(|&x| x as f64)); } o.push(k[4..].parse::<f64>().unwrap()); } } } }
 run!(f32); run!(f64);
 macro_rules! inc { ($t:ty) => { let mut d9:Vec<Vec<$t>>=vec![f1.to_vec(), f1.iter().map(|x| 0.9*x).collect(), f0.to_vec(), e1.to_vec(), e0.to_vec(), f0.to_vec(), e0.to_vec(), e1.to_vec(), f0.iter().map(|x| 0.3*x).collect()].iter().map(|r:&Vec<f64>| r.iter().map(|&x| x as $t).collect()).collect();
   include_secondary_model(&mut d9,&sec); for r in &d9 { o.extend(r.iter().map(|&x| x as f64)); } } }
 inc!(f64); inc!(f32);
 println!("{}", describe_model_gas_subtraction());
 { let sn:Vec<String>=SIGNAMES; let sv=rd(&format!("{d}/stab.bin")); let scol:Vec<Vec<f64>>=sv.chunks(7).map(|c| c.to_vec()).collect();
   let l2v=rd(&format!("{d}/lsf2.bin")); let lsf2:Vec<Vec<f64>>=l2v.chunks(nw).map(|c| c.to_vec()).collect();
   let lsf1:Vec<Vec<f64>>=vec![wl.iter().map(|w| 0.45+0.1*(w/37.0).sin().abs()).collect()];
   for suf in ["","_pm","_pek"] { for l in [&lsf1,&lsf2] { let r=add_gas_sigma_kms(&sn,&scol,7,wl,l,suf).unwrap();
       println!("@@SIG {}", r.iter().map(|x| x.0.clone()).collect::<Vec<_>>().join(","));
       for (_,v) in &r { o.extend(v.iter().map(|&x| x as f64)); } } }
   let wr:Vec<f64>=wl.iter().rev().copied().collect(); let l1s=vec![lsf1[0][..nw-1].to_vec()];
   o.push(if add_gas_sigma_kms(&sn,&scol,7,wl,&lsf1,"_x").is_err() {1.0} else {0.0});
   o.push(if add_gas_sigma_kms(&sn,&scol,7,&wr,&lsf1,"").is_err() {1.0} else {0.0});
   o.push(if add_gas_sigma_kms(&sn,&scol,7,wl,&l1s,"").is_err() {1.0} else {0.0}); }
 { let gq:Vec<Vec<f64>>=vec![f0.iter().zip(e0).map(|(f,e)| f-(0.83*f+0.1*e)).collect(), f1.iter().zip(e1).map(|(f,e)| f-(0.83*f+0.1*e)).collect()];
   let ee=vec![e0.to_vec(), e1.to_vec()];
   let pmv=rd(&format!("{d}/pm.bin")); let pm:Vec<Vec<f64>>=pmv.chunks(nw).map(|c| c.to_vec()).collect();
   let npm:Vec<Vec<f64>>=gq.iter().zip(&ee).map(|(g,e)| g.iter().zip(e).map(|(a,b)| a*0.9+0.01*b).collect()).collect();
   let bst:Vec<Vec<f64>>=gq.iter().zip(&ee).map(|(g,e)| g.iter().zip(e).map(|(a,b)| a-0.02*b).collect()).collect();
   let pek:Vec<Vec<f64>>=gq.iter().map(|g| g.iter().map(|a| a*0.97).collect()).collect();
   let mods=vec![("np".to_string(),npm.clone()),("pm".to_string(),pm.clone()),("best".to_string(),bst.clone())];
   let mut mods_b=mods.clone(); mods_b.push(("pek".to_string(),pek));
   let ids:Vec<String>=["Halpha","NII"," Hbeta ","OIII","nofit"].iter().map(|s| s.to_string()).collect(); let ews=[6562.85,6583.45,4861.36,5006.84,7000.1];
   let rn:Vec<String>=REFNAMES; let rc1:Vec<Vec<f64>>=REFCOLS1; let rc2:Vec<Vec<f64>>=REFCOLS2;
   for (mm,rc,nr) in [(&mods,&rc1,1usize),(&mods_b,&rc1,1),(&mods,&rc2,2)] {
     let t=build_average_emission_quality_table(wl,&gq,&ee,&bad,mm,&ids,&ews,&rn,rc,nr).unwrap();
     let mut names=vec!["line".to_string(),"wl".to_string()]; names.extend(t.cols.iter().map(|c| c.0.clone()));
     println!("@@Q {}|{}", names.join(","), t.line.join(","));
     o.extend(t.wl.iter().copied()); for (_,c) in &t.cols { o.extend(c.iter().copied()); } }
   o.push(if build_average_emission_quality_table(wl,&gq[..1].iter().map(|r| r[..0].to_vec()).collect::<Vec<_>>(),&ee[..1],&bad[..1],&mods,&ids,&ews,&rn,&rc1,1).is_err() {1.0} else {0.0});
   o.push(if build_average_emission_quality_table(wl,&gq,&ee[..1],&bad,&mods,&ids,&ews,&rn,&rc1,1).is_err() {1.0} else {0.0}); }
 std::fs::write(format!("{d}/out.bin"), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""
        code = code.replace("REFNAMES", "vec![" + ",".join(json.dumps(n) + ".to_string()" for n in ref1.colnames) + "]")
        code = code.replace("REFCOLS1", "vec![" + ",".join("vec![" + ",".join(repr(float(x)) for x in ref1[c]) + "]" for c in ref1.colnames) + "]")
        code = code.replace("REFCOLS2", "vec![" + ",".join("vec![" + ",".join(repr(float(x)) for x in ref2[c]) + "]" for c in ref2.colnames) + "]")
        code = code.replace("SIGNAMES", "vec![" + ",".join(json.dumps(n) + ".to_string()" for n in sig_float) + "]")
        code = code.replace("serde_names()", "vec![" + ",".join(json.dumps(n) + ".to_string()" for n in names) + "]")
        code = code.replace("METH", "vec![" + ",".join("vec![" + ",".join(json.dumps(x) + ".to_string()" for x in m) + "]" for m in meth) + "]")
        os.environ["D"] = str(tmp)
        with native_driver(None, code) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
    w = np.concatenate(want)
    same = w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))
    if not same:
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH sizes {w.size}/{got.size} first diff at {k}: py {w[max(0,(k or 0)-2):(k or 0)+3]} rs {got[max(0,(k or 0)-2):(k or 0)+3]}")
    exp_out = "\n".join([comment] + sig_lines + q_lines)
    assert sout.strip() == exp_out, (sout, exp_out)
    print(f"dap_core MODEL helpers on real fibres: {len(cases)} adopt/append cases (float32/float64, 8/9 planes, +-secondary), "
          f"BEST model, BEST quality (float32/float64 errors), include_secondary_model, add_gas_sigma_kms (3 suffixes x 1-D/2-D LSF), build_average_emission_quality_table (3 model/reference sets), KeyError/ValueError paths: {w.size} values identical")


if __name__ == "__main__":
    main()
