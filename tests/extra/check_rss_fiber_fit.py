"""Replay of dap_core.fit_individual_rss_spectrum (src/rss_fiber_fit.rs) against the pinned function on real LVM
fibres (SCFrame 6109) with the production DESI RSP library, the legacy config and the strong-line catalogue.

The reference never returns: it ends with SPS.output_fits_hdu(gas_models=True), whose TypeError is replicated. Its
observable behaviour is therefore compared:
- the printed text;
- the exception class and message;
- the next draw of the legacy NumPy RNG shared by the FIT3D fits;
- the run_random_seed counter consumed by flux_elines_RSS_EW_cl;
- the caller's args.redshift list, values and int/float types (unchanged: dap_core's copy is deepcopy).

Cases:
- defaults;
- supplied eline_spec with bad pixels;
- forced absorption-line redshift adoption, a zero LSF over the Halpha cluster and a header without CRVAL1;
- z_guess with smooth_method wspline, n_medium and a 'blended' catalogue column;
- the input errors.

lvmdap.dap_core is imported with mpl_stub, because dap_tools imports matplotlib at module level. Any use of the
stub during the replayed calls fails the test.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
from copy import copy
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpl_stub
from check_wls import native_driver

LIB36 = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"
CLASSES = ["ValueError", "TypeError", "IndexError", "KeyError", "AttributeError", "LinAlgError", "OverflowError",
           "UnboundLocalError", "NameError"]
RUST_HEAD = r"""
use std::path::PathBuf;
use lvmdap_rs::gas_output::PyNum;
use lvmdap_rs::rng::LegacyRandomState;
use lvmdap_rs::dap_models::Setting;
use lvmdap_rs::residual_cont::Args as ResidArgs;
use lvmdap_rs::rss_fiber_fit::*;
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn pn(v:f64, int:bool)->PyNum{ if int {PyNum::Int(v as i64)} else {PyNum::Float(v)} }
fn cls(m:&str)->String{ let mut best:(usize,&str)=(usize::MAX,"?");
  for k in ["ValueError","TypeError","IndexError","KeyError","AttributeError","LinAlgError","OverflowError","UnboundLocalError","NameError"] {
    if let Some(i)=m.find(k) { if i<best.0 { best=(i,k); } } } best.1.to_string() }
"""


def lit_opt(v):
    return "None" if v is None else f"Some({float(v)!r})"


def lit_pn(v):
    return f"pn({float(v)!r},{str(isinstance(v, (int, np.integer)) and not isinstance(v, bool)).lower()})"


def main():
    ref = sys.argv[1]
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.dap_core as dc
    from lvmdap.random_seed import run_random_seed
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cfg = str(Path(ref) / "_legacy/auto_ssp_LVM.config")
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky = str(Path(ref) / "_legacy/mask_bands_LVM_sky.txt")
    cat = np.genfromtxt(el_file, dtype=None, encoding=None)
    cat_wl = [float(r[0]) for r in cat]
    cat_id = [str(r[1]) for r in cat]
    clusters = [(["[NII]", "Halpha", "[NII]"], [6548.05, 6562.85, 6583.45]), (["[SII]", "[SII]"], [6716.44, 6730.82]),
                ([], []), (["Hbeta"], [4861.36])]
    gen = np.random.default_rng(20261223)
    base = dict(fib=0, eline=False, bad=False, adopt=True, sn_cut_st=10, lsf_zero=False, crval=True, zg=None, wsp=False,
                blended=False, n_medium=True, ipt=None, noid=False, short=False, seed=1, run=1234)
    cases = [dict(base), dict(base, fib=1, eline=True, bad=True, adopt=False, n_medium=False, seed=2, run=77),
             dict(base, sn_cut_st=-1e9, lsf_zero=True, crval=False, seed=3, run=5),
             dict(base, fib=1, zg=0.0002, wsp=True, blended=True, seed=4, run=900),
             dict(base, ipt=99, seed=5), dict(base, noid=True, seed=6), dict(base, short=True, seed=7)]
    want, outs, args_after = [], [], []
    code = [RUST_HEAD, "fn main(){"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, c in enumerate(cases):
            flux, ef = F[c["fib"]].copy(), E[c["fib"]].copy()
            badv = ~(np.isfinite(flux) & np.isfinite(ef))
            flux[badv], ef[badv] = 0.0, 0.0
            lsf = 0.9 + 1e-5 * (wl - 3600.0)
            if c["lsf_zero"]:
                lsf[(wl > 6500) & (wl < 6650)] = 0.0
            eline = flux - median_filter(flux, 51, mode="reflect") if c["eline"] else None
            bpm = gen.random(len(wl)) < 0.01 if c["bad"] else None
            n_pt = 12
            tab_pt = Table({"id": np.arange(n_pt) + 1000}) if not c["noid"] else Table({"idx": np.arange(n_pt)})
            tab_el = Table({"wl": cat_wl, "id": cat_id})
            if c["blended"]:
                tab_el["blended"] = [i % 3 == 0 for i in range(len(cat_wl))]
            el_clusters = [Table({"wl": np.asarray(w, float), "id": np.asarray(i, dtype=str)}) for i, w in clusters]
            hdr = fits.Header()
            if c["crval"]:
                hdr["CRVAL1"] = 3600.0
            hdr["CDELT1"] = 0.5
            ns = argparse.Namespace(redshift=[0.0, 0.00005, -0.0003, 0.0003], sigma=[1, 5, 0.1, 30], AV=[0, 0.1, 0.0, 2.5],
                                    rsp_file=LIB36, rsp_nl_file=LIB36, config_file=cfg, lvmdap_dir=ref.rstrip("/"),
                                    w_range=[3500.0, 10000.0], w_range_nl=[3750.0, 4200.0], flux_scale=[-1.0, 1.0],
                                    mask_file=sky, emission_lines_file=el_file, ignore_gas=False, single_gas_fit=False,
                                    sigma_gas=3.0, sigma_inst=0.01, label="r", output_path=str(tmp), plot=0, verbose=False)
            if c["n_medium"]:
                ns.n_medium = 5
            if c["wsp"]:
                ns.smooth_method = "wspline"; ns.n_medium = 7
            redshift_list = ns.redshift
            wl_in = wl[:-3] if c["short"] else wl
            i_fib = c["ipt"] if c["ipt"] is not None else 3 + ci
            np.random.seed(c["seed"])
            token = run_random_seed.set((c["run"], 0))
            buf = io.StringIO()
            mpl_stub.arm()
            with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                try:
                    dc.fit_individual_rss_spectrum(wl_in, flux, ef, lsf, tab_pt, i_fib, tab_el, el_clusters, hdr, ns,
                                                   eline_spec=eline, z_guess=c["zg"], dap_fwhm=1.0, plot=False,
                                                   SPS_master=None, adopt_st_z=c["adopt"], SN_cut_st_z=c["sn_cut_st"],
                                                   bad_pixel_mask=bpm)
                    err = "none"
                except Exception as ex:
                    err = f"{type(ex).__name__}: {ex}"
            assert not mpl_stub.USED, mpl_stub.USED
            state = run_random_seed.get()
            run_random_seed.reset(token)
            draw = np.random.random_sample()
            want.append((err, draw, state[1], [(float(v), isinstance(v, int)) for v in redshift_list]))
            outs.append(buf.getvalue())
            np.r_[wl_in].tofile(tmp / f"w{ci}.bin")
            np.r_[flux, ef, lsf].tofile(tmp / f"c{ci}.bin")
            if eline is not None:
                eline.tofile(tmp / f"e{ci}.bin")
            bad_lit = "None" if bpm is None else "Some(vec![" + ",".join("true" if b else "false" for b in bpm) + "])"
            ids = lambda xs: "vec![" + ",".join(json.dumps(x) + ".to_string()" for x in xs) + "]"
            fl = lambda xs: "vec![" + ",".join(repr(float(x)) for x in xs) + "]"
            blend = ("Some(vec![" + ",".join("true" if b else "false" for b in tab_el["blended"]) + "])") if c["blended"] else "None"
            cl_lit = "vec![" + ",".join(f"LineList{{ids:{ids(i)},wl:{fl(w)},blended:None}}" for i, w in clusters) + "]"
            attrs = []
            if c["n_medium"] or c["wsp"]:
                attrs.append(f'("n_medium".to_string(), Setting::Num({float(ns.n_medium)!r}))')
            if c["wsp"]:
                attrs.append('("smooth_method".to_string(), Setting::Text("wspline".into()))')
            code.append(f"""{{println!("@@CASE{ci}"); let w=rd({json.dumps(str(tmp / f'w{ci}.bin'))}); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))});
 let n=v.len()/3; let (f,e,l)=(&v[..n],&v[n..2*n],&v[2*n..]);
 let mut rng=LegacyRandomState::new({c['seed']}); let mut seed=Some(({c['run']}u64,0u64));
 let a=RssFitArgs{{redshift:vec![{','.join(lit_pn(x) for x in redshift_list)}],
  sigma:[{','.join('Some(' + lit_pn(x) + ')' for x in ns.sigma)}], av:[{','.join('Some(' + lit_pn(x) + ')' for x in ns.AV)}],
  rsp_file:PathBuf::from({json.dumps(LIB36)}), rsp_nl_file:Some(PathBuf::from({json.dumps(LIB36)})), config_file:PathBuf::from({json.dumps(cfg)}),
  lvmdap_dir:Some({json.dumps(ref.rstrip('/'))}.to_string()), w_range:(Some(3500.0),Some(10000.0)), w_range_nl:(Some(3750.0),Some(4200.0)),
  flux_scale:(Some(-1.0),Some(1.0)), mask_file:Some(PathBuf::from({json.dumps(sky)})), emission_lines_file:Some(PathBuf::from({json.dumps(el_file)})),
  ignore_gas:false, sigma_inst:Some(0.01), sigma_gas:Some(3.0), plot:0, verbose:Some(false), full_verbose:None,
  n_narrow:None, n_medium:{('Some(' + str(ns.n_medium) + ')') if hasattr(ns, 'n_medium') else 'None'}, n_broad:None, n_iter:None,
  peak_threshold:None, n_cut_peaks:None, velocity_tolerance:None, sn_cut:None, line_group_window_n_sigma:None, best_degenerate_n_sigma:None,
  resid:ResidArgs{{attrs:vec![{','.join(attrs)}], w_range:Some((3500.0,10000.0))}}, argv0:String::new()}};
 let o=RssFitOpts{{eline_spec:{('Some(rd(' + json.dumps(str(tmp / f'e{ci}.bin')) + '))') if eline is not None else 'None'}, z_guess:{lit_opt(c['zg'])},
  adopt_st_z:{str(c['adopt']).lower()}, sn_cut_st_z:{float(c['sn_cut_st'])!r}, bad_pixel_mask:{bad_lit}, ..RssFitOpts::default()}};
 let tab_el=LineList{{ids:{ids(cat_id)},wl:{fl(cat_wl)},blended:{blend}}};
 let r=fit_individual_rss_spectrum(&mut rng,&w,f,e,l,{n_pt},{str(not c['noid']).lower()},{i_fib},&tab_el,&{cl_lit},
  {'Some(3600.0)' if c['crval'] else 'None'},Some(0.5),&a,&o,&mut seed);
 match r {{ RssFitError::Py(m)=>println!("@@ERR {{}}|{{m}}", cls(&m)), RssFitError::Unsupported(m)=>println!("@@REFUSED {{m}}") }}
 println!("@@DRAW {{}}", rng.random_sample().to_bits()); println!("@@SEED {{}}", seed.unwrap().1);
 println!("@@RS {{}}", a.redshift.iter().map(|x| match x {{PyNum::Int(i)=>format!("i{{}}",(*i as f64).to_bits()), PyNum::Float(v)=>format!("f{{}}",v.to_bits())}}).collect::<Vec<_>>().join(","));}}
""")
        code.append('println!("@@END");}')
        with native_driver(None, "".join(code)) as run:
            out = run(b"").decode()
    blocks = out.split("@@CASE")[1:]
    assert len(blocks) == len(cases), len(blocks)
    bad, refused, kinds = 0, 0, {}
    for ci, (blk, (err, draw, cnt, rsl), pyout) in enumerate(zip(blocks, want, outs)):
        lines = blk.split("\n", 1)[1].split("@@END")[0]
        body, tail = lines.split("@@ERR " if "@@ERR " in lines else "@@REFUSED ", 1)
        if "@@REFUSED " in lines and "@@ERR " not in lines:
            refused += 1
            print(f"case {ci}: refused by Rust ({tail.splitlines()[0]}); py {err.split(':')[0]}")
            continue
        info = dict(l.split(" ", 1) for l in ("@@ERR " + tail).strip().splitlines())
        rcls, rmsg = info["@@ERR"].split("|", 1)
        pcls = err.split(":", 1)[0]
        kinds[pcls] = kinds.get(pcls, 0) + 1
        ok = True
        if rcls != pcls:
            print(f"case {ci}: class {rcls} != {pcls} ({rmsg} || {err})"); ok = False
        elif rmsg.startswith(pcls + ":") and rmsg != err:
            print(f"case {ci}: message differs\n rs {rmsg}\n py {err}"); ok = False
        if int(info["@@DRAW"]) != int(np.float64(draw).view(np.uint64)):
            print(f"case {ci}: RNG state differs"); ok = False
        if int(info["@@SEED"]) != cnt:
            print(f"case {ci}: run seed counter {info['@@SEED']} != {cnt}"); ok = False
        prs = ",".join(("i" if isint else "f") + str(np.float64(v).view(np.uint64)) for v, isint in rsl)
        if info["@@RS"] != prs:
            print(f"case {ci}: args.redshift differs {info['@@RS']} != {prs}"); ok = False
        if body != pyout:
            import difflib
            print(f"case {ci}: STDOUT differs"); ok = False
            print("".join(list(difflib.unified_diff(pyout.splitlines(True), body.splitlines(True), "py", "rs"))[:40]))
        bad += not ok
    assert bad == 0, f"{bad} mismatches"
    print(f"dap_core.fit_individual_rss_spectrum: {len(cases) - refused} cases ({kinds}), stdout, exception, RNG state, "
          f"run-seed counter and args.redshift identical; {refused} refused; matplotlib stub unused")


if __name__ == "__main__":
    main()
