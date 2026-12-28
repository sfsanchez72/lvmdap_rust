"""Replay of dap_core.fit_individual_rss_spectrum_or_adopt_result (src/rss_adopt_fit.rs) against the pinned
function. It runs on real LVM fibres (SCFrame 6109) with the production DESI RSP library, the legacy config and the
strong-line catalogue.

Each case is a chain of calls sharing one legacy NumPy RNG and one run_random_seed context, as in the pipeline. A
later call may reuse:
- an earlier SPS as SPS_master (mutated in place by both implementations);
- the ccf_template_out template of an earlier stellar_redshift_only call, as stellar_kinematics;
- adoption tables built from an earlier call's RSP/COEFFS rows;
- a fiber_parallel.copy_stellar_fit copy of an earlier SPS as SPS_master (the copy is mutated, the original is
  reused by a later call).

Compared for every call:
- the printed text, and the exception class and message;
- all returned tables (column names, order, dtype kind, values bitwise, NaN by class);
- SPS.output_spectra_list and SPS._pm_fit3d_bootstrap;
- the updated tab_rsp_adopt, the ccf_template_out dict and the returned redshift;
- the next draw of the legacy RNG, and the run-seed counter.

lvmdap.dap_core is imported with mpl_stub. Any use of the stub during the replayed calls fails the test.
"""
import argparse
import contextlib
import io
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpl_stub
from check_wls import native_driver

LIB36 = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"
RUST_HEAD = r"""
use std::path::PathBuf;
use lvmdap_rs::gas_output::PyNum;
use lvmdap_rs::rng::LegacyRandomState;
use lvmdap_rs::dap_models::{Setting, Tab, TabCol};
use lvmdap_rs::residual_cont::Args as ResidArgs;
use lvmdap_rs::rss_fiber_fit::*;
use lvmdap_rs::rss_adopt_fit::*;
use lvmdap_rs::pm_clusters::{PmClusterArgs, RecoveryArg};
use lvmdap_rs::pm_reconstruct::PmScipyArgs;
use lvmdap_rs::synthesis::StellarSynthesis;
fn rd(p:&str)->Vec<f64>{ std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn pn(v:f64, int:bool)->PyNum{ if int {PyNum::Int(v as i64)} else {PyNum::Float(v)} }
fn fb(x:f64)->String{ if x.is_nan() {"nan".into()} else {format!("f{}",x.to_bits())} }
fn hx(s:&str)->String{ s.bytes().map(|b| format!("{:02x}",b)).collect() }
fn dump(name:&str, t:&Tab){ println!("@@TAB {name} {}", t.len);
  for (n,c) in t.names.iter().zip(&t.cols) {
    let m = |i:usize, mk:&Option<Vec<bool>>| mk.as_ref().is_some_and(|m| m[i]);
    let s: Vec<String> = match c {
      TabCol::Num(v,mk)=> v.iter().enumerate().map(|(i,x)| if m(i,mk) {"M".into()} else {fb(*x)}).collect(),
      TabCol::Int(v,mk)=> v.iter().enumerate().map(|(i,x)| if m(i,mk) {"M".into()} else {format!("i{x}")}).collect(),
      TabCol::Text(v)=> v.iter().map(|s| format!("s{}",hx(s))).collect(),
      TabCol::Other=> vec!["?".into()] };
    println!("@@COL {} {}", hx(n), s.join(",")); } }
fn dumpv(name:&str, rows:&[Vec<f64>]){ println!("@@SPEC {name} {}", rows.iter().map(|r| r.iter().map(|x| fb(*x)).collect::<Vec<_>>().join(",")).collect::<Vec<_>>().join(";")); }
"""


def fb(x):
    x = float(x)
    return "nan" if np.isnan(x) else f"f{np.float64(x).view(np.uint64)}"


def hx(s):
    return str(s).encode().hex()


def pydump(name, t):
    out = [f"@@TAB {name} {len(t)}"]
    for n in t.colnames:
        c = t[n]
        mask = np.asarray(getattr(c, "mask", np.zeros(len(c), bool)), bool) if hasattr(c, "mask") else np.zeros(len(c), bool)
        if mask.ndim == 0:
            mask = np.full(len(c), bool(mask))
        kind = np.asarray(c).dtype.kind
        vals = []
        for i in range(len(c)):
            if mask[i]:
                vals.append("M")
            elif kind == "f":
                vals.append(fb(np.asarray(c)[i]))
            elif kind in "iub":
                vals.append(f"i{int(np.asarray(c)[i])}")
            else:
                vals.append("s" + hx(np.asarray(c)[i]))
        out.append(f"@@COL {hx(n)} {','.join(vals)}")
    return out


def pyspec(name, rows):
    return f"@@SPEC {name} " + ";".join(",".join(fb(x) for x in np.asarray(r, float)) for r in rows)


def lit_opt(v):
    return "None" if v is None else f"Some({float(v)!r})"


def lit_pn(v):
    return f"pn({float(v)!r},{str(isinstance(v, (int, np.integer)) and not isinstance(v, bool)).lower()})"


def fl(xs):
    return "vec![" + ",".join(repr(float(x)) for x in xs) + "]"


def ids(xs):
    return "vec![" + ",".join(json.dumps(str(x)) + ".to_string()" for x in xs) + "]"


def bl(xs):
    return "vec![" + ",".join("true" if b else "false" for b in xs) + "]"


def linelist(i, w):
    return f"LineList{{ids:{ids(i)},wl:{fl(w)},blended:None}}"


def tab_lit(t):
    cols = []
    for n in t.colnames:
        a = np.asarray(t[n])
        if a.dtype.kind == "f":
            cols.append(f"TabCol::Num({fl(a)},None)")
        elif a.dtype.kind in "iu":
            cols.append("TabCol::Int(vec![" + ",".join(str(int(x)) for x in a) + "],None)")
        else:
            cols.append("TabCol::Text(" + ids(a) + ")")
    return (f"Tab{{names:{ids(t.colnames)},cols:vec![{','.join(cols)}],len:{len(t)}}}")


def main():
    ref = sys.argv[1]
    mpl_stub.install()
    sys.path.insert(0, ref)
    import lvmdap.dap_core as dc
    import lvmdap.fiber_parallel as fp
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
                (["Hbeta"], [4861.36])]
    strong = [(["Halpha"], [6562.85]), (["[NII]"], [6583.45])]
    gen = np.random.default_rng(20261224)
    n_pt = 6
    D = dict(fib=0, scale=1.0, i_fib=1, kw={}, ns={}, master=None, template=None, adopt=None, want_tmpl=False, noid=False,
             badlen=False, short=False, copy=False)
    cases = [
        dict(seed=1, run=1234, steps=[dict(D), dict(D, fib=1, i_fib=2, master=0),
                                      dict(D, fib=0, scale=0.95, i_fib=3, master=0, adopt=0)]),
        dict(seed=2, run=77, steps=[dict(D, kw=dict(stellar_redshift_only=True), want_tmpl=True),
                                    dict(D, fib=1, i_fib=4, template=0, ns=dict(pm_fit_engine="both"),
                                         kw=dict(pm_strong_clusters="strong")),
                                    dict(D, fib=0, scale=1.05, i_fib=5, template=0, ns=dict(stellar_kinematics_method="nnls"),
                                         kw=dict(max_stellar_sigma=20.0)),
                                    dict(D, fib=1, i_fib=0, template=0,
                                         ns=dict(stellar_kinematics_method="grid", stellar_grid_two_pass=True),
                                         kw=dict(stellar_template_av=0.3))]),
        dict(seed=3, run=5, steps=[dict(D, fib=1, i_fib=2, ns=dict(smooth_method="wspline", n_medium=7, velocity_tolerance=80.0),
                                        kw=dict(z_gas_input=0.0001, gas_velocity_fixed=True, gas_fit_halfwidth=40.0,
                                                continuum_mask="rand", bad_pixel_mask="rand", np_direct_names=True)),
                                   dict(D, i_fib=3, kw=dict(fit_NP=False, fit_PM=False, fixed_stellar_redshift=True, z_guess=0.0001))]),
        dict(seed=4, run=9, steps=[dict(D, template="none", kw=dict(fixed_stellar_redshift=True))]),
        dict(seed=5, run=1, steps=[dict(D, badlen=True)]),
        dict(seed=6, run=1, steps=[dict(D, ns=dict(pm_fit_engine="bogus"))]),
        dict(seed=7, run=1, steps=[dict(D, i_fib=99)]),
        dict(seed=8, run=1, steps=[dict(D, noid=True)]),
        dict(seed=9, run=1, steps=[dict(D, short=True)]),
        # fiber_parallel.copy_stellar_fit masters: a copy, the original again, then a copy of the copy
        dict(seed=10, run=31, steps=[dict(D), dict(D, fib=1, i_fib=2, master=0, copy=True),
                                     dict(D, fib=0, scale=0.97, i_fib=3, master=0),
                                     dict(D, fib=1, scale=1.02, i_fib=4, master=1, copy=True)]),
    ]
    code = [RUST_HEAD, "fn main(){"]
    want = []
    nsteps = 0
    # ADOPT_CACHE=<dir>: keep the reference results and inputs there and reuse them on the next run (Rust-only rerun)
    cache = os.environ.get("ADOPT_CACHE")
    with (contextlib.nullcontext(cache) if cache else tempfile.TemporaryDirectory()) as tmp:
        tmp = Path(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        cached = tmp / "reference.pkl"
        if cache and cached.exists():
            code, want, nsteps = pickle.loads(cached.read_bytes())
            cases = []
        for ci, case in enumerate(cases):
            np.random.seed(case["seed"])
            token = run_random_seed.set((case["run"], 0))
            code.append(f"""{{println!("@@CASE{ci}"); let mut rng=LegacyRandomState::new({case['seed']}); let mut seed=Some(({case['run']}u64,0u64));
 let mut store: Vec<Option<StellarSynthesis>> = Vec::new(); let mut tmpls: Vec<Option<CcfTemplateOut>> = Vec::new();
""")
            py_sps, py_tmpl, py_out = [], [], []
            for si, s in enumerate(case["steps"]):
                nsteps += 1
                flux, ef = F[s["fib"]].copy() * s["scale"], E[s["fib"]].copy() * s["scale"]
                badv = ~(np.isfinite(flux) & np.isfinite(ef))
                flux[badv], ef[badv] = 0.0, 0.0
                lsf = 0.9 + 1e-5 * (wl - 3600.0)
                kw = dict(s["kw"])
                bpm = None
                if kw.get("bad_pixel_mask") == "rand":
                    bpm = gen.random(len(wl)) < 0.01
                    kw["bad_pixel_mask"] = bpm
                if s["badlen"]:
                    bpm = np.zeros(len(wl) - 1, bool)
                    kw["bad_pixel_mask"] = bpm
                cm = None
                if kw.get("continuum_mask") == "rand":
                    cm = gen.random(len(wl)) < 0.02
                    kw["continuum_mask"] = cm
                if kw.get("pm_strong_clusters") == "strong":
                    kw["pm_strong_clusters"] = [Table({"wl": np.asarray(w, float), "id": np.asarray(i, dtype=str)}) for i, w in strong]
                tab_pt = Table({"id": np.arange(n_pt) + 1000}) if not s["noid"] else Table({"idx": np.arange(n_pt)})
                tab_el = Table({"wl": cat_wl, "id": cat_id})
                el_clusters = [Table({"wl": np.asarray(w, float), "id": np.asarray(i, dtype=str)}) for i, w in clusters]
                hdr = fits.Header()
                hdr["CRVAL1"] = 3600.0
                hdr["CDELT1"] = 0.5
                ns = argparse.Namespace(redshift=[0.0, 0.00005, -0.0003, 0.0003], sigma=[1, 5, 0.1, 30], AV=[0, 0.1, 0.0, 2.5],
                                        rsp_file=LIB36, rsp_nl_file=LIB36, config_file=cfg, lvmdap_dir=ref.rstrip("/"),
                                        w_range=[3500.0, 10000.0], w_range_nl=[3750.0, 4200.0], flux_scale=[-1.0, 1.0],
                                        mask_file=sky, emission_lines_file=el_file, ignore_gas=False, single_gas_fit=False,
                                        sigma_gas=3.0, sigma_inst=0.01, label="r", output_path=str(tmp), plot=0, verbose=False,
                                        bin_AV=50, n_medium=5)
                for k, v in s["ns"].items():
                    setattr(ns, k, v)
                master = py_sps[s["master"]] if s["master"] is not None else None
                if s["copy"]:
                    master = fp.copy_stellar_fit(master)
                if s["template"] == "none":
                    kw["stellar_kinematics"] = (None, 0.0)
                elif s["template"] is not None:
                    kw["stellar_kinematics"] = (py_tmpl[s["template"]].get("template"), 0.0)
                tr = tc = None
                if s["adopt"] is not None:
                    o0 = py_out[s["adopt"]]
                    r0, c0 = o0[0], o0[1]
                    tr = Table({k: np.asarray([float(r0[k][0]) * (1 + 0.01 * j) for j in range(n_pt)], float)
                                for k in ("redshift", "disp", "Av", "med_flux", "e_med_flux", "flux")})
                    tr["id_fib"] = np.arange(n_pt)
                    nc = np.asarray(c0["N.Coeff"], float)
                    tc = Table({"N.Coeff": np.concatenate([nc * (1 + 0.1 * ((j + k) % 3)) for j in range(n_pt)
                                                           for k in [0]])})
                    tr_lit, tc_lit = tab_lit(tr), tab_lit(tc)
                    kw["tab_rsp_adopt"], kw["tab_coeffs_adopt"] = tr, tc
                cto = {} if s["want_tmpl"] else None
                wl_in = wl[:-3] if s["short"] else wl
                buf = io.StringIO()
                mpl_stub.arm()
                lines = []
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    try:
                        r = dc.fit_individual_rss_spectrum_or_adopt_result(
                            wl_in, flux, ef, lsf, tab_pt, s["i_fib"], tab_el, el_clusters, hdr, ns, SPS_master=master,
                            ccf_template_out=cto, **kw)
                        err = None
                    except Exception as ex:
                        r, err = None, f"{type(ex).__name__}: {ex}"
                assert not mpl_stub.USED, mpl_stub.USED
                if err is None and isinstance(r, tuple):
                    tab_rsp, tab_coeffs, tab_elines, tab_PM, tab_fe, hdu, SPS = r
                    for nm, t in zip(("rsp", "coeffs", "elines", "pm", "fe"), (tab_rsp, tab_coeffs, tab_elines, tab_PM, tab_fe)):
                        lines += pydump(nm, t)
                    lines.append(pyspec("out", SPS.output_spectra_list))
                    if getattr(SPS, "_pm_fit3d_bootstrap", None) is not None:
                        lines += pydump("boot", SPS._pm_fit3d_bootstrap)
                    py_sps.append(master if master is not None else SPS)
                    py_out.append(r)
                elif err is None:
                    lines.append(f"@@Z {fb(r)}")
                    py_sps.append(None); py_out.append(None)
                else:
                    lines.append(f"@@ERR {err}")
                    py_sps.append(None); py_out.append(None)
                if tr is not None:
                    lines += pydump("adopt", tr)
                if cto is not None:
                    t = cto.get("template")
                    lines.append(pyspec("tmpl", [] if t is None else [t[0], t[1]]))
                    lines.append(f"@@TMPL {' '.join(fb(cto[k]) if k in cto else '-' for k in ('sigma', 'AV', 'redshift'))}")
                py_tmpl.append(cto)
                want.append((ci, si, buf.getvalue(), lines))
                np.r_[wl_in].tofile(tmp / f"w{ci}_{si}.bin")
                np.r_[flux, ef, lsf].tofile(tmp / f"c{ci}_{si}.bin")
                o = []
                for k, v in kw.items():
                    if k in ("bad_pixel_mask", "continuum_mask"):
                        o.append(f"{k}:Some({bl(v)})")
                    elif k == "pm_strong_clusters":
                        o.append(f"pm_strong_clusters:Some(vec![{','.join(linelist(i, w) for i, w in strong)}])")
                    elif k == "stellar_kinematics":
                        tk = s["template"]
                        src = "None" if tk == "none" else f"tmpls[{tk}].as_ref().unwrap().template.clone()"
                        o.append(f"stellar_kinematics:Some({src})")
                    elif k in ("tab_rsp_adopt", "tab_coeffs_adopt"):
                        pass
                    elif k == "fit_NP":
                        o.append(f"fit_np:{str(v).lower()}")
                    elif k == "fit_PM":
                        o.append(f"fit_pm:{str(v).lower()}")
                    elif isinstance(v, bool):
                        o.append(f"{k}:{str(v).lower()}")
                    else:
                        o.append(f"{k}:{lit_opt(v)}")
                attrs = [f'("n_medium".to_string(), Setting::Num({float(ns.n_medium)!r}))']
                if hasattr(ns, "smooth_method"):
                    attrs.append(f'("smooth_method".to_string(), Setting::Text({json.dumps(ns.smooth_method)}.into()))')
                g = lambda k: getattr(ns, k, None)
                vt_pm = float(getattr(ns, "velocity_tolerance", 30.0))
                engine = str(getattr(ns, "pm_fit_engine", "fit3d"))
                fit = f"""RssFitArgs{{redshift:vec![{','.join(lit_pn(x) for x in ns.redshift)}],
  sigma:[{','.join('Some(' + lit_pn(x) + ')' for x in ns.sigma)}], av:[{','.join('Some(' + lit_pn(x) + ')' for x in ns.AV)}],
  rsp_file:PathBuf::from({json.dumps(LIB36)}), rsp_nl_file:Some(PathBuf::from({json.dumps(LIB36)})), config_file:PathBuf::from({json.dumps(cfg)}),
  lvmdap_dir:Some({json.dumps(ref.rstrip('/'))}.to_string()), w_range:(Some(3500.0),Some(10000.0)), w_range_nl:(Some(3750.0),Some(4200.0)),
  flux_scale:(Some(-1.0),Some(1.0)), mask_file:Some(PathBuf::from({json.dumps(sky)})), emission_lines_file:Some(PathBuf::from({json.dumps(el_file)})),
  ignore_gas:false, sigma_inst:Some(0.01), sigma_gas:Some(3.0), plot:0, verbose:Some(false), full_verbose:None,
  n_narrow:None, n_medium:Some({int(ns.n_medium)}), n_broad:None, n_iter:None, peak_threshold:None, n_cut_peaks:None,
  velocity_tolerance:{lit_opt(g('velocity_tolerance'))}, sn_cut:None, line_group_window_n_sigma:None, best_degenerate_n_sigma:None,
  resid:ResidArgs{{attrs:vec![{','.join(attrs)}], w_range:Some((3500.0,10000.0))}}, argv0:String::new()}}"""
                adopt_args = f"""AdoptArgs{{fit:{fit}, pm_fit_engine:{'Some(' + json.dumps(engine) + '.into())' if hasattr(ns, 'pm_fit_engine') else 'None'},
  bin_av:50, n_mc:None, min_matches:None,
  stellar_kinematics_method:{'Some(' + json.dumps(ns.stellar_kinematics_method) + '.into())' if hasattr(ns, 'stellar_kinematics_method') else 'None'},
  stellar_ratio_smooth_dw:None, stellar_grid_two_pass:{'Some(true)' if g('stellar_grid_two_pass') else 'None'}, stellar_grid_detect_nsigma:None,
  n_leg:None, smooth_method:{'Some(' + json.dumps(ns.smooth_method) + '.into())' if hasattr(ns, 'smooth_method') else 'None'},
  label:{'Some(' + json.dumps(str(ns.label)) + '.into())' if hasattr(ns, 'label') else 'None'},
  output_path:{'Some(' + json.dumps(str(ns.output_path)) + '.into())' if hasattr(ns, 'output_path') else 'None'},
  pm:PmClusterArgs{{sigma3:30.0, sigma_gas:3.0, engine:{json.dumps(engine.lower())}.into(), recovery:RecoveryArg::Bool(false),
    velocity_tolerance:{vt_pm!r}, line_group_window_n_sigma:3.0, best_degenerate_n_sigma:2.0,
    scipy:PmScipyArgs{{velocity_tolerance:{vt_pm!r}, ..PmScipyArgs::default()}}}}}}"""
                pt = "None" if s["noid"] else "Some(&pt[..])"
                mst = f"let mut master=store[{s['master']}].take();" if s["master"] is not None else "let mut master:Option<StellarSynthesis>=None;"
                put = f"store[{s['master']}]=master;" if s["master"] is not None else ""
                push = " match new_sps { Some(Some(s))=>store.push(Some(s)), Some(None)=>store.push(None), None=>store.push(None) }"
                if s["copy"]:
                    mst = f"let mut master=store[{s['master']}].as_ref().map(lvmdap_rs::fiber_parallel::copy_stellar_fit);"
                    put, push = "", " let _ = &new_sps; store.push(master);"
                code.append(f"""{{println!("@@STEP"); let w=rd({json.dumps(str(tmp / f'w{ci}_{si}.bin'))}); let v=rd({json.dumps(str(tmp / f'c{ci}_{si}.bin'))});
 let n=v.len()/3; let (f,e,l)=(&v[..n],&v[n..2*n],&v[2*n..]);
 let a={adopt_args};
 let o=AdoptOpts{{{''.join(x + ', ' for x in o)}..AdoptOpts::default()}};
 let tab_el=LineList{{ids:{ids(cat_id)},wl:{fl(cat_wl)},blended:None}};
 let cl=vec![{','.join(linelist(i, w) for i, w in clusters)}];
 let pt:Vec<PtId>=(0..{n_pt}).map(|k| PtId::Int(1000+k)).collect();
 {mst}
 let mut tr:Option<Tab>={('Some(' + tr_lit + ')') if tr is not None else 'None'}; let tc:Option<Tab>={('Some(' + tc_lit + ')') if tc is not None else 'None'};
 let mut cto:Option<CcfTemplateOut>={'Some(CcfTemplateOut::default())' if s['want_tmpl'] else 'None'};
 let r=fit_individual_rss_spectrum_or_adopt_result(&w,f,e,l,{n_pt},{pt},{s['i_fib']},&tab_el,&cl,Some(3600.0),Some(0.5),&a,&o,
   AdoptState{{rng:&mut rng, run_seed:&mut seed, sps_master:master.as_mut(), tab_rsp_adopt:tr.as_mut(), tab_coeffs_adopt:tc.as_ref(), ccf_template_out:cto.as_mut()}});
 let mut new_sps=None;
 match r {{
   Ok(AdoptOutput::Full(res))=>{{ let res=*res; dump("rsp",&res.tab_rsp); dump("coeffs",&res.tab_coeffs); dump("elines",&res.tab_elines); dump("pm",&res.tab_pm);
     dump("fe",&res.tab_fe); dumpv("out",&res.output_spectra); if let Some(b)=&res.pm_fit3d_bootstrap {{ dump("boot",b); }}
     new_sps=Some(match res.sps {{ Some(b)=>Some(*b), None=>None }}); }}
   Ok(AdoptOutput::Redshift(z))=>println!("@@Z {{}}", fb(z)),
   Err(RssFitError::Py(m))=>println!("@@ERR {{m}}"),
   Err(RssFitError::Unsupported(m))=>println!("@@REFUSED {{m}}"),
 }}
 {put}
{push}
 if let Some(t)=&tr {{ dump("adopt",t); }}
 if let Some(c)=&cto {{ match &c.template {{ Some((a,b))=>dumpv("tmpl",&[a.clone(),b.clone()]), None=>dumpv("tmpl",&[]) }}
   let q=|x:Option<f64>| x.map(fb).unwrap_or("-".into()); println!("@@TMPL {{}} {{}} {{}}", q(c.sigma), q(c.av), q(c.redshift)); }}
 tmpls.push(cto);
 println!("@@DRAW {{}}", rng.random_sample().to_bits()); println!("@@SEED {{}}", seed.map(|s| s.1).unwrap_or(0));
 let _ = rng.random_sample(); }}
""")
                # the extra draws keep both RNG streams aligned after the comparison draw
                want[-1] = want[-1] + (np.random.random_sample(), run_random_seed.get()[1])
                np.random.random_sample()
            run_random_seed.reset(token)
            code.append("}\n")
        if cases:
            code.append('println!("@@END");}')
            if cache:
                cached.write_bytes(pickle.dumps((code, want, nsteps)))
        code[0] = RUST_HEAD
        with native_driver(None, "".join(code)) as run:
            out = run(b"").decode()
    steps = [blk for c in out.split("@@CASE")[1:] for blk in c.split("@@STEP")[1:]]
    assert len(steps) == nsteps, (len(steps), nsteps)
    bad = refused = 0
    for (ci, si, pyout, lines, draw, cnt), blk in zip(want, steps):
        blk = blk.split("@@END")[0]
        body = blk.split("\n", 1)[1] if "\n" in blk else ""
        rlines = [l for l in body.splitlines() if l.startswith("@@")]
        text = "".join(l + "\n" for l in body.splitlines() if not l.startswith("@@"))
        tag = f"case {ci} step {si}"
        if any(l.startswith("@@REFUSED") for l in rlines):
            refused += 1
            print(f"{tag}: refused by Rust ({[l for l in rlines if l.startswith('@@REFUSED')][0][10:]}); py {lines[0][:80] if lines else ''}")
            continue
        info = {l.split(" ", 1)[0]: l.split(" ", 1)[1] if " " in l else "" for l in rlines if l.startswith(("@@DRAW", "@@SEED"))}
        rdata = [l for l in rlines if not l.startswith(("@@DRAW", "@@SEED"))]
        ok = True
        if rdata != lines:
            ok = False
            shown = 0
            for a, b in zip(rdata + [""] * len(lines), lines + [""] * len(rdata)):
                if a != b and (shown < 12 or a.startswith("@@SPEC")):
                    shown += 1
                    if a.startswith("@@SPEC") and b.startswith("@@SPEC"):
                        for ri, (x, y) in enumerate(zip(a.split(" ", 2)[-1].split(";"), b.split(" ", 2)[-1].split(";"))):
                            xs, ys = x.split(","), y.split(",")
                            d = [i for i, (u, v) in enumerate(zip(xs, ys)) if u != v]
                            if d:
                                print(f"{tag}: spectrum {a.split(' ')[1]} row {ri}: {len(d)} pixels differ, first {d[0]}")
                        continue
                    name = bytes.fromhex(a.split(" ")[1]).decode() if a.startswith("@@COL") else a.split(" ")[:2]
                    ra, pb = a.split(" ", 2)[-1].split(","), b.split(" ", 2)[-1].split(",")
                    k = next((i for i, (x, y) in enumerate(zip(ra, pb)) if x != y), None)
                    print(f"{tag}: data differs in {name}: first index {k} rs {ra[k] if k is not None else ra[:2]} py {pb[k] if k is not None else pb[:2]}")
        if int(info["@@DRAW"]) != int(np.float64(draw).view(np.uint64)):
            print(f"{tag}: RNG state differs"); ok = False
        if int(info["@@SEED"]) != cnt:
            print(f"{tag}: run seed counter {info['@@SEED']} != {cnt}"); ok = False
        if text != pyout:
            import difflib
            print(f"{tag}: STDOUT differs"); ok = False
            print("".join(list(difflib.unified_diff(pyout.splitlines(True), text.splitlines(True), "py", "rs"))[:40]))
        bad += not ok
        print(f"{tag}: {'ok' if ok else 'MISMATCH'} ({(lines[0] if lines else '')[:60]})")
    assert bad == 0, f"{bad} mismatches"
    print(f"dap_core.fit_individual_rss_spectrum_or_adopt_result: {nsteps - refused} calls identical (tables, output spectra, "
          f"stdout, exceptions, RNG state, run-seed counter); {refused} refused; matplotlib stub unused")


if __name__ == "__main__":
    main()
