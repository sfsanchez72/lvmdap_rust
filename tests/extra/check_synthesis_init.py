"""Replay StellarSynthesis construction (_load_masks, _greet, _create_spectra_dict, _load_ssp_fits,
_multi_AV, _fitting_init, ssp_init) and calc_SN_norm_window on real LVM spectra with the production
DESI RSP libraries.

Cases: both fibers of the example frame (with their NaNs) and cleaned copies; legacy auto_ssp config;
wavelength / non-linear ranges (given, partial, None, empty overlap); mask list as file, array,
missing file and a one-row file (reference ValueError in np.append); emission-line mask file present
or missing; sigma_inst None/given; ratio_master; min/max overrides; all-zero error spectrum;
verbose on/off. Every attribute and array, the SN window results and stdout must be identical.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from copy import deepcopy
from os.path import basename, isfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d

from check_lm_fit import namespace
from check_wls import native_driver, reference

LIBS = ["/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"]


def enc(out, x):
    if x is None:
        out.append(-1.0); return
    a = np.asarray(x, dtype=float).ravel()
    out.append(float(a.size)); out.extend(a.tolist())


def describe(S, out):
    s = S.spectra
    for v in (S.w_min, S.w_max, S.nl_w_min, S.nl_w_max, S.wl_range, S.nl_wl_range, S.e_masks, S.comp_masks,
              S.valid_flux, S.min_flux, S.max_flux, S.median_flux, S.ratio_master):
        enc(out, v)
    for k in ("orig_wave", "orig_flux", "orig_sigma_flux", "sel_wl", "sel_nl_wl", "sel_AV", "sel_wl_range", "sel_nl_wl_range",
              "sel_wl_masks", "sel_wl_emasks", "raw_wave", "raw_flux", "raw_sigma_flux", "msk_wave", "msk_flux", "msk_sigma_flux",
              "orig_flux_ratio", "sel_norm_window", "model_ssp_min", "model_ssp_min_uncorr", "res_ssp_no_corr", "model_joint",
              "res_joint", "res_ssp", "raw_flux_no_gas"):
        enc(out, s[k])
    for v in (S.AV_arr, S.ini_AV_arr, S.delta_AV_arr, S.ini_delta_AV_arr, S.best_chi_sq_nl_fit, S.best_coeffs_nl_fit,
              S.best_coeffs_ssp, S.best_chi_sq_ssp, S.best_redshift, S.best_sigma, S.best_AV, S.best_coeffs_redshift,
              S.best_chi_sq_redshift, S.best_coeffs_sigma, S.best_chi_sq_sigma, S.best_coeffs_AV, S.best_chi_sq_AV,
              S.systemic_velocity, S.models.n_models, S.models_nl_fit.n_models):
        enc(out, v)


RUST_DESCRIBE = r"""
fn enc(o:&mut Vec<f64>, x:Option<Vec<f64>>){ match x {None=>o.push(-1.0), Some(v)=>{o.push(v.len() as f64); o.extend(v);}} }
fn b(v:&[bool])->Option<Vec<f64>>{ Some(v.iter().map(|&x| if x {1.0} else {0.0}).collect()) }
fn f(x:f64)->Option<Vec<f64>>{ Some(vec![x]) }
fn describe(s:&StellarSynthesis, o:&mut Vec<f64>){
 let sp=s.spectra.as_ref().unwrap();
 let opt=|x:Option<f64>| x.map(|v| vec![v]);
 enc(o,opt(s.w_min)); enc(o,opt(s.w_max)); enc(o,opt(s.nl_w_min)); enc(o,opt(s.nl_w_max)); enc(o,Some(vec![s.wl_range.0,s.wl_range.1]));
 enc(o, match s.nl_wl_range {(Some(a),Some(c))=>Some(vec![a,c]), (None,None)=>Some(vec![f64::NAN,f64::NAN]), _=>Some(vec![f64::INFINITY])});
 enc(o,s.e_masks.as_ref().map(|e| e.iter().flatten().copied().collect()));
 enc(o,s.comp_masks.as_ref().map(|e| e.iter().flatten().copied().collect()));
 enc(o,f(s.valid_flux as f64)); enc(o,f(s.min_flux)); enc(o,f(s.max_flux)); enc(o,f(s.median_flux)); enc(o,Some(s.ratio_master.clone()));
 for v in [&sp.orig_wave,&sp.orig_flux,&sp.orig_sigma_flux] {enc(o,Some(v.clone()));}
 for v in [&sp.sel_wl,&sp.sel_nl_wl,&sp.sel_av,&sp.sel_wl_range,&sp.sel_nl_wl_range,&sp.sel_wl_masks,&sp.sel_wl_emasks] {enc(o,b(v));}
 for v in [&sp.raw_wave,&sp.raw_flux,&sp.raw_sigma_flux,&sp.msk_wave,&sp.msk_flux,&sp.msk_sigma_flux,&sp.orig_flux_ratio] {enc(o,Some(v.clone()));}
 enc(o,b(&sp.sel_norm_window));
 for v in [&sp.model_ssp_min,&sp.model_ssp_min_uncorr,&sp.res_ssp_no_corr,&sp.model_joint,&sp.res_joint,&sp.res_ssp,&sp.raw_flux_no_gas] {enc(o,Some(v.clone()));}
 for v in [&s.av_arr,&s.ini_av_arr,&s.delta_av_arr,&s.ini_delta_av_arr] {enc(o,Some(v.clone()));}
 enc(o,f(s.best_chi_sq_nl_fit)); enc(o,Some(s.best_coeffs_nl_fit.clone())); enc(o,Some(s.best_coeffs_ssp.clone())); enc(o,f(s.best_chi_sq_ssp));
 enc(o,f(s.best_redshift.f())); enc(o,f(s.best_sigma.f())); enc(o,f(s.best_av.f()));
 enc(o,Some(s.best_coeffs_redshift.clone())); enc(o,f(s.best_chi_sq_redshift)); enc(o,Some(s.best_coeffs_sigma.clone())); enc(o,f(s.best_chi_sq_sigma));
 enc(o,Some(s.best_coeffs_av.clone())); enc(o,f(s.best_chi_sq_av)); enc(o,f(s.systemic_velocity));
 enc(o,f(s.models.n_models as f64)); enc(o,f(s.models_nl_fit.n_models as f64));
}
"""


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    g.update({"sys": sys, "isfile": isfile, "basename": basename, "copy": deepcopy, "deepcopy": deepcopy, "fits": fits,
              "interp1d": interp1d, "__c__": 299792.458, "__mask_elines_window__": 4, "__selected_R_V__": 3.1,
              "__selected_extlaw__": "CCM", "__shift_convolve_lnwl_frac__": 5, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5,
              "_STATS_POS": {"mean": 0, "pRMS": 1, "median": 2, "min": 3, "max": 4, "adev": 5, "RMS": 6}})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose", "sel_waves", "trim_waves"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats", "WLS_invmat", "calc_chi_sq", "convolve_sigma", "shift_convolve",
                                                      "smooth_ratio", "median_filter", "median_box"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/dust.py", {"Cardelli_extlaw", "Calzetti_extlaw", "calc_extlaw", "spec_apply_dust"}, g)
    reference(ref, "lvmdap/modelling/ingredients.py", {"StellarModels"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/auto_ssp_tools.py", {"ConfigAutoSSP"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/stellar.py", {"_fit_WLS_invmat", "_fit_WLS_invmat_default", "StPopSynt"}, g)
    reference(ref, "lvmdap/modelling/synthesis.py", {"StellarSynthesis"}, g)
    SS, CA = g["StellarSynthesis"], g["ConfigAutoSSP"]
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cfg_path = str(Path(ref) / "_legacy/auto_ssp_LVM.config")
    mask_file = str(Path(ref) / "_legacy/mask_bands_LVM.txt")
    el_file = str(Path(ref) / "_legacy/emission_lines_long_list.LVM")
    gen = np.random.default_rng(5)
    out_s = io.StringIO()
    want = []
    code = ["use lvmdap_rs::{auto_ssp::*, synthesis::*, pyio::Table}; use std::path::{Path,PathBuf};", RUST_DESCRIBE,
            "fn rd(p:&str)->Vec<f64>{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}",
            "fn main(){let mut o:Vec<f64>=Vec::new(); let argv0=std::env::var(\"ARGV0\").unwrap();"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "onerow.txt").write_text("5775 5800\n")
        cases = []
        for fib in (0, 1):
            for clean in (False, True):
                cases.append(dict(fib=fib, clean=clean, w=(3800.0, 9000.0), nl=(3800.0, 4700.0), mask=("file", mask_file), el=el_file,
                                  sigma_inst=None if fib else 1.0, verbose=bool(clean), ratio=False, mm=(None, None), lib=(0, 1)))
        cases += [
            dict(fib=0, clean=True, w=(None, None), nl=(None, None), mask=None, el=None, sigma_inst=None, verbose=True, ratio=False, mm=(None, None), lib=(0, 0)),
            dict(fib=1, clean=True, w=(4000.0, None), nl=(None, None), mask=("array", [[6000.0, 6100.0], [7000.0, 7100.0]]), el=el_file, sigma_inst=2.5, verbose=False, ratio=True, mm=(0.0, 1e-13), lib=(1, 0)),
            dict(fib=0, clean=True, w=(3800.0, 9000.0), nl=(9100.0, 9200.0), mask=("file", str(tmp / "missing.txt")), el=str(tmp / "nope.LVM"), sigma_inst=1.0, verbose=True, ratio=False, mm=(None, 1e30), lib=(0, 1)),
            dict(fib=0, clean=True, w=(3800.0, 9000.0), nl=(3800.0, 4700.0), mask=("file", str(tmp / "onerow.txt")), el=el_file, sigma_inst=1.0, verbose=False, ratio=False, mm=(None, None), lib=(0, 1)),
            dict(fib=0, clean=True, w=(3800.0, 9000.0), nl=(3800.0, 4700.0), mask=("file", str(tmp / "onerow.txt")), el=None, sigma_inst=1.0, verbose=False, ratio=False, mm=(None, None), lib=(0, 1)),
            dict(fib=1, clean=True, w=(9500.0, 9600.0), nl=(9500.0, 9600.0), mask=None, el=el_file, sigma_inst=None, verbose=True, ratio=False, mm=(None, None), lib=(1, 1), zero_e=True),
            dict(fib=1, clean=True, w=(3800.0, 9000.0), nl=(3800.0, None), mask=None, el=None, sigma_inst=None, verbose=True, ratio=False, mm=(None, None), lib=(0, 1)),
        ]
        cf = CA(cfg_path, verbose=False, lvmdap_dir=ref.rstrip("/"))
        for ci, c in enumerate(cases):
            flux, ef = F[c["fib"]].copy(), E[c["fib"]].copy()
            if c["clean"]:
                bad = ~(np.isfinite(flux) & np.isfinite(ef))
                flux[bad], ef[bad] = 0.0, 0.0
            if c.get("zero_e"):
                ef[:] = 0.0
            ratio = 1.0 + 0.1 * np.sin(wl / 300.0) if c["ratio"] else None
            arrs = np.r_[wl, flux, ef, ratio if ratio is not None else []]
            arrs.tofile(tmp / f"c{ci}.bin")
            mask_list = None
            if c["mask"] is not None:
                mask_list = np.array(c["mask"][1]) if c["mask"][0] == "array" else c["mask"][1]
            kw = dict(ssp_nl_fit_file=LIBS[c["lib"][1]], sigma_inst=c["sigma_inst"], min=c["mm"][0], max=c["mm"][1], w_min=c["w"][0],
                      w_max=c["w"][1], nl_w_min=c["nl"][0], nl_w_max=c["nl"][1], elines_mask_file=c["el"], mask_list=mask_list,
                      ratio_master=ratio, verbose=c["verbose"])
            res = []
            try:
                with contextlib.redirect_stdout(out_s), np.errstate(all="ignore"):
                    S = SS(deepcopy(cf), wl.copy(), flux.copy(), ef.copy(), LIBS[c["lib"][0]], "out", **kw)
                    describe(S, res)
                    S.calc_SN_norm_window()
                res += [0.0]
                enc(res, S.coeffs_ssp_chain[-1]); enc(res, S.chi_sq_ssp_chain[-1]); enc(res, S.spectra["sel_norm_window"])
                res += [1.0 if isinstance(S.SN_norm_window, int) else 0.0, float(S.SN_norm_window)]
            except Exception as ex:
                res = [-7.0, float(["ValueError", "TypeError", "IndexError", "LinAlgError"].index(type(ex).__name__))]
            want += [float(len(res))] + res
            n = len(wl)
            mlit = "None"
            if c["mask"] is not None:
                if c["mask"][0] == "array":
                    mlit = "Some(MaskList::Array(Table::Rows(vec![" + ",".join(f"vec![{a!r},{b!r}]" for a, b in c["mask"][1]) + "])))"
                else:
                    mlit = f"Some(MaskList::File(PathBuf::from({json.dumps(c['mask'][1])})))"
            o = lambda v: "None" if v is None else f"Some({float(v)!r})"
            code.append(f"""{{let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))}); let n={n};
 let cf=ConfigAutoSsp::new(Path::new({json.dumps(cfg_path)}),[None,None,None],false,Some({json.dumps(ref.rstrip('/'))})).unwrap();
 let mut a=SynthArgs::new(PathBuf::from({json.dumps(LIBS[c['lib'][0]])}),"out"); a.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIBS[c['lib'][1]])}));
 a.sigma_inst={o(c['sigma_inst'])}; a.min={o(c['mm'][0])}; a.max={o(c['mm'][1])}; a.w_min={o(c['w'][0])}; a.w_max={o(c['w'][1])};
 a.nl_w_min={o(c['nl'][0])}; a.nl_w_max={o(c['nl'][1])}; a.elines_mask_file={'None' if c['el'] is None else f'Some(PathBuf::from({json.dumps(c["el"])}))'};
 a.mask_list={mlit}; a.verbose={int(c['verbose'])}; a.argv0=argv0.clone(); if v.len()>3*n {{a.ratio_master=Some(v[3*n..].to_vec());}}
 let mut res:Vec<f64>=Vec::new();
 let r=StellarSynthesis::new(cf,&v[..n],&v[n..2*n],&v[2*n..3*n],&a).and_then(|mut s| {{describe(&s,&mut res); s.calc_sn_norm_window()?; Ok(s)}});
 match r {{Ok(s)=>{{res.push(0.0); enc(&mut res,s.coeffs_ssp_chain.last().cloned()); enc(&mut res,Some(vec![*s.chi_sq_ssp_chain.last().unwrap()]));
   enc(&mut res,b(&s.spectra.as_ref().unwrap().sel_norm_window)); match s.sn_norm_window {{lvmdap_rs::gas_output::PyNum::Int(i)=>{{res.push(1.0); res.push(i as f64);}}, lvmdap_rs::gas_output::PyNum::Float(x)=>{{res.push(0.0); res.push(x);}}}}}},
  Err(e)=>{{let m=format!("{{e:?}}"); res=vec![-7.0, if m.contains("ValueError") {{0.0}} else if m.contains("TypeError") {{1.0}} else if m.contains("IndexError") {{2.0}} else {{eprintln!("{{m}}"); 9.0}}];}}}}
 o.push(res.len() as f64); o.extend(res);}}""")
        code.append("std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["ARGV0"] = sys.argv[0]
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
    want = np.array(want)
    # per-case comparison for diagnostics
    p = q = 0
    for ci in range(len(cases)):
        nw, ng = int(want[p]), int(got[q])
        a, b = want[p + 1:p + 1 + nw], got[q + 1:q + 1 + ng]
        same = nw == ng and np.array_equal(a.view(np.int64), b.view(np.int64))
        if not same:
            k = next((i for i in range(min(nw, ng)) if a[i:i+1].view(np.int64)[0] != b[i:i+1].view(np.int64)[0]), min(nw, ng))
            print(f"case {ci}: MISMATCH len {nw}/{ng} first diff at {k}: {a[k-2:k+3] if k < nw else None} vs {b[k-2:k+3] if k < ng else None}")
        p += 1 + nw; q += 1 + ng
    assert want.shape == got.shape and np.array_equal(want.view(np.int64), got.view(np.int64)), "values differ"
    assert sout == out_s.getvalue(), (sout[:600], out_s.getvalue()[:600])
    nerr = 0
    print(f"StellarSynthesis init + calc_SN_norm_window: {len(cases)} cases, {want.size} values bit-identical, stdout identical ({len(sout)} chars)")


if __name__ == "__main__":
    main()
