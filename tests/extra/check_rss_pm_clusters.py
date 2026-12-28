"""Direct replay of dap_core.fit_rss_pm_clusters (plot=False, verbose=False) on real LVM fibres.

The pinned function runs with its hash-checked call graph: dap_tools.fit_emission_line_system (pyFIT3D RND+LM,
NumPy's legacy global RandomState shared with Rust), emission_line_data_issue, fit_pm_cluster_scipy
(fit_linked_lines), score_pm_cluster_common_pixels, choose_fit3d_recovery, pm_cluster_weighted_errors,
_pm_fit3d_background and gas_width.invalid_line_fit. Inputs: binned-SFrame fibres in DAP units (gas = flux minus a
101-pixel running median, which is also the stellar model), errors, per-fibre LSF and bad pixels; strong clusters
plus empty and out-of-range clusters; engines fit3d/scipy/both, FIT3D recovery (bool/text), fixed velocity, velocity
half-widths, sigma-gas, the integrated bootstrap table and empirical errors. Every table column, value and mask, and
every raised error class, is compared bit for bit.
"""
import argparse
import contextlib
import io
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_lm_fit import namespace as lm_namespace, TOOLS
from check_pm_scipy import namespace as scipy_namespace
from check_pek_helpers import enc_table, text
from check_measure_np import dump_table

REGIONS = [
    [(["[NII]", "Halpha", "[NII]"], [6548.05, 6562.85, 6583.45]), (["[SII]", "[SII]"], [6716.44, 6730.82])],
    [(["Hbeta"], [4861.36]), (["[OIII]", "[OIII]"], [4958.91, 5006.84])],
    [(["[OI]"], [6300.3]), (["[NII]", "Halpha", "[NII]"], [6548.05, 6562.85, 6583.45])],
]


def namespace(ref):
    g = lm_namespace(ref)
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"InsufficientEmissionLineDataError", "fit_emission_line_system",
                                           "emission_line_data_issue"}, g)
    src = (Path(ref) / "lvmdap/gas_width.py").read_text()
    assert "C_KMS = 299792.458\n" in src and "FIT_VALIDITY_REL_TOL = 0.2\n" in src
    g["C_KMS"], g["FIT_VALIDITY_REL_TOL"], g["argparse"] = 299792.458, 0.2, argparse
    reference(ref, "lvmdap/gas_width.py", {"gas_sigma_max_observed", "group_window", "aperture_error",
                                           "aperture_flux", "invalid_line_fit"}, g)
    g["fit_pm_cluster_scipy"] = scipy_namespace(ref)["fit_pm_cluster_scipy"]
    reference(ref, "lvmdap/dap_core.py", {"score_pm_cluster_common_pixels", "choose_fit3d_recovery",
                                          "_pm_fit3d_background", "str_to_bool", "pm_cluster_weighted_errors",
                                          "_close_fit_diagnostic_figure", "fit_rss_pm_clusters"}, g)
    return g


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    np.random.seed(2612202058)
    gen = np.random.default_rng(2221)
    stream, want, texts = [], [], []
    counts = dict(calls=0, errors=0, nan_cols=0, finite=0, engines={})
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont = median_filter(clean, size=(1, 101), mode="nearest")
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core] - cont[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:6]) + list(gen.choice(flux.shape[0], 4, replace=False))
        for fib, region in ((f_, r_) for f_ in fibs for r_ in REGIONS):
            clusters = list(region)
            u = gen.random()
            if u < 0.15:
                clusters.append(([], []))
            elif u < 0.3:
                clusters.append((["far"], [9900.0]))
            allw = [w for _, ws in region for w in ws]
            sel = (wave > min(allw) - 200) & (wave < max(allw) + 200)
            wl, gas, ef, ls, st = wave[sel], (flux[fib] - cont[fib])[sel], err[fib][sel], lsf[fib][sel], cont[fib][sel]
            bad = ~np.isfinite(flux[fib][sel]) | ~np.isfinite(ef)
            use_bad = gen.random() < 0.8
            v = float(gen.uniform(-40, 40))
            z = v / 299792.458
            engine = str(gen.choice(["fit3d", "fit3d", "scipy", "both", "Both"]))
            rec = [False, True, "yes", "no", False][int(gen.integers(5))]
            if gen.random() < 0.03:
                rec = "maybe"
            hw = None if gen.random() < 0.6 else float(gen.choice([20.0, 60.0]))
            fixed = gen.random() < 0.2
            zg = z if (fixed and gen.random() < 0.8) else None
            sigma3 = float(gen.choice([350.0, 120.0, 40.0]))
            sgas = float("nan") if gen.random() < 0.7 else float(gen.choice([1.5, 4.0]))
            emp = gen.random() < 0.8
            vtol = float(gen.choice([30.0, 30.0, 80.0]))
            args = SimpleNamespace(sigma=[0, 0, 0, sigma3], sigma_gas=sgas, pm_fit_engine=engine,
                                   pm_fit3d_recovery=rec, velocity_tolerance=vtol, line_group_window_n_sigma=3.0,
                                   best_degenerate_n_sigma=2.0)
            tab = Table({"id": ["f"], "id_fib": [int(fib)]})
            if gen.random() < 0.3:
                tab["flux_Halpha_6562.85_pm"] = [123.0]
            boot = Table({"id": ["b"]}) if gen.random() < 0.3 else None
            tabs = [Table({"id": list(ids), "wl": np.array(ws, float)}) if ids else Table({"id": np.array([], str), "wl": np.array([], float)})
                    for ids, ws in clusters]
            stream += [len(wl), *wl, *gas, *ef, *ls, *st, float(use_bad), *bad.astype(float), len(clusters)]
            for ids, ws in clusters:
                stream += [len(ids)]
                for i_, w_ in zip(ids, ws):
                    stream += text(i_) + [w_]
            stream += enc_table(tab) + [0.0 if boot is None else 1.0] + (enc_table(boot) if boot is not None else [])
            rk = (0.0, float(rec)) if isinstance(rec, bool) else (2.0, 0.0)
            stream += [sigma3, sgas] + text(engine) + list(rk) + (text(rec) if isinstance(rec, str) else [])
            stream += [vtol, -1.0 if hw is None else hw, float(fixed), 0.0 if zg is None else 1.0, 0.0 if zg is None else zg,
                       z, float(emp)]
            counts["calls"] += 1
            counts["engines"][engine] = counts["engines"].get(engine, 0) + 1
            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    g["fit_rss_pm_clusters"](wl, gas, ef, ls, st, tabs, tab, z, args, i_fib=int(fib),
                                             gas_fit_halfwidth=hw, gas_velocity_fixed=fixed, z_gas_input=zg,
                                             bad_pixel_mask=bad if use_bad else None, fit3d_bootstrap_strong=boot,
                                             empirical_errors=emp)
            except Exception as ex:
                want.append(3.0 if type(ex).__name__ == "ArgumentTypeError" else 1.0)
                counts["errors"] += 1
                continue
            want.append(0.0)
            dump_table(tab, want, texts)
            if boot is not None:
                dump_table(boot, want, texts)
            for c in tab.colnames[2:]:
                x = float(tab[c][0])
                counts["finite"] += int(np.isfinite(x)); counts["nan_cols"] += int(np.isnan(x))
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    nt = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nt].decode().split("\x00")[:-1] if nt else []
    got = np.frombuffer(raw[8 + nt:], dtype=float)
    want = np.array(want, float)
    if got_texts != texts:
        bad_ = [(i, a_, b_) for i, (a_, b_) in enumerate(zip(got_texts, texts)) if a_ != b_][:3]
        print("texts", len(got_texts), len(texts), bad_); sys.exit(1)
    if got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        k = min(got.size, want.size)
        b_ = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b_.size, b_[:5], want[b_[:5]], got[b_[:5]]); sys.exit(1)
    print(f"{counts['calls']} fit_rss_pm_clusters calls on real LVM fibres (engines {counts['engines']}, "
          f"{counts['finite']} finite and {counts['nan_cols']} undefined PM values, {counts['errors']} raised errors) "
          f"matched bit-exactly ({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::pm_clusters::{fit_rss_pm_clusters, PmClusterArgs, PmcError, RecoveryArg};
use lvmdap_rs::pm_reconstruct::PmScipyArgs;
use lvmdap_rs::rng::LegacyRandomState;
use lvmdap_rs::strong_priority::{MCol, MData, MTable};
use std::io::{Read, Write};
fn dump(t: &MTable, o: &mut Vec<f64>, s: &mut String) {
    o.push(t.cols.len() as f64);
    for c in &t.cols {
        s.push_str(&c.name); s.push('\0');
        match &c.mask { Some(m) => o.extend(m.iter().map(|x| *x as i32 as f64)), None => o.extend(std::iter::repeat(0.0).take(t.len)) }
        match &c.data {
            MData::Str(x) => { o.push(4.0); for y in x { s.push_str(y); s.push('\0'); } }
            MData::F64(x) => { o.push(0.0); o.extend(x); }
            MData::F32(x) => { o.push(0.0); o.extend(x.iter().map(|y| *y as f64)); }
            MData::I64(x) => { o.push(2.0); o.extend(x.iter().map(|y| *y as f64)); }
            MData::Bool(x) => { o.push(3.0); o.extend(x.iter().map(|y| *y as i32 as f64)); }
        }
    }
}
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
    let mut rng = LegacyRandomState::new(2612202058);
    let take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    let one = |i: &mut usize| { let s = v[*i]; *i += 1; s };
    let text = |i: &mut usize| -> String { let n = v[*i] as usize; *i += 1; let s: Vec<u8> = v[*i..*i + n].iter().map(|x| *x as u8).collect(); *i += n; String::from_utf8(s).unwrap() };
    let table = |i: &mut usize| -> MTable {
        let n = one(i) as usize; let nc = one(i) as usize;
        let mut cols = vec![];
        for _ in 0..nc {
            let name = text(i); let code = one(i) as i32;
            let mask = if one(i) != 0.0 { Some(take(n, i).iter().map(|x| *x != 0.0).collect()) } else { None };
            let data = match code {
                0 => MData::F64(take(n, i)), 1 => MData::F32(take(n, i).iter().map(|x| *x as f32).collect()),
                2 => MData::I64(take(n, i).iter().map(|x| *x as i64).collect()), 3 => MData::Bool(take(n, i).iter().map(|x| *x != 0.0).collect()),
                _ => MData::Str((0..n).map(|_| text(i)).collect()),
            };
            cols.push(MCol { name, data, mask });
        }
        MTable { len: n, cols }
    };
    while i < v.len() {
        let n = one(&mut i) as usize;
        let wl = take(n, &mut i); let gas = take(n, &mut i); let ef = take(n, &mut i); let ls = take(n, &mut i); let st = take(n, &mut i);
        let use_bad = one(&mut i) != 0.0; let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect();
        let nclu = one(&mut i) as usize;
        let mut clusters = vec![];
        for _ in 0..nclu {
            let k = one(&mut i) as usize;
            let (mut ids, mut ws) = (vec![], vec![]);
            for _ in 0..k { ids.push(text(&mut i)); ws.push(one(&mut i)); }
            clusters.push((ids, ws));
        }
        let mut tab = table(&mut i);
        let mut boot = if one(&mut i) != 0.0 { Some(table(&mut i)) } else { None };
        let sigma3 = one(&mut i); let sigma_gas = one(&mut i); let engine = text(&mut i);
        let rk = one(&mut i); let rv = one(&mut i);
        let recovery = if rk == 2.0 { RecoveryArg::Text(text(&mut i)) } else { RecoveryArg::Bool(rv != 0.0) };
        let vtol = one(&mut i); let hw = one(&mut i); let fixed = one(&mut i) != 0.0;
        let has_zg = one(&mut i) != 0.0; let zg = one(&mut i); let z = one(&mut i); let emp = one(&mut i) != 0.0;
        let args = PmClusterArgs { sigma3, sigma_gas, engine, recovery, velocity_tolerance: vtol,
                                   line_group_window_n_sigma: 3.0, best_degenerate_n_sigma: 2.0,
                                   scipy: PmScipyArgs { velocity_tolerance: vtol, ..PmScipyArgs::default() } };
        let r = fit_rss_pm_clusters(&wl, &gas, &ef, &ls, &st, &clusters, &mut tab, z, &args, if hw == -1.0 { None } else { Some(hw) },
                                    fixed, if has_zg { Some(zg) } else { None }, if use_bad { Some(&bad) } else { None },
                                    boot.as_mut(), emp, &mut rng);
        match r {
            Ok(()) => { o.push(0.0); dump(&tab, &mut o, &mut t); if let Some(bt) = &boot { dump(bt, &mut o, &mut t); } }
            Err(PmcError::ArgType(_)) => o.push(3.0),
            Err(PmcError::Unsupported(s)) => { o.push(6.0); eprintln!("refusal: {s}"); }
            Err(_) => o.push(1.0),
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
