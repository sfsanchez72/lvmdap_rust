"""Replay of Claude's port of lvmdap.two_component.run_two_component on real LVM fibres.

Per frame six real fibres (strongest Halpha and random) form the RSS: gas = flux - 101-pixel running median,
errors, LSF, bad pixels; catalogues read as by read_tab_EL (U64 id, float32 wl), PM clusters as catalogue slices,
preliminary NP/PM/PEK tables filled from window sums of the real gas. Per-fibre component candidates cover the
pair, Halpha-only pair, fallback, out-of-prior, undefined-seed and MW-identity branches; one kept fibre
has out-of-prior preliminary velocities, so its kept rows change and BEST is rerun. Configurations:
sequential, joint, pilot fit with fiber_np and MW bounds, primary-only with two fibre workers, joint with a
'blended' catalogue and strong priority, and a given best_table. The real two_component module runs with
lvmdap.dap_core/flux_elines_tools stubs holding the hash-checked references; run seeds use the real
lvmdap.random_seed context and NumPy's legacy RandomState. Compared bit for bit: primary BEST rows (or
n_changed), secondary tables, model, totals, keys, updated pt / primary tables / best_table, printed text,
pilot count, seed counter and the next legacy draw."""
import argparse, contextlib, io, os, re, sys, types, warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))


LABELS = []
def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pek_tools, lvmdap.strong_priority, lvmdap.linked_line_fitter, lvmdap.gas_width
    import lvmdap.random_seed as rs
    from check_wls import native_driver, reference
    from check_linked_lines import frames
    from check_flux_elines import STRONG
    from check_pek_helpers import namespace as pek_namespace, enc_table, text
    from check_pm_reconstruct import namespace as pm_namespace, WEAK, STRONG_SET
    from check_rss_pm_clusters import namespace as pmc_namespace
    pm = pm_namespace(ref); pmc = pmc_namespace(ref); fe = pek_namespace(ref)
    fe["run_random_seed"] = rs.run_random_seed
    g0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, g0)
    gd = {"np": np, "re": re, "Table": Table, "eline": g0["eline"], "argparse": argparse}
    reference(ref, "lvmdap/dap_core.py", {"select_best_emission_lines", "create_best_emission_model", "create_elines_model_el",
                                          "create_elines_model_pm", "resolve_pilot_fit", "str_to_bool"}, gd)
    m = types.ModuleType("lvmdap.dap_core")
    for k in ("select_best_emission_lines", "create_best_emission_model", "create_elines_model_el", "create_elines_model_pm",
              "resolve_pilot_fit", "str_to_bool"):
        setattr(m, k, gd[k])
    m.reconstruct_pm_from_strong = pm["reconstruct_pm_from_strong"]; m.fit_rss_pm_clusters = pmc["fit_rss_pm_clusters"]
    sys.modules["lvmdap.dap_core"] = m
    f = types.ModuleType("lvmdap.flux_elines_tools"); f.flux_elines_RSS_EW_cl = fe["flux_elines_RSS_EW_cl"]
    sys.modules["lvmdap.flux_elines_tools"] = f
    import lvmdap.two_component as tc
    from lvmdap.strong_priority import line_keys
    from lvmdap.pek_tools import _clusters
    gen = np.random.default_rng(2312)
    lines = sorted(STRONG + WEAK)
    C = 299792.458
    configs = [
        dict(mode="sequential", secondary=True, pilot=False, fiber_np=False, mw=False, best_table=False, workers=1, blended=False, nsig=None, priority=False, retain="True"),
        dict(mode="joint", secondary=True, pilot=False, fiber_np=False, mw=False, best_table=True, workers=1, blended=False, nsig=None, priority=False, retain="True"),
        dict(mode="sequential", secondary=True, pilot=True, fiber_np=True, mw=True, best_table=False, workers=1, blended=False, nsig=None, priority=False, retain="False"),
        dict(mode="sequential", secondary=False, pilot=False, fiber_np=True, mw=False, best_table=False, workers=2, blended=False, nsig=None, priority=True, retain="True"),
        dict(mode="joint", secondary=True, pilot="false", fiber_np=True, mw=False, best_table=False, workers=1, blended=True, nsig=1.0, priority=True, retain="true"),
    ]
    fr = list(frames(root))
    stream, want, stats = [], [], {"runs": 0, "fibres": 0, "changed": 0, "secondary_rows": 0, "pilots": 0}
    for ci, cfg in enumerate(configs):
        name, wave, flux, err, lsf = fr[ci % len(fr)]
        clean = np.where(np.isfinite(flux), flux, 0.0)
        core = (wave > 6555) & (wave < 6572)
        gas_full = flux - median_filter(clean, size=(1, 101), mode="nearest")
        score = np.nansum(np.where(np.isfinite(gas_full[:, core]), gas_full[:, core], 0), axis=1)
        fibs = [int(x) for x in np.argsort(-score)[:2]] + [int(x) for x in gen.choice(flux.shape[0], 4, replace=False)]
        ssp = median_filter(clean[fibs], size=(1, 101), mode="nearest")
        gas = flux[fibs] - ssp
        e = err[fibs]; ls = lsf[fibs]
        bad = ~np.isfinite(flux[fibs]) | ~np.isfinite(e)
        n = len(fibs)
        cat = Table(names=("id", "wl"), dtype=("U64", "f4"))
        for w, nm in lines: cat.add_row((nm, w))
        if cfg["blended"]:
            cat["blended"] = np.array([nm in {"[OII]", "[NII]", "Halpha", "[SII]"} for _, nm in lines])
        strong_cat = Table(names=("id", "wl"), dtype=("U64", "f4"))
        for w, nm in sorted(STRONG): strong_cat.add_row((nm, w))
        keys = line_keys(cat)
        el_clusters = [cat[np.array(g)] for g in _clusters(cat, 60.0, 20.0)
                       if 4750 < min(cat["wl"][g]) and max(cat["wl"][g]) < 6850]
        pt = Table({"id": np.array([f"{ci}.{k}" for k in fibs]), "fiberid": np.array(fibs, dtype=np.int64) + 1})
        v0 = float(gen.uniform(-30, 30))
        seeds = v0 + gen.normal(0, 8, n)
        seeds[5] = np.nan
        vel = np.full((n, 3), np.nan); kinds = np.zeros((n, 3), bool); scores = np.full((n, 3), np.nan)
        vel[0, 0] = v0; scores[0, 0] = 5
        vel[1, :2] = [v0, v0 + 180]; scores[1, :2] = [5, 3]
        vel[2] = [v0, v0 - 200, v0 + 15]; kinds[2, 1] = True; scores[2] = [5, 4, 1]
        vel[4, 0] = v0 + 900; scores[4, 0] = 2
        bounds = (v0 - 120.0, v0 + 120.0)
        mw_bounds = (v0 + 150.0, v0 + 260.0) if cfg["mw"] else None
        prim = []
        for suffix in ("", "_pm", "_pek"):
            t = vstack([tc.blank_row(pt, i, keys, suffix) for i in range(n)])
            for j, key in enumerate(keys):
                rest = float(cat["wl"][j])
                for i in range(n):
                    c = rest * (1 + (seeds[i] if np.isfinite(seeds[i]) else v0) / C)
                    win = np.abs(wave - c) < 4
                    fl = float(np.nansum(gas[i][win]) * 0.5); ef = float(np.sqrt(np.nansum(e[i][win] ** 2)) * 0.5)
                    if gen.random() < 0.15: continue
                    t[f"flux_{key}{suffix}"][i] = fl; t[f"e_flux_{key}{suffix}"][i] = ef
                    t[f"vel_{key}{suffix}"][i] = v0 + gen.normal(0, 5); t[f"e_vel_{key}{suffix}"][i] = 3.0
                    t[f"disp_{key}{suffix}"][i] = 1.2 + gen.random(); t[f"e_disp_{key}{suffix}"][i] = 0.2
                    t[f"EW_{key}{suffix}"][i] = -fl / 10; t[f"e_EW_{key}{suffix}"][i] = ef / 10
            for key in keys[:4]:  # out-of-prior preliminary kinematics: the keep-primary branch reruns BEST
                t[f"vel_{key}{suffix}"][3] = v0 + 500.0
            prim.append(t)
        best_table = None
        if cfg["best_table"]:
            best_table = Table({"id": pt["id"].copy(), "id_fib": np.arange(n, dtype=np.int64),
                                "flux_Halpha_6562.85_best": np.zeros(n, np.float32)})
        args = SimpleNamespace(N_MC=12, w_range_FE=60, sigma=[0, 0, 0, 350.0], sigma_gas=float("nan"), pm_fit_engine="fit3d",
                               pm_fit3d_recovery=False, velocity_tolerance=30.0, line_group_window_n_sigma=3.0,
                               best_degenerate_n_sigma=2.0, pek_velocity_tolerance=40.0, pek_dispersion_tolerance=0.6,
                               pek_velocity_start="np_weighted", pek_np_weighted_halfwidth=20.0, pek_max_cluster_span=75.0,
                               pek_max_adjacent_distance=25.0, multicomp_fit_mode=cfg["mode"], secondary=cfg["secondary"],
                               strong_priority=cfg["priority"], do_pilot_fit=cfg["pilot"], retain_partial=cfg["retain"],
                               heii6560_max_ratio=0.3)
        if cfg["nsig"] is not None:
            args.pek_flux_lower_nsigma = cfg["nsig"]
        hdr = fits.Header(); hdr["CRVAL1"] = 3600.0; hdr["CDELT1"] = 0.5
        base = int(gen.integers(0, 2**32)); legacy = int(gen.integers(0, 2**32))
        pilot_qa = {}
        stream += [ci, n, len(wave), *wave, *gas.ravel(), *e.ravel(), *ls.ravel(), *ssp.ravel(), *bad.ravel().astype(float)]
        stream += enc_table(cat) + enc_table(strong_cat) + enc_table(pt) + sum((enc_table(t) for t in prim), [])
        stream += [*vel.ravel(), *kinds.ravel().astype(float), *scores.ravel(), *seeds, len(el_clusters)]
        for t in el_clusters: stream += enc_table(t)
        stream += [*bounds, *(mw_bounds if mw_bounds else (np.nan, np.nan)), base, legacy, v0]
        stream += [0.0] if best_table is None else [1.0] + enc_table(best_table)
        np.random.seed(legacy)
        token = rs.run_random_seed.set((base, 0))
        buf = io.StringIO()
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"), contextlib.redirect_stdout(buf):
                warnings.simplefilter("ignore")
                result, second, model, totals, keys_out = tc.run_two_component(
                    wave, gas, e, ls, ssp, bad, cat, strong_cat, pt, hdr, args, tuple(prim), vel, kinds, scores, seeds,
                    el_clusters, bounds, None, best_table=best_table, pilot_qa=pilot_qa, mw_bounds=mw_bounds,
                    fiber_np=cfg["fiber_np"], fiber_workers=cfg["workers"])
            count = rs.run_random_seed.get()[1]
        finally:
            rs.run_random_seed.reset(token)
        out = []
        LAB = []
        def mark(label): LAB.append((len(want) + len(out), f"cfg{ci}:{label}"))
        mark("result")
        if isinstance(result, dict):
            out += [0.0, len(result)]
            for i, row in result.items(): out += [i] + enc_table(row)
            stats["changed"] += len(result)
        else:
            out += [1.0, result]; stats["changed"] += result
        mark("second")
        out += [len(second)]
        for k, t in second.items():
            mark(f"second:{k}")
            out += text(k)
            out += enc_table(t); stats["secondary_rows"] += len(t)
            if os.environ.get("DEBUG_LABELS"):
                off = len(want) + len(out) - len(enc_table(t)) + 2
                for cn in t.colnames:
                    sub = Table(); sub[cn] = t[cn]; ln = len(enc_table(sub)) - 2
                    LABELS.append((off, f"cfg{ci}:second:{k}:{cn}")); off += ln
        mark("model")
        if os.environ.get("DEBUG_LABELS") and model is not None:
            mz = (np.asarray(model) == 0) & np.signbit(np.asarray(model))
            print("negzero cfg", ci, "per fibre", mz.sum(axis=1), "second", list(np.isfinite(pt["second_vel_det"])) if "second_vel_det" in pt.colnames else None)
        out += [0.0] if model is None else [1.0, *np.asarray(model, float).ravel()]
        mark("totals")
        out += list(np.asarray(totals, float)) + [len(keys_out)] + sum((text(k) for k in keys_out), [])
        mark("pt"); out += enc_table(pt)
        for q, t in enumerate(prim): mark(f"prim{q}"); out += enc_table(t)
        mark("best_table")
        out += [] if best_table is None else enc_table(best_table)
        mark("printed")
        out += text(buf.getvalue()) + [pilot_qa.get("count", -1), count, np.random.random()]
        want += out
        LABELS.extend(LAB)
        stats["runs"] += 1; stats["fibres"] += n; stats["pilots"] += pilot_qa.get("count", 0)
        if os.environ.get("DUMP_PRINTED"): sys.stderr.write(f"=== py {ci}\n" + buf.getvalue())
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        lab = sorted(LABELS)
        for i0 in badw[:1]:
            print("first bad word in", [l for o, l in lab if o <= i0][-3:])
        nz = [(int(i), got[i], want[i]) for i in badw if not (got[i] == 0 and want[i] == 0)]
        print("non-zero mismatches", len(nz), nz[:8])
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: run_two_component {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::two_component::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::rng::{RunSeed, LegacyRandomState};
use lvmdap_rs::pm_clusters::PmClusterArgs; use lvmdap_rs::dap_models::BoolArg; use std::io::{Read, Write};
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn put_table(o: &mut Vec<f64>, t: &MTable) {
    o.push(t.len as f64); o.push(t.cols.len() as f64);
    for c in &t.cols {
        text(o, &c.name);
        let code = match &c.data { MData::F64(_) => 0.0, MData::F32(_) => 1.0, MData::I64(_) => 2.0, MData::Bool(_) => 3.0, MData::Str(_) => 4.0 };
        o.push(code);
        match &c.mask { None => o.push(0.0), Some(m) => { o.push(1.0); o.extend(m.iter().map(|&b| b as i32 as f64)); } }
        match &c.data {
            MData::F64(v) => o.extend(v), MData::F32(v) => o.extend(v.iter().map(|&x| x as f64)),
            MData::I64(v) => o.extend(v.iter().map(|&x| x as f64)), MData::Bool(v) => o.extend(v.iter().map(|&x| x as i32 as f64)),
            MData::Str(v) => for s in v { text(o, s); },
        }
    }
}
struct R { v: Vec<f64>, i: usize }
impl R {
    fn f(&mut self) -> f64 { let x = self.v[self.i]; self.i += 1; x }
    fn n(&mut self) -> usize { self.f() as usize }
    fn vec(&mut self, k: usize) -> Vec<f64> { let s = self.v[self.i..self.i + k].to_vec(); self.i += k; s }
    fn rows(&mut self, n: usize, k: usize) -> Vec<Vec<f64>> { (0..n).map(|_| self.vec(k)).collect() }
    fn s(&mut self) -> String { let k = self.n(); String::from_utf8(self.vec(k).iter().map(|x| *x as u8).collect()).unwrap() }
    fn table(&mut self) -> MTable {
        let len = self.n(); let nc = self.n(); let mut cols = vec![];
        for _ in 0..nc {
            let name = self.s(); let code = self.n();
            let mask = if self.f() != 0.0 { Some(self.vec(len).iter().map(|x| *x != 0.0).collect()) } else { None };
            let data = match code {
                0 => MData::F64(self.vec(len)), 1 => MData::F32(self.vec(len).iter().map(|x| *x as f32).collect()),
                2 => MData::I64(self.vec(len).iter().map(|x| *x as i64).collect()),
                3 => MData::Bool(self.vec(len).iter().map(|x| *x != 0.0).collect()),
                _ => MData::Str((0..len).map(|_| self.s()).collect()),
            };
            cols.push(MCol { name, data, mask });
        }
        MTable { len, cols }
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let ci = r.n(); let n = r.n(); let nw = r.n();
        let wave = r.vec(nw); let gas = r.rows(n, nw); let er = r.rows(n, nw); let ls = r.rows(n, nw); let ssp = r.rows(n, nw);
        let bad: Vec<Vec<bool>> = r.rows(n, nw).iter().map(|x| x.iter().map(|&y| y != 0.0).collect()).collect();
        let cat = r.table(); let strong_cat = r.table(); let mut pt = r.table();
        let mut p0 = r.table(); let mut p1 = r.table(); let mut p2 = r.table();
        let vel = r.rows(n, 3); let kinds: Vec<Vec<bool>> = r.rows(n, 3).iter().map(|x| x.iter().map(|&y| y != 0.0).collect()).collect();
        let scores = r.rows(n, 3); let seeds = r.vec(n);
        let ncl = r.n();
        let el: Vec<(Vec<String>, Vec<f64>)> = (0..ncl).map(|_| {
            let t = r.table();
            let ids = match &t.get("id").unwrap().data { MData::Str(s) => s.clone(), _ => unreachable!() };
            (ids, t.get("wl").unwrap().as_float().unwrap())
        }).collect();
        let bounds = (r.f(), r.f()); let mw = (r.f(), r.f()); let mw_bounds = if mw.0.is_nan() { None } else { Some(mw) };
        let base = r.f() as u64; let legacy = r.f() as u32; let _v0 = r.f();
        let mut best_table = if r.f() != 0.0 { Some(r.table()) } else { None };
        let (mode, secondary, pilot, fiber_np, workers, nsig, priority, retain) = match ci {
            0 => ("sequential", true, BoolArg::Bool(false), false, 1, None, false, "True"),
            1 => ("joint", true, BoolArg::Bool(false), false, 1, None, false, "True"),
            2 => ("sequential", true, BoolArg::Bool(true), true, 1, None, false, "False"),
            3 => ("sequential", false, BoolArg::Bool(false), true, 2, None, true, "True"),
            _ => ("joint", true, BoolArg::Text("false"), true, 1, Some(1.0), true, "true"),
        };
        let seq = SequentialArgs { pek_flux_lower_nsigma: nsig, sigma3: 350.0, sigma_gas: f64::NAN, pek_max_cluster_span: 75.0,
            pek_max_adjacent_distance: 25.0, n_mc: 12, pek_velocity_tolerance: Some(40.0), pek_dispersion_tolerance: Some(0.6),
            pek_velocity_start: "np_weighted".into(), pek_np_weighted_halfwidth: 20.0, line_group_window_n_sigma: 3.0, best_degenerate_n_sigma: 2.0 };
        let args = RunTwoArgs { seq, pm: PmClusterArgs::default(), multicomp_fit_mode: mode.into(), secondary, strong_priority: priority,
            do_pilot_fit: Some(pilot), retain_partial: retain.into(), heii6560_max_ratio: 0.3 };
        let mut run = RunSeed(Some((base, 0)));
        let mut rng = LegacyRandomState::new(legacy);
        let out = run_two_component(&wave, &gas, &er, &ls, &ssp, &bad, &cat, &strong_cat, &mut pt, 3600.0, 0.5, None, true, &args,
            [&mut p0, &mut p1, &mut p2], &vel, &kinds, &scores, &seeds, &el, bounds, best_table.as_mut(), mw_bounds, fiber_np, workers,
            None, &mut run, &mut rng).unwrap();
        match &out.primary_best {
            Some(v) => { o.push(0.0); o.push(v.len() as f64); for (i, t) in v { o.push(*i as f64); put_table(&mut o, t); } }
            None => { o.push(1.0); o.push(out.n_changed as f64); }
        }
        o.push(out.secondary.len() as f64);
        for (k, t) in &out.secondary { text(&mut o, k); put_table(&mut o, t); }
        match &out.model { None => o.push(0.0), Some(m) => { o.push(1.0); for row in m { o.extend(row.iter().map(|&x| x as f64)); } } }
        o.extend(out.totals.iter().map(|&x| x as f64)); o.push(out.keys.len() as f64); for k in &out.keys { text(&mut o, k); }
        put_table(&mut o, &pt); put_table(&mut o, &p0); put_table(&mut o, &p1); put_table(&mut o, &p2);
        if let Some(t) = &best_table { put_table(&mut o, t); }
        if std::env::var("DUMP_PRINTED").is_ok() { eprint!("=== rust {ci}\n{}", out.printed.concat()); }
        text(&mut o, &out.printed.concat());
        o.push(out.pilot_count as f64);
        o.push(run.0.unwrap().1 as f64); o.push(rng.random_sample());
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
