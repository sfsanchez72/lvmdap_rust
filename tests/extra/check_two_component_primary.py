"""Replay of Claude's port of lvmdap.two_component._primary_sequential on real LVM fibres.

Binned SFrame fibres in DAP units (gas = flux - 101-pixel running median = stellar model), errors, LSF, bad
pixels; the strong+weak catalogue (with and without 'blended'), PEK groups and PM groups, strong membership and
flags, primary velocities and prior bounds, skip_intermediate_mc and header-derived names. lvmdap.dap_core and
lvmdap.flux_elines_tools are stub modules holding the hash-checked references (fit_rss_pm_clusters sharing NumPy's
legacy RandomState with FIT3D, reconstruct_pm_from_strong, create_elines_model_el, flux_elines_RSS_EW_cl); NP
generators are seeded through the run-seed context. The NP, PM and PEK rows, the printed text and the run-seed
counters compared bit for bit."""
import contextlib, io, os, sys, types, warnings, collections
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pek_tools, lvmdap.strong_priority, lvmdap.linked_line_fitter, lvmdap.gas_width  # real package first
    from check_wls import native_driver, reference
    from check_linked_lines import frames
    from check_flux_elines import STRONG
    from check_pek_helpers import namespace as pek_namespace, enc_table, text
    from check_pm_reconstruct import namespace as pm_namespace, WEAK, STRONG_SET
    from check_rss_pm_clusters import namespace as pmc_namespace
    pm = pm_namespace(ref); pmc = pmc_namespace(ref); fe = pek_namespace(ref)
    tg0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, tg0)
    tg = {"np": np, "eline": tg0["eline"]}
    reference(ref, "lvmdap/dap_core.py", {"create_elines_model_el"}, tg)
    m = types.ModuleType("lvmdap.dap_core")
    m.reconstruct_pm_from_strong = pm["reconstruct_pm_from_strong"]; m.fit_rss_pm_clusters = pmc["fit_rss_pm_clusters"]
    m.create_elines_model_el = tg["create_elines_model_el"]
    sys.modules["lvmdap.dap_core"] = m
    f = types.ModuleType("lvmdap.flux_elines_tools"); f.flux_elines_RSS_EW_cl = fe["flux_elines_RSS_EW_cl"]
    sys.modules["lvmdap.flux_elines_tools"] = f
    from lvmdap.strong_priority import line_keys, np_group_seed, measure_np, fit_primary_pm, fixed_group_amplitudes
    from lvmdap.pek_tools import _clusters
    from time import perf_counter
    gt = {"np": np, "Table": Table, "line_keys": line_keys, "np_group_seed": np_group_seed, "measure_np": measure_np,
          "fit_primary_pm": fit_primary_pm, "fixed_group_amplitudes": fixed_group_amplitudes, "perf_counter": perf_counter,
          "C_KMS": 299792.458}
    reference(ref, "lvmdap/two_component.py", {"_primary_sequential", "_np_measure", "blank_row"}, gt)
    ps = gt["_primary_sequential"]
    np.random.seed(2312202606)
    gen = np.random.default_rng(2312)
    lines = sorted(STRONG + WEAK)
    stream, want, stats = [], [], collections.Counter()
    for fi, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        gas_all = flux - ssp
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(gas_all[:, core]), gas_all[:, core], 0), axis=1)
        fibs = [int(x) for x in np.argsort(-score)[:2]] + [int(gen.integers(flux.shape[0]))]
        pt = Table({"id": np.array([f"{fi}.{k}" for k in range(flux.shape[0])]), "fiberid": np.arange(flux.shape[0]) + 1})
        for q, fib in enumerate(fibs):
            for variant in range(3):
                cat = Table({"id": np.array([n for _, n in lines]), "wl": np.array([w for w, _ in lines], float)})
                if (q + variant) % 2 == 0:
                    cat["blended"] = np.array([n in {"[OII]", "[NII]", "Halpha", "[SII]"} for _, n in lines])
                keys = line_keys(cat)
                groups = [list(map(int, g)) for g in _clusters(cat, 75.0, 25.0)]
                pm_groups = [g for g in (list(map(int, g)) for g in _clusters(cat, 60.0, 20.0))
                             if 4750 < min(cat["wl"][g]) and max(cat["wl"][g]) < 6850]
                strong = np.array([float(w) in STRONG_SET for w in cat["wl"]])
                flags = gen.random(len(cat)) < [0.0, 0.1, 0.25][variant]
                v = float(gen.uniform(-30, 30))
                bounds = (v - float(gen.choice([20.0, 50.0])), v + float(gen.choice([15.0, 45.0])))
                direct = variant != 1
                skip = variant == 2
                nsig = [None, 1.0, None][variant]
                bad = ~np.isfinite(flux[fib]) | ~np.isfinite(err[fib])
                args = SimpleNamespace(N_MC=12, w_range_FE=60, sigma=[0, 0, 0, 350.0], sigma_gas=float("nan"), pm_fit_engine="fit3d",
                                       pm_fit3d_recovery=False, velocity_tolerance=30.0, line_group_window_n_sigma=3.0,
                                       best_degenerate_n_sigma=2.0, pek_velocity_tolerance=40.0, pek_dispersion_tolerance=0.6,
                                       pek_velocity_start="np_weighted", pek_np_weighted_halfwidth=20.0, pek_max_cluster_span=75.0,
                                       pek_max_adjacent_distance=25.0)
                if nsig is not None:
                    args.pek_flux_lower_nsigma = nsig
                hdr = fits.Header(); hdr["CRVAL1"] = 3600.0; hdr["CDELT1"] = 0.5
                old = tuple(gt["blank_row"](pt, fib, keys, s) for s in ("", "_pm", "_pek"))
                base = int(gen.integers(0, 2**32))
                stream += [fib, variant, v, *bounds, len(wave), *wave, *gas_all[fib], *err[fib], *ssp[fib], *lsf[fib], *bad.astype(float)]
                stream += enc_table(cat) + [len(groups)] + sum(([len(g), *g] for g in groups), []) + [len(pm_groups)]
                stream += sum(([len(g), *g] for g in pm_groups), []) + list(strong.astype(float)) + list(flags.astype(float))
                stream += [base, -1.0 if nsig is None else nsig, flux.shape[0], fi]
                token = fe["run_random_seed"].set((base, 0))
                buf = io.StringIO()
                try:
                    with warnings.catch_warnings(), np.errstate(all="ignore"), contextlib.redirect_stdout(buf):
                        warnings.simplefilter("ignore")
                        row, pmr, pek = ps(wave, gas_all[fib], err[fib], lsf[fib], ssp[fib], bad, cat, groups, pm_groups, strong, flags, v, pt,
                                           fib, hdr, args, old, bounds, collections.defaultdict(float), direct_names=direct,
                                           skip_intermediate_mc=skip)
                    count = fe["run_random_seed"].get()[1]
                finally:
                    fe["run_random_seed"].reset(token)
                want += enc_table(row) + enc_table(pmr) + enc_table(pek) + text(buf.getvalue()) + [count]
                if os.environ.get("DUMP_PRINTED"): sys.stderr.write(f"=== call {stats['calls']}\n" + buf.getvalue())
                stats["calls"] += 1
                for t, s in ((row, ""), (pmr, "_pm"), (pek, "_pek")):
                    stats["finite" + (s or "_np")] += sum(int(np.isfinite(t[c][0])) for c in t.colnames if c.startswith("flux_"))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: _primary_sequential {dict(stats)}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::two_component::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::rng::{RunSeed, LegacyRandomState};
use lvmdap_rs::pm_clusters::PmClusterArgs; use std::io::{Read, Write};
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
    fn groups(&mut self) -> Vec<Vec<usize>> { let n = self.n(); (0..n).map(|_| { let k = self.n(); (0..k).map(|_| self.n()).collect() }).collect() }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut rng = LegacyRandomState::new(2312202606);
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fib = r.n(); let variant = r.n(); let vel = r.f(); let bounds = (r.f(), r.f());
        let nw = r.n();
        let wave = r.vec(nw); let gas = r.vec(nw); let er = r.vec(nw); let ssp = r.vec(nw); let ls = r.vec(nw);
        let bad: Vec<bool> = r.vec(nw).iter().map(|&x| x != 0.0).collect();
        let cat = r.table(); let nl = cat.len;
        let groups = r.groups(); let pm_groups = r.groups();
        let strong: Vec<bool> = r.vec(nl).iter().map(|&x| x != 0.0).collect();
        let flags: Vec<bool> = r.vec(nl).iter().map(|&x| x != 0.0).collect();
        let base = r.f() as u64; let ns = r.f(); let nsig = if ns == -1.0 { None } else { Some(ns) };
        let nfib = r.n(); let fi = r.n();
        let pt = MTable { len: nfib, cols: vec![
            MCol { name: "id".into(), data: MData::Str((0..nfib).map(|k| format!("{fi}.{k}")).collect()), mask: None },
            MCol { name: "fiberid".into(), data: MData::I64((1..=nfib as i64).collect()), mask: None }] };
        let ids: Vec<String> = match &cat.get("id").unwrap().data { MData::Str(s) => s.clone(), _ => unreachable!() };
        let keys = line_keys(&ids, &cat.get("wl").unwrap().as_float().unwrap());
        let old: Vec<MTable> = ["", "_pm", "_pek"].iter().map(|s| blank_row(&pt, fib, &keys, s).unwrap()).collect();
        let args = SequentialArgs { pek_flux_lower_nsigma: nsig, sigma3: 350.0, sigma_gas: f64::NAN, pek_max_cluster_span: 75.0, pek_max_adjacent_distance: 25.0,
            n_mc: 12, pek_velocity_tolerance: Some(40.0), pek_dispersion_tolerance: Some(0.6), pek_velocity_start: "np_weighted".into(),
            pek_np_weighted_halfwidth: 20.0, line_group_window_n_sigma: 3.0, best_degenerate_n_sigma: 2.0 };
        let pm_args = PmClusterArgs::default();
        let mut run = RunSeed(Some((base, 0)));
        let (row, pm, pek, printed) = primary_sequential(&wave, &gas, &er, &ls, &ssp, &bad, &cat, &groups, &pm_groups, &strong, &flags, vel, fib, 3600.0, 0.5,
            None, true, &args, &pm_args, (&old[0], &old[1], &old[2]), bounds, variant != 1, variant == 2, &mut run, &mut rng).unwrap();
        if std::env::var("DUMP_PRINTED").is_ok() { eprint!("=== rust\n{}", printed.concat()); }
        put_table(&mut o, &row); put_table(&mut o, &pm); put_table(&mut o, &pek); text(&mut o, &printed.concat()); o.push(run.0.unwrap().1 as f64);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
