"""Replay of Claude's port of lvmdap.two_component._fit_sequential_secondary on real LVM fibres.

Binned SFrame fibres in DAP units (gas = flux - 101-pixel running median, which is also the stellar model), real
errors and LSF, the strong-line catalogue (float32 wavelengths, with and without 'blended'), strong and flag masks.
Variants: the PEK branch (NP measurement + fit_pek_rss + fixed-group amplitudes) and the Halpha-only branch
(anchor fit, residual cluster fits, NP at the anchor velocity, lock_halpha_only), intermediate / MC-line modes,
header-derived names, flux_lower_nsigma, primary bounds and an empty selection. flux_elines_RSS_EW_cl is the
hash-checked reference function in a stub module; generators are seeded through the run-seed context. Both result
rows, the printed text and the final run-seed counter compared bit for bit."""
import contextlib, io, os, sys, types, warnings, collections
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG, CRVAL, CDELT
from check_pek_helpers import namespace as pek_namespace, enc_table, text

STRONG_SET = {6562.85, 4861.36, 5006.84, 6583.45, 6716.44, 3726.03}
BLENDED = {"[OII]", "[NII]", "Halpha", "[SII]"}
VARIANTS = [
    dict(only=False, inter=False, direct=True, nsig=None, bounds=False, skip=False, flags=0.0, nmc=12),
    dict(only=False, inter=True, direct=False, nsig=1.0, bounds=True, skip=False, flags=0.15, nmc=30),
    dict(only=True, inter=False, direct=True, nsig=None, bounds=False, skip=True, flags=0.1, nmc=12),
    dict(only=True, inter=True, direct=True, nsig=1.0, bounds=True, skip=False, flags=0.0, nmc=12),
    dict(only=False, inter=False, direct=True, nsig=None, bounds=False, skip=False, flags=1.1, nmc=12),
]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    g = pek_namespace(ref)
    stub = types.ModuleType("lvmdap.flux_elines_tools"); stub.flux_elines_RSS_EW_cl = g["flux_elines_RSS_EW_cl"]
    sys.modules["lvmdap.flux_elines_tools"] = stub
    gd = {"np": np, "__c__": 299792.458}
    reference(ref, "lvmdap/dap_core.py", {"reconstruct_pm_from_strong"}, gd)
    dstub = types.ModuleType("lvmdap.dap_core"); dstub.reconstruct_pm_from_strong = gd["reconstruct_pm_from_strong"]
    sys.modules["lvmdap.dap_core"] = dstub
    from lvmdap.strong_priority import line_keys, fixed_group_amplitudes
    from lvmdap.linked_line_fitter import fit_linked_lines
    from lvmdap.gas_width import gas_sigma_max_intrinsic_kms
    from lvmdap.pek_tools import _clusters
    gt = {"np": np, "Table": Table, "line_keys": line_keys, "fixed_group_amplitudes": fixed_group_amplitudes,
          "fit_linked_lines": fit_linked_lines, "gas_sigma_max_intrinsic_kms": gas_sigma_max_intrinsic_kms, "_clusters": _clusters,
          "HALPHA": 6562.85, "C_KMS": 299792.458}
    reference(ref, "lvmdap/two_component.py", {"_fit_sequential_secondary", "blank_row", "_linfit", "_kinematics", "_store",
                                               "_np_measure", "lock_halpha_only"}, gt)
    fss = gt["_fit_sequential_secondary"]
    gen = np.random.default_rng(2312)
    stream, want, stats = [], [], collections.Counter()
    for fi, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        ssp = median_filter(clean, size=(1, 101), mode="nearest")
        gas_all = flux - ssp
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(gas_all[:, core]), gas_all[:, core], 0), axis=1)
        fibs = [int(x) for x in np.argsort(-score)[:3]]
        pt = Table({"id": np.array([f"{fi}.{k}" for k in range(flux.shape[0])]), "fiberid": np.arange(flux.shape[0]) + 1})
        for q, fib in enumerate(fibs):
            sel = np.abs(wave - 6562.85) < 6
            with np.errstate(invalid="ignore", divide="ignore"):
                c = (np.nansum(gas_all[fib][sel] * wave[sel]) / np.nansum(gas_all[fib][sel]) - 6562.85) / 6562.85 * 299792.458
            v0 = 0.0 if not np.isfinite(c) or abs(c) > 300 else round(float(c), 1)
            for vi, var in enumerate(VARIANTS):
                with_bl = (q + vi) % 2 == 0
                cat = Table(names=("id", "wl"), dtype=("U64", "f4"))
                for w, n in STRONG:
                    cat.add_row((n, w))
                if with_bl:
                    cat["blended"] = np.array([n in BLENDED for _, n in STRONG])
                strong = np.array([w in STRONG_SET for w, _ in STRONG])
                flags = gen.random(len(cat)) < var["flags"]
                flags[[k for k, (w, _) in enumerate(STRONG) if w == 6562.85]] = var["flags"] > 1
                bad = ~np.isfinite(flux[fib]); bad[::61] = True
                v = v0 + [0.0, 6.0, -4.0][q]
                bounds = (v - 20.0, v + 12.0) if var["bounds"] else None
                args = SimpleNamespace(pek_flux_lower_nsigma=var["nsig"], sigma=[0, 0, 0, 110.0], sigma_gas=1.4, pek_max_cluster_span=75.0,
                                       pek_max_adjacent_distance=25.0, N_MC=var["nmc"], w_range_FE=60, pek_velocity_tolerance=40.0,
                                       pek_dispersion_tolerance=0.6, pek_velocity_start="np_weighted", pek_np_weighted_halfwidth=20.0,
                                       line_group_window_n_sigma=3.0, best_degenerate_n_sigma=2.0)
                hdr = fits.Header(); hdr["CRVAL1"] = CRVAL; hdr["CDELT1"] = CDELT
                base = int(gen.integers(0, 2**32))
                stream += [fib, vi, v, float(bounds is not None)] + (list(bounds) if bounds else [])
                stream += [len(wave)] + list(wave) + list(gas_all[fib]) + list(err[fib]) + list(ssp[fib]) + list(lsf[fib]) + list(bad.astype(float))
                stream += enc_table(cat) + list(strong.astype(float)) + list(flags.astype(float)) + [base, flux.shape[0], fi]
                token = g["run_random_seed"].set((base, 0))
                buf = io.StringIO()
                try:
                    with warnings.catch_warnings(), np.errstate(all="ignore"), contextlib.redirect_stdout(buf):
                        warnings.simplefilter("ignore")
                        row, pek = fss(wave, gas_all[fib], err[fib], bad, lsf[fib], ssp[fib], cat, strong, flags, v, pt, fib, hdr, args,
                                       var["only"], bounds, intermediate=var["inter"], direct_names=var["direct"],
                                       skip_intermediate_mc=var["skip"])
                    count = g["run_random_seed"].get()[1]
                finally:
                    g["run_random_seed"].reset(token)
                want += enc_table(row) + enc_table(pek) + text(buf.getvalue()) + [count]
                stats["calls"] += 1
                stats["pek values"] += sum(int(np.isfinite(pek[c][0])) for c in pek.colnames if c.startswith("flux_"))
                stats["np values"] += sum(int(np.isfinite(row[c][0])) for c in row.colnames if c.startswith("flux_"))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: _fit_sequential_secondary {dict(stats)}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::two_component::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::rng::RunSeed;
use std::io::{Read, Write};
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
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let variants = [(false, false, true, None, false, 12i64), (false, true, false, Some(1.0), false, 30), (true, false, true, None, true, 12),
                    (true, true, true, Some(1.0), false, 12), (false, false, true, None, false, 12)];
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fib = r.n(); let vi = r.n(); let vel = r.f();
        let bounds = if r.f() != 0.0 { Some((r.f(), r.f())) } else { None };
        let nw = r.n();
        let wave = r.vec(nw); let gas = r.vec(nw); let er = r.vec(nw); let ssp = r.vec(nw); let ls = r.vec(nw);
        let bad: Vec<bool> = r.vec(nw).iter().map(|&x| x != 0.0).collect();
        let cat = r.table(); let nl = cat.len;
        let strong: Vec<bool> = r.vec(nl).iter().map(|&x| x != 0.0).collect();
        let flags: Vec<bool> = r.vec(nl).iter().map(|&x| x != 0.0).collect();
        let base = r.f() as u64; let nfib = r.n(); let fi = r.n();
        let pt = MTable { len: nfib, cols: vec![
            MCol { name: "id".into(), data: MData::Str((0..nfib).map(|k| format!("{fi}.{k}")).collect()), mask: None },
            MCol { name: "fiberid".into(), data: MData::I64((1..=nfib as i64).collect()), mask: None }] };
        let (only, inter, direct, nsig, skip, nmc) = variants[vi];
        let args = SequentialArgs { pek_flux_lower_nsigma: nsig, sigma3: 110.0, sigma_gas: 1.4, pek_max_cluster_span: 75.0, pek_max_adjacent_distance: 25.0,
            n_mc: nmc, pek_velocity_tolerance: Some(40.0), pek_dispersion_tolerance: Some(0.6), pek_velocity_start: "np_weighted".into(),
            pek_np_weighted_halfwidth: 20.0, line_group_window_n_sigma: 3.0, best_degenerate_n_sigma: 2.0 };
        let mut run = RunSeed(Some((base, 0)));
        let (row, pek, printed) = fit_sequential_secondary(&wave, &gas, &er, &bad, &ls, &ssp, &cat, &strong, &flags, vel, &pt, fib, 3600.0, 0.5, true,
                                                           &args, only, bounds, inter, direct, skip, &mut run).unwrap();
        put_table(&mut o, &row); put_table(&mut o, &pek); text(&mut o, &printed.concat()); o.push(run.0.unwrap().1 as f64);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
