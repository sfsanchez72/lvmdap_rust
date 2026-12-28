"""Direct replay of strong_priority.fit_primary_pm on real LVM fibres.

lvmdap.dap_core is a stub module holding the hash-checked references fit_rss_pm_clusters (check_rss_pm_clusters.py
call graph, FIT3D sharing the legacy RandomState) and reconstruct_pm_from_strong (used by fixed_group_amplitudes).
Inputs: binned-SFrame fibres in DAP units (gas = flux - 101-pixel running median = stellar model), errors, LSF and bad
pixels; the strong+weak catalogue grouped at several gaps, strong membership (and random variants), blend flags,
primary velocities, half-widths, fixed velocity, engines fit3d/scipy/both and the noise lower bound. The full row
table (columns, values, masks) and every raised error class are compared bit for bit.
"""
import sys
import types
import warnings
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from astropy.table import Table
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG
from check_pek_helpers import enc_table, text
from check_measure_np import dump_table
from check_pm_reconstruct import namespace as pm_namespace, clusters_of, WEAK, STRONG_SET
from check_rss_pm_clusters import namespace as pmc_namespace, DRIVER as PMC_DRIVER


def namespace(ref):
    pm = pm_namespace(ref)
    pmc = pmc_namespace(ref)
    m = types.ModuleType("lvmdap.dap_core")
    m.reconstruct_pm_from_strong = pm["reconstruct_pm_from_strong"]
    m.fit_rss_pm_clusters = pmc["fit_rss_pm_clusters"]
    sys.modules["lvmdap.dap_core"] = m
    src = (Path(ref) / "lvmdap/component_scan.py").read_text()
    assert "C_KMS = 299792.458\n" in src
    g = {"np": np, "C_KMS": 299792.458}
    reference(ref, "lvmdap/strong_priority.py", {"line_keys", "clear_lines", "fixed_group_amplitudes", "fit_primary_pm"}, g)
    return g


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    np.random.seed(2612202058)
    gen = np.random.default_rng(2225)
    stream, want, texts = [], [], []
    counts = dict(calls=0, errors=0, columns=0, finite=0)
    lines = sorted(STRONG + WEAK)
    cat = Table({"id": [n for _, n in lines], "wl": np.array([w for w, _ in lines], float)})
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont = median_filter(clean, size=(1, 101), mode="nearest")
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core] - cont[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:6]) + list(gen.choice(flux.shape[0], 6, replace=False))
        for fib in fibs:
            sel = (wave > 4700) & (wave < 6900)
            wl, gas, ef, ls, st = wave[sel], (flux[fib] - cont[fib])[sel], err[fib][sel], lsf[fib][sel], cont[fib][sel]
            bad = ~np.isfinite(flux[fib][sel]) | ~np.isfinite(ef)
            groups = [gr for gr in clusters_of(cat, float(gen.choice([20.0, 40.0]))) if 4750 < float(np.min(gr["wl"])) and float(np.max(gr["wl"])) < 6850]
            strong = np.array([float(w) in STRONG_SET for w in cat["wl"]])
            if gen.random() < 0.15:
                strong = gen.random(len(cat)) < 0.4
            flags = gen.random(len(cat)) < float(gen.choice([0.0, 0.1, 0.3]))
            v = float(gen.uniform(-40, 40))
            hw = float(gen.choice([30.0, 60.0]))
            fixed = gen.random() < 0.25
            engine = str(gen.choice(["fit3d", "fit3d", "scipy", "both"]))
            ns = [None, None, 2.0][int(gen.integers(3))]
            args = SimpleNamespace(sigma=[0, 0, 0, 350.0], sigma_gas=float("nan"), pm_fit_engine=engine, pm_fit3d_recovery=False,
                                   velocity_tolerance=30.0, line_group_window_n_sigma=3.0, best_degenerate_n_sigma=2.0)
            if ns is not None:
                args.pek_flux_lower_nsigma = ns
            row = Table({"id": ["f"], "id_fib": [int(fib)]})
            if gen.random() < 0.3:
                row["flux_Halpha_6562.85_pm"] = [7.0]
                row["vel_[NII]_6583.45_pm"] = [1.0]
            stream += [len(wl), *wl, *gas, *ef, *ls, *st, *bad.astype(float)]
            stream += enc_table(cat) + [len(groups)]
            for gr in groups:
                stream += enc_table(gr)
            stream += [*strong.astype(float), *flags.astype(float), v, hw, float(fixed)] + text(engine) + [-1.0 if ns is None else ns]
            stream += enc_table(row)
            counts["calls"] += 1
            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    g["fit_primary_pm"](wl, gas, ef, ls, st, bad, cat, groups, strong, flags, v, hw, args, row, int(fib), fixed=fixed)
            except Exception as ex:
                want.append(1.0); counts["errors"] += 1
                continue
            want.append(0.0)
            dump_table(row, want, texts)
            counts["columns"] += len(row.colnames)
            counts["finite"] += sum(int(np.isfinite(float(row[c][0]))) for c in row.colnames[2:] if row[c].dtype.kind == "f")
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
    print(f"{counts['calls']} fit_primary_pm calls on real LVM fibres ({counts['columns']} row columns, {counts['finite']} finite "
          f"values, {counts['errors']} raised errors) matched bit-exactly ({want.size} values, {len(texts)} texts)")


_HEAD, _MAIN = PMC_DRIVER.split("fn main() {", 1)
DRIVER = _HEAD.replace("use lvmdap_rs::pm_clusters::{fit_rss_pm_clusters, PmClusterArgs, PmcError, RecoveryArg};",
                       "use lvmdap_rs::pm_clusters::{fit_primary_pm, PmClusterArgs, PmcError};") + r"""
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
    let cat_of = |tb: &MTable| -> (Vec<String>, Vec<f64>) {
        let ids = match &tb.get("id").unwrap().data { MData::Str(s) => s.clone(), _ => unreachable!() };
        (ids, tb.get("wl").unwrap().as_float().unwrap())
    };
    while i < v.len() {
        let n = one(&mut i) as usize;
        let wl = take(n, &mut i); let gas = take(n, &mut i); let ef = take(n, &mut i); let ls = take(n, &mut i); let st = take(n, &mut i);
        let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect();
        let (ci, cw) = cat_of(&table(&mut i));
        let ng = one(&mut i) as usize;
        let groups: Vec<(Vec<String>, Vec<f64>)> = (0..ng).map(|_| cat_of(&table(&mut i))).collect();
        let strong: Vec<bool> = take(ci.len(), &mut i).iter().map(|x| *x != 0.0).collect();
        let flags: Vec<bool> = take(ci.len(), &mut i).iter().map(|x| *x != 0.0).collect();
        let vv = one(&mut i); let hw = one(&mut i); let fixed = one(&mut i) != 0.0; let engine = text(&mut i);
        let ns = one(&mut i); let ns = if ns == -1.0 { None } else { Some(ns) };
        let mut row = table(&mut i);
        let args = PmClusterArgs { engine, ..PmClusterArgs::default() };
        match fit_primary_pm(&wl, &gas, &ef, &ls, &st, &bad, &ci, &cw, &groups, &strong, &flags, vv, hw, &args, ns, &mut row, fixed, &mut rng) {
            Ok(()) => { o.push(0.0); dump(&row, &mut o, &mut t); }
            Err(PmcError::Unsupported(s)) => { o.push(6.0); eprintln!("refusal: {s}"); }
            Err(e) => { o.push(1.0); eprintln!("error: {e:?}"); }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
