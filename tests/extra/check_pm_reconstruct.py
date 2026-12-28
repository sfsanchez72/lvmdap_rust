"""Direct replay of dap_core.reconstruct_pm_from_strong on real LVM fibres.

Inputs: binned SFrame fibres in DAP units (gas = flux - 101-pixel running median, which is also the stellar model),
the per-fibre LSF, real error spectra with random bad-pixel windows, the strong-line catalogue plus weak lines, and
PM strong tables whose fluxes are integrated from the real gas spectrum around randomly shifted strong lines.
Edge cases drawn per call: invalid anchors (NaN velocity, zero dispersion, NaN dispersion error), float32 and
masked strong columns, pre-existing weak-line columns (float64 plain/masked, int8 fbound), multi-row and empty
tables, missing error columns and catalogue lines absent from the table (KeyError), no usable anchor, a
near-zero/NaN stellar continuum, invalid nsigma, and the flux_lower_bound branch (nsigma 1, 3). flux_lower_bound
is provided as a stub module holding the hash-checked reference functions (verified separately).
"""
import sys
import types
import warnings
from pathlib import Path
import numpy as np
from astropy.table import Table, MaskedColumn, Column
from scipy.ndimage import median_filter
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG
from check_pek_helpers import enc_table, text
from check_measure_np import dump_table

WEAK = [(3868.75, "[NeIII]"), (5197.9, "[NI]"), (5200.26, "[NI]"), (5754.59, "[NII]"), (5875.62, "HeI"),
        (6312.06, "[SIII]"), (7065.19, "HeI"), (7135.8, "[ArIII]"), (7319.99, "[OII]"), (7330.73, "[OII]")]
STRONG_SET = [6562.85, 6583.45, 6548.05, 4861.36, 5006.84, 4958.91, 6716.44, 6730.82, 3726.03, 3728.82, 6300.3]
FIELDS = ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW')


def namespace(ref):
    const = (Path(ref) / "lvmdap/pyFIT3D/common/constants.py").read_text()
    assert "__c__ = 299792.458" in const
    flb = {"np": np, "lsq_linear": lsq_linear}
    reference(ref, "lvmdap/flux_lower_bound.py", {"line_limits", "bounded_coefficients", "flags_for_flux",
                                                   "coefficient_covariance"}, flb)
    m = types.ModuleType("lvmdap.flux_lower_bound"); m.__dict__.update(flb)
    sys.modules.setdefault("lvmdap", types.ModuleType("lvmdap"))
    sys.modules["lvmdap.flux_lower_bound"] = m
    g = {"np": np, "__c__": 299792.458}
    reference(ref, "lvmdap/dap_core.py", {"reconstruct_pm_from_strong"}, g)
    return g


def key(n, w):
    return f"{n}_{float(w):.2f}"


def clusters_of(cat, gap):
    order = np.argsort(np.asarray(cat["wl"]), kind="stable")
    out, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if cat["wl"][b] - cat["wl"][a] > gap:
            out.append(cur); cur = []
        cur.append(b)
    out.append(cur)
    return [cat[np.array(c)] for c in out]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    counts = dict(calls=0, errors=0, weak=0, fitted=0, bounded=0, ew=0, noanchor=0)
    lines = sorted(STRONG + WEAK)
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont_all = median_filter(clean, size=(1, 101), mode="nearest")
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core] - cont_all[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:6]) + list(gen.choice(flux.shape[0], 6, replace=False))
        for fib in fibs:
            sel = (wave > 3650) & (wave < 7450)
            wl, gas, ef, ls = wave[sel], (flux[fib] - cont_all[fib])[sel], err[fib][sel].copy(), lsf[fib][sel].copy()
            stellar = cont_all[fib][sel].copy()
            bad = ~np.isfinite(flux[fib][sel])
            for _ in range(gen.integers(0, 4)):
                c0 = gen.integers(0, wl.size - 40); bad[c0:c0 + gen.integers(5, 40)] = True
            r = gen.random()
            if r < 0.08:
                stellar[(wl > 5150) & (wl < 5900)] = 0.0
            elif r < 0.14:
                stellar[(wl > 7000) & (wl < 7400)] = np.nan
            sub = [ln for ln in lines if gen.random() < 0.85]
            cat = Table({"id": [n for _, n in sub], "wl": np.array([w for w, _ in sub], float)})
            v0 = float(gen.uniform(-80, 80))
            nrow = 0 if gen.random() < 0.02 else (2 if gen.random() < 0.05 else 1)
            t = Table()
            for w, n in sub:
                if w not in STRONG_SET or gen.random() < 0.1:
                    continue
                k = key(n, w)
                v = v0 + float(gen.normal(0, 8))
                inst = float(np.interp(w * (1 + v / 299792.458), wl, ls))
                disp = float(np.hypot(inst, w * gen.uniform(5, 40) / 299792.458))
                win = np.abs(wl - w * (1 + v / 299792.458)) < 3 * disp
                fl = float(np.nansum(gas[win]) * 0.5)
                vals = dict(flux=fl, e_flux=abs(fl) * 0.05 + 0.01, vel=v, e_vel=float(gen.uniform(1, 10)), disp=disp,
                            e_disp=float(gen.uniform(0.01, 0.2)), EW=-fl / 10, e_EW=0.1)
                q = gen.random()
                if q < 0.05: vals["vel"] = np.nan
                elif q < 0.08: vals["disp"] = 0.0
                elif q < 0.15: vals["e_disp"] = np.nan
                for f in FIELDS:
                    if f == "e_vel" and gen.random() < 0.01:
                        continue
                    col = np.full(nrow, vals[f]) if nrow else np.zeros(0)
                    u = gen.random()
                    if u < 0.05:
                        t[f"{f}_{k}_pm"] = col.astype(np.float32)
                    elif u < 0.10:
                        t[f"{f}_{k}_pm"] = MaskedColumn(col, mask=(gen.random(nrow) < 0.3))
                    else:
                        t[f"{f}_{k}_pm"] = col
            if gen.random() < 0.2 and len(sub):
                w, n = sub[gen.integers(len(sub))]
                if f"flux_{key(n, w)}_pm" not in t.colnames:
                    vcol = np.full(nrow, 3.0)
                    t[f"vel_{key(n, w)}_pm"] = MaskedColumn(vcol, mask=np.ones(nrow, bool)) if gen.random() < 0.5 else vcol
            if gen.random() < 0.15 and len(sub):
                w, n = sub[gen.integers(len(sub))]
                t[f"fbound_{key(n, w)}_pm"] = np.zeros(nrow, np.int8) + 1
            t["id_fib"] = np.arange(nrow)
            if not len(t.colnames):
                t = Table({"id_fib": np.arange(nrow)})
            gap = float(gen.choice([20.0, 40.0, 80.0]))
            cl = clusters_of(cat, gap) if len(cat) else []
            if gen.random() < 0.15:
                cl = [cat]
            if gen.random() < 0.03 and len(cl):
                extra = Table({"id": ["Xtra"], "wl": np.array([float(cl[0]["wl"][0]) + 3.0])})
                from astropy.table import vstack
                cl[0] = vstack([cl[0], extra])
            if gen.random() < 0.05:
                cl.append(cat[:0])
            ns = [None, None, 1.0, 3.0][gen.integers(4)]
            if gen.random() < 0.02:
                ns = 0.0
            pad = float(gen.choice([30.0, 30.0, 12.0]))
            stream += [len(wl), *wl, *gas, *ef, *ls, *bad.astype(float), *stellar, pad, -1.0 if ns is None else ns]
            stream += enc_table(cat) + [len(cl)]
            for c in cl:
                stream += enc_table(c)
            stream += enc_table(t)
            counts["calls"] += 1
            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    res = g["reconstruct_pm_from_strong"](wl, gas, ef, ls, bad, cat, cl, t, stellar, pad,
                                                          flux_lower_nsigma=ns)
            except (ValueError, KeyError, IndexError, OverflowError) as ex:
                code = {"ValueError": 1, "KeyError": 2, "IndexError": 3, "OverflowError": 4}[type(ex).__name__]
                want.append(float(code)); texts.append(str(ex)); counts["errors"] += 1
                continue
            want.append(0.0)
            dump_table(res, want, texts)
            new = [c for c in res.colnames if c.startswith("flux_") and c not in t.colnames]
            counts["weak"] += len(new)
            counts["noanchor"] += int(len(new) > 0 and all(np.all(np.isnan(np.asarray(res[c], float))) for c in new)
                                      and not any(c.startswith("e_disp_") and c not in t.colnames and np.any(np.isfinite(np.asarray(res[c], float))) for c in res.colnames))
            if len(res):
                counts["fitted"] += sum(np.isfinite(float(res[c][0])) for c in new)
                counts["ew"] += sum(np.isfinite(float(res["EW_" + c[5:]][0])) for c in new)
                counts["bounded"] += sum(int(res[c][0]) == 1 for c in res.colnames if c.startswith("fbound_"))
    payload = np.array(stream, float)
    with native_driver(None, DRIVER) as run:
        raw = run(payload.tobytes())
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
    print(f"{counts['calls']} reconstruct_pm_from_strong calls on real LVM fibres ({counts['weak']} weak lines, "
          f"{counts['fitted']} amplitudes fitted, {counts['ew']} EWs, {counts['bounded']} lower-bound-active flags, "
          f"{counts['errors']} raised errors) matched bit-exactly ({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::pm_reconstruct::*; use lvmdap_rs::strong_priority::{MCol, MData, MTable}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize;
    let (mut o, mut t) = (Vec::<f64>::new(), String::new());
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
        let wl = tb.get("wl").unwrap().as_float().unwrap();
        (ids, wl)
    };
    while i < v.len() {
        let n = one(&mut i) as usize;
        let wl = take(n, &mut i); let gas = take(n, &mut i); let ef = take(n, &mut i); let ls = take(n, &mut i);
        let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect(); let st = take(n, &mut i);
        let pad = one(&mut i); let ns = one(&mut i); let ns = if ns == -1.0 { None } else { Some(ns) };
        let (ids, cw) = cat_of(&table(&mut i));
        let ncl = one(&mut i) as usize;
        let cl: Vec<(Vec<String>, Vec<f64>)> = (0..ncl).map(|_| cat_of(&table(&mut i))).collect();
        let strong = table(&mut i);
        match reconstruct_pm_from_strong(&wl, &gas, &ef, &ls, &bad, &ids, &cw, &cl, &strong, &st, pad, ns) {
            Ok(row) => {
                o.push(0.0);
                o.push(row.cols.len() as f64);
                for c in &row.cols {
                    t.push_str(&c.name); t.push('\0');
                    match &c.mask { Some(m) => o.extend(m.iter().map(|x| *x as i32 as f64)), None => o.extend(std::iter::repeat(0.0).take(row.len)) }
                    match &c.data {
                        MData::Str(s) => { o.push(4.0); for x in s { t.push_str(x); t.push('\0'); } }
                        MData::F64(x) => { o.push(0.0); o.extend(x); }
                        MData::F32(x) => { o.push(0.0); o.extend(x.iter().map(|y| *y as f64)); }
                        MData::I64(x) => { o.push(2.0); o.extend(x.iter().map(|y| *y as f64)); }
                        MData::Bool(x) => { o.push(3.0); o.extend(x.iter().map(|y| *y as i32 as f64)); }
                    }
                }
            }
            Err(e) => {
                let (c, s) = match e { PmError::Value(s) => (1.0, s), PmError::Key(s) => (2.0, s), PmError::Index(s) => (3.0, s),
                                       PmError::Overflow(s) => (4.0, s), PmError::LinAlg(s) => (5.0, s), PmError::Unsupported(s) => (6.0, s) };
                o.push(c); t.push_str(&s); t.push('\0');
            }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
