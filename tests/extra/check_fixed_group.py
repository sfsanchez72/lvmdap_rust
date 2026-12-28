"""Direct replay of strong_priority.fixed_group_amplitudes on real LVM fibres.

reconstruct_pm_from_strong is provided through a stub lvmdap.dap_core module holding the hash-checked reference
function (verified by check_pm_reconstruct.py). Rows carry anchor measurements with suffixes '_pm', '_pm2', '_s'
and '' (renamed to '_pm' and back), unrelated and pre-existing target columns (replaced in place), masked and
float32 columns, groups with and without anchors in the row, and the optional noise lower bound.
"""
import sys
import types
import warnings
from pathlib import Path
import numpy as np
from astropy.table import Table, MaskedColumn
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG
from check_pek_helpers import enc_table
from check_measure_np import dump_table
from check_pm_reconstruct import namespace as pm_namespace, key, clusters_of, WEAK, STRONG_SET, FIELDS


def namespace(ref):
    pm = pm_namespace(ref)
    m = types.ModuleType("lvmdap.dap_core"); m.reconstruct_pm_from_strong = pm["reconstruct_pm_from_strong"]
    sys.modules["lvmdap.dap_core"] = m
    g = {"np": np}
    reference(ref, "lvmdap/strong_priority.py", {"line_keys", "fixed_group_amplitudes"}, g)
    return g


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2213)
    stream, want, texts = [], [], []
    counts = dict(calls=0, written=0, replaced=0, noop=0, errors=0)
    lines = sorted(STRONG + WEAK)
    cat = Table({"id": [n for _, n in lines], "wl": np.array([w for w, _ in lines], float)})
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont_all = median_filter(clean, size=(1, 101), mode="nearest")
        core = (wave > 6555) & (wave < 6572)
        score = np.nansum(np.where(np.isfinite(flux[:, core]), flux[:, core] - cont_all[:, core], 0), axis=1)
        fibs = list(np.argsort(-score)[:5]) + list(gen.choice(flux.shape[0], 5, replace=False))
        for fib in fibs:
            sel = (wave > 3650) & (wave < 7450)
            wl_f, gas_f, ef_f, ls_f = wave[sel], (flux[fib] - cont_all[fib])[sel], err[fib][sel], lsf[fib][sel]
            st_f = cont_all[fib][sel]
            bad_f = ~np.isfinite(flux[fib][sel])
            v0 = float(gen.uniform(-80, 80))
            for group in clusters_of(cat, float(gen.choice([20.0, 40.0, 150.0]))):
                strong = np.array([float(w) in STRONG_SET for w in group["wl"]])
                if gen.random() < 0.1:
                    strong = gen.random(len(group)) < 0.5
                anchor = group[strong]
                suffix = str(gen.choice(["_pm", "_pm", "_pm2", "_s", ""]))
                row = Table({"id": ["f"], "id_fib": [int(fib)]})
                for w, n in zip(anchor["wl"], anchor["id"]):
                    if gen.random() < 0.05:
                        continue
                    k = key(n, w)
                    v = v0 + float(gen.normal(0, 8))
                    inst = float(np.interp(w * (1 + v / 299792.458), wl_f, ls_f))
                    disp = float(np.hypot(inst, w * gen.uniform(5, 40) / 299792.458))
                    win = np.abs(wl_f - w * (1 + v / 299792.458)) < 3 * disp
                    fl = float(np.nansum(gas_f[win]) * 0.5)
                    vals = dict(flux=fl, e_flux=abs(fl) * 0.05 + 0.01, vel=v, e_vel=float(gen.uniform(1, 10)),
                                disp=disp, e_disp=float(gen.uniform(0.01, 0.2)), EW=-fl / 10, e_EW=0.1)
                    for f in FIELDS:
                        u = gen.random()
                        col = np.array([vals[f]])
                        if u < 0.05:
                            row[f"{f}_{k}{suffix}"] = col.astype(np.float32)
                        elif u < 0.1:
                            row[f"{f}_{k}{suffix}"] = MaskedColumn(col, mask=[gen.random() < 0.3])
                        else:
                            row[f"{f}_{k}{suffix}"] = col
                weak = group[~strong]
                if len(weak) and gen.random() < 0.3:
                    w, n = weak["wl"][0], weak["id"][0]
                    row[f"flux_{key(n, w)}{suffix}"] = MaskedColumn([5.0], mask=[True])
                    row[f"other_{key(n, w)}"] = [1.5]
                ns = [None, None, 2.0][gen.integers(3)]
                cut = (wave[sel] > float(np.min(group["wl"])) - 150) & (wave[sel] < float(np.max(group["wl"])) + 150)
                wl, gas, ef, ls, stellar, bad = (a[cut] for a in (wl_f, gas_f, ef_f, ls_f, st_f, bad_f))
                stream += [len(wl), *wl, *gas, *ef, *ls, *bad.astype(float), *stellar, -1.0 if ns is None else ns]
                stream += enc_table(group) + enc_table(anchor) + enc_table(row) + [len(suffix), *suffix.encode()]
                counts["calls"] += 1
                before = list(row.colnames)
                try:
                    with warnings.catch_warnings(), np.errstate(all="ignore"):
                        warnings.simplefilter("ignore")
                        g["fixed_group_amplitudes"](wl, gas, ef, ls, bad, stellar, group, anchor, row, suffix,
                                                    flux_lower_nsigma=ns)
                except (ValueError, KeyError, IndexError, OverflowError) as ex:
                    code = {"ValueError": 1, "KeyError": 2, "IndexError": 3, "OverflowError": 4}[type(ex).__name__]
                    want.append(float(code)); texts.append(str(ex)); counts["errors"] += 1
                    continue
                want.append(0.0)
                dump_table(row, want, texts)
                added = len(row.colnames) - len(before)
                counts["written"] += added
                counts["noop"] += int(added == 0)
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
    print(f"{counts['calls']} fixed_group_amplitudes calls on real LVM fibres ({counts['written']} columns written, "
          f"{counts['noop']} calls without new columns, {counts['errors']} raised errors) matched bit-exactly "
          f"({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::pm_reconstruct::PmError; use lvmdap_rs::strong_priority::{fixed_group_amplitudes, line_keys, MCol, MData, MTable};
use std::io::{Read, Write};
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
        (ids, tb.get("wl").unwrap().as_float().unwrap())
    };
    while i < v.len() {
        let n = one(&mut i) as usize;
        let wl = take(n, &mut i); let gas = take(n, &mut i); let ef = take(n, &mut i); let ls = take(n, &mut i);
        let bad: Vec<bool> = take(n, &mut i).iter().map(|x| *x != 0.0).collect(); let st = take(n, &mut i);
        let ns = one(&mut i); let ns = if ns == -1.0 { None } else { Some(ns) };
        let (gi, gw) = cat_of(&table(&mut i));
        let (ai, aw) = cat_of(&table(&mut i));
        let mut row = table(&mut i);
        let suffix = text(&mut i);
        let ak = line_keys(&ai, &aw);
        match fixed_group_amplitudes(&wl, &gas, &ef, &ls, &bad, &st, &gi, &gw, &ak, &mut row, &suffix, ns) {
            Ok(()) => {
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
