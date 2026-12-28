"""Direct replay of the two_component table helpers on real LVM fibres.

_store, blank_row, lock_halpha_only, _remove_outside_prior, _copy_primary_best and _as_best_model, with
line_keys/clear_lines from strong_priority (verified separately). Continua are the 101-pixel running medians of
real binned-SFrame fibres; fluxes/kinematics come from the real spectra. Cases cover float32/masked columns,
missing columns (KeyError), fbound columns, near-zero/NaN continua, NaN and out-of-prior velocities, new and
existing target columns with casting, and rename collisions.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
from astropy.table import Table, MaskedColumn
from scipy.ndimage import median_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG
from check_pek_helpers import enc_table, text
from check_measure_np import dump_table

FIELDS = ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp', 'EW', 'e_EW')


def namespace(ref):
    src = (Path(ref) / "lvmdap/component_scan.py").read_text()
    assert "C_KMS = 299792.458" in src and "HALPHA = 6562.85" in src
    g = {"np": np, "Table": Table, "C_KMS": 299792.458, "HALPHA": 6562.85}
    reference(ref, "lvmdap/strong_priority.py", {"line_keys", "clear_lines"}, g)
    reference(ref, "lvmdap/two_component.py", {"_store", "blank_row", "lock_halpha_only", "_remove_outside_prior",
                                               "_copy_primary_best", "_as_best_model"}, g)
    return g


def keys_of(lines):
    return [f"{n}_{float(w):.2f}" for w, n in lines]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2216)
    stream, want, texts = [], [], []
    counts = {}

    def run(kind, fn, out):
        counts[kind] = counts.get(kind, 0) + 1
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                r = fn()
        except KeyError as ex:
            want.append(1.0); texts.append(str(ex)); counts["errors"] = counts.get("errors", 0) + 1
            return
        want.append(0.0); out(r)

    def row_table(keys, suffix, nrow=1, f32=0.05, masked=0.05, drop=0.0):
        t = Table({"id": ["x"] * nrow})
        for k in keys:
            for f in FIELDS:
                if gen.random() < drop:
                    continue
                val = gen.normal(0, 50, nrow)
                u = gen.random()
                if u < f32: t[f"{f}_{k}{suffix}"] = val.astype(np.float32)
                elif u < f32 + masked: t[f"{f}_{k}{suffix}"] = MaskedColumn(val, mask=gen.random(nrow) < 0.5)
                else: t[f"{f}_{k}{suffix}"] = val
        return t

    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont = median_filter(clean, size=(1, 101), mode="nearest")
        for _ in range(25):
            fib = int(gen.integers(flux.shape[0]))
            sub = [l for l in STRONG if gen.random() < 0.7] or STRONG[:2]
            keys = keys_of(sub)
            suffix = str(gen.choice(["", "_pm", "_pek", "_c1"]))
            # _store
            row = row_table(keys, suffix, drop=0.01)
            cols = sorted(gen.choice(len(keys), int(gen.integers(1, len(keys) + 1)), replace=False))
            data = {f: np.array([np.nansum((flux[fib] - cont[fib])[np.abs(wave - sub[j][0]) < 4]) * 0.5 for j in cols]) if f == "flux"
                    else gen.normal(0, 30, len(cols)) if f == "vel" else np.abs(gen.normal(1, 0.5, len(cols)))
                    for f in ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp')}
            if gen.random() < 0.2: data["vel"][0] = np.nan
            if gen.random() < 0.3: data["fbound"] = gen.integers(-1, 3, len(cols))
            c = cont[fib].copy()
            q = gen.random()
            if q < 0.1: c[:] = 0.0
            elif q < 0.2: c[(wave > 6400) & (wave < 6800)] = np.nan
            stream += [1] + enc_table(row) + text(suffix) + [len(keys)] + sum((text(k) for k in keys), [])
            stream += [len(cols), *cols] + sum(([*data[f]] for f in ('flux', 'e_flux', 'vel', 'e_vel', 'disp', 'e_disp')), [])
            stream += ([1, *data["fbound"]] if "fbound" in data else [0]) + [len(wave), *c, *wave]
            run("store", lambda: g["_store"](row, suffix, keys, data, cols, c, wave), lambda r: dump_table(row, want, texts))
            # blank_row
            nrow = int(gen.integers(1, 5))
            pt = Table({"x": np.arange(nrow)})
            if gen.random() < 0.8: pt["id"] = [f"P{i}" for i in range(nrow)]
            if gen.random() < 0.6: pt["fiberid"] = (np.arange(nrow) * 7 + 1).astype(np.int64 if gen.random() < 0.7 else np.float32)
            idx = int(gen.integers(nrow))
            stream += [2] + enc_table(pt) + [idx] + text(suffix) + [len(keys)] + sum((text(k) for k in keys), [])
            run("blank", lambda: g["blank_row"](pt, idx, keys, suffix), lambda r: dump_table(r, want, texts))
            # lock_halpha_only
            strong = gen.random(len(keys)) < 0.6
            if gen.random() < 0.5 and "Halpha_6562.85" in keys:
                strong[keys.index("Halpha_6562.85")] = True
            np_row = row_table(keys, "", drop=0.3)
            pek = row_table(keys, "_pek", drop=0.02)
            stream += [3] + enc_table(np_row) + enc_table(pek) + [len(keys)] + sum((text(k) for k in keys), []) + list(strong.astype(float))
            run("lock", lambda: g["lock_halpha_only"](np_row, pek, keys, strong), lambda r: dump_table(np_row, want, texts))
            # _remove_outside_prior
            t = row_table(keys, suffix, f32=0.2, masked=0.1, drop=0.1)
            lo = float(gen.uniform(-80, 0)); bounds = (lo, lo + float(gen.uniform(20, 120)))
            if gen.random() < 0.05: bounds = (np.nan, 50.0)
            stream += [4] + enc_table(t) + text(suffix) + [len(keys)] + sum((text(k) for k in keys), []) + list(bounds)
            run("prior", lambda: g["_remove_outside_prior"](t, keys, suffix, bounds),
                lambda r: (want.append(float(r)), dump_table(t, want, texts)))
            # _copy_primary_best
            n = int(gen.integers(1, 4))
            target = Table({"id": ["a"] * n})
            for k in keys[:2]:
                target[f"flux_{k}"] = gen.normal(0, 1, n).astype(np.float32 if gen.random() < 0.3 else np.float64)
                target[f"vel_{k}"] = gen.normal(0, 1, n)
            src = Table({"id": ["z"], "id_fib": [fib], "flag": [bool(gen.random() < 0.5)]})
            for k in keys[:3]:
                src[f"flux_{k}"] = [float(gen.normal(0, 9))]
                src[f"vel_{k}"] = np.array([gen.normal(0, 9)], np.float32 if gen.random() < 0.3 else np.float64)
            i = int(gen.integers(n))
            stream += [5] + enc_table(target) + [i] + enc_table(src)
            run("copy", lambda: g["_copy_primary_best"](target, i, src), lambda r: dump_table(target, want, texts))
            # _as_best_model
            t2 = row_table(keys, suffix, drop=0.0)
            if gen.random() < 0.15:
                t2[f"flux_{keys[0]}_best"] = [1.0]
            sfx = str(gen.choice([suffix, "_best", "_pm"])) if suffix else "_pm"
            stream += [6] + enc_table(t2) + text(sfx)
            run("best", lambda: g["_as_best_model"](t2, sfx), lambda r: dump_table(r, want, texts))
    payload = np.array(stream, float)
    with native_driver(None, DRIVER) as run_:
        raw = run_(payload.tobytes())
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
    print(f"two_component table helpers on real LVM fibres matched bit-exactly: {counts} "
          f"({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::strong_priority::{MCol, MData, MTable}; use lvmdap_rs::two_component::*; use std::io::{Read, Write};
fn dump(row: &MTable, o: &mut Vec<f64>, t: &mut String) {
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
    let keys = |i: &mut usize| -> Vec<String> { let n = one(i) as usize; (0..n).map(|_| text(i)).collect() };
    let res = |r: Result<(), TableError>, o: &mut Vec<f64>, t: &mut String| -> bool {
        match r { Ok(()) => { o.push(0.0); true }
                  Err(TableError::Key(s)) => { o.push(1.0); t.push_str(&s); t.push('\0'); false }
                  Err(TableError::Unsupported(s)) => { o.push(9.0); t.push_str(&s); t.push('\0'); false } }
    };
    while i < v.len() {
        let kind = one(&mut i) as i32;
        match kind {
            1 => {
                let mut row = table(&mut i); let sfx = text(&mut i); let ks = keys(&mut i);
                let nc = one(&mut i) as usize; let cols: Vec<usize> = take(nc, &mut i).iter().map(|x| *x as usize).collect();
                let f: Vec<Vec<f64>> = (0..6).map(|_| take(nc, &mut i)).collect();
                let fb = if one(&mut i) != 0.0 { Some(take(nc, &mut i).iter().map(|x| *x as i8).collect()) } else { None };
                let nw = one(&mut i) as usize; let c = take(nw, &mut i); let w = take(nw, &mut i);
                let d = StoreData { flux: f[0].clone(), e_flux: f[1].clone(), vel: f[2].clone(), e_vel: f[3].clone(), disp: f[4].clone(), e_disp: f[5].clone(), fbound: fb };
                if res(store(&mut row, &sfx, &ks, &d, &cols, &c, &w), &mut o, &mut t) { dump(&row, &mut o, &mut t); }
            }
            2 => {
                let pt = table(&mut i); let idx = one(&mut i) as usize; let sfx = text(&mut i); let ks = keys(&mut i);
                match blank_row(&pt, idx, &ks, &sfx) { Ok(r) => { o.push(0.0); dump(&r, &mut o, &mut t); } Err(e) => { res(Err(e), &mut o, &mut t); } }
            }
            3 => {
                let mut nr = table(&mut i); let pek = table(&mut i); let ks = keys(&mut i);
                let st: Vec<bool> = take(ks.len(), &mut i).iter().map(|x| *x != 0.0).collect();
                if res(lock_halpha_only(&mut nr, &pek, &ks, &st), &mut o, &mut t) { dump(&nr, &mut o, &mut t); }
            }
            4 => {
                let mut tb = table(&mut i); let sfx = text(&mut i); let ks = keys(&mut i); let bd = take(2, &mut i);
                match remove_outside_prior(&mut tb, &ks, &sfx, (bd[0], bd[1])) {
                    Ok(any) => { o.push(0.0); o.push(any as i32 as f64); dump(&tb, &mut o, &mut t); }
                    Err(e) => { res(Err(e), &mut o, &mut t); }
                }
            }
            5 => {
                let mut tg = table(&mut i); let idx = one(&mut i) as usize; let src = table(&mut i);
                if res(copy_primary_best(&mut tg, idx, &src), &mut o, &mut t) { dump(&tg, &mut o, &mut t); }
            }
            _ => {
                let tb = table(&mut i); let sfx = text(&mut i);
                match as_best_model(&tb, &sfx) { Ok(r) => { o.push(0.0); dump(&r, &mut o, &mut t); } Err(e) => { res(Err(e), &mut o, &mut t); } }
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
