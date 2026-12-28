"""Direct replay of strong_priority.rebuild_model on real LVM wavelength grids.

create_elines_model_el/pm and dap_tools.eline are the hash-checked reference functions (verified separately),
provided through a stub lvmdap.dap_core module. Tables carry multi-row measurements for the strong catalogue
with suffixes '', '_pm', '_pm2' and '_s' (renamed to '_pm'), masked, float32, NaN, non-positive dispersion and
text columns, foreign-suffix line columns, missing dispersion/velocity columns (KeyError) and tables without any
matching column (zero-row slice). Fluxes and kinematics are taken from the real fibre spectra.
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


def namespace(ref):
    tg0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, tg0)
    tg = {"np": np, "eline": tg0["eline"]}
    reference(ref, "lvmdap/dap_core.py", {"create_elines_model_el", "create_elines_model_pm"}, tg)
    pkg = types.ModuleType("lvmdap"); pkg.__path__ = []
    sys.modules["lvmdap"] = pkg
    m = types.ModuleType("lvmdap.dap_core"); m.__dict__.update({k: tg[k] for k in ("create_elines_model_el", "create_elines_model_pm")})
    sys.modules["lvmdap.dap_core"] = m
    g = {"np": np}
    reference(ref, "lvmdap/strong_priority.py", {"rebuild_model"}, g)
    return g


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = namespace(ref)
    gen = np.random.default_rng(2215)
    stream, want, texts = [], [], []
    counts = dict(calls=0, rows=0, errors=0, empty=0)
    for name, wave, flux, err, lsf in frames(root):
        clean = np.where(np.isfinite(flux), flux, 0.0)
        cont = median_filter(clean, size=(1, 101), mode="nearest")
        for _ in range(30):
            nrow = int(gen.integers(1, 4))
            fibs = gen.choice(flux.shape[0], nrow, replace=False)
            suffix = str(gen.choice(["", "_pm", "_pm", "_pm2", "_s"]))
            t = Table({"id": [f"f{i}" for i in fibs], "id_fib": fibs})
            for w, n in STRONG:
                if gen.random() < 0.2:
                    continue
                k = f"{n}_{w:.2f}"
                v = gen.uniform(-60, 60, nrow)
                disp = np.hypot(np.interp(w, wave, lsf[0]), w * gen.uniform(5, 40, nrow) / 299792.458)
                fl = np.array([np.nansum((flux[f] - cont[f])[np.abs(wave - w) < 4]) * 0.5 for f in fibs])
                q = gen.random()
                if q < 0.05: disp[0] = 0.0
                elif q < 0.1: fl[-1] = np.nan
                cols = dict(flux=fl, vel=v, disp=disp, e_flux=np.abs(fl) * 0.1)
                for f, val in cols.items():
                    if f in ("disp", "vel") and gen.random() < 0.01:
                        continue
                    u = gen.random()
                    nm = f"{f}_{k}{suffix}"
                    if u < 0.05: t[nm] = val.astype(np.float32)
                    elif u < 0.1: t[nm] = MaskedColumn(val, mask=gen.random(nrow) < 0.3)
                    else: t[nm] = val
                if suffix != "_pm" and gen.random() < 0.05:
                    t[f"flux_{k}_pm"] = fl
            if gen.random() < 0.05:
                t = Table({"id": t["id"], "id_fib": t["id_fib"]})
                if gen.random() < 0.5:
                    t["flux_X_6000.00_pm"] = np.ones(nrow)
                counts["empty"] += 1
            wl = wave[(wave > 3650) & (wave < 9700)][::int(gen.choice([1, 3]))]
            stream += [len(wl), *wl] + enc_table(t) + [len(suffix), *suffix.encode()]
            counts["calls"] += 1
            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    m = g["rebuild_model"](wl, t, suffix)
            except (KeyError, ValueError) as ex:
                want.append(1.0); texts.append(f"{type(ex).__name__}: {ex}"); counts["errors"] += 1
                continue
            want += [0.0, float(m.shape[0]), *m.ravel()]
            counts["rows"] += m.shape[0]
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
    print(f"{counts['calls']} rebuild_model calls on real LVM grids ({counts['rows']} model rows, {counts['empty']} "
          f"tables without matching columns, {counts['errors']} raised errors) matched bit-exactly "
          f"({want.size} values, {len(texts)} texts)")


DRIVER = r"""
use lvmdap_rs::strong_priority::{rebuild_model, MCol, MData, MTable}; use lvmdap_rs::synthesis::SynthError;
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
    while i < v.len() {
        let n = one(&mut i) as usize; let wl = take(n, &mut i);
        let tb = table(&mut i); let suffix = text(&mut i);
        match rebuild_model(&wl, &tb, &suffix) {
            Ok(m) => { o.push(0.0); o.push(m.len() as f64); for r in m { o.extend(r); } }
            Err(SynthError::Value(s)) => { o.push(1.0); t.push_str(&s); t.push('\0'); }
            Err(e) => { o.push(9.0); t.push_str(&format!("{e:?}")); t.push('\0'); }
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
