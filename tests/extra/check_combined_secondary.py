"""Replay of Claude's port of production_products.combined_secondary_best.

Pointing tables from the science rows of the real LVM SFrames (id '<expnum>.<fiberid>', fiberid) with random
accepted-secondary flags; forced tables with forced_status 0-3, forced_vel/forced_disp and flux_/e_flux_<line>_forced
columns for real catalogue lines (some masked), values from real spectra; direct secondary BEST tables with int,
bool, text and float-only columns, or None. Variants: no forced rows, no fiberid, id type conflict
(TableMergeError). Output tables (column order, dtype codes, masks, values) compared exactly."""
import re, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn, vstack
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    from check_pek_helpers import enc_table, text
    g = {"np": np, "re": re, "fits": fits, "Table": Table, "vstack": vstack}
    reference(ref, "lvmdap/production_products.py", {"combined_secondary_best"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL"}, g)
    csb = g["combined_secondary_best"]
    cat = g["read_tab_EL"](str(Path(ref) / "_legacy/emission_lines_strong.LVM"))
    lines = [f"{l['id']}_{float(l['wl']):.2f}" for l in cat]
    gen = np.random.default_rng(2312)
    stream, want, n = [], [], 0
    for f in map(str, frames(root)):
        with fits.open(f) as hd:
            sm = Table(hd["SLITMAP"].data); flux = np.asarray(hd["FLUX"].data, float); exp = hd[0].header.get("EXPOSURE", 0)
        sci = np.flatnonzero(np.char.strip(np.asarray(sm["targettype"]).astype(str)) == "science")
        m = len(sci)
        for variant in range(6):
            pt = Table({"id": np.array([f"{exp}.{i}" for i in sm["fiberid"][sci]]), "second": gen.random(m) < 0.4})
            if variant != 2: pt["fiberid"] = np.asarray(sm["fiberid"][sci], np.int64)
            fo = Table({"forced_status": gen.integers(0, 4, m) if variant != 1 else np.zeros(m, np.int64),
                        "forced_vel": flux[sci, 100] , "forced_disp": flux[sci, 200]})
            for k, l in enumerate(lines[: 6]):
                v = flux[sci, 300 + k]
                fo[f"flux_{l}_forced"] = MaskedColumn(v, mask=gen.random(m) < 0.2) if k % 2 else v
                fo[f"e_flux_{l}_forced"] = np.abs(flux[sci, 400 + k]).astype(np.float32)
            if variant == 4: direct = None
            else:
                nd = int(gen.integers(1, 20)); rows = gen.choice(m, nd, replace=False)
                direct = Table({"id": pt["id"][rows] if variant != 5 else np.arange(nd), "id_fib": rows.astype(np.int64)})
                for l in lines[: 4]:
                    for fld in ("flux", "e_flux", "vel", "disp"): direct[f"{fld}_{l}_best"] = flux[sci[rows], gen.integers(0, 1000)]
                direct["n_comp"] = gen.integers(0, 3, nd); direct["accepted"] = gen.random(nd) < 0.5
                direct["best_method_Ha"] = np.array(["NP", "PEK"])[gen.integers(0, 2, nd)]
                direct["chi2"] = flux[sci[rows], 50]
            try:
                out = csb(direct, fo, pt)
                want += [0.0] if out is None else [1.0] + enc_table(out)
            except Exception as e:
                b = f"{type(e).__name__}: {e}".encode(); want += [2.0, len(b), *b]
            stream += [0.0] if direct is None else [1.0] + enc_table(direct)
            stream += enc_table(fo) + enc_table(pt)
            n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw[:5]); sys.exit(1)
    print(f"production_products: combined_secondary_best {n} calls on real pointings: {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::production_products::*; use lvmdap_rs::strong_priority::*; use std::io::{Read, Write};
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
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
fn enc(o: &mut Vec<f64>, t: &MTable) {
    o.push(t.len as f64); o.push(t.cols.len() as f64);
    for c in &t.cols {
        text(o, &c.name);
        o.push(match &c.data { MData::F64(_) => 0.0, MData::F32(_) => 1.0, MData::I64(_) => 2.0, MData::Bool(_) => 3.0, MData::Str(_) => 4.0 });
        match &c.mask { Some(m) => { o.push(1.0); o.extend(m.iter().map(|&b| b as i32 as f64)); } None => o.push(0.0) }
        match &c.data {
            MData::F64(v) => o.extend(v.iter().copied()), MData::F32(v) => o.extend(v.iter().map(|&x| x as f64)),
            MData::I64(v) => o.extend(v.iter().map(|&x| x as f64)), MData::Bool(v) => o.extend(v.iter().map(|&x| x as i32 as f64)),
            MData::Str(v) => for s in v { text(o, s); },
        }
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let direct = if r.f() != 0.0 { Some(r.table()) } else { None };
        let fo = r.table(); let pt = r.table();
        match combined_secondary_best(direct.as_ref(), &fo, &pt) {
            Ok(None) => o.push(0.0),
            Ok(Some(t)) => { o.push(1.0); enc(&mut o, &t); }
            Err(e) => { o.push(2.0); text(&mut o, &e); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
