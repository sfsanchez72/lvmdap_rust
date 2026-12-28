"""Replay of Claude's port of dap_tools.Table_mean_rows.

Tables: the SLITMAP extensions of the real LVM SFrames (float64, int, text columns), the same tables with
float32 copies, injected NaNs and all-NaN columns, and bool columns. The output one-row table (column order, dtype
codes and values) is compared bit for bit."""
import re, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    from check_pek_helpers import enc_table
    g = {"np": np, "re": re, "Table": Table}
    reference(ref, "lvmdap/dap_tools.py", {"Table_mean_rows"}, g)
    tm = g["Table_mean_rows"]
    gen = np.random.default_rng(2312)
    stream, want, n = [], [], 0
    for f in map(str, frames(root)):
        sm = Table(fits.getdata(f, "SLITMAP"))
        base = Table()
        for c in sm.colnames:
            col = np.asarray(sm[c])
            if col.dtype.kind == "S": col = np.char.decode(col, "ascii")
            if col.dtype.kind in "iu": col = col.astype(np.int64)
            if col.dtype.kind == "f": col = col.astype(np.float64)
            if col.dtype.kind in "Uif": base[c] = col
        for variant in range(4):
            t = base.copy()
            for c in list(t.colnames):
                if t[c].dtype.kind == "f":
                    v = np.array(t[c])
                    if variant >= 1: v[gen.random(len(v)) < 0.2] = np.nan
                    if variant == 2: t[c + "_f4"] = v.astype(np.float32)
                    t[c] = v
            if variant == 3:
                t["allnan"] = np.full(len(t), np.nan); t["allnan32"] = np.full(len(t), np.nan, np.float32)
                t["flag"] = gen.random(len(t)) < 0.5
            out = tm(t)
            stream += enc_table(t); want += enc_table(out); n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw[:5]); sys.exit(1)
    print(f"dap_tools: Table_mean_rows {n} real SLITMAP tables (NaN, float32, all-NaN, bool variants): {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::dap_tools::table_mean_rows; use lvmdap_rs::strong_priority::*; use std::io::{Read, Write};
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
        match &c.data {
            MData::F64(v) => { o.extend([0.0, 0.0]); o.extend(v.iter().copied()); }
            MData::F32(v) => { o.extend([1.0, 0.0]); o.extend(v.iter().map(|&x| x as f64)); }
            MData::I64(v) => { o.extend([2.0, 0.0]); o.extend(v.iter().map(|&x| x as f64)); }
            MData::Bool(v) => { o.extend([3.0, 0.0]); o.extend(v.iter().map(|&x| x as i32 as f64)); }
            MData::Str(v) => { o.extend([4.0, 0.0]); for s in v { text(o, s); } }
        }
    }
}
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() { let t = r.table(); enc(&mut o, &table_mean_rows(&t).unwrap()); }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
