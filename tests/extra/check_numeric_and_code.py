"""Replay of Claude's port of lvmdap.cube_io._numeric_and_code.

Every SLITMAP column of the real LVM SFrames (text: targettype, ifulabel, telescope, ...; integers; floats),
plain and with random masks (including fully masked columns), plus bool columns derived from them. Values,
codes and sorted names compared exactly."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    from check_pek_helpers import enc_table, text
    g = {"np": np}
    reference(ref, "lvmdap/cube_io.py", {"_numeric_and_code"}, g)
    nc = g["_numeric_and_code"]
    gen = np.random.default_rng(2312)
    stream, want, n = [], [], 0
    for f in map(str, frames(root)):
        sm = Table(fits.getdata(f, "SLITMAP"))
        cols = []
        for c in sm.colnames:
            col = sm[c]
            if col.dtype.kind == "S": col = np.char.decode(col.data, "ascii")
            col = np.asarray(col)
            if col.dtype.kind not in "Ubif": continue
            if col.dtype.kind in "iu": col = col.astype(np.int64)
            if col.dtype.kind == "f": col = col.astype(np.float64)
            cols.append((c, col))
        cols.append(("is_sci", np.asarray(sm["targettype"]).astype(str) == "science"))
        for c, col in cols:
            for variant in range(3):
                t = Table()
                if variant == 0: t[c] = col
                else: t[c] = MaskedColumn(col, mask=(gen.random(len(col)) < 0.3) if variant == 1 else np.ones(len(col), bool))
                values, names = nc(t[c])
                stream += enc_table(t)
                want += list(values) + ([0.0] if names is None else [1.0, len(names)] + sum((text(s) for s in names), []))
                n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw[:5]); sys.exit(1)
    print(f"cube_io: _numeric_and_code {n} real SLITMAP columns/variants: {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::cube_io::numeric_and_code; use lvmdap_rs::strong_priority::*; use std::io::{Read, Write};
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
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let t = r.table();
        let (values, names) = numeric_and_code(&t.cols[0]);
        o.extend(values);
        match names { None => o.push(0.0), Some(n) => { o.push(1.0); o.push(n.len() as f64); for s in &n { text(&mut o, s); } } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
