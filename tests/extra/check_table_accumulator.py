"""Replay of Claude's port of lvmdap.table_accumulator.TableAccumulator (with astropy vstack outer semantics).

Sequences of one-to-several-row tables whose values come from real LVM fibres (flux, error, fibre ids, line
names) with random column subsets and orders, float64/float32/int64/int16/bool/text columns, masked columns
(masked data preserved; int16 never meets float32), batch sizes 1..9, memory_summary after each append, finish() results, and the raised
errors (bad batch size, incompatible column types in append and finish, empty finish). Compared bit for bit."""
import sys, warnings
from pathlib import Path
import numpy as np
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_linked_lines import frames
    from check_pek_helpers import enc_table, text
    from astropy.table import vstack as tab_vstack
    g = {"tab_vstack": tab_vstack}
    reference(ref, "lvmdap/table_accumulator.py", {"TableAccumulator"}, g)
    TA = g["TableAccumulator"]
    gen = np.random.default_rng(2312)
    vals = []
    for name, wave, flux, err, lsf in frames(root):
        vals.append(np.concatenate([flux[:4].ravel(), err[:4].ravel()]))
    pool = np.concatenate(vals)
    words = ["Halpha", "[NII]", "[SII]", "Hbeta", "[OIII]", "", "x", "HeI_5875.62"]
    stream, want, stats = [], [], {"seq": 0, "rows": 0, "errors": 0}

    def make_table(schema, n):
        t = Table()
        for cname, kind, masked in schema:
            v = gen.choice(pool, n)
            if kind == "f8": col = v.astype(float)
            elif kind == "f4": col = v.astype(np.float32)
            elif kind == "i8": col = np.nan_to_num(v * 1e3, nan=-1, posinf=7, neginf=-7).astype(np.int64)
            elif kind == "i2": col = (np.nan_to_num(v, nan=0) % 300).astype(np.int16)
            elif kind == "b": col = np.isfinite(v) & (v > np.nanmedian(pool))
            else: col = np.array([words[int(k)] for k in gen.integers(0, len(words), n)])
            if masked:
                col = MaskedColumn(col, mask=gen.random(n) < 0.4)
            t[cname] = col
        return t

    for seq in range(160):
        names = [f"c{k}" for k in range(8)]
        base = {c: gen.choice(["f8", "f4", "i8", "i2", "b", "U"]) for c in names}
        batch = int(gen.integers(-1, 10)) if seq % 20 == 0 else int(gen.integers(1, 10))
        ntab = int(gen.integers(0 if seq % 25 == 0 else 1, 14))
        conflict = seq % 9 == 4
        if conflict:  # the TableMergeError text names int16 columns 'int16' (held as int64 here)
            base = {c: ("i8" if k == "i2" else k) for c, k in base.items()}
        ops = []
        for k in range(ntab):
            cols = [c for c in names if gen.random() < 0.8]
            gen.shuffle(cols)
            schema = []
            for c in cols:
                kind = base[c]
                if kind in ("f8", "f4", "i8", "i2") and gen.random() < 0.3:
                    # int16+float32 -> float32 is not representable (MTable holds int16 as int64; see
                    # port/discrepancies.md), so int16 columns only mix with int64/float64 and float32 never meets int16.
                    kind = gen.choice(["f8", "i8", "i2"] if kind in ("i2", "i8") and base[c] == "i2" else ["f8", "f4", "i8"])
                if conflict and k == ntab - 1 and gen.random() < 0.3:
                    kind = {"b": "f8", "U": "i8"}.get(kind, "b")
                schema.append((c, kind, gen.random() < 0.3))
            ops.append(make_table(schema, int(gen.integers(1, 4))))
        stream += [batch, len(ops)]
        for t in ops:
            stream += enc_table(t)
        out = []
        try:
            acc = TA(batch, metadata_conflicts="silent")
        except ValueError as e:
            want += [0.0] + text(f"ValueError: {e}"); stats["errors"] += 1; stats["seq"] += 1
            continue
        out.append(1.0)
        failed = False
        for t in ops:
            try:
                acc.append(t)
            except Exception as e:
                out += [0.0] + text(f"{type(e).__name__}: {e}"); failed = True; stats["errors"] += 1
                break
            s = acc.memory_summary()
            out += [1.0, s["rows"], s["chunks"], s["pending_tables"], s["batch_size"]]
        if not failed:
            try:
                r = acc.finish()
                out += [1.0] + enc_table(r); stats["rows"] += len(r)
                s = acc.memory_summary(); out += [s["rows"], s["chunks"], s["pending_tables"]]
            except Exception as e:
                out += [0.0] + text(f"{type(e).__name__}: {e}"); stats["errors"] += 1
        want += out
        stats["seq"] += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"table_accumulator: TableAccumulator {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::table_accumulator::*; use lvmdap_rs::strong_priority::*; use std::io::{Read, Write};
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
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let batch = r.f() as i64; let nt = r.n();
        let tabs: Vec<MTable> = (0..nt).map(|_| r.table()).collect();
        let mut acc = match TableAccumulator::new(batch) { Ok(a) => a, Err(e) => { o.push(0.0); text(&mut o, &e); continue; } };
        o.push(1.0);
        let mut failed = false;
        for t in tabs {
            if let Err(e) = acc.append(t) { o.push(0.0); text(&mut o, &e); failed = true; break; }
            let s = acc.memory_summary();
            o.extend([1.0, s.rows as f64, s.chunks as f64, s.pending_tables as f64, s.batch_size as f64]);
        }
        if !failed {
            match acc.finish() {
                Ok(t) => { o.push(1.0); put_table(&mut o, &t); let s = acc.memory_summary(); o.extend([s.rows as f64, s.chunks as f64, s.pending_tables as f64]); }
                Err(e) => { o.push(0.0); text(&mut o, &e); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
