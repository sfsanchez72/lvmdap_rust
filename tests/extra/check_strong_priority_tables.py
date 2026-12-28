"""Direct replay of strong_priority.heii_ratio_limit, line_keys, catalog_membership, clear_lines, set_ratio_flag.

Catalogues come from the pinned dap_tools.read_tab_EL on the shipped line lists (float32 'wl', as dap.py uses
them; float64 copies are checked too). Measurement tables use the real catalogue keys with the stage suffixes
('', '_pm', '_pek'), float64/float32/int/bool/text columns, masked and plain columns, and values drawn from the
real m_lvmSCFrame-00006109 spectra (HeII/Halpha ratios around the limit, NaN/masked entries). The full tables
(column order, names, dtypes, values, masks) after each call are compared bit for bit.
"""
import re
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn, Column
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[2]
KIND = {"f8": 0, "f4": 1, "i8": 2, "b1": 3, "U": 4}


def kind_of(col):
    if col.dtype.kind == "U":
        return "U"
    return {"float64": "f8", "float32": "f4", "int64": "i8", "bool": "b1"}[col.dtype.name]


def enc_table(t):
    s = [len(t), len(t.colnames)]
    for name in t.colnames:
        col = t[name]
        k = kind_of(col)
        nb = name.encode()
        s += [len(nb), *nb, KIND[k], float(isinstance(col, MaskedColumn))]
        if isinstance(col, MaskedColumn):
            s += list(np.asarray(col.mask, bool).astype(float))
        data = np.asarray(col.data if isinstance(col, MaskedColumn) else col)
        if k == "U":
            for v in data:
                b = str(v).encode(); s += [len(b), *b]
        else:
            s += list(data.astype(float))
    return s


def main():
    ref = sys.argv[1]
    g = {"np": np, "re": re, "Table": Table}
    reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL"}, g)
    reference(ref, "lvmdap/strong_priority.py", {"heii_ratio_limit", "line_keys", "catalog_membership", "clear_lines",
                                                 "set_ratio_flag"}, g)
    legacy = Path(ref) / "_legacy"
    cats = {n: g["read_tab_EL"](str(legacy / n)) for n in ("emission_lines_long_list_LVM.txt", "emission_lines_strong_261119.LVM",
                                                          "emission_lines_long_list.LVM")}
    F = np.asarray(fits.getdata(ROOT / "tests/reference/_examples/data/m_lvmSCFrame-00006109.fits"), float).ravel()
    F = F[np.isfinite(F)]
    gen = np.random.default_rng(2212)
    stream, want = [], []
    # line_keys / catalog_membership
    for name, cat in cats.items():
        ids = [str(x) for x in cat["id"]]
        wl32 = np.asarray(cat["wl"], np.float32)
        for c64 in (False, True):
            c = cat.copy()
            if c64:
                c["wl"] = np.asarray(c["wl"], float) + 0.0
            keys = g["line_keys"](c)
            stream += [1, float(c64), len(ids)]
            for i in ids:
                b = i.encode(); stream += [len(b), *b]
            stream += list(np.asarray(c["wl"], float))
            want += [len("".join(keys))] + [float(ord(ch)) for ch in "\x00".join(keys)]
            for other in cats.values():
                o = other.copy()
                if c64:
                    o["wl"] = np.asarray(o["wl"], float) + 0.0
                m = g["catalog_membership"](c, o)
                stream += [2, float(c64), len(c), *np.asarray(c["wl"], float), len(o), *np.asarray(o["wl"], float)]
                want += list(m.astype(float))
    # tables
    long_keys = g["line_keys"](cats["emission_lines_long_list_LVM.txt"])
    pool = [k for k in long_keys if "Halpha" in k or "HeII" in k] + list(gen.choice(long_keys, 10, replace=False))
    if "HeII_6560.10" not in pool:
        pool.append("HeII_6560.10")
    ntab = 0
    for trial in range(24):
        n = int(gen.integers(1, 9))
        suffix = ["", "_pm", "_pek"][trial % 3]
        t = Table()
        for key in pool:
            for field in ("flux", "e_flux", "vel"):
                vals = gen.choice(F, n) * 1e16 if field != "vel" else gen.uniform(-200, 200, n)
                if trial % 4 == 1 and field == "flux":
                    vals[gen.random(n) < 0.3] = np.nan
                kind = ["f8", "f4"][int(gen.integers(0, 2))] if trial % 2 else "f8"
                if gen.random() < 0.3:
                    t[f"{field}_{key}{suffix}"] = MaskedColumn(vals.astype(kind), mask=gen.random(n) < 0.3)
                else:
                    t[f"{field}_{key}{suffix}"] = Column(vals.astype(kind))
            t[f"name_{key}{suffix}"] = Column(np.array([f"{key}#{i}" for i in range(n)]))
            t[f"ok_{key}{suffix}"] = Column(gen.random(n) < 0.5)
            t[f"n_{key}{suffix}"] = Column(gen.integers(0, 9, n).astype(np.int64))
        if trial % 5 == 0:   # HeII near the ratio limit
            ha = t[f"flux_Halpha_6562.85{suffix}"]
            t[f"flux_HeII_6560.10{suffix}"] = Column(np.asarray(ha, float) * gen.uniform(0.0, 0.3, n))
        if trial % 7 == 3:
            del t[f"flux_HeII_6560.10{suffix}"]
        if trial % 6 == 2:
            t[f"limit_HeII_6560.10{suffix}"] = Column(np.zeros(n, np.int64))
        ratio = float(gen.uniform(0.02, 0.2))
        nk = int(gen.integers(1, len(pool) + 2))
        keys = list(gen.choice(pool, min(nk, len(pool)), replace=False))
        nflag = len(keys) + int(gen.integers(-1, 2))
        flags = gen.random((n, max(nflag, 0))) < 0.4
        # clear_lines
        t1 = t.copy(copy_data=True)
        g["clear_lines"](t1, keys, flags, suffix)
        stream += [3, *enc_table(t), len(keys)]
        for k in keys:
            b = k.encode(); stream += [len(b), *b]
        stream += [n, flags.shape[1], *flags.ravel().astype(float)]
        sb = suffix.encode(); stream += [len(sb), *sb]
        want += enc_table(t1)
        # heii_ratio_limit and set_ratio_flag
        lim = g["heii_ratio_limit"](t, suffix, ratio)
        t2 = t.copy(copy_data=True)
        lim2 = g["set_ratio_flag"](t2, suffix, ratio)
        stream += [4, *enc_table(t), ratio, len(sb), *sb]
        want += list(np.asarray(lim, float)) + list(np.asarray(lim2, float)) + enc_table(t2)
        ntab += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), float)
    want = np.array(want, float)
    if got.size != want.size or np.any((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))):
        k = min(got.size, want.size)
        b = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
        print("size", got.size, want.size, "mismatches", b.size, b[:3], want[b[:3]], got[b[:3]]); sys.exit(1)
    print(f"line_keys/catalog_membership on {len(cats)} shipped catalogues (float32 and float64) and {ntab} measurement "
          f"tables through clear_lines, heii_ratio_limit and set_ratio_flag matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::strong_priority::*; use std::io::{Read, Write};
struct R { v: Vec<f64>, i: usize }
impl R {
    fn f(&mut self) -> f64 { let x = self.v[self.i]; self.i += 1; x }
    fn n(&mut self) -> usize { self.f() as usize }
    fn vec(&mut self, k: usize) -> Vec<f64> { let s = self.v[self.i..self.i + k].to_vec(); self.i += k; s }
    fn s(&mut self) -> String { let k = self.n(); String::from_utf8(self.vec(k).iter().map(|x| *x as u8).collect()).unwrap() }
    fn table(&mut self) -> MTable {
        let len = self.n(); let nc = self.n(); let mut cols = vec![];
        for _ in 0..nc {
            let name = self.s(); let kind = self.n(); let masked = self.f() != 0.0;
            let mask = if masked { Some(self.vec(len).iter().map(|x| *x != 0.0).collect()) } else { None };
            let data = match kind {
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
fn put_s(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|b| b as f64)); }
fn put_table(o: &mut Vec<f64>, t: &MTable) {
    o.push(t.len as f64); o.push(t.cols.len() as f64);
    for c in &t.cols {
        put_s(o, &c.name);
        let kind = match &c.data { MData::F64(_) => 0, MData::F32(_) => 1, MData::I64(_) => 2, MData::Bool(_) => 3, MData::Str(_) => 4 };
        o.push(kind as f64); o.push(c.mask.is_some() as i32 as f64);
        if let Some(m) = &c.mask { o.extend(m.iter().map(|b| *b as i32 as f64)); }
        match &c.data {
            MData::F64(v) => o.extend(v), MData::F32(v) => o.extend(v.iter().map(|x| *x as f64)),
            MData::I64(v) => o.extend(v.iter().map(|x| *x as f64)), MData::Bool(v) => o.extend(v.iter().map(|x| *x as i32 as f64)),
            MData::Str(v) => for s in v { put_s(o, s); },
        }
    }
}
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut r = R { v, i: 0 }; let mut o = vec![];
    while r.i < r.v.len() {
        match r.n() {
            1 => {
                let c64 = r.f() != 0.0; let n = r.n();
                let ids: Vec<String> = (0..n).map(|_| r.s()).collect(); let wl = r.vec(n);
                let keys = if c64 { line_keys(&ids, &wl) } else { line_keys_f32(&ids, &wl.iter().map(|x| *x as f32).collect::<Vec<_>>()) };
                let joined = keys.join("\u{0}");
                o.push(keys.concat().len() as f64); o.extend(joined.chars().map(|c| c as u32 as f64));
            }
            2 => {
                let c64 = r.f() != 0.0; let n = r.n(); let a = r.vec(n); let m = r.n(); let s = r.vec(m);
                let res = if c64 { catalog_membership(&a, &s) } else {
                    catalog_membership_f32(&a.iter().map(|x| *x as f32).collect::<Vec<_>>(), &s.iter().map(|x| *x as f32).collect::<Vec<_>>()) };
                o.extend(res.iter().map(|x| *x as i32 as f64));
            }
            3 => {
                let mut t = r.table(); let nk = r.n(); let keys: Vec<String> = (0..nk).map(|_| r.s()).collect();
                let nrow = r.n(); let nf = r.n(); let flags: Vec<bool> = r.vec(nrow * nf).iter().map(|x| *x != 0.0).collect();
                let suffix = r.s();
                clear_lines(&mut t, &keys, &flags, nrow, nf, &suffix);
                put_table(&mut o, &t);
            }
            _ => {
                let t = r.table(); let ratio = r.f(); let suffix = r.s();
                let lim = heii_ratio_limit(&t, &suffix, ratio).unwrap();
                let mut t2 = t.clone();
                let lim2 = set_ratio_flag(&mut t2, &suffix, ratio).unwrap();
                o.extend(lim.iter().map(|x| *x as i32 as f64)); o.extend(lim2.iter().map(|x| *x as i32 as f64));
                put_table(&mut o, &t2);
            }
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
