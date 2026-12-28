"""Replay of Claude's port of lvmdap.two_component._best on real LVM fibres.

One-row NP/PM/PEK tables (suffixes '', '_pm', '_pek') built from the real spectra for HeII 6560.10, Halpha,
[NII], [SII], Hbeta: method-specific flux/vel/disp, e_* columns, NaN entries, float32 X_sq_* columns that the
selection replaces, a best_method text column; flagged (excluded) lines cleared by clear_lines; the HeII/Halpha
ratio limits when priority is set; retain_partial; a missing PM table; and a two-row table (IndexError in
clear_lines). The BEST table (every column) and the mutated input rows compared bit for bit."""
import os, re, sys, types
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_step3_refine import enc_table, enc_s
import check_batch8_audit as B

C = 299792.458
IDS = ["Hbeta", "HeII", "NII", "Halpha", "NII", "SII", "SII"]
WL = [4861.36, 6560.10, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.strong_priority import line_keys, clear_lines, set_ratio_flag
    g0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, g0)
    gd = {"np": np, "re": re, "Table": Table, "eline": g0["eline"]}
    reference(ref, "lvmdap/dap_core.py", {"select_best_emission_lines"}, gd)
    stub = types.ModuleType("lvmdap.dap_core"); stub.select_best_emission_lines = gd["select_best_emission_lines"]
    sys.modules["lvmdap.dap_core"] = stub
    gt = {"np": np, "line_keys": line_keys, "clear_lines": clear_lines, "set_ratio_flag": set_ratio_flag}
    reference(ref, "lvmdap/two_component.py", {"_best"}, gt)
    best_fn = gt["_best"]
    catalog = Table({"id": np.array(IDS), "wl": np.array(WL)})
    keys = line_keys(catalog)
    variants = [
        dict(groups=[[1, 2, 3, 4], [5, 6]], flag=[0, 0, 0, 0, 0, 0, 0], priority=False, retain=False, pm=True, rows=1),
        dict(groups=[[1, 2, 3, 4], [5, 6]], flag=[0, 0, 1, 0, 0, 0, 1], priority=True, retain=False, pm=True, rows=1),
        dict(groups=[[2, 3, 4], [5, 6]], flag=[1, 0, 0, 0, 0, 0, 0], priority=True, retain=True, pm=False, rows=1),
        dict(groups=[[3], [5, 6], [0]], flag=[0, 1, 0, 0, 0, 0, 0], priority=False, retain=True, pm=True, rows=1),
        dict(groups=[[1, 2, 3, 4]], flag=[0, 0, 0, 1, 0, 0, 0], priority=True, retain=False, pm=True, rows=2),
    ]
    stream, want, stats = [], [], {}
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float) * 1e16; iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan) * 1e16
        core = np.abs(wl - 6565) < 25
        order = np.argsort(-np.nan_to_num(np.nansum(np.where(mask[:, core], 0, fl[:, core]), axis=1)))
        for qf, fib in enumerate([int(x) for x in order[:4]] + [int(order[70])]):
            for vi, var in enumerate(variants):
                tabs = {}
                for mi, (m, suffix) in enumerate((("NP", ""), ("PM", "_pm"), ("PEK", "_pek"))):
                    if m == "PM" and not var["pm"]:
                        continue
                    t = Table()
                    for k, key in enumerate(keys):
                        cen = WL[k] * (1 + (8.0 + 3 * mi) / C); win = np.abs(wl - cen) < 3.5
                        flux = float(np.nansum(np.where(mask[fib][win], 0, fl[fib][win]))) * (1.0 + 0.07 * mi - 0.02 * k)
                        if k == 1:
                            flux = flux * (0.05 if (qf + mi) % 2 else 0.6)
                        disp = float(np.interp(cen, wl, lsf[fib])) * (1.05 + 0.05 * mi)
                        vals = [flux, abs(flux) * 0.04 + 0.5, 8.0 + 3 * mi, 2.0, disp, 0.05 * disp]
                        if (k + qf + mi + vi) % 9 == 4: vals[0] = np.nan
                        if (k + mi) % 8 == 5: vals[4] = -1.0
                        for f, v in zip(("flux", "e_flux", "vel", "e_vel", "disp", "e_disp"), vals):
                            t[f"{f}_{key}{suffix}"] = np.full(var["rows"], v)
                        if k in (3, 5):
                            t[f"X_sq_{key}{suffix}"] = np.full(var["rows"], 9.5, np.float32)
                    t[f"method_tag{suffix}"] = np.full(var["rows"], m, dtype="U4")
                    tabs[m] = t
                rows = [tabs.get("NP"), tabs.get("PM"), tabs.get("PEK")]
                flag = np.array(var["flag"], bool)
                stream += [fi, fib, vi] + sum(([float(r is not None)] + (enc_table(r) if r is not None else []) for r in rows), [])
                try:
                    with np.errstate(all="ignore"):
                        best = best_fn(wl, fl[fib], ef[fib], mask[fib], catalog, var["groups"], flag, rows, 0.3, var["priority"],
                                       retain_partial=var["retain"])
                except IndexError:
                    want += [1.0]; stats["IndexError"] = stats.get("IndexError", 0) + 1; continue
                want += [0.0, float(len(best.colnames))]
                for c in best.colnames:
                    col = best[c]
                    want += enc_s(c)
                    if col.dtype.kind in "US":
                        want += [1.0] + sum((enc_s(str(x)) for x in col), [])
                    else:
                        want += [0.0] + np.asarray(col, dtype=float).tolist()
                for r in rows:
                    if r is not None:
                        want += enc_table(r)
                stats["calls"] = stats.get("calls", 0) + 1
                stats["limit cols"] = stats.get("limit cols", 0) + sum(c.startswith("limit_") for c in best.colnames)
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: _best {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::two_component::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::dap_models::*; use lvmdap_rs::pyfits::*;
use std::io::{Read, Write}; use std::path::Path;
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
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let frames: Vec<String> = std::env::var("FRAMES").unwrap().split('|').map(String::from).collect();
    let load = |p: &str| {
        let h = read_hdus(Path::new(p)).unwrap();
        let get = |name: &str| -> Vec<f64> { let x = h.iter().find(|x| matches!(x.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == name)).unwrap();
            match &x.data.as_ref().unwrap().pixels { Pixels::F32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::F64(v) => v.clone(),
                Pixels::U8(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I16(v) => v.iter().map(|&a| a as f64).collect(),
                Pixels::I32(v) => v.iter().map(|&a| a as f64).collect(), Pixels::I64(v) => v.iter().map(|&a| a as f64).collect() } };
        let wave = get("WAVE"); let n = wave.len();
        let rows = |a: Vec<f64>| a.chunks(n).map(|c| c.to_vec()).collect::<Vec<_>>();
        let flux: Vec<Vec<f64>> = rows(get("FLUX")).iter().map(|r| r.iter().map(|&x| (x as f32 as f64) * 1e16).collect()).collect();
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| (if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }) * 1e16).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        (wave, flux, ef, mask)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let cat: Vec<LineRef> = [("Hbeta", 4861.36), ("HeII", 6560.10), ("NII", 6548.05), ("Halpha", 6562.85), ("NII", 6583.45), ("SII", 6716.44), ("SII", 6730.82)]
        .iter().map(|&(i, w)| LineRef { id: i.to_string(), wl: w }).collect();
    let variants: Vec<(Vec<Vec<usize>>, [bool; 7], bool, bool)> = vec![
        (vec![vec![1, 2, 3, 4], vec![5, 6]], [false; 7], false, false),
        (vec![vec![1, 2, 3, 4], vec![5, 6]], [false, false, true, false, false, false, true], true, false),
        (vec![vec![2, 3, 4], vec![5, 6]], [true, false, false, false, false, false, false], true, true),
        (vec![vec![3], vec![5, 6], vec![0]], [false, true, false, false, false, false, false], false, true),
        (vec![vec![1, 2, 3, 4]], [false, false, false, true, false, false, false], true, false)];
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fi = r.n(); let fib = r.n(); let vi = r.n();
        let mut tabs: Vec<Option<MTable>> = (0..3).map(|_| if r.f() != 0.0 { Some(r.table()) } else { None }).collect();
        let (wl, fl, ef, mask) = &data[fi];
        let (groups, flag, priority, retain) = &variants[vi];
        let [a, b2, c] = &mut tabs[..] else { panic!() };
        match best(wl, &fl[fib], &ef[fib], &mask[fib], &cat, groups, flag, [a.as_mut(), b2.as_mut(), c.as_mut()], 0.3, *priority, *retain) {
            Err(m) => { assert!(m.starts_with("IndexError"), "{m}"); o.push(1.0); }
            Ok(bt) => {
                o.push(0.0); o.push(bt.names.len() as f64);
                for (n, col) in bt.names.iter().zip(&bt.cols) {
                    put_s(&mut o, n);
                    match col {
                        BestCol::S(s) | BestCol::CopyText(s) => { o.push(1.0); for x in s { put_s(&mut o, x); } }
                        BestCol::F(v) | BestCol::Copy(v, _) => { o.push(0.0); o.extend(v); }
                        BestCol::I8(v) => { o.push(0.0); o.extend(v.iter().map(|&x| x as f64)); }
                        BestCol::B(v) => { o.push(0.0); o.extend(v.iter().map(|&x| x as i32 as f64)); }
                    }
                }
                for t in tabs.iter().flatten() { put_table(&mut o, t); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
