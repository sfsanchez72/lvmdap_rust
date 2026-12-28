"""Replay of Claude's port of lvmdap.two_component.linked_clusters on real LVM fibres.

Real FLUX + an injected second component (Halpha, [NII], [SII], HeI 6678 at v0 + dv), IVAR errors, MASK, LSF,
a smooth real-level continuum. Catalogue with strong (Halpha, [NII]6583, [SII]) and weak ([NII]6548, HeI 6678,
[SII] when flagged strong=False) lines in the same clusters, so the weak-line second pass with fixed anchors runs;
flagged lines per component; ha_only with and without a Halpha anchor; primary bounds; sigma limits. Both result
rows (flux, e_flux, vel, e_vel, disp, e_disp, EW, e_EW for every line) compared bit for bit."""
import os, sys, collections
from time import perf_counter
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_step3_refine import enc_table
import check_batch8_audit as B

C = 299792.458
IDS = ["NII", "Halpha", "NII", "HeI", "SII", "SII"]
WL = [6548.05, 6562.85, 6583.45, 6678.15, 6716.44, 6730.82]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.strong_priority import line_keys
    from lvmdap.linked_line_fitter import fit_linked_lines
    from lvmdap.gas_width import gas_sigma_max_intrinsic_kms
    g = {"np": np, "perf_counter": perf_counter, "line_keys": line_keys, "HALPHA": 6562.85, "C_KMS": C,
         "fit_linked_lines": fit_linked_lines, "gas_sigma_max_intrinsic_kms": gas_sigma_max_intrinsic_kms}
    reference(ref, "lvmdap/two_component.py", {"linked_clusters", "_linfit", "_kinematics", "_store"}, g)
    catalog = Table({"id": np.array(IDS), "wl": np.array(WL)})
    keys = line_keys(catalog)
    variants = [
        dict(groups=[[0, 1, 2], [3], [4, 5]], strong=[0, 1, 1, 0, 1, 1], flag=([0] * 6, [0] * 6), ha_only=False, bounds=None, sig=None),
        dict(groups=[[0, 1, 2], [3, 4, 5]], strong=[0, 1, 0, 0, 1, 0], flag=([0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]), ha_only=False, bounds="b", sig=None),
        dict(groups=[[0, 1, 2], [4, 5]], strong=[0, 1, 1, 0, 1, 1], flag=([0] * 6, [0] * 6), ha_only=True, bounds="b", sig=None),
        dict(groups=[[0, 1, 2, 3], [4, 5]], strong=[0, 1, 0, 0, 0, 0], flag=([0] * 6, [0, 0, 1, 0, 0, 0]), ha_only=True, bounds=None, sig=(120.0, 25.0)),
        dict(groups=[[0, 1, 2], [4, 5]], strong=[1, 1, 1, 1, 1, 1], flag=([0, 1, 0, 0, 0, 0], [0] * 6), ha_only=False, bounds=None, sig=(150.0, 30.0)),
    ]
    stream, want, stats = [], [], collections.Counter()
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, float); fl = h["FLUX"].data.astype(float) * 1e16; iv = h["IVAR"].data.astype(float)
            mask = h["MASK"].data > 0; lsf = h["LSF"].data.astype(float) / 2.355
        with np.errstate(divide="ignore"):
            ef = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), np.nan) * 1e16
        core = np.abs(wl - 6565) < 25
        order = np.argsort(-np.nan_to_num(np.nansum(np.where(mask[:, core], 0, fl[:, core]), axis=1)))
        for qf, fib in enumerate([int(x) for x in order[:4]] + [int(order[45])]):
            sel = np.abs(wl - 6562.85) < 8
            with np.errstate(invalid="ignore", divide="ignore"):
                c = (np.nansum(fl[fib][sel] * wl[sel]) / np.nansum(fl[fib][sel]) - 6562.85) / 6562.85 * C
            v0 = 0.0 if not np.isfinite(c) or abs(c) > 400 else round(float(c), 1)
            dv = [140.0, 220.0, 90.0, 300.0, 180.0][qf]
            peak = float(np.nanmax(np.where(core & ~mask[fib], fl[fib], np.nan)))
            sd = float(np.nanmedian(lsf[fib][core]))
            gas = fl[fib].copy()
            for k, a in enumerate([0.1, 0.35, 0.3, 0.04, 0.12, 0.09]):
                cen = WL[k] * (1 + (v0 + dv) / C)
                gas = gas + a * peak * np.exp(-0.5 * ((wl - cen) / (1.3 * sd)) ** 2)
            level = float(np.nanmedian(np.where(mask[fib], np.nan, fl[fib])))
            stellar = level * (0.7 + 0.3 * (wl - wl[0]) / (wl[-1] - wl[0]))
            for vi, var in enumerate(variants):
                rows = []
                for comp in range(2):
                    t = Table()
                    for key in keys:
                        for f in ("flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW"):
                            t[f"{f}_{key}_pek"] = [np.nan]
                    rows.append(t)
                flag = np.array(var["flag"], bool); strong = np.array(var["strong"], bool)
                velocities = [v0, v0 + dv]
                bounds = (v0 - 25.0, v0 + 20.0) if var["bounds"] else None
                stream += [fi, fib, vi, v0, dv] + list(gas) + list(stellar) + enc_table(rows[0]) + enc_table(rows[1])
                stream += [float(bounds is not None)] + (list(bounds) if bounds else [])
                elapsed = collections.defaultdict(float)
                with np.errstate(all="ignore"):
                    g["linked_clusters"](wl, gas, ef[fib], mask[fib], lsf[fib], stellar, catalog, var["groups"], strong, flag, velocities,
                                         rows, "_pek", var["ha_only"], bounds, elapsed, sigma_limits=var["sig"])
                want += enc_table(rows[0]) + enc_table(rows[1])
                stats["calls"] += 1
                stats["B3 subset passes"] += int(elapsed["joint_B3_subset"] > 0)
                stats["secondary rows filled"] += int(np.isfinite(rows[1][f"flux_{keys[1]}_pek"][0]))
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: linked_clusters {dict(stats)}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::two_component::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::pyfits::*; use std::io::{Read, Write}; use std::path::Path;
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
        let ef: Vec<Vec<f64>> = rows(get("IVAR")).iter().map(|r| r.iter().map(|&i| (if i > 0.0 { 1.0 / i.sqrt() } else { f64::NAN }) * 1e16).collect()).collect();
        let mask: Vec<Vec<bool>> = rows(get("MASK")).iter().map(|r| r.iter().map(|&m| m > 0.0).collect()).collect();
        let lsf: Vec<Vec<f64>> = rows(get("LSF")).iter().map(|r| r.iter().map(|&x| x / 2.355).collect()).collect();
        (wave, ef, mask, lsf)
    };
    let data: Vec<_> = frames.iter().map(|f| load(f)).collect();
    let ids: Vec<String> = ["NII", "Halpha", "NII", "HeI", "SII", "SII"].iter().map(|s| s.to_string()).collect();
    let wlc = [6548.05, 6562.85, 6583.45, 6678.15, 6716.44, 6730.82];
    let b = |v: [i32; 6]| v.map(|x| x != 0);
    let variants: Vec<(Vec<Vec<usize>>, [bool; 6], [[bool; 6]; 2], bool, Option<(f64, f64)>)> = vec![
        (vec![vec![0, 1, 2], vec![3], vec![4, 5]], b([0, 1, 1, 0, 1, 1]), [b([0; 6]), b([0; 6])], false, None),
        (vec![vec![0, 1, 2], vec![3, 4, 5]], b([0, 1, 0, 0, 1, 0]), [b([0, 0, 0, 0, 0, 1]), b([1, 0, 0, 0, 0, 0])], false, None),
        (vec![vec![0, 1, 2], vec![4, 5]], b([0, 1, 1, 0, 1, 1]), [b([0; 6]), b([0; 6])], true, None),
        (vec![vec![0, 1, 2, 3], vec![4, 5]], b([0, 1, 0, 0, 0, 0]), [b([0; 6]), b([0, 0, 1, 0, 0, 0])], true, Some((120.0, 25.0))),
        (vec![vec![0, 1, 2], vec![4, 5]], b([1; 6]), [b([0, 1, 0, 0, 0, 0]), b([0; 6])], false, Some((150.0, 30.0)))];
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fi = r.n(); let fib = r.n(); let vi = r.n(); let v0 = r.f(); let dv = r.f();
        let (wl, ef, mask, lsf) = &data[fi];
        let gas = r.vec(wl.len()); let stellar = r.vec(wl.len());
        let mut r0 = r.table(); let mut r1 = r.table();
        let bounds = if r.f() != 0.0 { Some((r.f(), r.f())) } else { None };
        let (groups, strong, flag, ha_only, sig) = &variants[vi];
        linked_clusters(wl, &gas, &ef[fib], &mask[fib], &lsf[fib], &stellar, &ids, &wlc, groups, strong, [&flag[0], &flag[1]], &[v0, v0 + dv],
                        [&mut r0, &mut r1], "_pek", *ha_only, bounds, *sig).unwrap();
        put_table(&mut o, &r0); put_table(&mut o, &r1);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
