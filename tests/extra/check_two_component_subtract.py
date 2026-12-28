"""Replay of Claude's port of lvmdap.two_component.subtract_component on real LVM fibres.

BEST rows built from the real spectra (flux, vel, disp from the LSF, e_flux/e_vel/e_disp) for Halpha/[NII]/[SII]/
Hbeta/[OIII]; best_method PEK or GAU per line (mixed case), missing/NaN/zero/negative errors, a non-positive and a
NaN width, a duplicated [SII] line (rank-deficient PEK covariance -> diagonal fallback), a fibre with every pixel
flagged (no valid rows) and float32 BEST columns. Residual, propagated error and the QA counters bit for bit."""
import os, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
from check_step3_refine import enc_table, enc_s
import check_batch8_audit as B

C = 299792.458
IDS = ["Hbeta", "OIII", "NII", "Halpha", "NII", "SII", "SII", "SII"]
WL = [4861.36, 5006.84, 6548.05, 6562.85, 6583.45, 6716.44, 6730.82, 6730.82]


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import types
    from check_wls import reference
    from lvmdap.strong_priority import line_keys
    from lvmdap.component_scan import C_KMS
    g0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, g0)
    gd = {"np": np, "Table": Table, "eline": g0["eline"]}
    reference(ref, "lvmdap/dap_core.py", {"create_best_emission_model"}, gd)
    stub = types.ModuleType("lvmdap.dap_core"); stub.create_best_emission_model = gd["create_best_emission_model"]
    sys.modules["lvmdap.dap_core"] = stub
    gt = {"np": np, "C_KMS": C_KMS}
    reference(ref, "lvmdap/two_component.py", {"subtract_component"}, gt)
    T = types.SimpleNamespace(subtract_component=gt["subtract_component"])
    keys = line_keys(Table({"id": np.array(IDS), "wl": np.array(WL)}))
    variants = [
        dict(groups=[[0], [1], [2, 3, 4], [5, 6]], methods="PEK", dup=False),
        dict(groups=[[2, 3, 4], [5, 6]], methods="mixed", dup=False),
        dict(groups=[[0, 1], [2, 3, 4], [5, 6, 7]], methods="PEK", dup=True),
        dict(groups=[[3], [5, 6]], methods="gau", dup=False),
        dict(groups=[[2, 3, 4], [5, 6]], methods="pek", dup=False, f32=True),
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
        for qf, fib in enumerate([int(x) for x in order[:5]] + [int(order[50])]):
            bad = mask[fib].copy()
            if fi == 3 and qf == 5:
                bad[:] = True
            for vi, var in enumerate(variants):
                row = Table()
                for k, key in enumerate(keys[:8 if var["dup"] else 7]):
                    if k == 7:
                        key = keys[6]  # duplicated column names are impossible; reuse via the group index only
                        continue
                    cen = WL[k] * (1 + 10.0 / C); win = np.abs(wl - cen) < 4
                    flux = float(np.nansum(np.where(bad[win], 0, fl[fib][win])))
                    disp = float(np.interp(cen, wl, lsf[fib])) * 1.1
                    e3 = [abs(flux) * 0.05 + 1, 3.0 + qf, 0.1 * disp]
                    if (k + qf + vi) % 6 == 1: e3[1] = np.nan
                    if (k + qf) % 7 == 2: e3[2] = 0.0
                    if (k + vi) % 9 == 4: e3[0] = -1.0
                    if (k + qf + vi) % 13 == 6: disp = -0.5
                    if (k * 3 + qf + vi) % 17 == 8: disp = np.nan
                    dt = np.float32 if var.get("f32") else float
                    for field, val in (("flux", flux), ("vel", 10.0 + qf), ("disp", disp), ("e_flux", e3[0]), ("e_vel", e3[1]), ("e_disp", e3[2])):
                        row[f"{field}_{key}_best"] = np.array([val], dt)
                    m = var["methods"]
                    meth = {"mixed": ["PEK", "GAU", "pek"][k % 3], "gau": "GAU"}.get(m, m)
                    row[f"best_method_{key}_best"] = np.array([meth], dtype="U8")
                kk = list(keys) if var["dup"] else list(keys[:7])
                qa = {"lines_missing_errors": 0, "pek_diagonal_groups": 0}
                with np.errstate(all="ignore"):
                    r, e = T.subtract_component(wl, fl[fib], ef[fib], bad, row, kk, var["groups"], qa=qa)
                stream += [fi, fib, float(bad.all())] + enc_table(row) + [len(kk)] + sum((enc_s(k) for k in kk), [])
                stream += [len(var["groups"])] + sum(([len(g), *g] for g in var["groups"]), [])
                want += list(r) + list(e) + [qa["lines_missing_errors"], qa["pek_diagonal_groups"]]
                stats["calls"] = stats.get("calls", 0) + 1
                for q in qa: stats[q] = stats.get(q, 0) + qa[q]
    os.environ["FRAMES"] = "|".join(map(str, B.frames(root)))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: subtract_component {stats}: {want.size} values bit-exact")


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
    let mut r = R { v, i: 0 }; let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let fi = r.n(); let fib = r.n(); let allbad = r.f() != 0.0;
        let row = r.table();
        let nk = r.n(); let keys: Vec<String> = (0..nk).map(|_| r.s()).collect();
        let ng = r.n(); let groups: Vec<Vec<usize>> = (0..ng).map(|_| { let k = r.n(); (0..k).map(|_| r.n()).collect() }).collect();
        let (wl, fl, ef, mask) = &data[fi];
        let bad: Vec<bool> = if allbad { vec![true; wl.len()] } else { mask[fib].clone() };
        let mut qa = SubtractQa::default();
        let (res, err) = subtract_component(wl, &fl[fib], &ef[fib], &bad, &row, &keys, &groups, Some(&mut qa)).unwrap();
        o.extend(&res); o.extend(&err); o.push(qa.lines_missing_errors as f64); o.push(qa.pek_diagonal_groups as f64);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
