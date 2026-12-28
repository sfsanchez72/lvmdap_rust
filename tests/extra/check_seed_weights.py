"""Replay of Claude's port of spatial_gas_seed.integrated_seed_weights.

Catalogues: the pinned _legacy emission-line lists read with the real dap_tools.read_tab_EL (U64 id, float32 wl),
as dap.py does. Tables: one-row best tables with float32 or float64 flux_/e_flux_<id>_<wl>_best columns: random
positive fluxes, masked, NaN, negative and zero entries, entries exactly at the S/N threshold (float32 promotion of
sn_cut * error), missing columns, absent or masked Halpha. Also None and two-row tables. Several S/N cuts and
redshift windows. Weights compared exactly in dict order."""
import re, sys
from pathlib import Path
import numpy as np
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    from check_pek_helpers import enc_table, text
    g = {"np": np, "re": re, "Table": Table}
    reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL"}, g)
    reference(ref, "lvmdap/spatial_gas_seed.py", {"_separate_from_halpha", "integrated_seed_weights"}, g)
    isw = g["integrated_seed_weights"]
    cats = []
    for name in ("emission_lines_long_list.LVM", "emission_lines_strong.LVM", "emission_lines_long_list_OII.LVM",
                 "emission_lines_long_list_261119.LVM", "emission_lines_strong_261119.LVM"):
        try: cats.append(g["read_tab_EL"](str(Path(ref) / "_legacy" / name)))
        except ValueError as e: print(f"{name}: read_tab_EL refuses ({str(e).splitlines()[-1]})")
    gen = np.random.default_rng(2312)
    stream, want, n = [], [], 0
    for cat in cats:
        ids = [f"{l['id']}_{float(l['wl']):.2f}" for l in cat]
        halpha = 6562.85 if any(i.startswith("Halpha_6562.85") for i in ids) else float(cat["wl"][len(cat) // 2])
        for trial in range(30):
            dt = np.float32 if trial % 2 == 0 else np.float64
            sn_cut = float(gen.choice([0.0, 1.0, 3.0, 2.7]))
            zmin, zmax = sorted(gen.uniform(-0.001, 0.005, 2))
            t = Table()
            for k, i in enumerate(ids):
                if gen.random() < 0.1: continue
                e = gen.uniform(0.1, 5.0, 1).astype(dt)
                f = (gen.lognormal(1, 1.5, 1) * gen.choice([1, 1, 1, -1])).astype(dt)
                if gen.random() < 0.15: f = (dt(sn_cut) * e).astype(dt) if dt is np.float32 else np.array([sn_cut * float(e[0])], dt)
                if gen.random() < 0.05: f[:] = np.nan
                if gen.random() < 0.05: e[:] = 0
                fm = gen.random() < 0.08
                t[f"flux_{i}_best"] = MaskedColumn(f, mask=[fm]) if trial % 3 else f
                t[f"e_flux_{i}_best"] = e
            if trial == 7: t = None
            if trial == 9: t = Table(t[0:1].as_array().repeat(2))
            w = isw(t, cat, halpha, sn_cut, zmin, zmax)
            stream += [0.0 if t is None else 1.0] + ([] if t is None else enc_table(t))
            stream += [len(cat)] + sum((text(str(l["id"])) + [float(l["wl"])] for l in cat), [])
            stream += [halpha, sn_cut, zmin, zmax]
            want += [len(w)] + sum((text(k) + [v] for k, v in w.items()), [])
            n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"spatial_gas_seed: integrated_seed_weights {n} calls on {len(cats)} real catalogues: {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::spatial_gas_seed::*; use lvmdap_rs::strong_priority::*; use std::io::{Read, Write};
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
        let t = if r.f() != 0.0 { Some(r.table()) } else { None };
        let nc = r.n(); let cat: Vec<(String, f64)> = (0..nc).map(|_| { let s = r.s(); let w = r.f(); (s, w) }).collect();
        let (h, sn, z0, z1) = (r.f(), r.f(), r.f(), r.f());
        let w = integrated_seed_weights(t.as_ref(), &cat, h, sn, z0, z1).unwrap();
        o.push(w.len() as f64); for (k, x) in w { text(&mut o, &k); o.push(x); }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
