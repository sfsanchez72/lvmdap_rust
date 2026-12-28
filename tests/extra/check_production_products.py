"""Replay of Claude's ports of production_products.stamp_product, compact_model_derived and
product_parameter_tables.

stamp_product: the primary headers of the real LVM SFrames (plus a header already holding PRODVER/OUTPROF),
compared as serialized header bytes. compact_model_derived: planes from real fibre spectra (FLUX as org_spec, SKY as
model_spec, LSF-derived and sparse planes as gas_model_best/second), float32 and float64, with and without the
secondary plane, and a missing plane (ValueError). product_parameter_tables: NP/PM/PEK/BEST(_SEC)(chunk) tables
with identifier columns and measurement columns named after the real emission-line catalogue (flux_, e_flux_,
vel_, disp_, EW_, sigma_kms_, X_sq_, RMS_, vel_w_, *_seq/_raw), values from real spectra; >999 columns (chunking),
no identifiers, empty secondary tables, PT_MAP/RSP/COEFFS/other tables, duplicate output keys; both profiles.
Output names, order, column names and values compared exactly."""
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
    from check_pek_helpers import enc_table, text
    g = {"np": np, "re": re, "fits": fits, "Table": Table, "__version__": "2.1.6"}
    src = (Path(ref) / "lvmdap/production_products.py").read_text()
    assert src.count("from lvmdap import __version__") == 1
    exec(compile(src.replace("from lvmdap import __version__", "__version__ = '2.1.6'"), "production_products.py", "exec"), g)
    reference(ref, "lvmdap/dap_tools.py", {"read_tab_EL"}, g)
    gen = np.random.default_rng(2312)
    fr = list(map(str, frames(root)))
    stream, want = [], []
    # stamp_product
    heads = [fits.getheader(f) for f in fr]
    h2 = heads[0].copy(); h2["PRODVER"] = ("2.0", "old"); h2["OUTPROF"] = "full"; heads.append(h2)
    for h in heads:
        for prof in ("full", "compact"):
            s = h.tostring().encode(); stream += [0, len(s), *s] + text(prof)
            hh = h.copy(); g["stamp_product"](hh, prof); o = hh.tostring().encode(); want += [len(o), *o]
    # compact_model_derived
    for f in fr:
        with fits.open(f) as hd:
            flux, lsf = hd["FLUX"].data, hd["LSF"].data
            sky = hd["SKY"].data if "SKY" in hd else flux[::-1]
            for r in gen.choice(len(flux), 4, replace=False):
                for dt in (np.float32, np.float64):
                    sec = np.where(gen.random(flux.shape[1]) < 0.1, lsf[r], 0).astype(dt)
                    planes = {"org_spec": flux[r].astype(dt), "model_spec": sky[r].astype(dt), "gas_model_best": (lsf[r] * 0.3).astype(dt)}
                    for variant in range(3):
                        p = dict(planes)
                        if variant == 1: p["gas_model_second"] = sec
                        if variant == 2: p.pop("model_spec")
                        names = list(p); data = np.array([p[n] for n in names])
                        stream += [1, float(dt is np.float32), len(names), data.shape[1]] + sum((text(n) for n in names), []) + list(data.astype(float).ravel())
                        try:
                            out = g["compact_model_derived"](data, names)
                            assert all(o.dtype == dt for o in out)
                            want += [0.0] + [float(x) for o in out for x in o]
                        except ValueError as e:
                            b = f"ValueError: {e}".encode(); want += [1.0, len(b), *b]
    # product_parameter_tables
    cat = g["read_tab_EL"](str(Path(ref) / "_legacy/emission_lines_long_list.LVM"))
    lines = [f"{l['id']}_{float(l['wl']):.2f}" for l in cat]
    with fits.open(fr[0]) as hd: vals = np.asarray(hd["FLUX"].data[:50], float)
    def table(nrows, ids, ncols, kinds):
        t = Table()
        for i in ids: t[i] = np.arange(nrows) + (0 if i != "ID" else 1000)
        names = []
        for k in kinds:
            for l in lines: names.append(f"{k}_{l}" if not k.endswith("_sec") else f"{k[:-4]}_{l}_sec")
        names += ["X_sq_NP", "RMS_NP", "vel_w_Ha", "e_vel_w_Ha", "flux_Ha_seq", "flux_Ha_raw", "chi2", "best_method_Ha", "valid_Ha", "fbound_Ha"]
        names = names[:ncols]
        for j, n in enumerate(names): t[n] = vals[: nrows, j % vals.shape[1]] if nrows else np.zeros(0)
        return t
    sets = []
    for prof in ("full", "compact"):
        tabs = [("NP_ELINES_B", table(5, ["id", "id_fib"], 40, ["flux", "e_flux", "vel"])),
                ("PM_ELINES_R", table(5, ["id"], 30, ["flux", "disp"])),
                ("PEK_ELINES_I_SEC", table(0, ["id", "fiberid"], 20, ["flux_sec", "EW_sec"])),
                ("BEST_ELINES_B_SEC2", table(4, ["id"], 25, ["sigma_kms_sec", "flux_sec"])),
                ("BEST_ELINES_B", table(6, ["id", "ID"], 2100, ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW", "sigma_kms", "e_sigma_kms", "RMS", "X_sq"])),
                ("NP_ELINES_R2", table(3, [], 12, ["flux", "vel_w"])),
                ("NP_ELINES_I", table(3, [], 0, [])),
                ("PT_MAP", table(3, ["id"], 3, ["flux"])), ("RSP", table(2, [], 2, ["flux"])), ("INFO", table(1, ["id"], 2, ["flux"])),
                ("NP_ELINES_B1", table(2, ["id"], 3, ["flux"]))]
        sets.append((tabs, prof))
    for tabs, prof in sets:
        stream += [2, len(tabs)] + text(prof)
        for n, t in tabs: stream += text(n) + enc_table(t)
        res = g["product_parameter_tables"](dict(tabs), prof)
        want += [len(res)]
        for n, t in res.items(): want += text(n) + enc_table(t)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw[:5]); sys.exit(1)
    print(f"production_products: stamp_product {2 * len(heads)} real headers, compact_model_derived on real spectra, "
          f"product_parameter_tables 2 profiles x 11 tables: {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::production_products::*; use lvmdap_rs::strong_priority::*; use lvmdap_rs::pyfits::{Card, Header}; use std::io::{Read, Write};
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
        let code = match &c.data { MData::F64(_) => 0.0, MData::F32(_) => 1.0, MData::I64(_) => 2.0, MData::Bool(_) => 3.0, MData::Str(_) => 4.0 };
        o.push(code);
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
        match r.n() {
            0 => {
                let n = r.n(); let bytes: Vec<u8> = r.vec(n).iter().map(|&x| x as u8).collect(); let prof = r.s();
                let s = String::from_utf8(bytes).unwrap();
                let mut h = Header::default();
                for k in 0..s.len() / 80 { let img = &s[k * 80..k * 80 + 80]; if img.starts_with("END") && img[3..].trim().is_empty() { break; } h.cards.push(Card::parse(img).unwrap()); }
                stamp_product(&mut h, &prof).unwrap();
                text(&mut o, &h.tostring().unwrap());
            }
            1 => {
                let f32m = r.f() != 0.0; let np_ = r.n(); let m = r.n();
                let names: Vec<String> = (0..np_).map(|_| r.s()).collect();
                let data: Vec<Vec<f64>> = (0..np_).map(|_| r.vec(m)).collect();
                let res = if f32m {
                    let d: Vec<Vec<f32>> = data.iter().map(|p| p.iter().map(|&x| x as f32).collect()).collect();
                    compact_model_derived(&d, &names).map(|(a, b, c)| [a, b, c].iter().flat_map(|p| p.iter().map(|&x| x as f64).collect::<Vec<_>>()).collect::<Vec<f64>>())
                } else { compact_model_derived(&data, &names).map(|(a, b, c)| [a, b, c].concat()) };
                match res { Ok(x) => { o.push(0.0); o.extend(x); } Err(e) => { o.push(1.0); text(&mut o, &e); } }
            }
            _ => {
                let nt = r.n(); let prof = r.s();
                let tabs: Vec<(String, MTable)> = (0..nt).map(|_| { let n = r.s(); let t = r.table(); (n, t) }).collect();
                let res = product_parameter_tables(&tabs, &prof).unwrap();
                o.push(res.len() as f64);
                for (n, t) in &res { text(&mut o, n); enc(&mut o, t); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
