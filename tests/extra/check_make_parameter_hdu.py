"""Replay of Claude's port of cube_io._make_parameter_hdu.

The celestial header comes from WCS(...).celestial.to_header(relax=True) for a TAN cube header centred on a real
LVM pointing. Parameter tables use real SFrame flux values and real SLITMAP text and ids. Cases:
- a spaxel table with masked int, text, bool, float32 and unit columns and a duplicated pixel;
- COEFFS with unsorted repeated templates, excluded id columns, masked values and text coded per template;
- empty and None tables, and COEFFS with only excluded columns;
- the KeyError, length ValueError, duplicate-pair ValueError and out-of-range ValueError paths.
The ImageHDU written bytes, PLANE_INDEX rows, CATEGORIES rows and error texts are compared."""
import io, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
from astropy.wcs import WCS
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import enc_table, text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "fits": fits}
    reference(ref, "lvmdap/cube_io.py", {"_numeric_and_code", "_make_parameter_hdu"}, g)
    mph = g["_make_parameter_hdu"]
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd:
        h0 = hd[0].header; slit = hd["SLITMAP"].data; flux = np.asarray(hd["FLUX"].data[:60, 2000:2040], float)
    ra0 = float(h0.get("POSCIRA", h0.get("TESCIRA", 150.0))); de0 = float(h0.get("POSCIDE", h0.get("TESCIDE", 2.0)))
    ch = fits.Header({"NAXIS": 3, "NAXIS1": 9, "NAXIS2": 7, "NAXIS3": 10, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra0, "CRVAL2": de0,
                      "CRPIX1": 5.0, "CRPIX2": 4.0, "CDELT1": -0.000277777, "CDELT2": 0.000277777, "CUNIT1": "deg", "CUNIT2": "deg", "CTYPE3": "WAVE",
                      "CRVAL3": 3600.0, "CDELT3": 0.5, "CRPIX3": 1.0, "CUNIT3": "Angstrom"})
    celestial = WCS(ch).celestial.to_header(relax=True)
    nx, ny = 9, 7
    gen = np.random.default_rng(468)
    n = 30
    xpix = gen.integers(0, nx, n); ypix = gen.integers(0, ny, n); xpix[7], ypix[7] = xpix[3], ypix[3]
    fib = np.asarray(slit["fiberid"][:n]); tt = np.asarray(slit["targettype"][:n]).astype(str)
    t1 = Table({"id": np.array([f"6109.{v}" for v in fib]), "flux": flux[:n, 0], "e_flux": flux[:n, 1].astype(np.float32),
                "n": MaskedColumn(gen.integers(0, 5, n), mask=gen.random(n) < 0.3), "kind": MaskedColumn(tt, mask=gen.random(n) < 0.2), "ok": gen.random(n) < 0.5})
    t1["flux"].unit = "1e-17 erg/s/cm2"; t1["e_flux"].unit = "km/s"
    m = 40
    tc = Table({"id": np.array([f"6109.{v}" for v in np.asarray(slit["fiberid"][:m])]), "id_fib": np.concatenate([gen.permutation(n)[:20], gen.permutation(n)[:20]]),
                "rsp": np.concatenate([np.full(20, 7), gen.choice([2, 4], 20)]), "coeff": flux[:m, 5], "norm": MaskedColumn(flux[:m, 6], mask=gen.random(m) < 0.2),
                "lab": np.asarray(slit["telescope"][:m]).astype(str), "fiberid": np.arange(m)})
    tc["coeff"].unit = "1e-16"
    # make template (2|4) fiber ids unique inside each template
    for t in (2, 4):
        sel = np.flatnonzero(tc["rsp"] == t); tc["id_fib"][sel] = gen.permutation(n)[: len(sel)]
    dup = tc.copy(); dup["id_fib"][1] = dup["id_fib"][0]
    oor = tc.copy(); oor["id_fib"][5] = n
    cases = [("NP_ELINES_B_1_C01", t1, xpix, ypix, False), ("COEFFS", tc, xpix, ypix, True), ("PT", t1[:0], xpix, ypix, False), ("PT", None, xpix, ypix, False),
             ("COEFFS", tc[["id_fib", "rsp", "id", "fiberid"]], xpix, ypix, True), ("COEFFS", tc[["id_fib", "coeff"]], xpix, ypix, True),
             ("INFO", t1, xpix[:-1], ypix[:-1], False), ("COEFFS", dup, xpix, ypix, True), ("COEFFS", oor, xpix, ypix, True), ("pt_lower", t1, xpix, ypix, False)]
    cel = "".join(c.image for c in celestial.cards).encode()
    stream, want = [len(cel), *cel], []
    kinds = []
    for name, tab, xp, yp, co in cases:
        stream += text(name) + [float(tab is not None)]
        if tab is not None:
            stream += enc_table(tab) + [len(tab.colnames)]
            for c in tab.colnames: stream += text("" if tab[c].unit is None else str(tab[c].unit)) + [float(tab[c].unit is not None)]
        stream += [len(xp), *xp, *yp, float(co)]
        try:
            hdu, cat, cats = mph(name, tab, xp, yp, nx, ny, celestial, coeffs=co)
            kinds.append('none' if hdu is None else f'hdu{len(cat)}')
            if hdu is None: want += [0]
            else:
                b = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(b); raw = b.getvalue()[2880:]; want += [1, len(raw), *raw]
            want += [len(cat)]
            for r in cat: want += text(r[0]) + [r[1]] + text(r[2]) + text(r[3]) + text(r[4])
            want += [len(cats)]
            for r in cats: want += text(r[0]) + [r[1], r[2]] + text(r[3])
        except Exception as e:
            kinds.append(type(e).__name__); want += [2] + text(f"{type(e).__name__}: {e}")
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        k = np.flatnonzero(got[: min(got.size, want.size)] != want[: min(got.size, want.size)])
        print("mismatch", got.size, want.size, k[:5], bytes(got[max(0, k[0] - 100):k[0] + 60].astype(np.uint8)) if k.size else "",
              bytes(want[max(0, k[0] - 100):k[0] + 60].astype(np.uint8)) if k.size else ""); sys.exit(1)
    print(f"cube_io: _make_parameter_hdu {len(cases)} cases (maps, COEFFS, empty, error paths): ImageHDU written bytes, PLANE_INDEX and CATEGORIES identical; outcomes {kinds}")


DRIVER = r"""
use lvmdap_rs::cube_io::make_parameter_hdu; use lvmdap_rs::strong_priority::*; use lvmdap_rs::pyfits::{Card, Header}; use lvmdap_rs::fits_table::hdu_bytes; use std::io::{Read, Write};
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
    let mut r = R { v: b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect(), i: 0 };
    let cel = r.s(); let celestial = Header { cards: (0..cel.len() / 80).map(|i| Card::parse(&cel[i * 80..(i + 1) * 80]).unwrap()).collect() };
    let mut o: Vec<f64> = Vec::new();
    while r.i < r.v.len() {
        let name = r.s();
        let (tab, units) = if r.f() != 0.0 {
            let t = r.table(); let nc = r.n(); let u: Vec<Option<String>> = (0..nc).map(|_| { let s = r.s(); if r.f() != 0.0 { Some(s) } else { None } }).collect(); (Some(t), u)
        } else { (None, vec![]) };
        let k = r.n(); let xp: Vec<i64> = r.vec(k).iter().map(|&x| x as i64).collect(); let yp: Vec<i64> = r.vec(k).iter().map(|&x| x as i64).collect();
        let co = r.f() != 0.0;
        match make_parameter_hdu(&name, tab.as_ref(), &units, &xp, &yp, 9, 7, &celestial, co) {
            Ok((hdu, cat, cats)) => {
                match hdu { None => o.push(0.0), Some((h, d)) => { let raw = hdu_bytes(&h, &d).unwrap(); o.push(1.0); o.push(raw.len() as f64); o.extend(raw.iter().map(|&x| x as f64)); } }
                o.push(cat.len() as f64);
                for c in &cat { text(&mut o, &c.0); o.push(c.1 as f64); text(&mut o, &c.2); text(&mut o, &c.3); text(&mut o, c.4); }
                o.push(cats.len() as f64);
                for c in &cats { text(&mut o, &c.0); o.push(c.1 as f64); o.push(c.2 as f64); text(&mut o, &c.3); }
            }
            Err(e) => { o.push(2.0); text(&mut o, &e); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
