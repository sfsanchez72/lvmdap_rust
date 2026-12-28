"""Replay of Claude's port of production_products.model_product_hdus (written bytes).

MODEL headers: the primary header of a real LVM SFrame turned into a 3-D MODEL header (NAXIS=3, BUNIT, COMMENT,
NAME<i>/CONTENT<i> for the DAP plane names, a stale NAME beyond the planes, a pre-existing PRODVER). Planes: real
fibre spectra (FLUX/SKY/LSF rows), float32 and float64; error from IVAR; mask from MASK. Profiles full and compact,
secondary accepted or not, without gas_model_second/forced, missing compact planes (ValueError), a repeated NAME
keyword (KeyError). The HDUList.writeto bytes are compared with the Rust HDUs serialized the same way."""
import io, re, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver
    from check_batch8_audit import frames
    from check_pek_helpers import text
    g = {}
    src = (Path(ref) / "lvmdap/production_products.py").read_text()
    exec(compile(src.replace("from lvmdap import __version__", "__version__ = '2.1.6'"), "production_products.py", "exec"), g)
    mph = g["model_product_hdus"]
    gen = np.random.default_rng(2312)
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd:
        base = hd[0].header.copy(); flux = hd["FLUX"].data[:12]; ivar = hd["IVAR"].data[:12]; mask = hd["MASK"].data[:12] != 0
        sky = hd["SKY"].data[:12] if "SKY" in hd else flux[::-1]; lsf = hd["LSF"].data[:12]
    allnames = ["org_spec", "model_spec", "mod_joint_spec", "gas_model_NP", "gas_model_PEK", "gas_model_best", "gas_model_second", "gas_model_forced", "res", "abc"]
    stream, want, n = [], [], 0
    variants = [(allnames, "full", True), (allnames, "compact", True), (allnames, "compact", False),
                (allnames[:6], "compact", True), (allnames[:6], "full", False), (["org_spec", "gas_model_best"], "compact", True),
                (allnames, "dupe", True)]
    for k, (names, prof, acc) in enumerate(variants):
        dt = np.float32 if k % 2 == 0 else np.float64
        planes = [flux, sky, flux - sky, lsf * 0.1, lsf * 0.2, lsf * 0.3, np.where(gen.random(flux.shape) < 0.1, lsf, 0), lsf * 0.05, flux * 0.5, flux * 0.25]
        data = np.array(planes[: len(names)], dtype=dt)
        h = fits.Header()
        for c in base.cards:
            if c.keyword not in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND"): h.append(c)
        h.insert(0, ("SIMPLE", True)); h.insert(1, ("BITPIX", -32)); h.insert(2, ("NAXIS", 3))
        h.insert(3, ("NAXIS1", data.shape[2])); h.insert(4, ("NAXIS2", data.shape[1])); h.insert(5, ("NAXIS3", data.shape[0]))
        h["BUNIT"] = ("10**(-17) erg/s/cm**2/Angstrom", "flux unit")
        for i, nm in enumerate(names): h[f"NAME{i}"] = nm; h[f"CONTENT{i}"] = (f"plane {nm}", "old")
        h[f"NAME{len(names) + 3}"] = "stale"; h["PRODVER"] = "2.0"; h["COMMENT"] = "MODEL planes"
        if prof == "dupe": h.append(("NAME1", "again")); prof = "full"
        err = np.where(ivar > 0, 1 / np.sqrt(np.abs(ivar) + 1e-30), np.nan).astype(np.float32)
        try:
            hl = mph(data, h, err, mask, prof, secondary_accepted=acc)
            bio = io.BytesIO(); hl.writeto(bio); b = bio.getvalue(); want += [0.0, len(b), *b]
        except (ValueError, KeyError) as e:
            b = f"{type(e).__name__}: {e}".encode() if isinstance(e, ValueError) else f"KeyError: {e}".encode(); want += [1.0, len(b), *b]
        hs = h.tostring().encode()
        stream += [len(hs), *hs] + text(prof) + [float(acc), float(dt is np.float32), *data.shape, *data.astype(float).ravel(),
                   *err.shape, *err.astype(float).ravel(), *mask.astype(float).ravel()]
        n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        k = np.flatnonzero(got[: min(got.size, want.size)] != want[: min(got.size, want.size)])
        print("mismatch", got.size, want.size, k[:3], bytes(got[k[0] - 60:k[0] + 40].astype(np.uint8)) if k.size else "", bytes(want[k[0] - 60:k[0] + 40].astype(np.uint8)) if k.size else ""); sys.exit(1)
    print(f"production_products: model_product_hdus {n} calls on real spectra: written bytes identical ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::production_products::*; use lvmdap_rs::pyfits::{Card, Header, Image, Pixels}; use lvmdap_rs::fits_table::hdu_bytes; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let take = |i: &mut usize, n: usize| -> Vec<f64> { let s = v[*i..*i + n].to_vec(); *i += n; s };
    while i < v.len() {
        let n = take(&mut i, 1)[0] as usize; let hs = String::from_utf8(take(&mut i, n).iter().map(|&x| x as u8).collect()).unwrap();
        let mut h = Header::default();
        for k in 0..hs.len() / 80 { let img = &hs[k * 80..k * 80 + 80]; if img.starts_with("END") && img[3..].trim().is_empty() { break; } h.cards.push(Card::parse(img).unwrap()); }
        let pn = take(&mut i, 1)[0] as usize; let prof = String::from_utf8(take(&mut i, pn).iter().map(|&x| x as u8).collect()).unwrap();
        let acc = take(&mut i, 1)[0] != 0.0; let f32m = take(&mut i, 1)[0] != 0.0;
        let s = take(&mut i, 3); let shape: Vec<usize> = s.iter().map(|&x| x as usize).collect();
        let d = take(&mut i, shape.iter().product());
        let data = Image { shape: shape.clone(), pixels: if f32m { Pixels::F32(d.iter().map(|&x| x as f32).collect()) } else { Pixels::F64(d) } };
        let es = take(&mut i, 2); let eshape: Vec<usize> = es.iter().map(|&x| x as usize).collect();
        let e = take(&mut i, eshape.iter().product());
        let err = Image { shape: eshape.clone(), pixels: Pixels::F32(e.iter().map(|&x| x as f32).collect()) };
        let m: Vec<bool> = take(&mut i, eshape.iter().product()).iter().map(|&x| x != 0.0).collect();
        match model_product_hdus(&data, &h, &err, &m, &prof, acc) {
            Ok(hdus) => { let mut bytes = Vec::new(); for (hh, dd) in &hdus { bytes.extend(hdu_bytes(hh, dd).unwrap()); }
                o.extend([0.0, bytes.len() as f64]); o.extend(bytes.iter().map(|&x| x as f64)); }
            Err(e) => { o.extend([1.0, e.len() as f64]); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
