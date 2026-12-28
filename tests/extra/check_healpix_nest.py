"""Replay of Claude's ports of gaia_velocity_lookup._ang2pix_nest and _pix2radec_nest.

Real SLITMAP fibre positions of the binned SFrames at nside = 2**order (order 0..20), round trips through
_pix2radec_nest, random valid pixel ids per resolution, edge angles (poles, ra = 0/360/-0/negative, dec = +-0,
polar-cap boundary z = 2/3) and NaN inputs; _pix2radec_nest error paths (nside 0/negative, ids outside the 12 faces,
negative ids that wrap the face tables). Outputs and error classes compared bit for bit."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/gaia_velocity_lookup.py", {"_spread_bits", "_compress_bits", "_xyf2nest", "_ang2pix_nest", "_pix2radec_nest"}, g)
    gen = np.random.default_rng(2232)
    pos = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            pos.append((np.asarray(h["SLITMAP"].data["ra"], float), np.asarray(h["SLITMAP"].data["dec"], float)))
    zb = np.degrees(np.arcsin(2.0 / 3.0))
    edge_ra = np.array([0.0, -0.0, 360.0, -15.0, 359.9999999, 720.5, 90.0, 180.0, 270.0, 45.0, 0.0, 10.0, np.nan, 5.0])
    edge_dec = np.array([90.0, -90.0, 0.0, -0.0, zb, -zb, np.nextafter(zb, 0), 89.999, -89.999, 41.8, np.nan, 0.0, 0.0, -60.0])
    stream, want, counts = [], [], dict(ang=0, pix=0, errors=0)
    for order in range(0, 21):
        nside = 2 ** order
        sets = [p for p in pos] + [(edge_ra, edge_dec), (gen.uniform(-30, 400, 50), np.degrees(np.arcsin(gen.uniform(-1, 1, 50))))]
        for ra, dec in sets:
            with np.errstate(all="ignore"):
                pix = g["_ang2pix_nest"](nside, order, ra, dec)
            stream += [1, nside, order, ra.size, *ra, *dec]; want += list(pix.astype(float)); counts["ang"] += 1
            ok = pix[(pix >= 0) & (pix < 12 * nside * nside)]
            for ids in (ok, gen.integers(0, 12 * nside * nside, 40)):
                r = g["_pix2radec_nest"](nside, ids)
                stream += [2, nside, ids.size, *ids.astype(float)]; want += [1.0, *r[0], *r[1]]; counts["pix"] += 1
    for nside, ids in ((0, np.array([1])), (-4, np.array([3])), (4, np.array([12 * 16 + 5])), (4, np.array([-3, -20])), (4, np.array([-16 * 13])), (8, np.array([], int))):
        try:
            with np.errstate(all="ignore"):
                r = g["_pix2radec_nest"](nside, ids)
            res = [1.0, *r[0], *r[1]]
        except (ValueError, OverflowError, IndexError, ZeroDivisionError) as ex:
            res = [{"ValueError": -1.0, "OverflowError": -2.0, "IndexError": -3.0, "ZeroDivisionError": -4.0}[type(ex).__name__]]
            counts["errors"] += 1
        stream += [2, nside, ids.size, *ids.astype(float)]; want += res; counts["pix"] += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    bad = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)) if got.size == want.size else None
    if bad is None or bad.any():
        j = None if bad is None else np.flatnonzero(bad)[:5]
        print("mismatch", got.size, want.size, j, None if j is None else (want[j], got[j])); sys.exit(1)
    print(f"_ang2pix_nest ({counts['ang']} calls) and _pix2radec_nest ({counts['pix']} calls, {counts['errors']} errors) on real "
          f"SLITMAP positions, orders 0-20, matched bit-exactly ({want.size} values)")


DRIVER = r"""
use lvmdap_rs::healpix_nest::{ang2pix_nest, pix2radec_nest}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let kind = v[i] as i32; i += 1;
        if kind == 1 {
            let (ns, ord, n) = (v[i] as i64, v[i + 1] as i64, v[i + 2] as usize); i += 3;
            let ra = v[i..i + n].to_vec(); i += n; let dec = v[i..i + n].to_vec(); i += n;
            o.extend(ang2pix_nest(ns, ord, &ra, &dec).iter().map(|x| *x as f64));
        } else {
            let (ns, n) = (v[i] as i64, v[i + 1] as usize); i += 2;
            let ids: Vec<i64> = v[i..i + n].iter().map(|x| *x as i64).collect(); i += n;
            match pix2radec_nest(ns, &ids) {
                Ok((r, d)) => { o.push(1.0); o.extend(r); o.extend(d); }
                Err(e) => o.push(if e.starts_with("ValueError") { -1.0 } else if e.starts_with("OverflowError") { -2.0 } else if e.starts_with("IndexError") { -3.0 } else { -4.0 }),
            }
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
