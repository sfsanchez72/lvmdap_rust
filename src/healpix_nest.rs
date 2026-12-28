//! `gaia_velocity_lookup._ang2pix_nest` and `_pix2radec_nest` (exact replication of the NumPy code).
//!
//! Replicated details: `np.radians`/`np.degrees` constant multiplies, `np.mod` for floats (fmod with sign
//! correction, signed zero of the divisor), x86 float -> int64 casts (NaN and out-of-range give i64::MIN),
//! int64 arithmetic shifts / floor division / wrapping products, NumPy fancy indexing of the 12-entry face tables
//! (negative indices wrap, others raise IndexError), libm sin/sqrt/asin, and the
//! `int(round(np.log2(nside)))` errors of `_pix2radec_nest`.
use crate::local_candidates::{_compress_bits::_compress_bits, _xyf2nest::_xyf2nest};
use std::f64::consts::PI;

/// `np.mod(a, b)` for float64 (npy_divmod remainder).
fn np_mod(a: f64, b: f64) -> f64 {
    if b == 0.0 { return f64::NAN; }
    let m = a % b; // C fmod
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m + b } else { m }
    } else {
        0.0f64.copysign(b)
    }
}

/// NumPy `astype(np.int64)` on x86-64 (cvttsd2si): truncation, NaN/out-of-range -> i64::MIN.
fn to_i64(x: f64) -> i64 {
    if x.is_nan() || x >= 9.223372036854775807e18 || x < -9.223372036854775808e18 { i64::MIN } else { x as i64 }
}

fn np_max(a: f64, b: f64) -> f64 { if a.is_nan() || b.is_nan() { f64::NAN } else if a >= b { a } else { b } }

/// `_ang2pix_nest(nside, order, ra_deg, dec_deg)`.
pub fn ang2pix_nest(nside: i64, order: i64, ra_deg: &[f64], dec_deg: &[f64]) -> Vec<i64> {
    let n = ra_deg.len();
    let (mut ix, mut iy, mut face) = (vec![0i64; n], vec![0i64; n], vec![0i64; n]);
    let rad = PI / 180.0;
    let nsf = nside as f64;
    for k in 0..n {
        let z = (dec_deg[k] * rad).sin();
        let za = z.abs();
        let phi = np_mod(ra_deg[k] * rad, 2.0 * PI);
        let tt = np_mod(phi * (2.0 / PI), 4.0);
        if za <= 2.0 / 3.0 {
            let temp1 = nsf * (0.5 + tt);
            let temp2 = nsf * z * 0.75;
            let jp = to_i64((temp1 - temp2).floor());
            let jm = to_i64((temp1 + temp2).floor());
            let (ifp, ifm) = (jp >> order, jm >> order);
            face[k] = if ifp == ifm { (ifp & 3) + 4 } else if ifp < ifm { ifp & 3 } else { (ifm & 3) + 8 };
            ix[k] = jm & (nside.wrapping_sub(1));
            iy[k] = nside.wrapping_sub(jp & nside.wrapping_sub(1)).wrapping_sub(1);
        } else {
            let ntt = 3i64.min(to_i64(tt));
            let tp = tt - ntt as f64;
            let tmp = nsf * np_max(3.0 * (1.0 - za), 0.0).sqrt();
            let jp = to_i64(tp * tmp).min(nside - 1);
            let jm = to_i64((1.0 - tp) * tmp).min(nside - 1);
            let north = z >= 0.0;
            face[k] = if north { ntt } else { ntt + 8 };
            ix[k] = if north { nside - jm - 1 } else { jp };
            iy[k] = if north { nside - jp - 1 } else { jm };
        }
    }
    _xyf2nest(order, &ix, &iy, &face)
}

fn py_floordiv(a: i64, b: i64) -> i64 { let q = a.wrapping_div(b); if (a % b != 0) && ((a < 0) != (b < 0)) { q - 1 } else { q } }
fn py_mod(a: i64, b: i64) -> i64 { let r = a % b; if r != 0 && ((r < 0) != (b < 0)) { r + b } else { r } }

/// `_pix2radec_nest(nside, ipix)` -> (ra_deg, dec_deg). Err carries Python's exception text.
pub fn pix2radec_nest(nside: i64, ipix: &[i64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    // order = int(round(np.log2(nside))) (unused by the algorithm, but it raises for nside <= 0)
    let l = (nside as f64).log2();
    if l.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if l.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    let npface = nside.wrapping_mul(nside);
    if npface == 0 && !ipix.is_empty() { return Err("ZeroDivisionError: integer division by zero".into()); }
    const JRLL: [i64; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
    const JPLL: [i64; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];
    let nsf = nside as f64;
    let mut ra = Vec::with_capacity(ipix.len());
    let mut dec = Vec::with_capacity(ipix.len());
    for &pix in ipix {
        let face = py_floordiv(pix, npface);
        if !(-12..12).contains(&face) {
            return Err(format!("IndexError: index {face} is out of bounds for axis 0 with size 12"));
        }
        let fi = if face < 0 { (face + 12) as usize } else { face as usize };
        let p = py_mod(pix, npface);
        let ix = _compress_bits(&[p])[0];
        let iy = _compress_bits(&[((p as u64) >> 1) as i64])[0];
        let jr = (JRLL[fi].wrapping_mul(nside)).wrapping_sub(ix).wrapping_sub(iy).wrapping_sub(1);
        let (z, nr, kshift) = if jr < nside {
            let nr = jr;
            (1.0 - (nr.wrapping_mul(nr)) as f64 / (3.0 * nsf * nsf), nr, 0)
        } else if jr > 3 * nside {
            let nr = 4 * nside - jr;
            ((nr.wrapping_mul(nr)) as f64 / (3.0 * nsf * nsf) - 1.0, nr, 0)
        } else {
            ((2 * nside - jr) as f64 * (2.0 / (3.0 * nsf)), nside, (jr - nside) & 1)
        };
        let mut jp = py_floordiv(JPLL[fi].wrapping_mul(nr) + ix - iy + 1 + kshift, 2);
        if jp > 4 * nside { jp -= 4 * nside; }
        if jp < 1 { jp += 4 * nside; }
        let phi = (jp as f64 - (kshift + 1) as f64 * 0.5) * (PI / 2.0 / nr as f64);
        ra.push(np_mod(phi, 2.0 * PI) * (180.0 / PI));
        dec.push(z.asin() * (180.0 / PI));
    }
    Ok((ra, dec))
}
