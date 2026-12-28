//! pyFIT3D emission-line fitting primitives (LVM-DAP 2.1.6 `pyFIT3D/common/stats.py`, `pyFIT3D/modelling/gas.py`):
//! `pdl_stats`, `calc_chi_sq`, `_eline_model`, `_voigt_model`, `_poly1d_model`.
use crate::npcompat::{np_median, np_sum};
use crate::redshift::np_scalar_pow;

pub const C_FIT3D: f64 = 299792.458; // pyFIT3D.common.constants.__c__

/// `pdl_stats(x, ddof=1)` -> [mean, pRMS, median, min, max, adev, RMS] (NaN when nothing is finite).
pub fn pdl_stats(x: &[f64]) -> [f64; 7] {
    let v: Vec<f64> = x.iter().copied().filter(|a| a.is_finite()).collect();
    if v.is_empty() {
        return [f64::NAN; 7];
    }
    let n = v.len() as f64;
    let np_ = (v.len() as i64 - 1) as f64;
    let mean = np_sum(&v) / n;
    let d: Vec<f64> = v.iter().map(|a| a - mean).collect();
    let sq: Vec<f64> = d.iter().map(|a| a * a).collect();
    let sdd = np_sum(&sq);
    let rms = (sdd / n).sqrt();
    let prms = (sdd / np_).sqrt();
    let median = np_median(&v);
    let mn = v.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ab: Vec<f64> = d.iter().map(|a| a.abs()).collect();
    let adev = np_sum(&ab) / n;
    [mean, prms, median, mn, mx, adev, rms]
}

/// `calc_chi_sq(f_obs, f_mod, ef_obs, ddof)` -> (chi_sq_red, N_obs).
pub fn calc_chi_sq(f_obs: &[f64], f_mod: &[f64], ef: &[f64], ddof: i64) -> (f64, i64) {
    let mut n_obs = 0i64;
    let chi2: Vec<f64> = (0..f_obs.len())
        .map(|i| {
            if ef[i] != 0.0 {
                n_obs += 1;
                let c = (f_obs[i] - f_mod[i]) / ef[i];
                c * c
            } else {
                0.0
            }
        })
        .collect();
    let s = np_sum(&chi2);
    let red = if n_obs - ddof > 0 { s / (n_obs - ddof) as f64 } else { s };
    (red, n_obs)
}

/// `_eline_model(parameters, wavelength, normed)`.
pub fn eline_model(p: &[f64], w: &[f64], normed: bool) -> Vec<f64> {
    let f = 1.0 + p[3] / C_FIT3D;
    let mu = p[0];
    let sigma = p[2];
    let peak = if normed { 1.0 } else { p[1] };
    if sigma != 0.0 {
        let c = mu * f;
        let norm = sigma * np_scalar_pow(2.0 * std::f64::consts::PI, 0.5);
        w.iter().map(|&x| { let t = (x - c) / sigma; peak * (-0.5 * (t * t)).exp() / norm }).collect()
    } else {
        vec![1.0; w.len()]
    }
}

/// NumPy complex128 division `(ar + i ai) / (br + i bi)` (Smith's algorithm, `nc_quot` loop of NumPy 2.3).
pub fn np_cdiv(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    let (bra, bia) = (br.abs(), bi.abs());
    if bra >= bia {
        if bra == 0.0 && bia == 0.0 {
            (ar / bra, ai / bra)
        } else {
            let rat = bi / br;
            let scl = 1.0 / (br + bi * rat);
            ((ar + ai * rat) * scl, (ai - ar * rat) * scl)
        }
    } else {
        let rat = br / bi;
        let scl = 1.0 / (bi + br * rat);
        ((ar * rat + ai) * scl, (ai * rat - ar) * scl)
    }
}

/// `astropy.modeling.functional_models.Voigt1D(x_0, amplitude_L, fwhm_L, fwhm_G)(x)` (astropy 7.2, method `wofz`) on a
/// fresh instance: `z = np.atleast_1d(2 * (x - x_0) + 1j * fwhm_L) * sqrt_ln2 / fwhm_G` with NumPy's complex128
/// multiply / Smith division, `_wrap_wofz` (a one-element `z` allclose to the class `_last_z = [0j]` returns the
/// class `_last_w = [0.0]`), then `w.real * sqrt_ln2pi / fwhm_G * fwhm_L * amplitude_L`.
pub fn voigt1d(x: &[f64], x_0: f64, amplitude_l: f64, fwhm_l: f64, fwhm_g: f64) -> Vec<f64> {
    let sqrt_ln2 = f64::from_bits(0x3feaa4499161cd47); // np.sqrt(np.log(2))
    let sqrt_ln2pi = f64::from_bits(0x3ff79c5282f43941); // np.sqrt(np.log(2) * np.pi)
    // 1j * fwhm_L: (0 + 1i) * (fwhm_L + 0i)
    let (c_re, c_im) = (0.0 * fwhm_l - 1.0 * 0.0, 0.0 * 0.0 + 1.0 * fwhm_l);
    let z: Vec<(f64, f64)> = x.iter().map(|&xi| {
        let d = 2.0 * (xi - x_0);
        let (re, im) = (d + c_re, 0.0 + c_im);
        let (re, im) = (re * sqrt_ln2 - im * 0.0, re * 0.0 + im * sqrt_ln2);
        np_cdiv(re, im, fwhm_g, 0.0)
    }).collect();
    let cached = z.len() == 1 && {
        let (dr, di) = (z[0].0 - 0.0, z[0].1 - 0.0);
        dr.hypot(di) <= 1.0e-15 + 1.0e-14 * 0.0
    };
    z.iter().map(|&(zr, zi)| {
        let w_re = if cached { 0.0 } else { crate::faddeeva::wofz(zr, zi).0 };
        w_re * sqrt_ln2pi / fwhm_g * fwhm_l * amplitude_l
    }).collect()
}

/// `_voigt_model(parameters, wavelength)` (gas.py): `Voigt1D(mu*f, peak, 2.355*sigma_L, 2.355*sigma_G)(wavelength)`
/// with `f = 1 + parameters[4] / __c__`, or ones when both widths are zero. A row shorter than five is the IndexError.
pub fn voigt_model(p: &[f64], w: &[f64]) -> Option<Vec<f64>> {
    let (mu, peak, sigma_l, sigma_g, vel) = (*p.first()?, *p.get(1)?, *p.get(2)?, *p.get(3)?, *p.get(4)?);
    let f = 1.0 + vel / C_FIT3D;
    if sigma_l != 0.0 || sigma_g != 0.0 {
        Some(voigt1d(w, mu * f, peak, 2.355 * sigma_l, 2.355 * sigma_g))
    } else {
        Some(vec![1.0; w.len()])
    }
}

/// `wavelength ** j` for a float64 array and a Python int: NumPy fast paths for 0, 1, 2; libm `pow` otherwise.
pub fn np_array_pow_int(w: &[f64], j: i64) -> Vec<f64> {
    match j {
        0 => vec![1.0; w.len()],
        1 => w.to_vec(),
        2 => w.iter().map(|x| x * x).collect(),
        _ => w.iter().map(|&x| np_scalar_pow(x, j as f64)).collect(),
    }
}

/// `_poly1d_model(parameters, wavelength)`.
pub fn poly1d_model(p: &[f64], w: &[f64]) -> Vec<f64> {
    let mut m = vec![0.0f64; w.len()];
    for (j, &pj) in p.iter().enumerate() {
        let wp = np_array_pow_int(w, j as i64);
        for (mi, x) in m.iter_mut().zip(&wp) {
            *mi += pj * x;
        }
    }
    m
}
