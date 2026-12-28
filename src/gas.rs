//! Width constraints, aperture checks and lower-bounded linear fits.
use crate::{spectra::median, C};
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use std::f64::consts::PI;

pub fn gas_sigma_max_observed(center: f64, inst: f64, max_kms: f64, gas: Option<f64>) -> f64 {
    let x = (inst.powi(2) + (center * max_kms / C).powi(2)).sqrt();
    if x.is_nan() {
        x
    } else {
        gas.filter(|a| a.is_finite()).map_or(x, |v| x.max(v))
    }
}
pub fn gas_sigma_max_intrinsic_kms(center: f64, inst: f64, max_kms: f64, gas: Option<f64>) -> f64 {
    let v = gas_sigma_max_observed(center, inst, max_kms, gas).powi(2) - inst.powi(2);
    if v.is_nan() {
        return v;
    }
    C * v.max(0.).sqrt() / center
}
pub fn blend_groups(centers: &[f64], inst: &[f64], resolution: f64) -> Vec<Vec<usize>> {
    assert_eq!(centers.len(), inst.len());
    // np.argsort(centers) (default kind, float64): NumPy 2.3.5 AVX2 tie order, NaN last (D8)
    let order: Vec<usize> = crate::np_argsort::np_argsort_f64(centers);
    let mut groups: Vec<Vec<usize>> = vec![];
    for i in order {
        if let Some(g) = groups.last_mut() {
            if centers[i] - centers[g[g.len() - 1]] <= resolution * 2.354 * inst[i] {
                g.push(i);
                continue;
            }
        }
        groups.push(vec![i]);
    }
    groups
}
pub fn group_window(wave: &[f64], lines: &[(f64, f64)], scale: f64) -> Vec<bool> {
    wave.iter()
        .map(|w| lines.iter().any(|(c, s)| (w - c).abs() <= scale * s))
        .collect()
}
pub fn gradient(w: &[f64], i: usize) -> f64 {
    let a = i.saturating_sub(1);
    let b = (i + 1).min(w.len() - 1);
    (w[b] - w[a]) / (b - a) as f64
}
/// Returns aperture_flux and aperture_error, using their independent validity masks.
pub fn aperture(w: &[f64], f: &[f64], e: &[f64], bad: &[bool], window: &[bool]) -> (f64, f64) {
    let mut sum = None;
    let mut variance = None;
    for i in 0..w.len() {
        if window[i] && !bad[i] {
            let d = gradient(w, i);
            if f[i].is_finite() {
                *sum.get_or_insert(0.) += d * f[i]
            }
            if e[i].is_finite() && e[i] > 0. {
                *variance.get_or_insert(0.) += (e[i] * d).powi(2)
            }
        }
    }
    (sum.unwrap_or(f64::NAN), variance.unwrap_or(f64::NAN).sqrt())
}
#[derive(Clone, Copy)]
pub struct Line {
    pub center: f64,
    pub width: f64,
    pub flux: f64,
    pub error: f64,
    pub cap: f64,
}
impl Line {
    fn valid(&self) -> bool {
        [self.center, self.width, self.flux, self.error]
            .iter()
            .all(|x| x.is_finite())
            && self.width > 0.
    }
}
pub fn invalid_line_fit(
    w: &[f64],
    gas: &[f64],
    e: &[f64],
    bad: &[bool],
    lines: &[Line],
    nwidth: f64,
    nsigma: f64,
) -> Vec<&'static str> {
    lines
        .iter()
        .map(|l| {
            if !l.valid() {
                return "non-finite flux, error or width";
            }
            if l.error > l.flux.abs() {
                return "flux error larger than flux";
            }
            let win = group_window(w, &[(l.center, l.width.min(l.cap))], nwidth);
            let (sum, noise) = aperture(w, gas, e, bad, &win);
            if !sum.is_finite() || !noise.is_finite() {
                return "no valid pixels in the line window";
            }
            let mut model = 0.;
            for i in 0..w.len() {
                if win[i] && !bad[i] && gas[i].is_finite() {
                    for a in lines.iter().filter(|x| x.valid()) {
                        model += a.flux / ((2. * PI).sqrt() * a.width)
                            * (-0.5 * ((w[i] - a.center) / a.width).powi(2)).exp()
                            * gradient(w, i);
                    }
                }
            }
            if l.width >= 0.999 * l.cap
                && model.abs() > sum.abs() + (nsigma * noise).max(0.2 * sum.abs())
            {
                "width at the maximum with flux above the aperture flux"
            } else {
                ""
            }
        })
        .collect()
}
pub fn line_limits(
    w: &[f64],
    f: &[f64],
    e: &[f64],
    lines: &[(f64, f64)],
    step: f64,
    nsigma: f64,
) -> Result<Vec<(f64, f64)>, &'static str> {
    if !nsigma.is_finite() || nsigma <= 0. || w.len() != f.len() || w.len() != e.len() {
        return Err("invalid noise limit or spectrum");
    }
    Ok(lines
        .iter()
        .map(|&(c, s)| {
            let mut noise = vec![];
            let mut peak = f64::NEG_INFINITY;
            for (i, &v) in w.iter().enumerate() {
                if (v - c).abs() <= 2. * s {
                    noise.push(e[i]);
                    peak = peak.max(f[i]);
                }
            }
            if noise.is_empty() {
                (f64::NEG_INFINITY, f64::NAN)
            } else {
                (
                    -nsigma * median(&noise) * (2. * PI.sqrt() * s * step).sqrt(),
                    1.5 * (2. * PI).sqrt() * peak * s,
                )
            }
        })
        .collect())
}
pub fn flags_for_flux(flux: f64, lower: f64, upper: f64, active: bool) -> i8 {
    if active {
        1
    } else if upper.is_finite() && flux > upper {
        2
    } else if !lower.is_finite() {
        -1
    } else {
        0
    }
}
pub fn coefficient_covariance(j: &Matrix<f64>) -> Option<Matrix<f64>> {
    if j.ncols() == 0 || j.nrows() < j.ncols() {
        return None;
    }
    let svd = j.clone().svd(false, true);
    let s = svd.singular_values;
    if s[s.len() - 1] <= s[0] * 1e-10 {
        return None;
    }
    let v = svd.v_t?;
    Some(v.transpose() * Matrix::from_diagonal(&s.map(|x| 1. / (x * x))) * v)
}
/// Active-set least squares with a lower limit per variable, allowing -infinity.
pub fn bounded_coefficients(
    a: &Matrix<f64>,
    b: &Vector<f64>,
    lower: &[f64],
) -> Result<(Vector<f64>, Vec<bool>), &'static str> {
    let n = a.ncols();
    if n == 0
        || a.nrows() != b.len()
        || b.is_empty()
        || n != lower.len()
        || lower.iter().any(|&v| v.is_nan() || v == f64::INFINITY)
        || a.iter().chain(b.iter()).any(|x| !x.is_finite())
    {
        return Err("invalid bounded fit input");
    }
    let mut x = Vector::from_iterator(n, lower.iter().map(|&v| if v.is_finite() { v } else { 0. }));
    let mut active: Vec<_> = lower.iter().map(|v| v.is_finite()).collect();
    let tol = 1e-12 * a.norm() * b.norm();
    for _ in 0..2000 {
        let free: Vec<_> = (0..n).filter(|&i| !active[i]).collect();
        if !free.is_empty() {
            let sub = a.select_columns(&free);
            let mut fixed = x.clone();
            for &i in &free {
                fixed[i] = 0.
            }
            let rhs = b - a * fixed;
            let eps = f64::EPSILON * sub.norm() * sub.nrows().max(free.len()) as f64;
            let trial = sub.svd(true, true).solve(&rhs, eps)?;
            let mut alpha = 1.;
            let mut hit = None;
            for (k, &i) in free.iter().enumerate() {
                if trial[k] < lower[i] {
                    let ratio = (x[i] - lower[i]) / (x[i] - trial[k]);
                    if ratio <= alpha {
                        alpha = ratio;
                        hit = Some(i)
                    }
                }
            }
            for (k, &i) in free.iter().enumerate() {
                x[i] = (x[i] + alpha * (trial[k] - x[i])).max(lower[i])
            }
            if let Some(i) = hit {
                x[i] = lower[i];
                active[i] = true;
                continue;
            }
        }
        let grad = a.transpose() * (b - a * &x);
        match (0..n)
            .filter(|&i| active[i] && grad[i] > tol)
            .max_by(|&i, &j| grad[i].total_cmp(&grad[j]))
        {
            Some(i) => active[i] = false,
            None => return Ok((x, active)),
        }
    }
    Err("bounded least squares did not converge")
}
