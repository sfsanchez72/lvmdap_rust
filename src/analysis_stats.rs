//! LVM-DAP analysis/stats.py.
pub fn gaussian_kernel(sigma: f64, half_box: isize) -> Vec<f64> {
    if half_box < 0 {
        return Vec::new();
    }
    let n = 2 * half_box + 1;
    let mut kernel = Vec::with_capacity(n as usize);
    for i in 0..n {
        let x = (i as f64 - half_box as f64) / sigma;
        let squared = x * x;
        let val = (-0.5 * squared).exp();
        kernel.push(val);
    }
    let sum = crate::npcompat::np_sum(&kernel);
    for val in &mut kernel {
        *val /= sum;
    }
    kernel
}

use crate::npcompat::np_sum;
use crate::redshift::np_scalar_pow;

#[derive(Debug, PartialEq)]
pub enum StatsError {
    /// ValueError with the reference message.
    Value(String),
    /// IndexError (percentile walk past the support).
    Index,
}

/// `np.trapezoid(y, x)` for 1-D `x`: `add.reduce(diff(x) * (y[1:] + y[:-1]) / 2.0)`.
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    let t: Vec<f64> = (1..y.len()).map(|i| (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0).collect();
    np_sum(&t)
}

/// `ndarray ** n` for a Python int exponent: NumPy's fast scalar paths, else elementwise `pow`.
fn array_pow(v: f64, n: i64) -> f64 {
    match n {
        2 => v * v,
        1 => v,
        0 => 1.0,
        -1 => 1.0 / v,
        _ => np_scalar_pow(v, n as f64),
    }
}

/// `normalize_to_pdf(pdf, x)` for an array `pdf`; `None` is the scalar `np.nan` return.
pub fn normalize_to_pdf(pdf: &[f64], x: &[f64]) -> Option<Vec<f64>> {
    if pdf.iter().all(|&p| p == 0.0) {
        return None;
    }
    let t = trapezoid(pdf, x);
    Some(pdf.iter().map(|p| p / t).collect())
}

/// `get_nth_moment(x, pdf, nth, mu)` for an array `pdf`.
pub fn get_nth_moment(x: &[f64], pdf: &[f64], nth: i64, mu: Option<f64>) -> Result<f64, StatsError> {
    if pdf.iter().all(|&p| p == 0.0) {
        return Ok(f64::NAN);
    }
    let mu_ = match mu {
        None => {
            let xp: Vec<f64> = x.iter().zip(pdf).map(|(a, b)| a * b).collect();
            let m = trapezoid(&xp, x) / trapezoid(pdf, x);
            if nth == 1 {
                return Ok(m);
            }
            m
        }
        Some(m) => {
            // x.min()/x.max() propagate NaN, and NaN comparisons are false
            let mn = x.iter().copied().fold(f64::INFINITY, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) });
            let mx = x.iter().copied().fold(f64::NEG_INFINITY, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) });
            if m < mn || m > mx {
                return Err(StatsError::Value("the passed value of 'mu' is out of the given support range".into()));
            }
            m
        }
    };
    let w: Vec<f64> = x.iter().zip(pdf).map(|(&a, &b)| array_pow(a - mu_, nth) * b).collect();
    Ok(trapezoid(&w, x) / trapezoid(pdf, x))
}

/// `get_nth_percentile(x, pdf, percent)` with the percent list already given (`sorted` is applied).
pub fn get_nth_percentile(x: &[f64], pdf: &[f64], percent: &[f64]) -> Result<Vec<f64>, StatsError> {
    let mut pct = percent.to_vec();
    pct.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if !pct.iter().all(|&p| 0.0 <= p && p <= 100.0) {
        return Err(StatsError::Value("[get_nth_percentile] you must provide percent values between 0 and 100".into()));
    }
    if pdf.iter().all(|p| p.is_nan()) || pdf.iter().all(|&p| p == 0.0) {
        return Ok(vec![f64::NAN; pct.len()]);
    }
    let norm = trapezoid(pdf, x);
    // np.isclose(norm, 1.0): |a - b| <= atol + rtol*|b| (NaN → False)
    if !((norm - 1.0).abs() <= 1e-8 + 1e-5 * 1.0) {
        return Err(StatsError::Value(format!(
            "[get_nth_percentile] the PDF you provided does not normalize to one ({})", crate::npcompat::py_repr_f64(norm))));
    }
    let (mut i, mut j, mut prob) = (0usize, 0usize, 0.0f64);
    let mut idx: Vec<i64> = Vec::new();
    while idx.len() != pct.len() {
        if i + 1 >= x.len() {
            return Err(StatsError::Index);
        }
        prob += (x[i + 1] - x[i]) * pdf[i];
        let target = pct[j] / 100.0;
        if prob == target {
            idx.push(i as i64);
            j += 1;
        } else if prob > target {
            idx.push(i as i64 - 1);
            j += 1;
        }
        i += 1;
    }
    idx.iter()
        .map(|&k| {
            let k = if k < 0 { k + x.len() as i64 } else { k };
            if k < 0 || k >= x.len() as i64 { Err(StatsError::Index) } else { Ok(x[k as usize]) }
        })
        .collect()
}

/// `weighted_pdf(hdus, ihdu, coeffs)` for an HDU with C-order data `(NAXIS3, NAXIS2, NAXIS1)`.
/// Returns `wPDF.T` as C-order `(NAXIS2, NAXIS1)` plus the two axis scales.
/// `(coeffs[None,None,:] * PDF).sum(axis=-1)` keeps the HDU memory order, so the template axis
/// is the outermost one and is reduced sequentially from the identity.
pub fn weighted_pdf(
    data: &[f64], naxis: [usize; 3], crval: [f64; 2], cdelt: [f64; 2], coeffs: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let [n1, n2, n3] = naxis;
    let x_scale = (0..n1).map(|i| crval[0] + i as f64 * cdelt[0]).collect();
    let y_scale = (0..n2).map(|i| crval[1] + i as f64 * cdelt[1]).collect();
    let mut w = vec![0.0; n1 * n2];
    for (k, &c) in coeffs.iter().enumerate().take(n3) {
        for (o, &p) in w.iter_mut().zip(&data[k * n1 * n2..(k + 1) * n1 * n2]) {
            *o += c * p;
        }
    }
    (w, x_scale, y_scale)
}
