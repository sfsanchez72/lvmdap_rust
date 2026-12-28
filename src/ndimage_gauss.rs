//! SciPy 1.17 `scipy.ndimage.gaussian_filter1d(input, sigma, mode=..., truncate=4.0)` (order 0) for 1-D float64 input.
//!
//! Replicated: `_gaussian_kernel1d` (`exp(-0.5 / sigma2 * x**2)` evaluated per element as NumPy does, normalised by
//! the pairwise `phi_x.sum()`), the kernel reversal, and `NI_Correlate1D`: the symmetry test with `DBL_EPSILON`, the
//! symmetric path `o = in[0]*w[0]; o += (in[-j] + in[j]) * w[-j]` for j = size1..1, the antisymmetric path, and the
//! generic path, on a line buffer extended by `NI_ExtendLine`.
use crate::npcompat::np_sum;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Nearest, Reflect, Mirror, Wrap, Constant }

/// `_gaussian_kernel1d(sigma, 0, radius)`.
pub fn gaussian_kernel1d(sigma: f64, radius: usize) -> Vec<f64> {
    let sigma2 = sigma * sigma;
    let r = radius as i64;
    let factor = -0.5 / sigma2;
    let phi: Vec<f64> = (-r..=r).map(|x| (factor * ((x * x) as f64)).exp()).collect();
    let s = np_sum(&phi);
    phi.iter().map(|p| p / s).collect()
}

/// `NI_ExtendLine` for one line: `size1` values before and `size2` after.
fn extend(line: &[f64], size1: usize, size2: usize, mode: Mode, cval: f64) -> Vec<f64> {
    let n = line.len() as i64;
    let at = |k: i64| -> f64 {
        if (0..n).contains(&k) { return line[k as usize]; }
        match mode {
            Mode::Nearest => line[if k < 0 { 0 } else { (n - 1) as usize }],
            Mode::Constant => cval,
            Mode::Wrap => line[k.rem_euclid(n) as usize],
            Mode::Reflect => {
                // period 2n: ... d c b a | a b c d | d c b a ...
                let m = k.rem_euclid(2 * n);
                line[if m < n { m } else { 2 * n - 1 - m } as usize]
            }
            Mode::Mirror => {
                if n == 1 { return line[0]; }
                let m = k.rem_euclid(2 * n - 2);
                line[if m < n { m } else { 2 * n - 2 - m } as usize]
            }
        }
    };
    (-(size1 as i64)..n + size2 as i64).map(at).collect()
}

/// `scipy.ndimage.correlate1d(input, weights, mode=mode, cval=cval, origin=0)` for 1-D float64 input.
pub fn correlate1d(input: &[f64], weights: &[f64], mode: Mode, cval: f64) -> Vec<f64> {
    let fs = weights.len();
    let size1 = fs / 2;
    let size2 = fs - size1 - 1;
    let mut symmetric = 0i32;
    if fs & 1 == 1 {
        symmetric = 1;
        for ii in 1..=fs / 2 {
            if (weights[ii + size1] - weights[size1 - ii]).abs() > f64::EPSILON { symmetric = 0; break; }
        }
        if symmetric == 0 {
            symmetric = -1;
            for ii in 1..=fs / 2 {
                if (weights[size1 + ii] + weights[size1 - ii]).abs() > f64::EPSILON { symmetric = 0; break; }
            }
        }
    }
    let buf = extend(input, size1, size2, mode, cval);
    let fw = |j: i64| weights[(size1 as i64 + j) as usize];
    (0..input.len()).map(|ll| {
        let c = ll + size1; // index of iline[0]
        let il = |j: i64| buf[(c as i64 + j) as usize];
        match symmetric {
            1 => {
                let mut o = il(0) * fw(0);
                for jj in -(size1 as i64)..0 { o += (il(jj) + il(-jj)) * fw(jj); }
                o
            }
            -1 => {
                let mut o = il(0) * fw(0);
                for jj in -(size1 as i64)..0 { o += (il(jj) - il(-jj)) * fw(jj); }
                o
            }
            _ => {
                let mut o = il(size2 as i64) * fw(size2 as i64);
                for jj in -(size1 as i64)..size2 as i64 { o += il(jj) * fw(jj); }
                o
            }
        }
    }).collect()
}

/// `gaussian_filter1d(input, sigma, mode=mode, cval=cval, truncate=truncate)` (order 0, radius None).
pub fn gaussian_filter1d(input: &[f64], sigma: f64, mode: Mode, cval: f64, truncate: f64) -> Result<Vec<f64>, String> {
    let lw = (truncate * sigma + 0.5).trunc();
    if !lw.is_finite() { return Err("cannot convert float to integer".into()); }
    if lw < 0.0 { return Err("Radius must be a nonnegative integer.".into()); }
    let mut w = gaussian_kernel1d(sigma, lw as usize);
    w.reverse();
    Ok(correlate1d(input, &w, mode, cval))
}
