//! `lvmdap.joint_uncertainty.joint_errors` (LVM-DAP 2.1.6); `analytic_errors` is the accepted
//! `local_candidates::analytic_errors`. NumPy pieces: `widths**3` is libm `pow(x, 3.0)` (NumPy's scalar fast path
//! covers only -1, 0, 0.5, 1, 2), `@` through `linked_lines::matmul`, `np.linalg.norm(axis=0)` of the F-ordered column selection as
//! a pairwise sum of squares per column, `coefficient_covariance` from `flux_lower_bound`, `np.fmax` on the overlapping lines.
use crate::flux_lower_bound::coefficient_covariance;
use crate::linked_lines::matmul;
use crate::local_candidates::analytic_errors::analytic_errors;
use crate::npcompat::np_sum;

const C_KMS: f64 = 299792.458;

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

fn fmax(a: f64, b: f64) -> f64 { if a.is_nan() { b } else if b.is_nan() { a } else if a >= b { a } else { b } }

/// `joint_errors(wave, error, rest, widths, flux, velocity, labels, free_velocity, at_floor, pixel_step, chi2)` ->
/// (result (3, n) row-major, raw (3, n) row-major, dof).
#[allow(clippy::too_many_arguments)]
pub fn joint_errors(wave: &[f64], error: &[f64], rest: &[f64], widths: &[f64], flux: &[f64], velocity: &[f64; 2], labels: &[usize],
                    free_velocity: &[bool; 2], at_floor: &[bool], pixel_step: f64, chi2: f64) -> Result<(Vec<f64>, Vec<f64>, i64), String> {
    let m = wave.len();
    let n = rest.len();
    let centers: Vec<f64> = (0..n).map(|k| rest[k] * (1.0 + velocity[labels[k]] / C_KMS)).collect();
    let n_free_flux = at_floor.iter().filter(|&&a| !a).count() as i64;
    let n_free_v = free_velocity.iter().filter(|&&f| f).count() as i64;
    let dof = m as i64 - n_free_flux - 2 - n_free_v;
    let mut result = analytic_errors(wave, error, &centers, widths, flux, pixel_step, chi2, dof as f64);
    let mut raw = vec![f64::NAN; 3 * n];
    let sqrt2pi = (2.0 * std::f64::consts::PI).sqrt();
    let mut gaussian = vec![0.0f64; m * n];
    let mut cder = vec![0.0f64; m * n];
    let mut wder = vec![0.0f64; m * n];
    for p in 0..m {
        for k in 0..n {
            let d = wave[p] - centers[k];
            let z = d / widths[k];
            let g = (-0.5 * (z * z)).exp() / (sqrt2pi * widths[k]);
            gaussian[p * n + k] = g;
            cder[p * n + k] = ((g * flux[k]) * d) / (widths[k] * widths[k]);
            let w3 = unsafe { pow(widths[k], std::hint::black_box(3.0)) };
            wder[p * n + k] = (g * flux[k]) * ((d * d) / w3 - 1.0 / widths[k]);
        }
    }
    let varied: Vec<usize> = (0..2).filter(|&k| free_velocity[k]).collect();
    let dv: Vec<Vec<f64>> = varied.iter().map(|&kk| {
        let cols: Vec<usize> = (0..n).filter(|&k| labels[k] == kk).collect();
        let sub: Vec<f64> = (0..m).flat_map(|p| cols.iter().map(move |&k| (p, k))).map(|(p, k)| cder[p * n + k]).collect();
        let vec_r: Vec<f64> = cols.iter().map(|&k| rest[k] / C_KMS).collect();
        matmul(&sub, m, cols.len(), &vec_r, 1)
    }).collect();
    let mean = np_sum(wave) / m as f64;
    let (mut lo, mut hi) = (wave[0], wave[0]);
    for &t in wave { if t < lo { lo = t } if t > hi { hi = t } }
    let ptp = hi - lo;
    let scale = if 1.0 > ptp { 1.0 } else { ptp };
    let nv = varied.len();
    let ncol = n + 2 + nv + n;
    let mut jac = vec![0.0f64; m * ncol];
    for p in 0..m {
        let row = &mut jac[p * ncol..(p + 1) * ncol];
        for k in 0..n { row[k] = gaussian[p * n + k]; }
        row[n] = 1.0;
        row[n + 1] = (wave[p] - mean) / scale;
        for (j, d) in dv.iter().enumerate() { row[n + 2 + j] = d[p]; }
        for k in 0..n { row[n + 2 + nv + k] = wder[p * n + k]; }
        for v in row.iter_mut() { *v /= error[p]; }
    }
    let covariance_errors = |selected: &[bool]| -> Result<Vec<f64>, String> {
        let mut values = vec![f64::NAN; ncol];
        let cols: Vec<usize> = (0..ncol).filter(|&k| selected[k]).collect();
        let kc = cols.len();
        let design: Vec<f64> = (0..m).flat_map(|p| cols.iter().map(move |&k| (p, k))).map(|(p, k)| jac[p * ncol + k]).collect();
        // `jac[:, selected]` is F-contiguous (advanced index on axis 1), so the axis-0 sum runs along contiguous
        // memory: NumPy's pairwise sum per column.
        let sums: Vec<f64> = (0..kc).map(|q| np_sum(&(0..m).map(|p| { let v = design[p * kc + q]; v * v }).collect::<Vec<_>>())).collect();
        let norms: Vec<f64> = sums.iter().map(|s| s.sqrt()).collect();
        if norms.iter().any(|&x| !x.is_finite() || x == 0.0) { return Ok(values); }
        let scaled: Vec<f64> = (0..m * kc).map(|t| design[t] / norms[t % kc]).collect();
        if let Some(cov) = coefficient_covariance(&scaled, m, kc).map_err(|e| format!("{e:?}"))? {
            for (q, &k) in cols.iter().enumerate() {
                let dg = cov[q * kc + q];
                let mx = if dg.is_nan() { f64::NAN } else if dg >= 0.0 { dg } else { 0.0 };
                values[k] = mx.sqrt() / norms[q];
            }
        }
        Ok(values)
    };
    let mut mask: Vec<bool> = at_floor.iter().map(|&a| !a).collect();
    mask.extend(std::iter::repeat_n(true, 2 + nv + n));
    let mut errors = covariance_errors(&mask)?;
    if at_floor.iter().any(|&a| a) {
        let unc = covariance_errors(&vec![true; ncol])?;
        for k in 0..n { if at_floor[k] { errors[k] = unc[k]; } }
    }
    for k in 0..n { raw[k] = errors[k]; raw[2 * n + k] = errors[ncol - n + k]; }
    for (j, &kk) in varied.iter().enumerate() {
        for k in 0..n { if labels[k] == kk { raw[n + k] = errors[n + 2 + j]; } }
    }
    for i in 0..n {
        let overlap = (0..n).any(|j| { let sep = if i == j { f64::INFINITY } else { (centers[i] - centers[j]).abs() }; sep < 3.0 * widths[i] });
        if overlap { for r in 0..3 { result[r * n + i] = fmax(result[r * n + i], raw[r * n + i]); } }
    }
    Ok((result, raw, dof))
}
