//! `dap_masking.detect_lvm_artifacts`: exact port of the pinned one- and two-pixel LVM artifact detector.
//!
//! This replaces nothing: `preparation::detect_lvm_artifacts` is an earlier approximate translation and is kept
//! unchanged for its existing callers.
//!
//! For each fibre with at least `median_window` valid pixels:
//! - **Baseline.** `np.interp` over the pixel index fills invalid pixels. `median_filter(size, mode='nearest')`
//!   gives the baseline, and the residual is `flux - baseline`.
//! - **One-pixel spikes.** The spike must exceed `spike_sigma` errors, and the neighbour flux missing with respect to
//!   a Gaussian of the LSF width must exceed `shape_sigma * hypot(e[c-1], e[c+1])` and 0.
//! - **Two-pixel spikes.** Both pixels have the same sign and exceed `spike_sigma` errors, and both wings fall below
//!   the Gaussian expectation by `shape_sigma` errors.
//! - **Isolation.** No valid pixel within `ceil(3 sigma) + 2` may be as strong as the peak.
//!
//! The result excludes the DRP-masked pixels.

/// `lsf`: one row broadcast to all fibres, or one row per fibre.
pub enum Lsf<'a> { Row(&'a [f64]), Rss(&'a [Vec<f64>]) }

/// `detect_lvm_artifacts(flux, error, wavelength, lsf, drp_mask, spike_sigma=, shape_sigma=, support_fraction=,
/// min_lsf_pixels=, median_window=)`.
/// - `drp_mask` values are tested with `!= 0`.
/// - Errors are `"ValueError: ..."` texts.
#[allow(clippy::too_many_arguments)]
pub fn detect_lvm_artifacts(flux: &[Vec<f64>], error: &[Vec<f64>], wavelength: &[f64], lsf: Lsf, drp_mask: Option<&[Vec<f64>]>,
                            spike_sigma: f64, shape_sigma: f64, support_fraction: f64, min_lsf_pixels: f64,
                            median_window: i64) -> Result<Vec<Vec<bool>>, String> {
    let n_fib = flux.len();
    let n_wave = wavelength.len();
    let shape_ok = |m: &[Vec<f64>]| m.len() == n_fib && m.iter().all(|r| r.len() == n_wave);
    if !shape_ok(flux) || !shape_ok(error) {
        return Err("ValueError: flux/error must share RSS shape and wavelength match columns".into());
    }
    if n_wave < 7 || !wavelength.iter().all(|w| w.is_finite()) || wavelength.windows(2).any(|p| p[1] - p[0] <= 0.0) {
        return Err("ValueError: wavelength must be strictly increasing and contain >=7 samples".into());
    }
    if median_window < 7 || median_window % 2 != 1 {
        return Err("ValueError: median_window must be odd and >=7".into());
    }
    if ![spike_sigma, shape_sigma, support_fraction, min_lsf_pixels].iter().all(|&x| x.is_finite() && x > 0.0) {
        return Err("ValueError: detection parameters must be finite and positive".into());
    }
    if support_fraction >= 1.0 { return Err("ValueError: support_fraction must be < 1".into()); }
    let bad: Vec<Vec<bool>> = match drp_mask {
        None => vec![vec![false; n_wave]; n_fib],
        Some(m) => {
            if !shape_ok(m) { return Err("ValueError: DRP mask must match RSS shape".into()); }
            m.iter().map(|r| r.iter().map(|&x| x != 0.0).collect()).collect()
        }
    };
    let lsf_row = |i: usize| -> &[f64] { match &lsf { Lsf::Row(r) => r, Lsf::Rss(m) => &m[i] } };
    match &lsf {
        Lsf::Row(r) if r.len() == n_wave => {}
        Lsf::Rss(m) if shape_ok(m) => {}
        _ => return Err("ValueError: LSF must be (n_wave,) or (n_fiber, n_wave)".into()),
    }
    // np.gradient(w): one-sided differences at the edges, central differences inside
    let mut dw = vec![0.0; n_wave];
    dw[0] = wavelength[1] - wavelength[0];
    dw[n_wave - 1] = wavelength[n_wave - 1] - wavelength[n_wave - 2];
    for k in 1..n_wave - 1 { dw[k] = (wavelength[k + 1] - wavelength[k - 1]) / 2.0; }
    let window = median_window as usize;
    let mut extra = vec![vec![false; n_wave]; n_fib];
    let maxv = |a: f64, b: f64| if a.is_nan() { a } else if b > a { b } else { a }; // np.maximum(a, b) with finite b
    let minv = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else if b < a { b } else { a }; // np.minimum
    let sign = |x: f64| if x.is_nan() { f64::NAN } else if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 };
    for i in 0..n_fib {
        let (f, e, ls) = (&flux[i], &error[i], lsf_row(i));
        let valid: Vec<bool> = (0..n_wave).map(|k| !bad[i][k] && f[k].is_finite() && e[k].is_finite() && e[k] > 0.0).collect();
        let xp: Vec<f64> = (0..n_wave).filter(|&k| valid[k]).map(|k| k as f64).collect();
        if xp.len() < window { continue; }
        let fp: Vec<f64> = (0..n_wave).filter(|&k| valid[k]).map(|k| f[k]).collect();
        let x: Vec<f64> = (0..n_wave).map(|k| k as f64).collect();
        let baseline_data = crate::npcompat::np_interp(&x, &xp, &fp);
        let baseline = crate::gas_redshift::median_filter_nearest(&baseline_data, window);
        let residual: Vec<f64> = (0..n_wave).map(|k| f[k] - baseline[k]).collect();
        let sigma_pix: Vec<f64> = (0..n_wave).map(|k| ls[k] / dw[k]).collect();
        let lsf_good: Vec<bool> = sigma_pix.iter().map(|&s| s.is_finite() && s >= min_lsf_pixels).collect();
        if n_wave > 4 {
            for c in 2..n_wave - 2 {
                let r = residual[c];
                let absolute = r.abs();
                let neighbor = sign(r) * (residual[c - 1] + residual[c + 1]);
                let sig = sigma_pix[c];
                let m = maxv(sig, 1e-12);
                let expected = 2.0 * (-0.5 / (m * m)).exp() * absolute * support_fraction;
                let missing = expected - neighbor;
                let uncertainty = e[c - 1].hypot(e[c + 1]);
                let ok = valid[c - 1] && valid[c] && valid[c + 1] && lsf_good[c - 1] && lsf_good[c] && lsf_good[c + 1]
                    && absolute >= spike_sigma * e[c] && missing >= shape_sigma * uncertainty && missing > 0.0;
                if !ok { continue; }
                let radius = (3.0 * sigma_pix[c]).ceil() as i64 + 2;
                let lo = (c as i64 - radius).max(0) as usize;
                let hi = ((c as i64 + radius + 1) as usize).min(n_wave);
                let peak = residual[c].abs();
                let blocked = (lo..hi).any(|k| valid[k] && (if k == c { 0.0 } else { residual[k].abs() }) >= peak);
                if blocked { continue; }
                extra[i][c] = true;
            }
        }
        if n_wave > 5 {
            for a in 2..n_wave - 3 {
                let b = a + 1;
                let (r1, r2) = (residual[a], residual[b]);
                let same_sign = r1 * r2 > 0.0;
                let sg = sign(r1);
                let peak = minv(r1.abs(), r2.abs());
                let sig = minv(sigma_pix[a], sigma_pix[b]);
                let m = maxv(sig, 1e-12);
                let wing_min = peak * support_fraction * (-1.0 / (m * m)).exp();
                let left = wing_min - sg * residual[a - 1];
                let right = wing_min - sg * residual[b + 1];
                let ok = same_sign && valid[a - 1] && valid[a] && valid[b] && valid[b + 1]
                    && lsf_good[a - 1] && lsf_good[a] && lsf_good[b] && lsf_good[b + 1]
                    && r1.abs() >= spike_sigma * e[a] && r2.abs() >= spike_sigma * e[b]
                    && left >= shape_sigma * e[a - 1] && right >= shape_sigma * e[b + 1];
                if !ok { continue; }
                let radius = (3.0 * sig).ceil() as i64 + 2;
                let lo = (a as i64 - radius).max(0) as usize;
                let hi = ((b as i64 + radius + 1) as usize).min(n_wave);
                let blocked = (lo..hi).any(|k| valid[k] && (if k >= a && k <= b { 0.0 } else { residual[k].abs() }) >= peak);
                if blocked { continue; }
                extra[i][a] = true;
                extra[i][b] = true;
            }
        }
    }
    for i in 0..n_fib { for k in 0..n_wave { extra[i][k] &= !bad[i][k]; } }
    Ok(extra)
}
