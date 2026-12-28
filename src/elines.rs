//! Exact translation of `dap_tools.process_elines_spec` (LVM-DAP 2.1.6) with `running_std_spec` and `eline`.
use crate::decompose::{interpolate_emission_line_regions, median_fit_spectrum_spline};
use crate::npcompat::np_sum;
use crate::redshift::{np_scalar_pow, peak_finder};

/// `np.nanstd(a, ddof)` over a contiguous 1-D array (NumPy `_nanvar`: NaN -> 0, pairwise sums, `cnt - ddof`).
pub fn nanstd_ddof(a: &[f64], ddof: usize) -> f64 {
    let cnt = a.iter().filter(|x| !x.is_nan()).count();
    let mut arr: Vec<f64> = a.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
    let avg = np_sum(&arr) / cnt as f64;
    for (v, &x) in arr.iter_mut().zip(a) {
        *v = if x.is_nan() { 0.0 } else { *v - avg };
    }
    for v in arr.iter_mut() {
        *v = *v * *v;
    }
    let dof = cnt as i64 - ddof as i64;
    if dof <= 0 { f64::NAN } else { (np_sum(&arr) / dof as f64).sqrt() }
}

/// `running_std_spec(wave, flux, width, mode, ddof)`.
pub fn running_std_spec(wave: &[f64], flux: &[f64], width: f64, pixels: bool, ddof: usize) -> Result<Vec<f64>, String> {
    if wave.len() != flux.len() {
        return Err("ValueError: wave and flux must have the same shape".into());
    }
    let n = flux.len();
    let mut std = vec![f64::NAN; n];
    if pixels {
        let width = width as i64; // int(width)
        if width < 2 {
            return Err("ValueError: width must be >= 2 pixels".into());
        }
        let half = (width / 2) as usize;
        for (i, s) in std.iter_mut().enumerate() {
            let i0 = i.saturating_sub(half);
            let i1 = n.min(i + half + 1);
            let v = &flux[i0..i1];
            if v.iter().filter(|x| x.is_finite()).count() > ddof {
                *s = nanstd_ddof(v, ddof);
            }
        }
    } else {
        let hw = width / 2.0;
        for i in 0..n {
            let w = wave[i];
            let sel: Vec<f64> = (0..n).filter(|&k| wave[k] >= w - hw && wave[k] <= w + hw && flux[k].is_finite()).map(|k| flux[k]).collect();
            if sel.len() > ddof {
                std[i] = nanstd_ddof(&sel, ddof);
            }
        }
    }
    Ok(std)
}

/// `eline(w, W, F, D, V, dap_fwhm)` added into `acc`.
pub fn eline_add(acc: &mut [f64], w: &[f64], ww: f64, f: f64, d: f64, v: f64, dap_fwhm: f64) {
    let c = 299792.0;
    let w0 = ww * (1.0 + v / c);
    let sigma = d / dap_fwhm;
    let norm = sigma * np_scalar_pow(2.0 * 3.1416, 0.5);
    for (a, &x) in acc.iter_mut().zip(w) {
        let t = (x - w0) / sigma;
        let e1 = (-0.5 * (t * t)).exp();
        *a = *a + f * e1 / norm;
    }
}

pub struct ElinesResult {
    pub emission_model: Vec<f64>,
    pub stellar_spectrum: Vec<f64>,
    pub stellar_line_mask: Vec<bool>,
    pub w_peaks: Vec<f64>,
    pub f_peaks: Vec<f64>,
    pub mask_good_peaks: Vec<bool>,
    pub mask_matched_peaks: Vec<bool>,
    pub noise: Vec<f64>,
}

/// `process_elines_spec(wl, flux, eflux, eline_spec, lsf, tab_el, z_guess, peak_threshold, n_cut_peaks, smooth_size,
/// velocity_tolerance, do_plot=False, verbose, bad_pixel_mask, interpolate_stellar)`.
#[allow(clippy::too_many_arguments)]
pub fn process_elines_spec(wl: &[f64], flux: &[f64], eflux: &[f64], eline_spec: &[f64], lsf: &[f64], rest: &[f64], z_guess: f64,
                           peak_threshold: f64, n_cut_peaks: f64, smooth_size: i64, velocity_tolerance: f64, verbose: bool,
                           bad_pixel_mask: Option<&[bool]>, interpolate_stellar: bool, log: &mut Vec<String>)
    -> Result<ElinesResult, String> { let _prof = crate::prof::scope("elines::process_elines_spec");
    let pk = peak_finder(wl, eline_spec, 2, peak_threshold, 2, verbose, log);
    let w_peaks = pk.wave_hyperb.clone();
    let f_peaks = pk.flux.clone();
    let std = running_std_spec(wl, eline_spec, smooth_size as f64, true, 1)?;
    let noise_in: Vec<f64> = std.iter().zip(eflux).map(|(s, e)| 0.5 * (2.0 * s + e)).collect();
    let noise = median_fit_spectrum_spline(wl, &noise_in, smooth_size as f64, 3, 1)?;
    let argmin_abs = |w: f64| -> usize {
        let mut best = 0usize;
        let mut bv = f64::INFINITY;
        for (i, &x) in wl.iter().enumerate() {
            let d = (x - w).abs();
            if d.is_nan() {
                return i;
            }
            if d < bv {
                bv = d;
                best = i;
            }
        }
        best
    };
    let mut good = vec![false; w_peaks.len()];
    for k in 0..w_peaks.len() {
        let i = argmin_abs(w_peaks[k]);
        good[k] = w_peaks[k].is_finite() && f_peaks[k].is_finite() && f_peaks[k] > 0.0 && f_peaks[k] > n_cut_peaks * noise[i];
    }
    let c_kms = 299792.458;
    let obs_ref: Vec<f64> = rest.iter().map(|r| r * (1.0 + z_guess)).collect();
    let mut matched = vec![false; w_peaks.len()];
    for (j, &wp) in w_peaks.iter().enumerate() {
        if !good[j] {
            continue;
        }
        for &wr in &obs_ref {
            let dv = c_kms * (wp - wr).abs() / wr;
            if dv <= velocity_tolerance {
                matched[j] = true;
                break;
            }
        }
    }
    let mut model = vec![0.0f64; flux.len()];
    for k in 0..w_peaks.len() {
        if !matched[k] {
            continue;
        }
        let idx = argmin_abs(w_peaks[k]);
        let si = lsf[idx];
        if !si.is_finite() || si <= 0.0 {
            continue;
        }
        let lf = (2.0 * std::f64::consts::PI).sqrt() * f_peaks[k] * si;
        let mut e = vec![0.0f64; flux.len()];
        eline_add(&mut e, wl, w_peaks[k], lf, si, 0.0, 1.0);
        for (m, v) in model.iter_mut().zip(&e) {
            *m += v;
        }
    }
    let sub: Vec<f64> = flux.iter().zip(&model).map(|(f, m)| f - m).collect();
    let (ss, sm) = if interpolate_stellar {
        interpolate_emission_line_regions(wl, &sub, lsf, rest, z_guess, 3.0, bad_pixel_mask, None)?
    } else {
        (sub, vec![false; wl.len()])
    };
    if verbose {
        log.push(format!("# Detected peaks: {}", w_peaks.len()));
        log.push(format!("# Significant peaks: {}", good.iter().filter(|&&b| b).count()));
        log.push(format!("# Matched emission lines: {}", matched.iter().filter(|&&b| b).count()));
    }
    Ok(ElinesResult { emission_model: model, stellar_spectrum: ss, stellar_line_mask: sm, w_peaks, f_peaks, mask_good_peaks: good,
                      mask_matched_peaks: matched, noise })
}

/// The `tab_el` columns read by `find_and_subtract_elines_spec`.
pub struct ElTable {
    pub wl: Vec<f64>,
    pub id: Vec<String>,
    pub weight: Option<Vec<f64>>,
    pub use_for_z: Option<Vec<bool>>,
    pub subtract: Option<Vec<bool>>,
}

/// Output of `find_and_subtract_elines_spec`.
pub struct SubtractResult {
    pub stellar_spectrum: Vec<f64>,
    pub emission_model: Vec<f64>,
    pub velocity: f64,
    pub velocity_error: f64,
    pub velocity_score: f64,
    pub velocity_valid: bool,
    pub redshift: f64,
    pub redshift_solutions: Vec<crate::redshift::WeightedSolution>,
    pub w_peaks: Vec<f64>,
    pub f_peaks: Vec<f64>,
    pub mask_good_peaks: Vec<bool>,
    pub subtraction_mask: Vec<bool>,
    pub noise: Vec<f64>,
    pub stdout: Vec<String>,
}

/// `np.argmin` of `|a - x|` (first minimum; the first NaN wins).
fn argmin_abs(a: &[f64], x: f64) -> usize {
    let d: Vec<f64> = a.iter().map(|&v| (v - x).abs()).collect();
    if let Some(k) = d.iter().position(|v| v.is_nan()) { return k; }
    let mut k = 0;
    for q in 1..d.len() { if d[q] < d[k] { k = q; } }
    k
}

/// `dap_tools.find_and_subtract_elines_spec(wl, flux, eflux, eline_spec, lsf, tab_el, z_min, z_max, peak_threshold,
/// n_cut_peaks, smooth_size, velocity_tolerance, min_matches, line_groups, subtract_mode, do_plot, verbose)`.
/// - Peaks come from `peak_finder(nsearch=2, dmin=int(0.3)=0)`.
/// - Noise: spline `median_fit_spectrum` of `0.5*(2*running_std(pixels, ddof=1) + eflux)`. A peak is good when
///   finite, > 0 and above `n_cut_peaks` times the noise at its nearest pixel.
/// - The redshift comes from the general `find_redshift_weights` on the use_for_z lines, with the dict weights and
///   the groups whose members are all selected.
/// - Subtracted peaks are those within `velocity_tolerance` of a subtract line at `z_best`, or at the window
///   centre when no redshift is found (all peaks in 'all' mode).
/// - Each subtracted peak adds `eline(wl, w, sqrt(2*pi)*f*lsf, lsf, 0, dap_fwhm=1)`.
/// - `do_plot` (matplotlib) is refused.
#[allow(clippy::too_many_arguments)]
pub fn find_and_subtract_elines_spec(wl: &[f64], flux: &[f64], eflux: &[f64], eline_spec: &[f64], lsf: &[f64], tab: &ElTable,
                                     z_min: f64, z_max: f64, peak_threshold: f64, n_cut_peaks: f64, smooth_size: f64,
                                     velocity_tolerance: f64, min_matches: i64, line_groups: &[(String, Vec<String>, f64)],
                                     subtract_mode: &str, do_plot: bool, verbose: bool) -> Result<SubtractResult, String> {
    let n = wl.len();
    if [flux.len(), eflux.len(), eline_spec.len(), lsf.len()].iter().any(|&l| l != n) {
        return Err("ValueError: All spectral arrays must have the same shape".into());
    }
    if subtract_mode != "matched" && subtract_mode != "all" {
        return Err("ValueError: subtract_mode must be 'matched' or 'all'".into());
    }
    if do_plot { return Err("Unsupported: find_and_subtract_elines_spec do_plot (matplotlib) not ported".into()); }
    let nl = tab.wl.len();
    let weights = tab.weight.clone().unwrap_or_else(|| vec![1.0; nl]);
    let use_z = tab.use_for_z.clone().unwrap_or_else(|| vec![true; nl]);
    let use_sub = tab.subtract.clone().unwrap_or_else(|| vec![true; nl]);
    let line_weights: Vec<(String, f64)> = (0..nl).filter(|&k| use_z[k]).map(|k| (tab.id[k].clone(), weights[k])).collect();
    let rest_z: Vec<f64> = (0..nl).filter(|&k| use_z[k]).map(|k| tab.wl[k]).collect();
    let names_z: Vec<String> = (0..nl).filter(|&k| use_z[k]).map(|k| tab.id[k].clone()).collect();
    let active: Vec<(String, Vec<String>, f64)> = line_groups.iter()
        .filter(|(_, members, _)| members.iter().all(|m| names_z.contains(m))).cloned().collect();
    let mut stdout = Vec::new();
    let pk = crate::redshift::peak_finder(wl, eline_spec, 2, peak_threshold, 0, verbose, &mut stdout);
    let w_peaks = pk.wave_hyperb.clone();
    let f_peaks = pk.flux.clone();
    let std_spec = running_std_spec(wl, eline_spec, smooth_size, true, 1)?;
    let noise_input: Vec<f64> = (0..n).map(|i| 0.5 * (2.0 * std_spec[i] + eflux[i])).collect();
    // median_fit_spectrum(method="spline", spline_k=3, spline_s=0.0, min_points_bin=1) is the spline path
    let abs_noise = median_fit_spectrum_spline(wl, &noise_input, smooth_size, 3, 1)?;
    let mask_good: Vec<bool> = (0..w_peaks.len()).map(|k| {
        let pi = argmin_abs(wl, w_peaks[k]);
        w_peaks[k].is_finite() && f_peaks[k].is_finite() && f_peaks[k] > 0.0 && f_peaks[k] > abs_noise[pi] * n_cut_peaks
    }).collect();
    let good_w: Vec<f64> = (0..w_peaks.len()).filter(|&k| mask_good[k]).map(|k| w_peaks[k]).collect();
    let good_f: Vec<f64> = (0..w_peaks.len()).filter(|&k| mask_good[k]).map(|k| f_peaks[k]).collect();
    if verbose { stdout.push(format!("# Found {} peaks, {} significant", w_peaks.len(), good_w.len())); }
    let mut sols = Vec::new();
    if good_w.len() as i64 >= min_matches && rest_z.len() as i64 >= min_matches {
        let o = crate::redshift::WeightOpts { names: Some(&names_z), line_weights: Some(&line_weights), line_groups: &active,
            zmin: z_min, zmax: z_max, velocity_tolerance, min_matches, relativistic: true, merge_velocity: 50.0,
            residual_weight: 0.5, obs_sn: None };
        sols = crate::redshift::find_redshift_weights_general(&rest_z, &good_w, &o)?;
    }
    let (mut velocity, mut velocity_error, mut velocity_score, mut velocity_valid, mut z_best) = (f64::NAN, f64::NAN, 0.0, false, f64::NAN);
    if let Some(b) = sols.first() {
        z_best = b.z; velocity = b.velocity_kms; velocity_error = b.rms_velocity_kms; velocity_score = b.score; velocity_valid = true;
    }
    let mut sub = vec![false; good_w.len()];
    if subtract_mode == "all" {
        sub.iter_mut().for_each(|s| *s = true);
    } else {
        let zr = if z_best.is_finite() { z_best } else { 0.5 * (z_min + z_max) };
        for (j, &w_obs) in good_w.iter().enumerate() {
            for k in 0..nl {
                if !use_sub[k] { continue; }
                let we = tab.wl[k] * (1.0 + zr);
                let dv = 299792.458 * (w_obs - we).abs() / we;
                if dv <= velocity_tolerance { sub[j] = true; break; }
            }
        }
    }
    let mut model = vec![0.0f64; n];
    let s2pi = (2.0 * std::f64::consts::PI).sqrt();
    for j in 0..good_w.len() {
        if !sub[j] { continue; }
        let idx = argmin_abs(wl, good_w[j]);
        let si = lsf[idx];
        if !si.is_finite() || si <= 0.0 { continue; }
        let line_flux = s2pi * good_f[j] * si;
        eline_add(&mut model, wl, good_w[j], line_flux, si, 0.0, 1.0);
    }
    let stellar: Vec<f64> = (0..n).map(|i| flux[i] - model[i]).collect();
    Ok(SubtractResult { stellar_spectrum: stellar, emission_model: model, velocity, velocity_error, velocity_score, velocity_valid,
                        redshift: z_best, redshift_solutions: sols, w_peaks, f_peaks, mask_good_peaks: mask_good,
                        subtraction_mask: sub, noise: abs_noise, stdout })
}
