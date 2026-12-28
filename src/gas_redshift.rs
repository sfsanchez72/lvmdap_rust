//! `dap_core.estimate_gas_redshift`: the gas redshift from catalogue-compatible emission peaks.
//!
//! Composition, as in the reference:
//! - pyFIT3D `peak_finder(wl, detection_flux, 2, peak_threshold, dmin=0.3)`. Peak index steps are integers >= 1, so
//!   `dmin=0.3` rejects nothing, exactly like the ported `dmin=0`.
//! - SciPy `median_filter(size=51, mode='nearest')` for the continuum.
//! - The SciPy fallback: `median_filter(size=3, mode='nearest')`, then `find_peaks(height, prominence, distance=2)`.
//! - `dap_tools.find_redshift_weights` with REFERENCE_LINES / LINE_WEIGHTS / LINE_GROUPS, or a reference catalogue
//!   filtered by `gas_velocity_reference_lines`.
//!
//! `plot=True` is refused (matplotlib).
use crate::dap_models::gas_velocity_reference_lines;
use crate::npcompat::{ni_select, np_interp, np_median, py_format_f};
use crate::redshift::{find_peaks, find_redshift_weights_general, median3_nearest, peak_finder, WeightOpts, WeightedSolution,
                      LINE_GROUPS, LINE_WEIGHTS, REFERENCE_LINES};

/// `estimate_gas_redshift` keyword arguments.
#[derive(Clone, Debug)]
pub struct GasRedshiftOpts {
    pub z: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub peak_threshold: f64,
    pub n_cut_peaks: f64,
    pub velocity_tolerance: f64,
    pub min_matches: f64,
    pub plot: bool,
    pub verbose: bool,
    pub reference_wavelength_range: Option<(f64, f64)>,
    pub sn_weighted: bool,
}

impl Default for GasRedshiftOpts {
    fn default() -> Self {
        Self { z: 0.0, z_min: -0.003, z_max: 0.005, peak_threshold: 1.0, n_cut_peaks: 2.0, velocity_tolerance: 15.0,
               min_matches: 3.0, plot: false, verbose: false, reference_wavelength_range: None, sn_weighted: false }
    }
}

/// The result: `z`, plus the best solution and all solutions, which the `return_details` /
/// `return_all_solutions` dictionaries are built from. Without a match, `best` is None and `solutions` is empty.
#[derive(Clone, Debug)]
pub struct GasRedshift { pub z: f64, pub best: Option<WeightedSolution>, pub solutions: Vec<WeightedSolution> }

/// `scipy.ndimage.median_filter(x, size=k, mode='nearest')` for a 1-D float64 array (origin 0).
pub fn median_filter_nearest(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len() as isize;
    let half = (k / 2) as isize;
    let mut buf = vec![0f64; k];
    (0..n).map(|c| {
        for (j, b) in buf.iter_mut().enumerate() {
            *b = x[(c - half + j as isize).clamp(0, n - 1) as usize];
        }
        ni_select(&mut buf, 0, k - 1, k / 2)
    }).collect()
}

/// Python builtin `max(a, b, ...)`: the first argument is kept unless a later one is greater.
fn py_max(v: &[f64]) -> f64 { v[1..].iter().fold(v[0], |m, &b| if b > m { b } else { m }) }

/// `estimate_gas_redshift(wl, flux, eflux, ..., bad_pixel_mask, reference_catalog)`.
/// - `reference_catalog` is (ids as `str(id)`, float64 wl).
/// - The printed (verbose) text goes to stdout.
pub fn estimate_gas_redshift(wl: &[f64], flux: &[f64], eflux: &[f64], o: &GasRedshiftOpts, bad_pixel_mask: Option<&[bool]>,
                             reference_catalog: Option<(&[String], &[f64])>) -> Result<GasRedshift, String> {
    let n = wl.len();
    if flux.len() != n || eflux.len() != n {
        return Err("ValueError: wl, flux, eflux must be matching 1D arrays".into());
    }
    if n < 5 || !wl.iter().all(|v| v.is_finite()) || !wl.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err("ValueError: wl must have at least five finite increasing pixels".into());
    }
    if o.z_min > o.z_max || o.min_matches < 1.0 {
        return Err("ValueError: Invalid redshift range or min_matches".into());
    }
    if o.plot { return Err("Unsupported: estimate_gas_redshift plot=True (matplotlib)".into()); }
    let bad: Vec<bool> = match bad_pixel_mask {
        None => vec![false; n],
        Some(b) => {
            if b.len() != n { return Err("ValueError: bad_pixel_mask must have the same shape as wl".into()); }
            b.to_vec()
        }
    };
    let input = || GasRedshift { z: o.z, best: None, solutions: vec![] };
    let measured: Vec<bool> = (0..n).map(|i| !bad[i] && flux[i].is_finite() && eflux[i].is_finite() && eflux[i] > 0.0).collect();
    let n_meas = measured.iter().filter(|&&b| b).count() as f64;
    if n_meas < py_max(&[5.0, o.min_matches]) {
        if o.verbose { println!("# Gas redshift: too few unmasked measurements; using input z"); }
        return Ok(input());
    }
    let mut detection = flux.to_vec();
    if measured.iter().any(|&b| !b) {
        let xm: Vec<f64> = (0..n).filter(|&i| measured[i]).map(|i| wl[i]).collect();
        let fm: Vec<f64> = (0..n).filter(|&i| measured[i]).map(|i| flux[i]).collect();
        let xu: Vec<f64> = (0..n).filter(|&i| !measured[i]).map(|i| wl[i]).collect();
        let fu = np_interp(&xu, &xm, &fm);
        for (k, i) in (0..n).filter(|&i| !measured[i]).enumerate() { detection[i] = fu[k]; }
    }
    let continuum = median_filter_nearest(&detection, 51);
    let signal: Vec<f64> = (0..n).map(|i| detection[i] - continuum[i]).collect();
    let good: Vec<f64> = (0..n).filter(|&i| measured[i]).map(|i| signal[i]).collect();
    let med_s = np_median(&good);
    let dev: Vec<f64> = good.iter().map(|&v| (v - med_s).abs()).collect();
    let scatter = 1.4826 * np_median(&dev);
    let em: Vec<f64> = (0..n).filter(|&i| measured[i]).map(|i| eflux[i]).collect();
    let pixel_noise = np_median(&em);
    let diffs: Vec<f64> = wl.windows(2).map(|p| p[1] - p[0]).collect();
    let dw = np_median(&diffs);

    let (mut rest, mut names): (Vec<f64>, Vec<String>) = match reference_catalog {
        None => (REFERENCE_LINES.iter().map(|r| r.1).collect(), REFERENCE_LINES.iter().map(|r| r.0.to_string()).collect()),
        Some((ids, cwl)) => {
            let keep = gas_velocity_reference_lines(cwl);
            let r: Vec<f64> = (0..cwl.len()).filter(|&i| keep[i]).map(|i| cwl[i]).collect();
            let nm: Vec<String> = (0..cwl.len()).filter(|&i| keep[i]).map(|i| format!("{}_{}", ids[i], py_format_f(cwl[i], 2))).collect();
            if r.is_empty() { return Ok(input()); }
            (r, nm)
        }
    };
    if let Some((lo, hi)) = o.reference_wavelength_range {
        let keep: Vec<bool> = rest.iter().map(|&w| w >= lo && w <= hi).collect();
        names = names.into_iter().zip(&keep).filter(|(_, &k)| k).map(|(s, _)| s).collect();
        rest = rest.into_iter().zip(&keep).filter(|(_, &k)| k).map(|(w, _)| w).collect();
        if rest.is_empty() { return Ok(input()); }
    }
    let margin: Vec<f64> = rest.iter().map(|&r| {
        let a = 1.5 * dw;
        let b = r * (1.0 + o.z_max) * o.velocity_tolerance / 299792.458;
        if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a }
    }).collect();
    let allowed: Vec<bool> = wl.iter().map(|&w| rest.iter().zip(&margin).any(|(&r, &m)| {
        w >= r * (1.0 + o.z_min) - m && w <= r * (1.0 + o.z_max) + m
    })).collect();
    let clean = |idx: &[i64]| -> Vec<usize> {
        let mut v: Vec<usize> = idx.iter().filter(|&&i| i >= 0 && (i as usize) < n).map(|&i| i as usize).collect();
        v.sort_unstable();
        v.dedup();
        v.into_iter().filter(|&i| measured[i] && allowed[i] && signal[i] > 0.0 && signal[i] > o.n_cut_peaks * eflux[i]).collect()
    };
    let mut log = Vec::new();
    let pk = peak_finder(wl, &detection, 2, o.peak_threshold, 0, o.verbose, &mut log);
    for l in &log { println!("{l}"); }
    let w_peaks: Vec<f64> = pk.wave_hyperb.iter().copied().filter(|v| v.is_finite()).collect();
    let j: Vec<i64> = w_peaks.iter().map(|&w| {
        let s = wl.partition_point(|&x| x < w) as i64; // np.searchsorted, side='left'
        let jj = s.clamp(0, n as i64 - 1);
        let jl = (jj - 1).max(0);
        if (wl[jl as usize] - w).abs() < (wl[jj as usize] - w).abs() { jl } else { jj }
    }).collect();
    let primary = clean(&j);

    let refined = |idx: &[usize]| -> Vec<f64> {
        let mut c: Vec<f64> = idx.iter().map(|&i| wl[i]).collect();
        for (k, &i) in idx.iter().enumerate() {
            if i < 1 || i + 1 >= n || !(measured[i - 1] && measured[i] && measured[i + 1]) { continue; }
            let (yl, ym, yr) = (signal[i - 1], signal[i], signal[i + 1]);
            let curvature = yl - 2.0 * ym + yr;
            if curvature < -1e-12 {
                let dx = 0.5 * (yl - yr) / curvature;
                if dx.is_finite() && dx.abs() <= 0.75 {
                    c[k] += dx * 0.5 * (wl[i + 1] - wl[i - 1]);
                }
            }
        }
        c
    };
    let weights: Vec<(String, f64)> = LINE_WEIGHTS.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let groups: Vec<(String, Vec<String>, f64)> =
        LINE_GROUPS.iter().map(|(g, m, b)| (g.to_string(), m.iter().map(|s| s.to_string()).collect(), *b)).collect();
    let do_match = |idx: &[usize]| -> Result<Vec<WeightedSolution>, String> {
        if (idx.len() as f64) < o.min_matches { return Ok(vec![]); }
        let obs = refined(idx);
        let sn: Option<Vec<f64>> = if o.sn_weighted {
            Some(idx.iter().map(|&i| { let r = signal[i] / eflux[i]; if r.is_nan() { f64::NAN } else if r > 0.0 { r } else { 0.0 } }).collect())
        } else { None };
        let w = WeightOpts { names: Some(&names), line_weights: Some(&weights), line_groups: &groups, zmin: o.z_min, zmax: o.z_max,
                             velocity_tolerance: o.velocity_tolerance, min_matches: o.min_matches.ceil() as i64, relativistic: true,
                             merge_velocity: 50.0, residual_weight: 0.5, obs_sn: sn.as_deref() };
        find_redshift_weights_general(&rest, &obs, &w)
    };
    let mut solutions = do_match(&primary)?;
    let mut candidate_count = primary.len();
    if solutions.is_empty() {
        let smooth = median3_nearest(&signal);
        let height = py_max(&[o.peak_threshold * scatter, o.n_cut_peaks * pixel_noise, 0.0]);
        let prominence = py_max(&[0.5 * scatter, 0.5 * pixel_noise, 1e-12]);
        let cand: Vec<i64> = find_peaks(&smooth, height, prominence, 2.0).into_iter().map(|i| i as i64).collect();
        let secondary = clean(&cand);
        let mut all: Vec<usize> = primary.iter().chain(&secondary).copied().collect();
        all.sort_unstable();
        all.dedup();
        candidate_count = all.len();
        solutions = do_match(&all)?;
        if o.verbose {
            println!("# Gas redshift: {} primary peaks, {} secondary peaks, {} unique significant peaks",
                     primary.len(), secondary.len(), candidate_count);
        }
    }
    if solutions.is_empty() {
        if o.verbose { println!("# Gas redshift: no weighted match; using input z={}", py_format_f(o.z, 8)); }
        return Ok(input());
    }
    let z_best = solutions[0].z;
    if o.verbose {
        println!("# Gas redshift: z={}; {} significant catalog-compatible peaks", py_format_f(z_best, 8), candidate_count);
    }
    Ok(GasRedshift { z: z_best, best: Some(solutions[0].clone()), solutions })
}
