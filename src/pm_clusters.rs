//! `dap_tools.emission_line_data_issue`, `gas_width.invalid_line_fit` (exact replication) and
//! `dap_core.fit_rss_pm_clusters` (plot=False, verbose=False).
//!
//! Replicated details: Python's `sum()` of per-line profiles starts from integer 0 (elementwise `0.0 + p`), `np.sum`
//! pairwise sums, builtin `max` (first argument kept unless the second is greater), `np.gradient` (unit spacing),
//! `np.nan_to_num` of the FIT3D background, NumPy `mean`/`std`/`median`/`nanmax`, and Python float `**2` (pow,
//! OverflowError on overflow) in the EW error. The unconditional "invalid fit" print is returned by the `_log` variants.
use crate::npcompat::{np_interp, np_median, np_sum, py_format_f};
use crate::strong_priority::MTable;

/// NumPy `np.gradient(w)` (unit spacing, edge_order=1). Python raises ValueError below two samples.
fn np_gradient(w: &[f64]) -> Result<Vec<f64>, String> {
    let n = w.len();
    if n < 2 {
        return Err("Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into());
    }
    let mut d = vec![0.0; n];
    for i in 1..n - 1 {
        d[i] = (w[i + 1] - w[i - 1]) / 2.0;
    }
    d[0] = (w[1] - w[0]) / 1.0;
    d[n - 1] = (w[n - 1] - w[n - 2]) / 1.0;
    Ok(d)
}

fn np_mean(a: &[f64]) -> f64 { np_sum(a) / a.len() as f64 }

thread_local! {
    /// The `stellar_model` handed to `fit_rss_pm_clusters` is a float32 array (the RSS `output_model[1]` in the
    /// lvm-dap-conf Stage 1, or a float32 integrated model): `fit_rss_pm_clusters` does not convert it, so NumPy
    /// takes the continuum median and std of the slices in float32 (dap_core.py 7238-7245).
    /// `reconstruct_pm_from_strong` converts to float64 and does not use this switch.
    static STELLAR_F32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The float32 stellar-model switch of this thread (fibre pools carry it into their worker threads).
pub fn stellar_f32() -> bool { STELLAR_F32.with(|c| c.get()) }

/// Run `f` with the float32 stellar-model semantics on or off (restored afterwards).
pub fn with_stellar_f32<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = STELLAR_F32.with(|c| c.replace(on));
    let r = f();
    STELLAR_F32.with(|c| c.set(old));
    r
}

/// `float(np.median(cont))`, `float(np.std(cont))` of a finite stellar-model slice, in the model's dtype.
pub fn continuum_stats(cont: &[f64]) -> (f64, f64) {
    if STELLAR_F32.with(|c| c.get()) {
        let c32: Vec<f32> = cont.iter().map(|&x| x as f32).collect();
        let m = crate::npcompat::np_sum(&c32) / c32.len() as f32;
        let d: Vec<f32> = c32.iter().map(|&v| (v - m) * (v - m)).collect();
        let sd = (crate::npcompat::np_sum(&d) / c32.len() as f32).sqrt();
        (np_median(&c32) as f64, sd as f64)
    } else {
        (np_median(cont), np_std(cont))
    }
}

/// `np.std(a)` (ddof=0).
fn np_std(a: &[f64]) -> f64 {
    let m = np_mean(a);
    let d: Vec<f64> = a.iter().map(|&v| (v - m) * (v - m)).collect();
    (np_sum(&d) / a.len() as f64).sqrt()
}

/// Python builtin `max(a, b)`.
fn py_max(a: f64, b: f64) -> f64 { if b > a { b } else { a } }

/// `np.nan_to_num` for float64.
fn nan_to_num(x: f64) -> f64 { if x.is_nan() { 0.0 } else if x == f64::INFINITY { f64::MAX } else if x == f64::NEG_INFINITY { f64::MIN } else { x } }

/// `emission_line_data_issue(wl, flux, eflux, line_wavelengths, redshift, fit_padding, error_scale,
/// local_window)`: the reference message, or None. Python raises ValueError for an empty line list (np.min).
pub fn emission_line_data_issue(wl: &[f64], flux: &[f64], eflux: &[f64], lines: &[f64], redshift: f64, fit_padding: f64,
                                error_scale: f64, local_window: f64) -> Result<Option<String>, String> {
    if lines.is_empty() {
        return Err("zero-size array to reduction operation minimum which has no identity".into());
    }
    let observed: Vec<f64> = lines.iter().map(|&l| l * (1.0 + redshift)).collect();
    let red = |f: fn(f64, f64) -> bool| observed[1..].iter().fold(observed[0], |m, &b| if m.is_nan() || b.is_nan() { f64::NAN } else if f(b, m) { b } else { m });
    let w_min = red(|b, m| b < m) - fit_padding;
    let w_max = red(|b, m| b > m) + fit_padding;
    let valid: Vec<usize> = (0..wl.len())
        .filter(|&i| wl[i] > w_min && wl[i] < w_max && wl[i].is_finite() && flux[i].is_finite() && eflux[i].is_finite())
        .collect();
    if valid.len() < 5 {
        return Ok(Some(format!("Insufficient valid data between {} and {} Angstrom.", py_format_f(w_min, 2), py_format_f(w_max, 2))));
    }
    if !valid.iter().any(|&i| { let e = error_scale * eflux[i].abs(); e.is_finite() && e > 0.0 }) {
        return Ok(Some("eflux does not contain positive uncertainties.".into()));
    }
    for (&rest, &obs) in lines.iter().zip(&observed) {
        if !(0..wl.len()).any(|i| wl[i] > obs - local_window && wl[i] < obs + local_window && flux[i].is_finite()) {
            return Ok(Some(format!("No valid data around the line at {} Angstrom.", py_format_f(rest, 2))));
        }
    }
    Ok(None)
}

pub const FIT_VALIDITY_REL_TOL: f64 = 0.2;

/// `gas_width.invalid_line_fit(wave, gas, error, bad, centers, widths, fluxes, e_fluxes, sigma_cap, n_width,
/// n_sigma, background)`. `sigma_cap` has one value (broadcast) or one per center.
#[allow(clippy::too_many_arguments)]
pub fn invalid_line_fit(wave: &[f64], gas: &[f64], error: &[f64], bad: &[bool], centers: &[f64], widths: &[f64],
                        fluxes: &[f64], e_fluxes: &[f64], sigma_cap: &[f64], n_width: f64, n_sigma: f64,
                        background: Option<&[f64]>) -> Result<Vec<&'static str>, String> {
    let n = centers.len();
    if widths.len() != n || fluxes.len() != n || e_fluxes.len() != n {
        return Err("operands could not be broadcast together".into());
    }
    let cap: Vec<f64> = match sigma_cap.len() {
        1 => vec![sigma_cap[0]; n],
        m if m == n => sigma_cap.to_vec(),
        _ => return Err("sigma_cap could not be broadcast to the centers".into()),
    };
    let gas: Vec<f64> = match background {
        Some(b) => gas.iter().zip(b).map(|(&g, &v)| g - nan_to_num(v)).collect(),
        None => gas.to_vec(),
    };
    let finite: Vec<bool> = (0..n)
        .map(|k| fluxes[k].is_finite() && e_fluxes[k].is_finite() && centers[k].is_finite() && widths[k].is_finite() && widths[k] > 0.0)
        .collect();
    let dl = np_gradient(wave)?;
    let mut reasons = Vec::with_capacity(n);
    for k in 0..n {
        if !finite[k] {
            reasons.push("non-finite flux, error or width");
            continue;
        }
        if e_fluxes[k] > fluxes[k].abs() {
            reasons.push("flux error larger than flux");
            continue;
        }
        // np.minimum propagates NaN
        let wk = if widths[k].is_nan() || cap[k].is_nan() { f64::NAN } else if cap[k] < widths[k] { cap[k] } else { widths[k] };
        let window: Vec<bool> = wave.iter().map(|&w| (w - centers[k]).abs() <= n_width * wk).collect();
        let ok: Vec<usize> = (0..wave.len()).filter(|&i| window[i] && !bad[i] && gas[i].is_finite()).collect();
        let eterms: Vec<f64> = (0..wave.len())
            .filter(|&i| window[i] && !bad[i] && error[i].is_finite() && error[i] > 0.0)
            .map(|i| { let t = error[i] * dl[i]; t * t })
            .collect();
        let sigma_ap = if eterms.is_empty() { f64::NAN } else { np_sum(&eterms).sqrt() };
        if ok.is_empty() || !sigma_ap.is_finite() {
            reasons.push("no valid pixels in the line window");
            continue;
        }
        let a_terms: Vec<f64> = ok.iter().map(|&i| gas[i] * dl[i]).collect();
        let a = np_sum(&a_terms);
        let root = (2.0 * std::f64::consts::PI).sqrt();
        let mut profile = vec![0.0f64; ok.len()];
        for j in (0..n).filter(|&j| finite[j]) {
            let (c, w, f) = (centers[j], widths[j], fluxes[j]);
            let amp = f / (root * w);
            for (p, &i) in profile.iter_mut().zip(&ok) {
                let u = (wave[i] - c) / w;
                *p = *p + amp * (-0.5 * (u * u)).exp();
            }
        }
        let m_terms: Vec<f64> = profile.iter().zip(&ok).map(|(&p, &i)| p * dl[i]).collect();
        let m = np_sum(&m_terms);
        let tol = py_max(n_sigma * sigma_ap, FIT_VALIDITY_REL_TOL * a.abs());
        reasons.push(if widths[k] >= 0.999 * cap[k] && m.abs() > a.abs() + tol {
            "width at the maximum with flux above the aperture flux"
        } else {
            ""
        });
    }
    Ok(reasons)
}

#[cfg(feature = "openblas64")]
pub use fit::*;

#[cfg(feature = "openblas64")]
mod fit {
    use super::*;
    use crate::dap_models::{pm_fit3d_background, str_to_bool, BoolArg};
    use crate::dap_pm::{choose_fit3d_recovery, pm_cluster_weighted_errors, score_pm_cluster_common_pixels};
    use crate::emission_system::{fit_emission_line_system, SystemError, SystemOpts};
    use crate::fit_elines::ElinesFit;
    use crate::local_candidates::gas_sigma_max_observed::gas_sigma_max_observed;
    use crate::pm_reconstruct::{fit_pm_cluster_scipy, get0, py_sq, set_scalar, PmScipyArgs, PmScipyError};
    use crate::rng::LegacyRandomState;

    /// Python `args.pm_fit3d_recovery` (a bool or a text value parsed by `str_to_bool`).
    #[derive(Clone, Debug)]
    pub enum RecoveryArg { Bool(bool), Text(String) }

    /// The `args` attributes read by `fit_rss_pm_clusters` (and `fit_pm_cluster_scipy`).
    #[derive(Clone, Debug)]
    pub struct PmClusterArgs {
        /// `float(args.sigma[3])`.
        pub sigma3: f64,
        /// `float(getattr(args, 'sigma_gas', np.nan))`.
        pub sigma_gas: f64,
        /// `str(getattr(args, 'pm_fit_engine', 'fit3d'))`.
        pub engine: String,
        /// `getattr(args, 'pm_fit3d_recovery', False)`.
        pub recovery: RecoveryArg,
        /// `float(getattr(args, 'velocity_tolerance', 30.0))`; also used by the SciPy fit.
        pub velocity_tolerance: f64,
        pub line_group_window_n_sigma: f64,
        pub best_degenerate_n_sigma: f64,
        pub scipy: PmScipyArgs,
    }

    impl Default for PmClusterArgs {
        fn default() -> Self {
            Self { sigma3: 350.0, sigma_gas: f64::NAN, engine: "fit3d".into(), recovery: RecoveryArg::Bool(false),
                   velocity_tolerance: 30.0, line_group_window_n_sigma: 3.0, best_degenerate_n_sigma: 2.0,
                   scipy: PmScipyArgs::default() }
        }
    }

    #[derive(Debug)]
    pub enum PmcError {
        /// An exception raised by the FIT3D system fit (message), re-raised as in Python.
        Fit3d(String),
        /// An exception raised by `fit_pm_cluster_scipy` with engine 'scipy'.
        Scipy(String),
        /// argparse.ArgumentTypeError from `str_to_bool`.
        ArgType(String),
        /// ValueError from the PM scoring or weighted-error helpers.
        Value(String),
        /// OverflowError of Python float `**2` in the EW error.
        Overflow(String),
        /// Operations the port refuses (non-float64 target column, ragged FIT3D parameters, SciPy refusals).
        Unsupported(String),
        /// KeyError (message as Python's `str(KeyError)`).
        Key(String),
        /// An error raised by `fixed_group_amplitudes`.
        Group(crate::pm_reconstruct::PmError),
    }

    /// FIT3D parameters as (row-major data, ncol).
    type Params = (Vec<f64>, usize);
    type Candidate = (Params, Params);

    fn flat(rows: &[Vec<f64>]) -> Result<Params, PmcError> {
        let ncol = rows.first().map_or(0, |r| r.len());
        if rows.iter().any(|r| r.len() != ncol) {
            return Err(PmcError::Unsupported("ragged FIT3D parameter rows".into()));
        }
        Ok((rows.concat(), ncol))
    }

    fn system_params(e: &ElinesFit) -> Result<Candidate, PmcError> {
        let (m, s) = match e {
            ElinesFit::Rnd(x) => (&x.final_fit_params_mean, &x.final_fit_params_std),
            ElinesFit::Lm(x) => (&x.final_fit_params_mean, &x.final_fit_params_std),
        };
        Ok((flat(m)?, flat(s)?))
    }

    fn at(p: &Params, r: usize, c: usize) -> Result<f64, PmcError> {
        let (d, nc) = p;
        if c >= *nc || r * nc + c >= d.len() {
            return Err(PmcError::Unsupported(format!("IndexError: index ({r}, {c}) out of bounds")));
        }
        Ok(d[r * nc + c])
    }

    fn tab_err(e: crate::pm_reconstruct::PmError) -> PmcError { PmcError::Unsupported(format!("{e:?}")) }

    const FIELDS: [&str; 8] = ["flux", "e_flux", "vel", "e_vel", "disp", "e_disp", "EW", "e_EW"];

    fn key(id: &str, wl: f64) -> String { format!("{id}_{}", py_format_f(wl, 2)) }

    /// `fit_rss_pm_clusters(wl, gas_spec, eflux, lsf, stellar_model, pm_clusters, tab_PM, z, args, i_fib=...,
    /// gas_fit_halfwidth, gas_velocity_fixed, z_gas_input, bad_pixel_mask, fit3d_bootstrap_strong,
    /// empirical_errors, plot=False, verbose=False)`. Clusters are (ids, float64 rest wavelengths). The legacy
    /// RandomState is NumPy's global state used by the FIT3D fits.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_rss_pm_clusters(wl: &[f64], gas: &[f64], eflux: &[f64], lsf: &[f64], stellar: &[f64],
                               clusters: &[(Vec<String>, Vec<f64>)], tab: &mut MTable, z: f64, args: &PmClusterArgs,
                               gas_fit_halfwidth: Option<f64>, gas_velocity_fixed: bool, z_gas_input: Option<f64>,
                               bad: Option<&[bool]>, bootstrap: Option<&mut MTable>, empirical_errors: bool,
                               rng: &mut LegacyRandomState) -> Result<(), PmcError> {
        let mut log = Vec::new();
        fit_rss_pm_clusters_log(wl, gas, eflux, lsf, stellar, clusters, tab, z, args, gas_fit_halfwidth, gas_velocity_fixed, z_gas_input,
                                bad, bootstrap, empirical_errors, rng, 0, &mut log)
    }

    /// `fit_rss_pm_clusters` with `i_fib` and the printed text (the unconditional per-line invalid-fit message;
    /// the other prints are verbose-only and verbose is False).
    #[allow(clippy::too_many_arguments)]
    pub fn fit_rss_pm_clusters_log(wl: &[f64], gas: &[f64], eflux: &[f64], lsf: &[f64], stellar: &[f64],
                                   clusters: &[(Vec<String>, Vec<f64>)], tab: &mut MTable, z: f64, args: &PmClusterArgs,
                                   gas_fit_halfwidth: Option<f64>, gas_velocity_fixed: bool, z_gas_input: Option<f64>,
                                   bad: Option<&[bool]>, mut bootstrap: Option<&mut MTable>, empirical_errors: bool,
                                   rng: &mut LegacyRandomState, i_fib: i64, log: &mut Vec<String>) -> Result<(), PmcError> {
        let c_const = 299792.458; // pyFIT3D constants __c__
        for (ids, rest) in clusters {
            if ids.is_empty() {
                continue;
            }
            let names: Vec<String> = ids.iter().zip(rest).map(|(i, &w)| key(i, w)).collect();
            let obs: Vec<f64> = rest.iter().map(|&r| r * (1.0 + z)).collect();
            let local_lsf = np_interp(&obs, wl, lsf);
            let good_lsf: Vec<f64> = local_lsf.iter().copied().filter(|v| v.is_finite() && *v > 0.0).collect();
            let issue = emission_line_data_issue(wl, gas, eflux, rest, z, 30.0, 1.0, 50.0).map_err(PmcError::Value)?;
            if issue.is_some() || good_lsf.is_empty() {
                for name in &names {
                    for f in FIELDS {
                        let col = format!("{f}_{name}_pm");
                        set_scalar(tab, &col, f64::NAN).map_err(tab_err)?;
                        if let Some(b) = bootstrap.as_deref_mut() { set_scalar(b, &col, f64::NAN).map_err(tab_err)?; }
                    }
                }
                continue;
            }
            let sigma_guess = np_mean(&good_lsf);
            let sigma_scatter = np_std(&good_lsf);
            let sigma_min = py_max(1e-3, 0.8 * sigma_guess - sigma_scatter);
            let gmax = gas_sigma_max_observed(&obs, &local_lsf, args.sigma3, Some(args.sigma_gas));
            let nanmax = gmax.iter().copied().filter(|v| !v.is_nan()).fold(f64::NAN, |m, b| if m.is_nan() || b > m { b } else { m });
            let sigma_max = py_max(sigma_min * 1.01, nanmax);

            let engine = args.engine.to_lowercase();
            let fit3d_engine = engine == "fit3d" || engine == "both";
            let recovery_enabled = fit3d_engine && match &args.recovery {
                RecoveryArg::Bool(b) => str_to_bool(BoolArg::Bool(*b)),
                RecoveryArg::Text(s) => str_to_bool(BoolArg::Text(s)),
            }.map_err(PmcError::ArgType)?;
            let mut fit3d: Option<Candidate> = None;
            let mut scipy: Option<Candidate> = None;
            let vrange = gas_fit_halfwidth.unwrap_or(args.velocity_tolerance);
            let fixed = gas_velocity_fixed && z_gas_input.is_some();
            let opts = |sigma: f64, v0: Option<f64>| SystemOpts {
                redshift: z, fit_padding: 30.0, velocity_range: vrange, fixed_velocity: fixed, sigma_guess: sigma,
                sigma_bounds: (sigma_min, sigma_max), error_scale: 1.0, n_mc: 30, n_loops: 5, tie_kinematics: true,
                add_background: true, bg_order: 1, initial_velocity: v0, ..SystemOpts::default()
            };
            if fit3d_engine {
                match fit_emission_line_system(wl, gas, eflux, rest, &opts(sigma_guess, None), bad, rng) {
                    Ok(r) => fit3d = Some(system_params(&r.fit)?),
                    Err(SystemError::Insufficient(_)) => {}
                    Err(e) => {
                        if engine == "fit3d" && !recovery_enabled {
                            return Err(PmcError::Fit3d(format!("{e:?}")));
                        }
                    }
                }
                if recovery_enabled {
                    let mut restart_v = None;
                    let mut restart_sigma = sigma_guess;
                    if let Some((p, _)) = &fit3d {
                        if !p.0.is_empty() && p.1 >= 4 {
                            let v = at(p, 0, 3)?;
                            if v.is_finite() { restart_v = Some(v); }
                            let s = at(p, 0, 2)?;
                            if s.is_finite() && s > 0.0 {
                                // np.clip(s, lo, hi) = minimum(maximum(s, lo), hi)
                                let lo_c = if s.is_nan() || sigma_min.is_nan() { f64::NAN } else if sigma_min > s { sigma_min } else { s };
                                restart_sigma = if lo_c.is_nan() || sigma_max.is_nan() { f64::NAN } else if sigma_max < lo_c { sigma_max } else { lo_c };
                            }
                        }
                    }
                    let second = match fit_emission_line_system(wl, gas, eflux, rest, &opts(restart_sigma, restart_v), bad, rng) {
                        Ok(r) => Some(system_params(&r.fit)?),
                        Err(_) => None,
                    };
                    let p1 = fit3d.as_ref().map(|c| (c.0 .0.as_slice(), c.0 .1));
                    let p2 = second.as_ref().map(|c| (c.0 .0.as_slice(), c.0 .1));
                    let (use_rec, _, _) = choose_fit3d_recovery(wl, gas, eflux, rest, z, p1, p2, bad)
                        .map_err(|crate::dap_pm::PmError::Value(m)| PmcError::Value(m))?;
                    let selected = if use_rec { second } else { fit3d.take() };
                    if selected.is_some() {
                        fit3d = selected;
                    }
                }
            }
            if engine == "scipy" || engine == "both" {
                let init = if engine == "both" { fit3d.as_ref().map(|c| c.0.clone()) } else { None };
                let shape = init.as_ref().map(|(d, nc)| vec![if *nc == 0 { 0 } else { d.len() / nc }, *nc]);
                let init_ref = init.as_ref().zip(shape.as_ref()).map(|((d, _), s)| (d.as_slice(), s.as_slice()));
                match fit_pm_cluster_scipy(wl, gas, eflux, lsf, rest, z, &args.scipy, bad, Some((sigma_min, sigma_max)),
                                           init_ref, fixed, gas_fit_halfwidth) {
                    Ok((p, e)) => scipy = Some(((p, 4), (e, 4))),
                    Err(PmScipyError::Unsupported(m)) => return Err(PmcError::Unsupported(m)),
                    Err(e) => {
                        if engine == "scipy" {
                            return Err(PmcError::Scipy(format!("{e:?}")));
                        }
                    }
                }
            }
            let any = fit3d.is_some() || scipy.is_some();
            let winner_scipy;
            if engine == "both" || !any {
                let mut best: Option<(f64, bool)> = None;
                for (is_scipy, c) in [(false, &fit3d), (true, &scipy)] {
                    if let Some(((p, nc), _)) = c {
                        let s = score_pm_cluster_common_pixels(wl, gas, eflux, rest, p, *nc, z, bad, 30.0)
                            .map_err(|crate::dap_pm::PmError::Value(m)| PmcError::Value(m))?;
                        // min over (score, 0 for fit3d / 1 for scipy) among finite scores
                        if s.is_finite() && best.is_none_or(|(b, _)| s < b) {
                            best = Some((s, is_scipy));
                        }
                    }
                }
                match best {
                    None => {
                        for name in &names {
                            for f in FIELDS { set_scalar(tab, &format!("{f}_{name}_pm"), f64::NAN).map_err(tab_err)?; }
                        }
                        continue;
                    }
                    Some((_, s)) => winner_scipy = s,
                }
            } else {
                winner_scipy = engine == "scipy";
            }
            let (fit_params, fit_errors) = if winner_scipy { scipy.clone().unwrap() } else { fit3d.clone().unwrap() };
            let nl = ids.len();

            if let Some(b) = bootstrap.as_deref_mut() {
                let mut emp: Option<(Vec<f64>, f64, f64)> = None;
                if let Some((p, _)) = &fit3d {
                    if empirical_errors {
                        let fl: Vec<f64> = (0..nl).map(|i| at(p, i, 1)).collect::<Result<_, _>>()?;
                        emp = Some(pm_cluster_weighted_errors(wl, eflux, rest, &fl, at(p, 0, 3)?, at(p, 0, 2)?, bad, 30.0, true)
                            .map_err(|crate::dap_pm::PmError::Value(m)| PmcError::Value(m))?);
                    }
                }
                for (i, name) in names.iter().enumerate() {
                    for (ip, field) in [(1usize, "flux"), (2, "disp"), (3, "vel")] {
                        let value = match &fit3d { Some((p, _)) => at(p, i, ip)?, None => f64::NAN };
                        set_scalar(b, &format!("{field}_{name}_pm"), value).map_err(tab_err)?;
                        let mut evalue = match &fit3d { Some((_, e)) => at(e, i, ip)?, None => f64::NAN };
                        if let Some((fe, ve, de)) = &emp {
                            let o = match ip { 1 => fe[i], 2 => *de, _ => *ve };
                            if o.is_finite() { evalue = o; }
                        }
                        set_scalar(b, &format!("e_{field}_{name}_pm"), evalue).map_err(tab_err)?;
                    }
                }
            }

            let mut emp: Option<(Vec<f64>, f64, f64)> = None;
            if empirical_errors && !winner_scipy {
                let fl: Vec<f64> = (0..nl).map(|i| at(&fit_params, i, 1)).collect::<Result<_, _>>()?;
                emp = Some(pm_cluster_weighted_errors(wl, eflux, rest, &fl, at(&fit_params, 0, 3)?, at(&fit_params, 0, 2)?,
                                                      bad, 30.0, true)
                    .map_err(|crate::dap_pm::PmError::Value(m)| PmcError::Value(m))?);
            }
            for (i, name) in names.iter().enumerate() {
                let p = |c| at(&fit_params, i, c);
                let e = |c| at(&fit_errors, i, c);
                set_scalar(tab, &format!("flux_{name}_pm"), p(1)?).map_err(tab_err)?;
                set_scalar(tab, &format!("e_flux_{name}_pm"), e(1)?).map_err(tab_err)?;
                set_scalar(tab, &format!("vel_{name}_pm"), p(3)?).map_err(tab_err)?;
                set_scalar(tab, &format!("e_vel_{name}_pm"), e(3)?).map_err(tab_err)?;
                set_scalar(tab, &format!("disp_{name}_pm"), p(2)?).map_err(tab_err)?;
                set_scalar(tab, &format!("e_disp_{name}_pm"), e(2)?).map_err(tab_err)?;
                if let Some((fe, ve, de)) = &emp {
                    if fe[i].is_finite() { set_scalar(tab, &format!("e_flux_{name}_pm"), fe[i]).map_err(tab_err)?; }
                    if ve.is_finite() { set_scalar(tab, &format!("e_vel_{name}_pm"), *ve).map_err(tab_err)?; }
                    if de.is_finite() { set_scalar(tab, &format!("e_disp_{name}_pm"), *de).map_err(tab_err)?; }
                }
                let center = rest[i] * (1.0 + z);
                let cont: Vec<f64> = (0..wl.len())
                    .filter(|&k| wl[k] > center - 20.0 && wl[k] < center + 20.0 && stellar[k].is_finite())
                    .map(|k| stellar[k]).collect();
                let (cf, ecf) = if cont.is_empty() { (f64::NAN, f64::NAN) } else { continuum_stats(&cont) };
                let (ew, e_ew) = if !cf.is_finite() || cf.abs() < 1e-20 {
                    (f64::NAN, f64::NAN)
                } else {
                    let f = p(1)?;
                    let e_f = get0(tab, &format!("e_flux_{name}_pm")).map_err(tab_err)?;
                    let ew = -f / cf;
                    let a = py_sq(e_f / cf).map_err(|e| PmcError::Overflow(format!("{e:?}")))?;
                    let c2 = py_sq(cf).map_err(|e| PmcError::Overflow(format!("{e:?}")))?;
                    let b = py_sq(ecf * f / c2).map_err(|e| PmcError::Overflow(format!("{e:?}")))?;
                    (ew, (a + b).sqrt())
                };
                set_scalar(tab, &format!("EW_{name}_pm"), ew).map_err(tab_err)?;
                set_scalar(tab, &format!("e_EW_{name}_pm"), e_ew).map_err(tab_err)?;
            }
            let pm_value = |t: &MTable, field: &str| -> Result<Vec<f64>, PmcError> {
                names.iter().map(|n| get0(t, &format!("{field}_{n}_pm")).map_err(tab_err)).collect()
            };
            let vel = pm_value(tab, "vel")?;
            let centers: Vec<f64> = rest.iter().zip(&vel).map(|(&r, &v)| r * (1.0 + v / c_const)).collect();
            let zeros;
            let badv = match bad { Some(b) => b, None => { zeros = vec![false; wl.len()]; &zeros } };
            let background = if winner_scipy { None } else { pm_fit3d_background(wl, &fit_params.0, fit_params.1, nl) };
            let reasons = invalid_line_fit(wl, gas, eflux, badv, &centers, &pm_value(tab, "disp")?, &pm_value(tab, "flux")?,
                                           &pm_value(tab, "e_flux")?, &[sigma_max], args.line_group_window_n_sigma,
                                           args.best_degenerate_n_sigma, background.as_deref()).map_err(PmcError::Value)?;
            for (name, reason) in names.iter().zip(&reasons) {
                if reason.is_empty() {
                    continue;
                }
                log.push(format!("# Fiber {i_fib}, PM line {name}: invalid fit ({reason}); PM left undefined, BEST uses NP\n"));
                for f in FIELDS {
                    let col = format!("{f}_{name}_pm");
                    set_scalar(tab, &col, f64::NAN).map_err(tab_err)?;
                    if let Some(b) = bootstrap.as_deref_mut() { set_scalar(b, &col, f64::NAN).map_err(tab_err)?; }
                }
            }
        }
        Ok(())
    }

    /// `strong_priority.fit_primary_pm(wave, gas, errors, lsf, stellar, bad, catalog, groups, strong, flags, primary,
    /// width, args, row, index, fixed=...)`: catalogue and groups as (ids, float64 wl); `strong`/`flags` in catalogue
    /// order; `flux_lower_nsigma` is `getattr(args, 'pek_flux_lower_nsigma', None)`. Modifies `row` in place.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_primary_pm(wave: &[f64], gas: &[f64], errors: &[f64], lsf: &[f64], stellar: &[f64], bad: &[bool],
                          cat_ids: &[String], cat_wl: &[f64], groups: &[(Vec<String>, Vec<f64>)], strong: &[bool],
                          flags: &[bool], primary: f64, width: f64, args: &PmClusterArgs, flux_lower_nsigma: Option<f64>,
                          row: &mut MTable, fixed: bool, rng: &mut LegacyRandomState) -> Result<(), PmcError> {
        let mut log = Vec::new();
        fit_primary_pm_log(wave, gas, errors, lsf, stellar, bad, cat_ids, cat_wl, groups, strong, flags, primary, width, args,
                           flux_lower_nsigma, row, fixed, rng, 0, &mut log)
    }

    /// `fit_primary_pm` with `index` (passed on as `i_fib`) and the printed text of its PM cluster fits.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_primary_pm_log(wave: &[f64], gas: &[f64], errors: &[f64], lsf: &[f64], stellar: &[f64], bad: &[bool],
                              cat_ids: &[String], cat_wl: &[f64], groups: &[(Vec<String>, Vec<f64>)], strong: &[bool],
                              flags: &[bool], primary: f64, width: f64, args: &PmClusterArgs, flux_lower_nsigma: Option<f64>,
                              row: &mut MTable, fixed: bool, rng: &mut LegacyRandomState, index: i64,
                              log: &mut Vec<String>) -> Result<(), PmcError> {
        use crate::strong_priority::{clear_lines, fixed_group_amplitudes, line_keys};
        let cat_keys = line_keys(cat_ids, cat_wl);
        let lookup = |k: &str| cat_keys.iter().rposition(|c| c == k); // dict comprehension: the last index wins
        let z = primary / 299792.458; // component_scan.C_KMS
        for (gid, gwl) in groups {
            let gkeys = line_keys(gid, gwl);
            let idx: Vec<usize> = gkeys.iter().map(|k| lookup(k).ok_or_else(|| PmcError::Key(format!("'{k}'")))).collect::<Result<_, _>>()?;
            let s: Vec<bool> = idx.iter().map(|&j| strong[j]).collect();
            let use_: Vec<bool> = idx.iter().map(|&j| !flags[j]).collect();
            if !s.iter().any(|&b| b) || s.iter().all(|&b| b) {
                continue;
            }
            let pick = |m: &[bool]| -> (Vec<String>, Vec<f64>) {
                (gid.iter().zip(m).filter(|(_, &b)| b).map(|(x, _)| x.clone()).collect(),
                 gwl.iter().zip(m).filter(|(_, &b)| b).map(|(x, _)| *x).collect())
            };
            let anchors = pick(&s);
            let mut first = MTable { len: row.len, cols: vec![] };
            for name in ["id", "id_fib"] {
                first.cols.push(row.get(name).ok_or_else(|| PmcError::Key(format!("'{name}'")))?.clone());
            }
            fit_rss_pm_clusters_log(wave, gas, errors, lsf, stellar, std::slice::from_ref(&anchors), &mut first, z, args,
                                    Some(width), fixed, if fixed { Some(z) } else { None }, Some(bad), None, true, rng, index, log)?;
            for col in first.cols {
                match row.cols.iter_mut().find(|c| c.name == col.name) {
                    Some(c) => *c = col,
                    None => row.cols.push(col),
                }
            }
            let (uid, uwl) = pick(&use_);
            let akeys = line_keys(&anchors.0, &anchors.1);
            fixed_group_amplitudes(wave, gas, errors, lsf, bad, stellar, &uid, &uwl, &akeys, row, "_pm", flux_lower_nsigma)
                .map_err(PmcError::Group)?;
        }
        clear_lines(row, &cat_keys, flags, 1, flags.len(), "_pm");
        Ok(())
    }
}
