//! `dap_core.estimate_rss_gas_velocity_map(wl, rss_flux, rss_eflux, lsf_rss, tab_el, tab_pt, z_st, args,
//! bad_pixels, integrated_gas_z, integrated_lines, spatial_search_lines)` (LVM-DAP 2.1.6): the per-fibre gas-velocity
//! prepass of `lvm-dap-conf` before the full RSS emission-line fit.
//!
//! Reproduced branch by branch, in the reference order:
//! - The system redshift (`gas_prior_redshift`, else `args.redshift[0]`, else the median stellar redshift, else 0)
//!   and the stellar fallback map.
//! - The guarded initialisation (dimension, grid, configuration and coverage checks): any failure returns the
//!   fallback dict and prints its reason; exceptions there give 'unusable gas-map inputs'.
//! - The per-fibre loop: the good-pixel and LSF checks, `decompose_spectrum_masked_iterative` with
//!   `mask_nsigma = 3 + max(rest * half_width / c / sigma)`, then one of three measurements:
//!   - the Halpha-weighted seed (`measure_halpha_weighted_seed`),
//!   - the spatial peak seed (`measure_peak_seed`, keeping the Halpha slice for the joint filter),
//!   - the classic `estimate_gas_redshift` solutions with the line S/N test and the Halpha-only fallback.
//!   A Python exception inside the loop counts as a fibre failure; the progress bar is printed in `finally`.
//! - The Halpha identity guard, the joint or plain spatial seed filters, or the classic nearest/linear `griddata`
//!   map over the raw (ra, dec).
//! Rust-only `Unsupported` errors are never swallowed by the reference `except Exception` handlers: they are
//! returned, so that an unported path can never pass as a fibre failure.

use crate::gas_redshift::{estimate_gas_redshift, GasRedshiftOpts};
use crate::npcompat::{np_interp, np_median, np_sum, py_format_f, py_format_g, py_repr_f64};
use crate::py_ns::Ns;
use crate::pyyaml_dump::PyVal;
use crate::strong_priority::MTable;

const C_KMS: f64 = 299792.458;

/// A line catalogue (`tab_el` / `spatial_search_lines`): `str(line['id'])` and `float(line['wl'])`.
#[derive(Clone, Debug, Default)]
pub struct LineCat { pub id: Vec<String>, pub wl: Vec<f64> }

impl LineCat {
    fn take(&self, keep: &[bool]) -> LineCat {
        let idx: Vec<usize> = (0..self.wl.len()).filter(|&i| keep[i]).collect();
        LineCat { id: idx.iter().map(|&i| self.id[i].clone()).collect(), wl: idx.iter().map(|&i| self.wl[i]).collect() }
    }
    fn pairs(&self) -> Vec<(String, f64)> { self.id.iter().cloned().zip(self.wl.iter().copied()).collect() }
}

/// The returned dict. Only the keys of the branch taken are `Some`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GasMap {
    pub z_gas_measured: Vec<f64>,
    pub z_gas_interpolated: Vec<f64>,
    pub sn_gas: Vec<f64>,
    pub n_matches: Vec<i64>,
    pub source: Vec<String>,
    pub peak_wave: Option<Vec<f64>>,
    pub peak_flux: Option<Vec<f64>>,
    pub spatial_anchor: Option<Vec<bool>>,
    pub spatial_rejected: Option<Vec<bool>>,
    pub spatial_supported: Option<Vec<bool>>,
    pub neighbor_z: Option<Vec<f64>>,
    pub neighbor_velocity_std: Option<Vec<f64>>,
    pub neighbor_halpha_flux_guess: Option<Vec<f64>>,
    pub neighbor_halpha_flux_std: Option<Vec<f64>>,
    pub spatial_rejected_iteration: Option<Vec<i32>>,
    pub halpha_flux_guess: Option<Vec<f64>>,
    pub halpha_peak_sn: Option<Vec<f64>>,
    pub z_before_halpha_guard: Option<Vec<f64>>,
    pub halpha_identity_replaced: Option<Vec<bool>>,
}

fn pek_err(e: crate::pek_tools::PekError) -> String {
    match e {
        crate::pek_tools::PekError::Unsupported(m) => format!("Unsupported: {m}"),
        crate::pek_tools::PekError::Value(m) => format!("ValueError: {m}"),
        crate::pek_tools::PekError::LinAlg(m) => format!("LinAlgError: {m}"),
    }
}

fn is_unsupported(e: &str) -> bool { e.starts_with("Unsupported") }

/// `str(exc)` of a Python-style "Class: message" error.
fn exc_str(e: &str) -> String { e.split_once(": ").map(|(_, m)| m.to_string()).unwrap_or_else(|| e.to_string()) }

/// `np.interp(x, xp, fp, left=nan, right=nan)`.
fn interp_nan(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let (a, b) = (xp[0], xp[xp.len() - 1]);
    np_interp(x, xp, fp).into_iter().zip(x).map(|(v, &xv)| if xv < a || xv > b { f64::NAN } else { v }).collect()
}

/// `np.gradient(w)` (unit spacing, edge_order 1).
fn np_gradient(w: &[f64]) -> Result<Vec<f64>, String> {
    let n = w.len();
    if n < 2 { return Err("ValueError: Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.".into()); }
    let mut g = vec![0.0; n];
    for i in 1..n - 1 { g[i] = (w[i + 1] - w[i - 1]) / 2.0; }
    g[0] = (w[1] - w[0]) / 1.0;
    g[n - 1] = (w[n - 1] - w[n - 2]) / 1.0;
    Ok(g)
}

/// `np.searchsorted(a, v, side)`.
fn searchsorted(a: &[f64], v: f64, right: bool) -> usize {
    if right { a.partition_point(|&x| x <= v) } else { a.partition_point(|&x| x < v) }
}

/// `float(np.sum(gas[region] * dw[region]))` and `float(np.sqrt(np.sum((err[region] * dw[region])**2)))`.
fn line_flux(gas: &[f64], err: &[f64], dw: &[f64], region: &[bool]) -> (f64, f64) {
    let v: Vec<f64> = (0..gas.len()).filter(|&j| region[j]).map(|j| gas[j] * dw[j]).collect();
    let q: Vec<f64> = (0..gas.len()).filter(|&j| region[j]).map(|j| { let t = err[j] * dw[j]; t * t }).collect();
    (np_sum(&v), np_sum(&q).sqrt())
}

/// The inputs of one call.
pub struct GasMapInput<'a> {
    pub wl: &'a [f64],
    /// `rss_flux`, `rss_eflux` and `lsf_rss`: row-major `(nf, nw)`.
    pub flux: &'a [f64],
    pub eflux: &'a [f64],
    pub lsf: &'a [f64],
    pub nf: usize,
    pub tab_el: &'a LineCat,
    /// `tab_pt['ra']`, `tab_pt['dec']` as float.
    pub ra: &'a [f64],
    pub dec: &'a [f64],
    pub z_st: &'a [f64],
    pub bad_pixels: Option<&'a [bool]>,
    pub integrated_gas_z: Option<f64>,
    pub integrated_lines: Option<&'a MTable>,
    pub spatial_search_lines: Option<&'a LineCat>,
}

/// `estimate_rss_gas_velocity_map(...)`. Printed lines go to stdout as in the reference.
pub fn estimate_rss_gas_velocity_map(inp: &GasMapInput, args: &Ns) -> Result<GasMap, String> {
    let nf = inp.nf;
    let stellar_z = inp.z_st;
    let gas_prior = args.get("gas_prior_redshift").cloned().unwrap_or(PyVal::None);
    let z_sys_try = (|| -> Result<f64, String> {
        let v = if matches!(gas_prior, PyVal::None) {
            match args.attr("redshift")? {
                PyVal::List(l) | PyVal::Tuple(l) => l.first().cloned().ok_or("IndexError: list index out of range")?,
                PyVal::Str(s) => PyVal::Str(s.chars().next().ok_or("IndexError: string index out of range")?.to_string()),
                PyVal::None => return Err("TypeError: 'NoneType' object is not subscriptable".into()),
                PyVal::Int(_) | PyVal::Float(_) | PyVal::Bool(_) => return Err("TypeError: object is not subscriptable".into()),
                _ => return Err("Unsupported: args.redshift[0] of this value".into()),
            }
        } else { gas_prior.clone() };
        crate::py_ns::py_float(&v)
    })();
    let mut z_system = match z_sys_try {
        Ok(z) => z,
        Err(e) if is_unsupported(&e) => return Err(e),
        Err(_) => f64::NAN,
    };
    if !z_system.is_finite() {
        let st: Vec<f64> = stellar_z.iter().copied().filter(|v| v.is_finite()).collect();
        z_system = if st.is_empty() { 0.0 } else { np_median(&st) };
    }
    let mut stellar_fallback = vec![z_system; nf];
    if stellar_z.len() == nf {
        stellar_fallback = stellar_z.iter().map(|&z| if z.is_finite() { z } else { z_system }).collect();
    }
    let spatial_mode = args.bool_or("gas_map_spatial_peak_seed", false)?;
    let verbose = args.truthy_or("verbose", false)?;
    let fallback = |reason: &str| -> GasMap {
        println!("# Gas map: {reason}; using the interpolated stellar map");
        GasMap { z_gas_measured: vec![f64::NAN; nf], z_gas_interpolated: stellar_fallback.clone(), sn_gas: vec![f64::NAN; nf],
                 n_matches: vec![0; nf], source: vec!["stellar".into(); nf], ..Default::default() }
    };
    let diagnostic = |m: &str| if verbose { println!("# Gas map: {m}"); };

    // ---- guarded initialisation
    struct Init { select: Vec<usize>, w: Vec<f64>, bad: Vec<bool>, rest_min: f64, rest_max: f64, sn_cut: f64, n_matches_min: i64,
                  half_width: f64, lo: f64, hi: f64, catalog: LineCat, search_catalog: LineCat, coords: Vec<[f64; 2]> }
    let nw = inp.wl.len();
    let init = (|| -> Result<Result<Init, &'static str>, String> {
        let wave = inp.wl;
        if inp.flux.len() != nf * nw || inp.eflux.len() != inp.flux.len() || inp.lsf.len() != inp.flux.len() || stellar_z.len() != nf {
            return Ok(Err("inconsistent RSS prepass dimensions"));
        }
        if !wave.iter().all(|v| v.is_finite()) || !wave.windows(2).all(|p| p[1] - p[0] > 0.0) {
            return Ok(Err("invalid RSS wavelength grid"));
        }
        let bad = match inp.bad_pixels { None => vec![false; nf * nw], Some(b) => b.to_vec() };
        if bad.len() != nf * nw { return Ok(Err("invalid RSS bad-pixel mask dimensions")); }
        let rest_min = args.float_or("gas_map_wave_min", 6548.05)?;
        let rest_max = args.float_or("gas_map_wave_max", 6730.82)?;
        let sn_cut = args.float_or("gas_map_sn_cut", 5.0)?;
        let n_matches_min = args.int_or("gas_map_min_matches", 2)?;
        let half_width = args.float_or("gas_map_velocity_half_range_kms", 300.0)?;
        let pad = args.float_or("gas_map_padding", 60.0)?;
        if !(rest_min.is_finite() && rest_max.is_finite() && 0.0 < rest_min && rest_min < rest_max && sn_cut.is_finite() && sn_cut > 0.0
             && n_matches_min >= 1 && half_width.is_finite() && half_width > 0.0 && pad.is_finite() && pad >= 0.0 && z_system > -1.0) {
            return Ok(Err("invalid gas-map search configuration"));
        }
        let lo = z_system - half_width / C_KMS;
        let hi = z_system + half_width / C_KMS;
        if lo <= -1.0 { return Ok(Err("unusable gas-map redshift bounds")); }
        diagnostic(&format!("search centered on v={} km/s, half-width={} km/s ([{}, {}] km/s)", py_format_f(z_system * C_KMS, 1),
                            py_format_g(half_width, 6), py_format_f(lo * C_KMS, 1), py_format_f(hi * C_KMS, 1)));
        let select: Vec<usize> = (0..nw).filter(|&j| wave[j] >= (rest_min - pad) * (1.0 + lo) && wave[j] <= (rest_max + pad) * (1.0 + hi)).collect();
        if select.len() < 30 { return Ok(Err("insufficient [NII]--[SII] wavelength coverage")); }
        let w: Vec<f64> = select.iter().map(|&j| wave[j]).collect();
        let rc = &inp.tab_el.wl;
        let catalog = inp.tab_el.take(&rc.iter().map(|&x| x >= rest_min && x <= rest_max && x.is_finite()).collect::<Vec<_>>());
        if (catalog.wl.len() as i64) < n_matches_min { return Ok(Err("insufficient [NII]--[SII] reference lines")); }
        let mut search_catalog = catalog.clone();
        if let Some(s) = inp.spatial_search_lines {
            search_catalog = s.take(&s.wl.iter().map(|&x| x.is_finite() && x >= rest_min && x <= rest_max).collect::<Vec<_>>());
        }
        let keep = crate::dap_models::gas_velocity_reference_lines(&search_catalog.wl);
        let search_catalog = search_catalog.take(&keep);
        if inp.ra.len() != nf || inp.dec.len() != nf { return Ok(Err("inconsistent RSS fiber coordinates")); }
        let coords: Vec<[f64; 2]> = inp.ra.iter().zip(inp.dec).map(|(&a, &b)| [a, b]).collect();
        Ok(Ok(Init { select, w, bad, rest_min, rest_max, sn_cut, n_matches_min, half_width, lo, hi, catalog, search_catalog, coords }))
    })();
    let it = match init {
        Ok(Ok(i)) => i,
        Ok(Err(reason)) => return Ok(fallback(reason)),
        Err(e) if is_unsupported(&e) => return Err(e),
        Err(e) => { diagnostic(&format!("prepass initialization: {}", exc_str(&e))); return Ok(fallback("unusable gas-map inputs")); }
    };
    let Init { select, w, bad, rest_min, rest_max, sn_cut, n_matches_min, half_width, lo, hi, catalog, search_catalog, coords } = it;

    let mut prepass_method = crate::pyyaml_dump::py_str(&args.get_or("smooth_method", PyVal::Str("spline".into())))?;
    if prepass_method == "nspline" { prepass_method = "spline".into(); }
    let mut measured_z = vec![f64::NAN; nf];
    let mut sn = vec![f64::NAN; nf];
    let mut n_matched = vec![0i64; nf];
    let dw = np_gradient(&w)?;
    let mut n_failed = 0usize;
    let mut halpha_only = vec![false; nf];
    let use_halpha_only = args.bool_or("gas_map_halpha_only_fallback", false)?;
    let ha_rest = crate::redshift::REFERENCE_LINES.iter().find(|r| r.0 == "Halpha").unwrap().1;
    let spatial_rest = search_catalog.wl.clone();
    let halpha_eligible = inp.spatial_search_lines.is_none()
        || spatial_rest.iter().any(|&x| (x * 100.0).round_ties_even() / 100.0 == ha_rest);
    let joint_settings = if spatial_mode { joint_spatial_settings(args)? } else { None };
    let weighted_halpha = spatial_mode && args.bool_or("gas_map_halpha_weighted_seed", false)?;
    let mut line_weights: Vec<(String, f64)> = Vec::new();
    let mut halpha_cut = f64::NAN;
    let mut matched_halpha_flux = vec![f64::NAN; nf];
    if weighted_halpha {
        if joint_settings.is_none() { return Err("ValueError: Halpha-weighted seeds require joint spatial settings".into()); }
        if !(rest_min <= ha_rest && ha_rest <= rest_max) {
            return Err("ValueError: Halpha-weighted seeds require Halpha in the gas-map interval".into());
        }
        if !halpha_eligible { return Ok(fallback("Halpha absent from the spatial search catalogue")); }
        halpha_cut = crate::py_ns::py_float(args.attr("gas_map_spatial_peak_sn_cut")?)?;
        line_weights = crate::spatial_gas_seed::integrated_seed_weights(inp.integrated_lines, &search_catalog.pairs(), ha_rest, halpha_cut, lo, hi)?;
        if line_weights.len() == 1 {
            println!("# Halpha-primary gas seed: no eligible integrated support weights; using Halpha alone");
        }
        let d: Vec<String> = line_weights.iter().map(|(k, v)| format!("'{}': {}", k, py_repr_f64(*v))).collect();
        println!("# Halpha-primary gas seed line weights: {{{}}}", d.join(", "));
    }
    let mut ha_slice = 0..0;
    let mut ha_data: Vec<(usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<bool>)> = Vec::new();
    if joint_settings.is_some() && !weighted_halpha {
        let ia = (searchsorted(&w, ha_rest * (1.0 + lo), false) as i64 - 1).max(0) as usize;
        let ib = w.len().min(searchsorted(&w, ha_rest * (1.0 + hi), true) + 1);
        ha_slice = ia..ib.max(ia);
    }
    let mut peak_wave = vec![f64::NAN; nf];
    let mut peak_flux = vec![f64::NAN; nf];
    let peak_threshold = args.float_or("gas_map_peak_threshold", 2.0);
    let cfg_n = |name: &str, d: i64| args.int_or(name, d);
    for i in 0..nf {
        let res = (|| -> Result<(), String> {
            let row = |a: &[f64]| -> Vec<f64> { select.iter().map(|&j| a[i * nw + j]).collect() };
            let (f_s, e_s, l_s) = (row(inp.flux), row(inp.eflux), row(inp.lsf));
            let b_s: Vec<bool> = select.iter().map(|&j| bad[i * nw + j]).collect();
            let good: Vec<bool> = (0..w.len()).map(|j| !b_s[j] && f_s[j].is_finite() && e_s[j].is_finite() && e_s[j] > 0.0).collect();
            if good.iter().filter(|&&g| g).count() < 30 { return Ok(()); }
            let mut lsf_i = l_s.clone();
            let good_lsf: Vec<bool> = lsf_i.iter().map(|&v| v.is_finite() && v > 0.0).collect();
            if good_lsf.iter().filter(|&&g| g).count() < 2 { return Ok(()); }
            if !good_lsf.iter().all(|&g| g) {
                let xp: Vec<f64> = (0..w.len()).filter(|&j| good_lsf[j]).map(|j| w[j]).collect();
                let fp: Vec<f64> = (0..w.len()).filter(|&j| good_lsf[j]).map(|j| lsf_i[j]).collect();
                lsf_i = np_interp(&w, &xp, &fp);
            }
            let centers: Vec<f64> = catalog.wl.iter().map(|&x| x * (1.0 + z_system)).collect();
            let sigma_lines = interp_nan(&centers, &w, &lsf_i);
            if sigma_lines.iter().any(|&s| !s.is_finite() || s <= 0.0) { return Ok(()); }
            let ratios: Vec<f64> = catalog.wl.iter().zip(&sigma_lines).map(|(&x, &s)| x * half_width / C_KMS / s).collect();
            let mask_nsigma = 3.0 + ratios[1..].iter().fold(ratios[0], |m, &v| if v > m || v.is_nan() { v } else { m });
            let cfg = crate::decompose::FitCfg { method: prepass_method.clone(), degree: cfg_n("n_leg", 11)?, spline_k: 3, spline_s: 0.0, min_points_bin: 1 };
            let d = crate::decompose::decompose_spectrum_masked_iterative_with(
                &w, &f_s, cfg_n("n_narrow", 3)? as f64, cfg_n("n_medium", 5)? as f64, cfg_n("n_broad", 21)? as f64, Some(&catalog.wl),
                z_system, mask_nsigma, &lsf_i, Some(&b_s), None, cfg_n("n_iter", 5)?, &cfg)?;
            let gas = d.eline_residual;
            let thr = peak_threshold.clone()?;
            if weighted_halpha {
                let r = crate::spatial_gas_seed::measure_halpha_weighted_seed(&w, &gas, &e_s, &lsf_i, &good, lo, hi, ha_rest, &line_weights, halpha_cut, thr)?;
                measured_z[i] = r.0; peak_wave[i] = r.1; peak_flux[i] = r.2; sn[i] = r.3; matched_halpha_flux[i] = r.4;
                return Ok(());
            }
            if spatial_mode {
                let h = if use_halpha_only && halpha_eligible { Some(ha_rest) } else { None };
                let r = crate::recipe_ports::measure_peak_seed(&w, &gas, &e_s, &good, &spatial_rest, lo, hi, h, thr);
                measured_z[i] = r.0; peak_wave[i] = r.1; peak_flux[i] = r.2; sn[i] = r.3;
                if joint_settings.is_some() && measured_z[i].is_finite() {
                    let s = ha_slice.clone();
                    ha_data.push((i, gas[s.clone()].to_vec(), e_s[s.clone()].to_vec(), l_s[s.clone()].to_vec(), good[s].to_vec()));
                }
                return Ok(());
            }
            let opts = GasRedshiftOpts {
                z: z_system, z_min: lo, z_max: hi, peak_threshold: thr, n_cut_peaks: args.float_or("n_cut_peaks", 1.0)?,
                velocity_tolerance: args.float_or("velocity_tolerance", 100.0)?, min_matches: n_matches_min as f64, plot: false,
                verbose: false, reference_wavelength_range: Some((rest_min, rest_max)), sn_weighted: true,
            };
            let refcat = inp.spatial_search_lines.map(|_| (search_catalog.id.as_slice(), search_catalog.wl.as_slice()));
            let candidate = estimate_gas_redshift(&w, &gas, &e_s, &opts, Some(&b_s), refcat)?;
            for sol in &candidate.solutions {
                if (sol.n_matches as i64) < n_matches_min { continue; }
                let mut line_sn: Vec<(f64, f64)> = Vec::new();
                for m in &sol.matches {
                    let key = m.1;
                    if line_sn.iter().any(|(k, _)| *k == key) { continue; }
                    let center = key * (1.0 + sol.z);
                    let width = interp_nan(&[center], &w, &lsf_i)[0];
                    if !width.is_finite() || width <= 0.0 { continue; }
                    let region: Vec<bool> = (0..w.len()).map(|j| good[j] && (w[j] - center).abs() <= 3.0 * width).collect();
                    if region.iter().filter(|&&r| r).count() < 2 { continue; }
                    let (value, noise) = line_flux(&gas, &e_s, &dw, &region);
                    if noise > 0.0 { line_sn.push((key, value / noise)); }
                }
                let significant: Vec<f64> = line_sn.iter().map(|p| p.1).filter(|v| v.is_finite() && *v >= sn_cut).collect();
                if significant.len() as i64 >= n_matches_min && coords[i][0].is_finite() && coords[i][1].is_finite() {
                    measured_z[i] = sol.z;
                    sn[i] = significant[1..].iter().fold(significant[0], |m, &v| if v < m { v } else { m });
                    n_matched[i] = significant.len() as i64;
                    break;
                }
            }
            if use_halpha_only && halpha_eligible && !measured_z[i].is_finite() && rest_min <= ha_rest && ha_rest <= rest_max {
                let o1 = GasRedshiftOpts { min_matches: 1.0, reference_wavelength_range: Some((ha_rest, ha_rest)), ..opts.clone() };
                let solo = estimate_gas_redshift(&w, &gas, &e_s, &o1, Some(&b_s), None)?;
                let n_solo = solo.best.as_ref().map(|b| b.n_matches).unwrap_or(0);
                if n_solo == 1 {
                    let center = ha_rest * (1.0 + solo.z);
                    let width = interp_nan(&[center], &w, &lsf_i)[0];
                    if width.is_finite() && width > 0.0 {
                        let region: Vec<bool> = (0..w.len()).map(|j| good[j] && (w[j] - center).abs() <= 3.0 * width).collect();
                        if region.iter().filter(|&&r| r).count() >= 2 {
                            let (value, noise) = line_flux(&gas, &e_s, &dw, &region);
                            if noise > 0.0 && value / noise >= sn_cut {
                                measured_z[i] = solo.z;
                                sn[i] = value / noise;
                                n_matched[i] = 1;
                                halpha_only[i] = true;
                                diagnostic(&format!("fiber {i}: Halpha-only velocity {} km/s (S/N={})", py_format_f(measured_z[i] * C_KMS, 2),
                                                    py_format_f(sn[i], 2)));
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            if is_unsupported(&e) { return Err(e); }
            n_failed += 1;
            diagnostic(&format!("fiber {i}: {}; retained for interpolation/fallback", exc_str(&e)));
        }
        if !verbose {
            if let Some((text, end)) = crate::pek_tools::print_progress_bar(i as i64, nf as i64, "Gas-velocity prepass", 40) {
                print!("{text}{end}");
            }
        }
    }

    let mut identity: Option<(Vec<f64>, Vec<bool>)> = None;
    if spatial_mode && !weighted_halpha && args.bool_or("gas_map_spatial_halpha_identity_guard", false)? {
        let original_z = measured_z.clone();
        let mut replaced = vec![false; nf];
        if let Some(iz) = inp.integrated_gas_z.filter(|z| z.is_finite()) {
            if halpha_eligible && rest_min <= ha_rest && ha_rest <= rest_max {
                let halfwidth = args.float_or("velocity_tolerance", 30.0)? * crate::py_ns::py_float(args.attr("gas_map_spatial_fit_fraction")?)?;
                let sc = crate::py_ns::py_float(args.attr("gas_map_spatial_peak_sn_cut")?)?;
                let (z, r) = crate::local_candidates::guard_halpha_identity::guard_halpha_identity(&original_z, &peak_wave, &sn, ha_rest, iz, halfwidth, sc);
                measured_z = z;
                replaced = r.into_iter().map(|b| b != 0).collect();
            }
        }
        identity = Some((original_z, replaced));
    }
    let (zbg, hir) = match identity { Some((a, b)) => (Some(a), Some(b)), None => (None, None) };

    if let Some((neighbors, velocity_n_sigma, flux_n_sigma, iterations)) = joint_settings {
        let (mut halpha_flux, mut halpha_sn) = (vec![f64::NAN; nf], vec![f64::NAN; nf]);
        if weighted_halpha {
            halpha_flux = matched_halpha_flux;
            halpha_sn = sn.clone();
        } else {
            let wh = &w[ha_slice.clone()];
            for (i, g, e, l, gd) in &ha_data {
                let r = crate::recipe_ports::guess_halpha_flux(wh, g, e, l, gd, ha_rest * (1.0 + measured_z[*i]));
                halpha_flux[*i] = r.0;
                halpha_sn[*i] = r.1;
            }
        }
        let sc = crate::py_ns::py_float(args.attr("gas_map_spatial_peak_sn_cut")?)?;
        let j = crate::spatial_gas_seed::filter_joint_spatial_seeds(&measured_z, &halpha_flux, &halpha_sn, &coords, sc, neighbors,
                                                                    velocity_n_sigma, flux_n_sigma, iterations)?;
        return Ok(GasMap {
            z_gas_measured: measured_z, z_gas_interpolated: j.z_gas_interpolated, sn_gas: sn, n_matches: n_matched, source: j.source,
            peak_wave: Some(peak_wave), peak_flux: Some(peak_flux), spatial_anchor: Some(j.spatial_anchor),
            spatial_rejected: Some(j.spatial_rejected), spatial_supported: Some(j.spatial_supported), neighbor_z: Some(j.neighbor_z),
            neighbor_velocity_std: Some(j.neighbor_velocity_std), neighbor_halpha_flux_guess: Some(j.neighbor_peak_flux),
            neighbor_halpha_flux_std: Some(j.neighbor_peak_flux_std), spatial_rejected_iteration: Some(j.spatial_rejected_iteration),
            halpha_flux_guess: Some(halpha_flux), halpha_peak_sn: Some(halpha_sn), z_before_halpha_guard: zbg, halpha_identity_replaced: hir,
        });
    }
    if spatial_mode {
        let sc = crate::py_ns::py_float(args.attr("gas_map_spatial_peak_sn_cut")?)?;
        let dk = crate::py_ns::py_float(args.attr("gas_map_spatial_difference_kms")?)?;
        let (seed, source, anchors, rejected, supported, local) = crate::spatial_gas_seed::filter_spatial_seeds(&measured_z, &sn, &coords, sc, dk)?;
        return Ok(GasMap {
            z_gas_measured: measured_z, z_gas_interpolated: seed, source, sn_gas: sn, n_matches: n_matched, peak_wave: Some(peak_wave),
            peak_flux: Some(peak_flux), spatial_anchor: Some(anchors), spatial_rejected: Some(rejected), spatial_supported: Some(supported),
            neighbor_z: Some(local), z_before_halpha_guard: zbg, halpha_identity_replaced: hir, ..Default::default()
        });
    }

    let anchors: Vec<bool> = measured_z.iter().map(|z| z.is_finite()).collect();
    let mut interp_z = stellar_fallback.clone();
    let mut sources: Vec<String> = vec!["stellar".into(); nf];
    if anchors.iter().any(|&a| a) {
        let idx: Vec<usize> = (0..nf).filter(|&i| coords[i][0].is_finite() && coords[i][1].is_finite()).collect();
        let pa: Vec<f64> = (0..nf).filter(|&i| anchors[i]).flat_map(|i| coords[i]).collect();
        let za: Vec<f64> = (0..nf).filter(|&i| anchors[i]).map(|i| measured_z[i]).collect();
        let q: Vec<f64> = idx.iter().flat_map(|&i| coords[i]).collect();
        match crate::qhull::griddata(&pa, za.len(), 2, &za, &q, "nearest") {
            Ok(near) => for (k, &i) in idx.iter().enumerate() { if near[k].is_finite() { interp_z[i] = near[k]; sources[i] = "interpolated".into(); } },
            Err(e) if is_unsupported(&e) => return Err(e),
            Err(e) => diagnostic(&format!("nearest gas interpolation: {}; retaining stellar fallback", exc_str(&e))),
        }
        if za.len() >= 3 {
            let xy: Vec<[f64; 2]> = pa.chunks(2).map(|p| [p[0], p[1]]).collect();
            let (mut s0, mut s1) = (0.0, 0.0);
            for p in &xy { s0 += p[0]; s1 += p[1]; }
            let (m0, m1) = (s0 / xy.len() as f64, s1 / xy.len() as f64);
            let centred: Vec<f64> = xy.iter().flat_map(|p| [p[0] - m0, p[1] - m1]).collect();
            if !centred.iter().all(|v| v.is_finite()) {
                // np.linalg.matrix_rank -> svd raises LinAlgError on non-finite input
                diagnostic("linear gas interpolation: SVD did not converge; retaining nearest/fallback");
            } else if crate::rbf_interp::matrix_rank(&centred, xy.len(), 2) == 2 {
                match crate::qhull::griddata(&pa, za.len(), 2, &za, &q, "linear") {
                    Ok(lin) => for (k, &i) in idx.iter().enumerate() { if lin[k].is_finite() { interp_z[i] = lin[k]; sources[i] = "interpolated".into(); } },
                    Err(e) if is_unsupported(&e) => return Err(e),
                    Err(e) => diagnostic(&format!("linear gas interpolation: {}; retaining nearest/fallback", exc_str(&e))),
                }
            }
        }
        for i in 0..nf { if anchors[i] { interp_z[i] = measured_z[i]; sources[i] = "measured".into(); } }
        for i in 0..nf { if halpha_only[i] { sources[i] = "halpha_only".into(); } }
    } else {
        println!("# Gas map: no reliable emission-line anchors; adopting the interpolated stellar redshift map for ALL fibers");
    }
    if n_failed > 0 { println!("# Gas map: {n_failed}/{nf} fiber prepass failures; RSS analysis continues"); }
    if let Some(v) = args.get("gas_map_debug_fibers") {
        let items: Vec<PyVal> = match v {
            PyVal::None => vec![],
            PyVal::List(l) | PyVal::Tuple(l) => l.clone(),
            o if !crate::py_ns::truthy(o)? => vec![],
            _ => return Err("Unsupported: gas_map_debug_fibers of a non-list value".into()),
        };
        for x in items {
            let ii = crate::py_ns::py_int(&x)?;
            if ii >= 0 && (ii as usize) < nf {
                let u = ii as usize;
                println!("# Gas map fiber {ii}: source={}, v={} km/s, n_matches={}, S/N={}", sources[u], py_format_f(interp_z[u] * C_KMS, 3),
                         n_matched[u], py_format_g(sn[u], 3));
            }
        }
    }
    Ok(GasMap { z_gas_measured: measured_z, z_gas_interpolated: interp_z, sn_gas: sn, n_matches: n_matched, source: sources, ..Default::default() })
}

/// `spatial_gas_seed.joint_spatial_settings(args)` -> (neighbors, velocity_n_sigma, flux_n_sigma, iterations) or None.
pub fn joint_spatial_settings(args: &Ns) -> Result<Option<(usize, f64, f64, usize)>, String> {
    let g = |n: &str| args.get(n).filter(|v| !matches!(v, PyVal::None)).cloned();
    let (common, velocity, flux) = (g("gas_map_spatial_n_sigma"), g("gas_map_spatial_velocity_n_sigma"), g("gas_map_spatial_flux_n_sigma"));
    if common.is_none() && velocity.is_none() && flux.is_none() { return Ok(None); }
    let velocity = velocity.or_else(|| common.clone());
    let flux = flux.or_else(|| common.clone());
    let mut out = [0.0; 2];
    for (k, (key, value)) in [("gas_map_spatial_velocity_n_sigma", &velocity), ("gas_map_spatial_flux_n_sigma", &flux)].iter().enumerate() {
        let bad = || format!("ValueError: {key} must resolve to a positive value");
        let Some(v) = value else { return Err(bad()) };
        let f = crate::py_ns::py_float(v)?;
        if !f.is_finite() || f <= 0.0 { return Err(bad()); }
        out[k] = f;
    }
    let neighbors = args.float_or("gas_map_spatial_neighbors", 6.0)?;
    let iterations = args.float_or("gas_map_spatial_iterations", 1.0)?;
    if neighbors.fract() != 0.0 || !neighbors.is_finite() || neighbors < 2.0 {
        return Err("ValueError: gas_map_spatial_neighbors must be an integer of at least 2".into());
    }
    if iterations.fract() != 0.0 || !iterations.is_finite() || iterations < 1.0 {
        return Err("ValueError: gas_map_spatial_iterations must be a positive integer".into());
    }
    Ok(Some((neighbors as usize, out[0], out[1], iterations as usize)))
}

/// `pek_tools.interpolate_ha_kinematics(tab_pt, tab_pm, sn_cut, line_key)` -> (vel, sigma) for every fibre:
/// `_table_value` lookups (`vel`/`disp`/`flux`/`e_flux` with the `_pm` suffix), anchors with finite coordinates,
/// velocity and positive dispersion and `flux/e_flux > sn_cut`; `griddata` nearest, then linear (when at least three
/// anchors of rank >= 2; ValueError/RuntimeError ignored) where finite, anchors kept as measured. Without anchors the
/// original columns are returned and the UserWarning goes to stderr.
pub fn interpolate_ha_kinematics(ra: &[f64], dec: &[f64], tab_pm: &MTable, sn_cut: f64, line_key: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    ha_kinematics(ra, dec, tab_pm, sn_cut, line_key, line_key)
}

/// `pek_tools_PM_dependent.interpolate_ha_kinematics(tab_pt, tab_pm, sn_cut)`: the same algorithm with the line key
/// fixed to `Halpha_6562.85` (its `_table_value` is the inlined `_measurement_column` lookup of pek_tools) and the
/// warning `No usable Halpha anchors; returning original kinematics`.
pub fn interpolate_ha_kinematics_pm_dependent(ra: &[f64], dec: &[f64], tab_pm: &MTable, sn_cut: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
    ha_kinematics(ra, dec, tab_pm, sn_cut, "Halpha_6562.85", "Halpha")
}

fn ha_kinematics(ra: &[f64], dec: &[f64], tab_pm: &MTable, sn_cut: f64, line_key: &str, warn_name: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = tab_pm.len as i64;
    let tv = |field: &str| -> Result<Vec<f64>, String> {
        (0..n).map(|i| crate::pek_tools::table_value(Some(tab_pm), i, field, line_key, "_pm", f64::NAN).map_err(pek_err)).collect()
    };
    let (vel, sig, flux, eflux) = (tv("vel")?, tv("disp")?, tv("flux")?, tv("e_flux")?);
    if !(ra.len() == vel.len() && vel.len() == dec.len()) {
        return Err("ValueError: tab_pt and tab_pm must have one row per same fiber in same order".into());
    }
    let sn: Vec<f64> = flux.iter().zip(&eflux).map(|(f, e)| f / e).collect();
    let source: Vec<bool> = (0..vel.len()).map(|i| ra[i].is_finite() && dec[i].is_finite() && vel[i].is_finite() && sig[i].is_finite()
                                                 && sig[i] > 0.0 && sn[i].is_finite() && sn[i] > sn_cut).collect();
    if !source.iter().any(|&s| s) {
        eprintln!("UserWarning: No usable {warn_name} anchors; returning original kinematics");
        return Ok((vel, sig));
    }
    let coords: Vec<f64> = ra.iter().zip(dec).flat_map(|(&a, &b)| [a, b]).collect();
    let si: Vec<usize> = (0..vel.len()).filter(|&i| source[i]).collect();
    let src: Vec<f64> = si.iter().flat_map(|&i| [ra[i], dec[i]]).collect();
    let rank_ok = si.len() >= 3 && {
        let (mut s0, mut s1) = (0.0, 0.0);
        for &i in &si { s0 += ra[i]; s1 += dec[i]; }
        let (m0, m1) = (s0 / si.len() as f64, s1 / si.len() as f64);
        let c: Vec<f64> = si.iter().flat_map(|&i| [ra[i] - m0, dec[i] - m1]).collect();
        crate::rbf_interp::matrix_rank(&c, si.len(), 2) >= 2
    };
    let interpolate = |values: &[f64]| -> Result<Vec<f64>, String> {
        let vs: Vec<f64> = si.iter().map(|&i| values[i]).collect();
        let mut nearest = crate::qhull::griddata(&src, si.len(), 2, &vs, &coords, "nearest")?;
        if rank_ok {
            match crate::qhull::griddata(&src, si.len(), 2, &vs, &coords, "linear") {
                Ok(lin) => for (k, l) in lin.into_iter().enumerate() { if l.is_finite() { nearest[k] = l; } },
                Err(e) if is_unsupported(&e) => return Err(e),
                Err(e) if e.starts_with("ValueError") || e.starts_with("QhullError") || e.starts_with("RuntimeError") => {}
                Err(e) => return Err(e),
            }
        }
        for &i in &si { nearest[i] = values[i]; }
        Ok(nearest)
    };
    Ok((interpolate(&vel)?, interpolate(&sig)?))
}
