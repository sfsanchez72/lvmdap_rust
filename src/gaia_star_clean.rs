//! `magellanic_star_cleaning.clean_gaia_star_fibers`: Gaia foreground-star cleaning of the fibres that contain a
//! Milky Way star (parallax >= 5 sigma).
//!
//! Steps:
//! - **Neighbours.** Each affected fibre takes its two hexagonal rings of eligible neighbours. Eligible fibres
//!   contain no star, have a valid pixel and finite coordinates. At least six are required.
//! - **Interpolate.** The flux and error are replaced by `neighbor_statistics` with the arc distances.
//! - **Subtract.** `fit_star_residual` (RSP templates with Gaia teff/logg/A0) is fitted to the residual from the
//!   neighbour spectrum. The model is subtracted, and its error is added in quadrature.
//!
//! The pointing-table columns are returned. The printed text is appended to `out` as Python prints it, including
//! before an exception.
use crate::gaia_photometry::{extinction_curve, load_rsp, RspLibrary};
use crate::gaia_stars::{fiber_radii, pairs};
use crate::npcompat::{np_median, py_repr_f64};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// `gaia_stars.FIBER_RADIUS`.
pub const FIBER_RADIUS: f64 = 17.65;

/// The catalogue columns used by the reference. `ra`/`dec` are the raw columns; the others are `gaia_stars.values`
/// (NaN for masked or missing).
pub struct GaiaCatalog { pub ra: Vec<f64>, pub dec: Vec<f64>, pub parallax: Vec<f64>, pub parallax_error: Vec<f64>,
                         pub teff: Vec<f64>, pub logg: Vec<f64>, pub azero: Vec<f64> }

/// The pointing-table columns written by the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanColumns { pub gaia_mw_star: Vec<bool>, pub cleaned: Vec<bool>, pub gaia_clean_warning: Vec<i16> }

/// `json.dumps` of a float.
fn json_f(x: f64) -> String {
    if x.is_nan() { "NaN".into() } else if x == f64::INFINITY { "Infinity".into() } else if x == f64::NEG_INFINITY { "-Infinity".into() } else { py_repr_f64(x) }
}

/// `clean_gaia_star_fibers(lvm_file, catalog, pt, flux, error, bad, seeing, method=, wave=, rsp_file=,
/// emission_mask=, verbose=)`.
/// - `pt` is given as `fiberid`, `ra` and `dec`. `fiberid_dtype` names the NumPy integer type (for example
///   `"int64"`) used in a `KeyError` message.
/// - `flux`/`error` are (nfib, nwave) and are updated in place.
/// - `etc` is the directory of the pinned extinction table.
/// - Returns the replaced flags (the return value) and the pt columns.
#[allow(clippy::too_many_arguments)]
pub fn clean_gaia_star_fibers(lvm_file: &str, catalog: &GaiaCatalog, fiberid: &[i64], fiberid_dtype: &str, pt_ra: &[f64],
                              pt_dec: &[f64], flux: &mut [Vec<f64>], error: &mut [Vec<f64>], bad: &[Vec<bool>], seeing: f64,
                              method: &str, wave: &[f64], rsp_file: &str, emission_mask: &dyn Fn(usize) -> Vec<bool>,
                              verbose: bool, etc: &Path, out: &mut String) -> Result<(Vec<bool>, CleanColumns), String> {
    clean_gaia_star_fibers_only(lvm_file, catalog, fiberid, fiberid_dtype, pt_ra, pt_dec, flux, error, bad, seeing, method, wave, rsp_file,
                                emission_mask, verbose, etc, out, None)
}

/// `clean_gaia_star_fibers` on the fibres with `only[i]` (None: all). Rust only: the template fallback of the Local
/// Volume star guess (owner 2026-12-30). Fibres outside `only` are not cleaned and not counted.
#[allow(clippy::too_many_arguments)]
pub fn clean_gaia_star_fibers_only(lvm_file: &str, catalog: &GaiaCatalog, fiberid: &[i64], fiberid_dtype: &str, pt_ra: &[f64],
                              pt_dec: &[f64], flux: &mut [Vec<f64>], error: &mut [Vec<f64>], bad: &[Vec<bool>], seeing: f64,
                              method: &str, wave: &[f64], rsp_file: &str, emission_mask: &dyn Fn(usize) -> Vec<bool>,
                              verbose: bool, etc: &Path, out: &mut String, only: Option<&[bool]>) -> Result<(Vec<bool>, CleanColumns), String> {
    let npt = fiberid.len();
    let mw: Vec<usize> = (0..catalog.ra.len()).filter(|&k| {
        let (p, e) = (catalog.parallax[k], catalog.parallax_error[k]);
        p.is_finite() && e.is_finite() && e > 0.0 && p >= 5.0 * e
    }).collect();
    let fg_ra: Vec<f64> = mw.iter().map(|&k| catalog.ra[k]).collect();
    let fg_dec: Vec<f64> = mw.iter().map(|&k| catalog.dec[k]).collect();
    let radii = fiber_radii(lvm_file, fiberid, FIBER_RADIUS)?;
    let (fiber_index, star_index, _, _) = pairs(pt_ra, pt_dec, &fg_ra, &fg_dec, &radii, seeing).map_err(|e| format!("ValueError: {e}"))?;
    let subtract = method == "subtract";
    let mut library: Option<RspLibrary> = None;
    let mut parameters: Vec<[f64; 3]> = Vec::new();
    let mut band: Vec<bool> = Vec::new();
    if subtract && !fiber_index.is_empty() {
        library = Some(load_rsp(Path::new(rsp_file))?);
        parameters = mw.iter().map(|&k| [catalog.teff[k], catalog.logg[k], catalog.azero[k]]).collect();
        band = wave.iter().map(|&w| w >= 6000.0 && w <= 6400.0).collect();
    }
    let (mut missing_parameters, mut insufficient_fit, mut insufficient_neighbors) = (0usize, 0usize, 0usize);
    let mut contains_mw = vec![false; npt];
    for &f in &fiber_index { contains_mw[f as usize] = true; }
    let mut replaced = vec![false; npt];
    let coords = crate::local_candidates::unit_vectors::unit_vectors(pt_ra, pt_dec);
    let nw = flux.first().map_or(0, |r| r.len());
    let valid: Vec<Vec<bool>> = (0..npt).map(|i| (0..nw).map(|k| !bad[i][k] && flux[i][k].is_finite() && error[i][k].is_finite() && error[i][k] > 0.0).collect()).collect();
    let eligible: Vec<bool> = (0..npt).map(|i| !contains_mw[i] && valid[i].iter().any(|&v| v) && coords[3 * i..3 * i + 3].iter().all(|c| c.is_finite())).collect();
    let mut row_by_id: HashMap<i64, usize> = HashMap::new();
    for (i, &f) in fiberid.iter().enumerate() { row_by_id.insert(f, i); }
    let adjacency: HashMap<i64, Vec<i64>> = if contains_mw.iter().any(|&c| c) {
        crate::magellanic::fiber_adjacency(lvm_file)?.into_iter().collect()
    } else { HashMap::new() };
    let mut extinction: Option<(Vec<f64>, Vec<f64>)> = None;
    for i in (0..npt).filter(|&i| contains_mw[i] && only.is_none_or(|o| o[i])) {
        let fiber = fiberid[i];
        let first = adjacency.get(&fiber).ok_or_else(|| format!("KeyError: np.{fiberid_dtype}({fiber})"))?;
        let mut rings: BTreeSet<i64> = first.iter().copied().collect();
        for j in first { rings.extend(adjacency[j].iter().copied()); }
        rings.remove(&fiber);
        let mut neighbors: Vec<usize> = rings.iter().filter_map(|j| row_by_id.get(j).copied()).filter(|&r| eligible[r]).collect();
        neighbors.sort_unstable();
        if neighbors.len() < 6 { insufficient_neighbors += 1; continue; }
        let arc: Vec<f64> = neighbors.iter().map(|&r| {
            let d: Vec<f64> = (0..3).map(|m| coords[3 * r + m] - coords[3 * i + m]).collect();
            let distance = ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt();
            let half = (distance / 2.0).clamp(0.0, 1.0);
            let half = if (distance / 2.0).is_nan() { f64::NAN } else { half };
            (2.0 * half.asin()) * (180.0 / std::f64::consts::PI)
        }).collect();
        let spectra: Vec<f64> = neighbors.iter().flat_map(|&r| flux[r].iter().copied()).collect();
        let vmask: Vec<bool> = neighbors.iter().flat_map(|&r| valid[r].iter().copied()).collect();
        let (spectrum, uncertainty, count) = crate::recipe_ports::neighbor_statistics(&spectra, &vmask, nw, &arc);
        let usable: Vec<bool> = (0..nw).map(|k| !bad[i][k] && count[k] > 0 && spectrum[k].is_finite() && uncertainty[k].is_finite()).collect();
        if !subtract {
            for k in 0..nw { if usable[k] { flux[i][k] = spectrum[k]; error[i][k] = uncertainty[k]; } }
            replaced[i] = usable.iter().any(|&u| u);
            continue;
        }
        let star_parameters: Vec<[f64; 3]> = fiber_index.iter().zip(&star_index).filter(|(&f, _)| f as usize == i).map(|(_, &s)| parameters[s as usize]).collect();
        if !star_parameters.iter().all(|p| p.iter().all(|v| v.is_finite())) || star_parameters.iter().any(|p| p[0] <= 0.0) {
            missing_parameters += 1;
            out.push_str(&format!("# Gaia star subtract fiber {fiber}: not cleaned (missing Gaia parameters)\n"));
            continue;
        }
        let emask = emission_mask(i);
        let resid: Vec<f64> = (0..nw).map(|k| flux[i][k] - spectrum[k]).collect();
        let err: Vec<f64> = (0..nw).map(|k| error[i][k].hypot(uncertainty[k])).collect();
        let use_: Vec<bool> = (0..nw).map(|k| usable[k] && valid[i][k] && !emask[k]).collect();
        if extinction.is_none() { extinction = Some(extinction_curve(etc)?); }
        let fitted = crate::star_residual_fit::fit_star_residual(wave, &resid, &err, &use_, &star_parameters,
                                                                  library.as_ref().unwrap(), extinction.as_ref().unwrap())?;
        let apply: Option<Vec<bool>> = fitted.as_ref().map(|(m, me, _, _)| (0..nw).map(|k| valid[i][k] && m[k].is_finite() && me[k].is_finite()).collect());
        if fitted.is_none() || !apply.as_ref().unwrap().iter().any(|&a| a) {
            insufficient_fit += 1;
            out.push_str(&format!("# Gaia star subtract fiber {fiber}: not cleaned (no usable star fit)\n"));
            continue;
        }
        let (model, model_error, tpairs, chi_sq) = fitted.unwrap();
        let apply = apply.unwrap();
        let compare: Vec<usize> = (0..nw).filter(|&k| band[k] && usable[k] && apply[k]).collect();
        let mut ratio: Option<f64> = None;
        if !compare.is_empty() {
            let background = np_median(&compare.iter().map(|&k| spectrum[k]).collect::<Vec<_>>());
            if background != 0.0 { ratio = Some(np_median(&compare.iter().map(|&k| model[k]).collect::<Vec<_>>()) / background); }
        }
        for k in 0..nw {
            if apply[k] { flux[i][k] -= model[k]; error[i][k] = error[i][k].hypot(model_error[k]); }
        }
        replaced[i] = true;
        if verbose {
            let tp: Vec<String> = tpairs.iter().map(|p| format!("[{}]", p.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "))).collect();
            out.push_str(&format!("# Gaia star fit {{\"fiberid\": {fiber}, \"template_pairs\": [{}], \"chi_sq_reduced\": {}, \"star_background_ratio\": {}}}\n",
                                  tp.join(", "), json_f(chi_sq), ratio.map_or("null".to_string(), json_f)));
        }
    }
    let warning: Vec<bool> = (0..npt).map(|i| contains_mw[i] && only.is_none_or(|o| o[i]) && !replaced[i]).collect();
    let nrep = replaced.iter().filter(|&&r| r).count();
    let nwarn = warning.iter().filter(|&&w| w).count();
    if subtract {
        out.push_str(&format!("# Gaia star cleaning: subtracted {nrep} fibers, {nwarn} not cleaned ({missing_parameters} missing Gaia parameters, \
{insufficient_fit} unusable fits, {insufficient_neighbors} with fewer than 6 eligible neighbors)\n"));
    } else {
        out.push_str(&format!("# Gaia star cleaning: replaced {nrep} fibers, {nwarn} flagged without usable two-ring replacements\n"));
    }
    let cols = CleanColumns { gaia_mw_star: contains_mw, cleaned: replaced.clone(), gaia_clean_warning: warning.iter().map(|&w| w as i16).collect() };
    Ok((replaced, cols))
}

/// `gaia_stars.values(catalog, key)` on acquired rows: numeric columns as float, a missing column as NaN.
pub(crate) fn rows_values(rows: &crate::gaia_live::Rows, key: &str) -> Result<Vec<f64>, String> {
    use crate::gaia_live::NCol;
    match rows.cols.iter().find(|c| c.0 == key).map(|c| &c.1) {
        None => Ok(vec![f64::NAN; rows.len()]),
        Some(NCol::F64(v)) => Ok(v.clone()),
        Some(NCol::I64(v)) => Ok(v.iter().map(|&x| x as f64).collect()),
        Some(NCol::Bool(v)) => Ok(v.iter().map(|&x| x as i64 as f64).collect()),
        Some(NCol::S(..)) => Err(format!("Unsupported: string Gaia column {key}")),
    }
}

/// `clean_magellanic_star_fibers(lvm_file, options, pt, flux, error, bad, code_version, method=, wave=, rsp_file=,
/// emission_mask=)`. The `options` used are:
/// - `gaia_footprint`: `None` or an empty string means the input file;
/// - the `acquire` arguments, with `home` for `~` expansion;
/// - `gaia_star_seeing_arcsec`, already `float()`;
/// - `verbose`.
///
/// Return values: `Ok(None)` is the reference `None`. A cache miss queries the Gaia archive (feature `tap`);
/// `Unsupported` errors (a build without `tap`, or a refused VOTable form) propagate instead of being printed as an
/// unavailable catalogue.
#[allow(clippy::too_many_arguments)]
pub fn clean_magellanic_star_fibers(lvm_file: &str, footprint: Option<&str>, acquire_args: &crate::gaia_live::AcquireArgs,
                                    home: Option<&str>, seeing_option: f64, verbose: bool, fiberid: &[i64], fiberid_dtype: &str,
                                    pt_ra: &[f64], pt_dec: &[f64], flux: &mut [Vec<f64>], error: &mut [Vec<f64>], bad: &[Vec<bool>],
                                    code_version: &str, method: &str, wave: &[f64], rsp_file: &str, emission_mask: &dyn Fn(usize) -> Vec<bool>,
                                    etc: &Path, out: &mut String) -> Result<Option<(Vec<bool>, CleanColumns)>, String> {
    use crate::pyfits::Value;
    if method != "interpolate" && method != "subtract" {
        return Err("ValueError: gaia_star_cleaning_method must be interpolate or subtract".into());
    }
    let footprint = footprint.filter(|f| !f.is_empty()).unwrap_or(lvm_file);
    let (expnum, mut ra, mut dec, mut header) = crate::gaia_live::exposure_geometry(lvm_file)?;
    if crate::local_candidates::cloud_map_region::cloud_map_region(ra, dec) == 0 {
        out.push_str("# Gaia star cleaning ignored outside the LMC, SMC and Magellanic Bridge\n");
        return Ok(None);
    }
    if footprint != lvm_file {
        let (fexp, fra, fdec, fh) = crate::gaia_live::exposure_geometry(footprint)?;
        if fexp != expnum { return Err("ValueError: Gaia footprint exposure differs from input exposure".into()); }
        (ra, dec, header) = (fra, fdec, fh);
    }
    let rows = match crate::gaia_live::acquire(acquire_args, expnum, ra, dec, home, code_version) {
        Ok((rows, _, _, _)) => rows,
        Err(e) if e.starts_with("Unsupported") => return Err(e),
        Err(e) => {
            out.push_str(&format!("# Gaia star cleaning skipped: Gaia catalogue unavailable ({e})\n"));
            return Ok(None);
        }
    };
    // isinstance(seeing, (int, float)) admits bool and Python int/float, not NumPy integers
    let seeing = match header.get("GDRCOADD FWHMMED") {
        Some(Value::Bool(b)) => Some(*b as i64 as f64),
        Some(Value::Int(v)) => Some(*v as f64),
        Some(Value::Float(v) | Value::NpFloat(v)) => Some(*v),
        _ => None,
    };
    let seeing = match seeing { Some(s) if s.is_finite() && s > 0.0 => s, _ => seeing_option };
    let catalog = GaiaCatalog {
        ra: rows_values(&rows, "ra")?, dec: rows_values(&rows, "dec")?, parallax: rows_values(&rows, "parallax")?,
        parallax_error: rows_values(&rows, "parallax_error")?, teff: rows_values(&rows, "teff_gspphot")?,
        logg: rows_values(&rows, "logg_gspphot")?, azero: rows_values(&rows, "azero_gspphot")?,
    };
    clean_gaia_star_fibers(lvm_file, &catalog, fiberid, fiberid_dtype, pt_ra, pt_dec, flux, error, bad, seeing, method, wave,
                           rsp_file, emission_mask, verbose, etc, out).map(Some)
}

/// `subtract_star_guess(lvm_file, stars, pt, flux, stellar, seeing, min_neighbors=3, min_catalogue_fraction=0.1)` of
/// `dap_clean_st_mw.py` (sdss/lvmdap fac00ed, owner 2026-12-20): the Local Volume star cleaning from the first-pass
/// stellar models.
/// - Galactic Gaia stars (finite parallax and error, error > 0, parallax >= 5 x error) are matched to the fibres as in
///   `clean_gaia_star_fibers`.
/// - A fibre with a star is left as observed (no warning) when its catalogue `gaia_frac` is <= `min_catalogue_fraction`
///   and flagged when it is not finite.
/// - Otherwise the guess is its stellar model minus the inverse-distance mean of the stellar models of the star-free
///   fibres with a finite model in the two rings (at least `min_neighbors`), negatives and NaN set to 0, subtracted
///   from `flux` in place. `error` is not changed.
/// Returns the guess (zero outside the cleaned fibres), the PT flags and the new `gaia_frac` (guess over the
/// first-pass stellar model, NaN where that sum is <= 0, 0 in fibres without a star).
#[allow(clippy::too_many_arguments)]
pub fn subtract_star_guess(lvm_file: &str, catalog: &GaiaCatalog, fiberid: &[i64], pt_ra: &[f64], pt_dec: &[f64],
                           catalogue_frac: &[f64], flux: &mut [Vec<f64>], stellar: &[Vec<f64>], seeing: f64,
                           min_neighbors: usize, min_catalogue_fraction: f64, chi2: Option<(&[f64], f64)>)
                           -> Result<(Vec<Vec<f64>>, CleanColumns, Vec<f64>, Vec<bool>), String> {
    let npt = fiberid.len();
    let mw: Vec<usize> = (0..catalog.ra.len()).filter(|&k| {
        let (p, e) = (catalog.parallax[k], catalog.parallax_error[k]);
        p.is_finite() && e.is_finite() && e > 0.0 && p >= 5.0 * e
    }).collect();
    let fg_ra: Vec<f64> = mw.iter().map(|&k| catalog.ra[k]).collect();
    let fg_dec: Vec<f64> = mw.iter().map(|&k| catalog.dec[k]).collect();
    let radii = fiber_radii(lvm_file, fiberid, FIBER_RADIUS)?;
    let (fiber_index, _, _, _) = pairs(pt_ra, pt_dec, &fg_ra, &fg_dec, &radii, seeing).map_err(|e| format!("ValueError: {e}"))?;
    let mut contains = vec![false; npt];
    for &f in &fiber_index { contains[f as usize] = true; }
    let adjacency: HashMap<i64, Vec<i64>> = if contains.iter().any(|&c| c) {
        crate::magellanic::fiber_adjacency(lvm_file)?.into_iter().collect()
    } else { HashMap::new() };
    star_guess_rings(&contains, &adjacency, fiberid, pt_ra, pt_dec, catalogue_frac, flux, stellar, min_neighbors, min_catalogue_fraction, chi2)
}

/// The part of `subtract_star_guess` after the Gaia match (`contains`) and `fiber_adjacency` (`adjacency`).
#[allow(clippy::too_many_arguments)]
pub fn star_guess_rings(contains: &[bool], adjacency: &HashMap<i64, Vec<i64>>, fiberid: &[i64], pt_ra: &[f64], pt_dec: &[f64],
                        catalogue_frac: &[f64], flux: &mut [Vec<f64>], stellar: &[Vec<f64>], min_neighbors: usize,
                        min_catalogue_fraction: f64, chi2: Option<(&[f64], f64)>)
                        -> Result<(Vec<Vec<f64>>, CleanColumns, Vec<f64>, Vec<bool>), String> {
    let npt = fiberid.len();
    let contains = contains.to_vec();
    if catalogue_frac.len() != npt { return Err("Unsupported: gaia_frac length differs from the PT".into()); }
    let unknown: Vec<bool> = (0..npt).map(|i| contains[i] && !catalogue_frac[i].is_finite()).collect();
    let faint: Vec<bool> = (0..npt).map(|i| contains[i] && catalogue_frac[i].is_finite() && catalogue_frac[i] <= min_catalogue_fraction).collect();
    let nw = flux.first().map_or(0, |r| r.len());
    let finite: Vec<Vec<bool>> = stellar.iter().map(|r| r.iter().map(|x| x.is_finite()).collect()).collect();
    let coords = crate::local_candidates::unit_vectors::unit_vectors(pt_ra, pt_dec);
    let eligible: Vec<bool> = (0..npt).map(|i| !contains[i] && finite[i].iter().any(|&f| f) && coords[3 * i..3 * i + 3].iter().all(|c| c.is_finite())).collect();
    let mut row_by_id: HashMap<i64, usize> = HashMap::new();
    for (i, &f) in fiberid.iter().enumerate() { row_by_id.insert(f, i); }
    let mut guess = vec![vec![0.0f64; nw]; npt];
    let mut cleaned = vec![false; npt];
    // Rust only (owner 2026-12-30): fibres whose star-free neighbours have a bad first-pass fit (median MIN_CHISQ above
    // the threshold) are left to the template fit of `clean_gaia_star_fibers`.
    let mut fallback = vec![false; npt];
    let empty: Vec<i64> = Vec::new();
    for i in (0..npt).filter(|&i| contains[i] && !unknown[i] && !faint[i]) {
        let fiber = fiberid[i];
        // first.union(*(adjacency.get(j, set()) for j in first)) - {fiber}
        let first = adjacency.get(&fiber).unwrap_or(&empty);
        let mut rings: BTreeSet<i64> = first.iter().copied().collect();
        for j in first { rings.extend(adjacency.get(j).unwrap_or(&empty).iter().copied()); }
        rings.remove(&fiber);
        let mut neighbors: Vec<usize> = rings.iter().filter_map(|j| row_by_id.get(j).copied()).filter(|&r| eligible[r]).collect();
        neighbors.sort_unstable();
        if neighbors.len() < min_neighbors || !finite[i].iter().any(|&f| f) { continue; }
        if let Some((c, threshold)) = chi2 {
            let m = np_median(&neighbors.iter().map(|&r| c[r]).collect::<Vec<_>>());
            if !(m <= threshold) { fallback[i] = true; continue; }
        }
        let arc: Vec<f64> = neighbors.iter().map(|&r| {
            let d: Vec<f64> = (0..3).map(|m| coords[3 * r + m] - coords[3 * i + m]).collect();
            let distance = ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt();
            let half = (distance / 2.0).clamp(0.0, 1.0);
            let half = if (distance / 2.0).is_nan() { f64::NAN } else { half };
            (2.0 * half.asin()) * (180.0 / std::f64::consts::PI)
        }).collect();
        let spectra: Vec<f64> = neighbors.iter().flat_map(|&r| stellar[r].iter().copied()).collect();
        let vmask: Vec<bool> = neighbors.iter().flat_map(|&r| finite[r].iter().copied()).collect();
        let (around, _, _) = crate::recipe_ports::neighbor_statistics(&spectra, &vmask, nw, &arc);
        for k in 0..nw {
            // np.nan_to_num(np.clip(stellar[i] - around, 0, None), nan=0.0)
            let x = stellar[i][k] - around[k];
            let c = if x.is_nan() { 0.0 } else if x < 0.0 { 0.0 } else if x == f64::INFINITY { f64::MAX } else { x };
            guess[i][k] = c;
            flux[i][k] -= c;
        }
        cleaned[i] = true;
    }
    let mut fraction = vec![f64::NAN; npt];
    for i in 0..npt {
        let masked: Vec<f64> = (0..nw).map(|k| if finite[i][k] { stellar[i][k] } else { 0.0 }).collect();
        // np.nansum(np.where(finite, stellar, 0.0), axis=1) and guess.sum(axis=1)
        let total = crate::npcompat::np_sum(&masked);
        let g = crate::npcompat::np_sum(&guess[i]);
        if total > 0.0 { fraction[i] = g / total; }
        if !contains[i] { fraction[i] = 0.0; }
    }
    let warning: Vec<i16> = (0..npt).map(|i| (contains[i] && !cleaned[i] && !faint[i] && !fallback[i]) as i16).collect();
    let n = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let nwarn = warning.iter().filter(|&&w| w != 0).count();
    println!("# Gaia star guess (first-pass stellar models): {} fibers subtracted; {} with catalogue gaia_frac <= {} left as observed; \
{} not cleaned ({} without catalogue gaia_frac, {} with fewer than {} star-free neighbors)",
             n(&cleaned), n(&faint), crate::redshift::py_general(min_catalogue_fraction, 6), nwarn, n(&unknown), nwarn as i64 - n(&unknown) as i64,
             min_neighbors);
    if let Some((_, threshold)) = chi2 {
        println!("# Gaia star guess: {} fibers left to the template fit (median first-pass chi2 of the neighbors > {})",
                 n(&fallback), crate::redshift::py_general(threshold, 6));
    }
    Ok((guess, CleanColumns { gaia_mw_star: contains, cleaned, gaia_clean_warning: warning }, fraction, fallback))
}

#[cfg(test)]
mod star_guess_tests {
    //! Port of tests/test_lv_star_guess.py (sdss/lvmdap fac00ed): fibre 0 surrounded by a ring of fibres.
    use super::*;

    fn run(frac: f64, n_ring: usize, star_fibers: &[usize], dip: bool) -> (CleanColumns, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let (n, nw) = (n_ring + 1, 50);
        let step = 35.3 / 3600.0;
        let angle: Vec<f64> = (0..n_ring).map(|k| 2.0 * std::f64::consts::PI * k as f64 / n_ring as f64).collect();
        let fiberid: Vec<i64> = (1..=n as i64).collect();
        let ra: Vec<f64> = std::iter::once(10.0).chain(angle.iter().map(|a| 10.0 + step * a.cos())).collect();
        let dec: Vec<f64> = std::iter::once(0.0).chain(angle.iter().map(|a| step * a.sin())).collect();
        let mut contains = vec![false; n];
        for &i in star_fibers { contains[i] = true; }
        let mut adjacency: HashMap<i64, Vec<i64>> = HashMap::new();
        adjacency.insert(1, (2..=n as i64).collect());
        for i in 2..=n as i64 { adjacency.insert(i, vec![1]); }
        let mut stellar = vec![vec![2.0; nw]; n];
        stellar[0] = vec![10.0; nw];
        if dip { for k in 0..5 { stellar[0][k] = 1.0; } }
        let mut flux: Vec<Vec<f64>> = stellar.iter().map(|r| r.iter().map(|x| x + 0.5).collect()).collect();
        let (guess, cols, frac_out, _) = star_guess_rings(&contains, &adjacency, &fiberid, &ra, &dec, &vec![frac; n], &mut flux, &stellar, 3, 0.1, None).unwrap();
        (cols, frac_out, flux, guess)
    }
    fn close(a: f64, b: f64) -> bool { (a - b).abs() <= 1e-8 + 1e-5 * b.abs() }

    #[test]
    fn bright_star_is_subtracted() {
        let (c, f, flux, g) = run(0.8, 6, &[0], false);
        assert!(g[0].iter().all(|&x| close(x, 8.0)) && g[1..].iter().flatten().all(|&x| x == 0.0));
        assert!(flux.iter().flatten().all(|&x| close(x, 2.5)));
        assert!(c.cleaned[0] && c.gaia_mw_star[0] && c.gaia_clean_warning[0] == 0);
        assert!(close(f[0], 0.8) && f[1..].iter().all(|&x| x == 0.0));
    }
    #[test]
    fn negative_guess_is_zero() {
        let (_, _, flux, g) = run(0.8, 6, &[0], true);
        assert!((0..5).all(|k| g[0][k] == 0.0 && close(flux[0][k], 1.5)));
    }
    #[test]
    fn faint_star_is_left_without_warning() {
        let (c, f, flux, g) = run(0.1, 6, &[0], false);
        assert!(g.iter().flatten().all(|&x| x == 0.0) && flux[0].iter().all(|&x| close(x, 10.5)));
        assert!(!c.cleaned[0] && c.gaia_clean_warning[0] == 0 && f[0] == 0.0);
    }
    #[test]
    fn not_cleaned_is_flagged() {
        for (frac, n_ring, stars) in [(f64::NAN, 6, vec![0]), (0.8, 2, vec![0]), (0.8, 4, vec![0, 1, 2])] {
            let (c, _, flux, g) = run(frac, n_ring, &stars, false);
            assert!(g[0].iter().all(|&x| x == 0.0) && flux[0].iter().all(|&x| close(x, 10.5)));
            assert!(!c.cleaned[0] && c.gaia_clean_warning[0] == 1, "{frac} {n_ring} {stars:?}");
        }
    }
    #[test]
    fn bad_neighbor_fits_go_to_the_template() {
        let n = 7;
        let fiberid: Vec<i64> = (1..=n as i64).collect();
        let angle: Vec<f64> = (0..6).map(|k| 2.0 * std::f64::consts::PI * k as f64 / 6.0).collect();
        let ra: Vec<f64> = std::iter::once(10.0).chain(angle.iter().map(|a| 10.0 + 0.0098 * a.cos())).collect();
        let dec: Vec<f64> = std::iter::once(0.0).chain(angle.iter().map(|a| 0.0098 * a.sin())).collect();
        let mut contains = vec![false; n];
        contains[0] = true;
        let mut adjacency: HashMap<i64, Vec<i64>> = HashMap::new();
        adjacency.insert(1, (2..=n as i64).collect());
        for i in 2..=n as i64 { adjacency.insert(i, vec![1]); }
        let mut stellar = vec![vec![2.0; 10]; n];
        stellar[0] = vec![10.0; 10];
        for (chi, expect) in [(vec![1.0, 1.0, 1.0, 1.0, 9.0, 9.0, 9.0], false), (vec![1.0, 9.0, 9.0, 9.0, 9.0, 1.0, 1.0], true)] {
            let mut flux = stellar.clone();
            let (g, c, _, fb) = star_guess_rings(&contains, &adjacency, &fiberid, &ra, &dec, &vec![0.8; n], &mut flux, &stellar, 3, 0.1,
                                                 Some((&chi, 5.0))).unwrap();
            assert_eq!(fb[0], expect);
            assert_eq!(c.cleaned[0], !expect);
            assert_eq!(c.gaia_clean_warning[0], 0);
            assert_eq!(g[0][0] != 0.0, !expect);
        }
    }
    #[test]
    fn three_neighbors_are_enough() {
        assert!(run(0.8, 3, &[0], false).0.cleaned[0]);
    }
}
