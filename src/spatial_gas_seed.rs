//! `lvmdap/spatial_gas_seed.py`: `integrated_seed_weights`.
use crate::npcompat::py_format_f;
use crate::strong_priority::{MData, MTable};

/// `_separate_from_halpha(rest, halpha, zmin, zmax)`.
fn separate_from_halpha(rest: f64, halpha: f64, zmin: f64, zmax: f64) -> bool {
    rest * (1.0 + zmax) + 0.5 < halpha * (1.0 + zmin) || rest * (1.0 + zmin) - 0.5 > halpha * (1.0 + zmax)
}

/// A row-0 table scalar with its NumPy type (only float32 and float64 columns are supported).
#[derive(Clone, Copy)]
enum Scalar { F32(f32), F64(f64) }

/// `integrated_seed_weights(table, catalog, halpha, sn_cut, zmin, zmax)` -> the weights dict in insertion order.
/// `catalog` holds (`line['id']` as text, `float(line['wl'])`). The `flux >= sn_cut * error` test follows NumPy 2
/// scalar promotion: a Python float times a float32 scalar stays float32. Integer/bool/text flux columns are refused.
pub fn integrated_seed_weights(table: Option<&MTable>, catalog: &[(String, f64)], halpha: f64, sn_cut: f64, zmin: f64,
                               zmax: f64) -> Result<Vec<(String, f64)>, String> {
    let primary = format!("Halpha_{}", py_format_f(halpha, 2));
    let mut weights: Vec<(String, f64)> = Vec::new();
    if let Some(t) = table.filter(|t| t.len == 1) {
        let get = |name: &str| -> Result<Option<Option<Scalar>>, String> {
            let Some(c) = t.cols.iter().find(|c| c.name == name) else { return Ok(None) };
            if c.mask.as_ref().is_some_and(|m| m[0]) { return Ok(Some(None)); }
            match &c.data {
                MData::F32(v) => Ok(Some(Some(Scalar::F32(v[0])))),
                MData::F64(v) => Ok(Some(Some(Scalar::F64(v[0])))),
                _ => Err(format!("Unsupported: non-float column {name}")),
            }
        };
        let mut fluxes: Vec<(String, f64)> = Vec::new();
        for (id, wl) in catalog {
            let label = py_format_f(*wl, 2);
            let identity = format!("{id}_{label}");
            let rest: f64 = match label.as_str() { "nan" => f64::NAN, "inf" => f64::INFINITY, "-inf" => f64::NEG_INFINITY,
                s => s.parse().unwrap() };
            if identity != primary && !separate_from_halpha(rest, halpha, zmin, zmax) { continue; }
            let (Some(f), Some(e)) = (get(&format!("flux_{identity}_best"))?, get(&format!("e_flux_{identity}_best"))?) else { continue };
            let (Some(f), Some(e)) = (f, e) else { continue };
            let fv = match f { Scalar::F32(x) => x as f64, Scalar::F64(x) => x };
            let ev = match e { Scalar::F32(x) => x as f64, Scalar::F64(x) => x };
            let product = match e { Scalar::F32(x) => (sn_cut as f32 * x) as f64, Scalar::F64(x) => sn_cut * x };
            if fv.is_finite() && ev.is_finite() && fv > 0.0 && ev > 0.0 && fv >= product {
                match fluxes.iter_mut().find(|(k, _)| *k == identity) { Some(s) => s.1 = fv, None => fluxes.push((identity, fv)) }
            }
        }
        if let Some(&(_, p)) = fluxes.iter().find(|(k, _)| *k == primary) {
            weights = fluxes.iter().map(|(k, v)| (k.clone(), v / p)).collect();
        }
    }
    match weights.iter_mut().find(|(k, _)| *k == primary) { Some(s) => s.1 = 1.0, None => weights.push((primary, 1.0)) }
    Ok(weights)
}

/// `measure_halpha_weighted_seed(wave, gas, error, lsf, good, zmin, zmax, halpha, weights, sn_cut, peak_threshold)`
/// -> (z, centre, gas peak, S/N, flux), all NaN when absent. `weights` is the dict in insertion order.
/// - Each Halpha candidate peak (`trial_z` in [zmin, zmax]) with `guess_halpha_flux` S/N >= sn_cut is scored with
///   its S/N, plus `weight * peak S/N` for the nearest unused peak within 0.5 A of every separate positive-weight
///   line. Lines are taken in descending weight, keeping dict order for ties (stable sort).
/// - The redshift is the `np.arange(zmin, zmax, 5/C)` grid node at `clip(rint(...))`.
/// - The first strictly highest score wins.
#[allow(clippy::too_many_arguments)]
pub fn measure_halpha_weighted_seed(wave: &[f64], gas: &[f64], error: &[f64], lsf: &[f64], good: &[bool], zmin: f64,
                                    zmax: f64, halpha: f64, weights: &[(String, f64)], sn_cut: f64, peak_threshold: f64)
                                    -> Result<(f64, f64, f64, f64, f64), String> {
    const C_KMS: f64 = 299792.458;
    let absent = (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    let valid: Vec<bool> = (0..good.len()).map(|i| good[i] && gas[i].is_finite() && error[i].is_finite() && error[i] > 0.0).collect();
    let (pixels, centers) = crate::recipe_ports::measured_peaks(wave, gas, &valid, peak_threshold);
    if pixels.is_empty() { return Ok(absent); }
    let dz = 5.0 / C_KMS;
    let q = (zmax - zmin) / dz;
    if q.is_nan() { return Err("ValueError: arange: cannot compute length".into()); }
    if q.is_infinite() { return Err("Unsupported: np.arange with an infinite length".into()); }
    let grid = crate::decompose::np_arange(zmin, zmax, dz);
    if grid.is_empty() { return Ok(absent); }
    let px: Vec<usize> = pixels.iter().map(|&p| p as usize).collect();
    let peak_sn: Vec<f64> = px.iter().map(|&p| gas[p] / error[p]).collect();
    let trial_z: Vec<f64> = centers.iter().map(|&c| c / halpha - 1.0).collect();
    let candidates: Vec<usize> = (0..trial_z.len()).filter(|&i| trial_z[i] >= zmin && trial_z[i] <= zmax).collect();
    let mut best = absent;
    let mut best_score = f64::NEG_INFINITY;
    let mut supporting: Vec<(f64, f64)> = Vec::new();
    for (identity, weight) in weights {
        let parts: Vec<&str> = identity.rsplitn(2, '_').collect();
        if parts.len() < 2 { return Err("IndexError: list index out of range".into()); }
        let rest = crate::astropy_ecsv::py_float(parts[0]).map_err(|e| if e.starts_with("Unsupported") { e } else { format!("ValueError: {e}") })?;
        if *weight > 0.0 && separate_from_halpha(rest, halpha, zmin, zmax) { supporting.push((rest, *weight)); }
    }
    // list.sort(key=lambda item: -item[1]) is stable; the weights are > 0, so never NaN
    supporting.sort_by(|a, b| (-a.1).partial_cmp(&-b.1).unwrap());
    for &i in &candidates {
        let (flux, sn) = crate::recipe_ports::guess_halpha_flux(wave, gas, error, lsf, &valid, centers[i]);
        if !sn.is_finite() || sn < sn_cut { continue; }
        let r = ((trial_z[i] - zmin) / dz).round_ties_even();
        let hi = (grid.len() - 1) as f64;
        // np.clip(x, 0, hi) propagates NaN; int(nan) raises
        let c = if r.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()) } else { r.max(0.0).min(hi) };
        let z = grid[c as usize];
        let mut score = sn;
        let mut available = vec![true; px.len()];
        available[i] = false;
        for &(rest, weight) in &supporting {
            let target = rest * (1.0 + z);
            let distance: Vec<f64> = centers.iter().map(|&c| (c - target).abs()).collect();
            let matched: Vec<usize> = (0..px.len()).filter(|&k| available[k] && distance[k] <= 0.5).collect();
            if !matched.is_empty() {
                let mut j = matched[0];
                for &k in &matched[1..] { if distance[k] < distance[j] { j = k; } }
                score += weight * peak_sn[j];
                available[j] = false;
            }
        }
        if score > best_score {
            best_score = score;
            best = (z, centers[i], gas[px[i]], sn, flux);
        }
    }
    Ok(best)
}

// ---------------------------------------------------------------------------------------------------------------
// filter_spatial_seeds / filter_joint_spatial_seeds (owner instruction of 25 Dec 2026: lvm-dap-conf first; griddata
// through the vendored Qhull 8.0.2, feature `qhull`).
// ---------------------------------------------------------------------------------------------------------------

#[cfg(feature = "qhull")]
const C_KMS: f64 = 299792.458;

/// NumPy `np.remainder` for float64.
#[cfg(feature = "qhull")]
fn np_rem(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 { if (b < 0.0) != (m < 0.0) { m + b } else { m } } else { 0.0f64.copysign(b) }
}

/// `np.std(a, ddof=1)` of a 1-D float64 array (pairwise sums, as NumPy `_var`).
#[cfg(feature = "qhull")]
fn np_std_ddof1(a: &[f64]) -> f64 {
    use crate::npcompat::np_sum;
    let n = a.len();
    let mean = np_sum(a) / n as f64;
    let dev: Vec<f64> = a.iter().map(|&x| { let d = x - mean; d * d }).collect();
    let rcount = (n as f64 - 1.0).max(0.0);
    (np_sum(&dev) / rcount).sqrt()
}

/// `xy = np.column_stack(((x - x[0] + 180) % 360 - 180) * np.cos(np.deg2rad(np.median(y))), y)` for the given rows.
#[cfg(feature = "qhull")]
fn local_xy(coords: &[[f64; 2]], rows: &[usize]) -> Vec<f64> {
    let y: Vec<f64> = rows.iter().map(|&r| coords[r][1]).collect();
    let x0 = coords[rows[0]][0];
    let c = (crate::npcompat::np_median(&y) * (std::f64::consts::PI / 180.0)).cos();
    rows.iter().flat_map(|&r| { let dx = np_rem(coords[r][0] - x0 + 180.0, 360.0) - 180.0; [dx * c, coords[r][1]] }).collect()
}

/// The shared fill: nearest anchor, then `griddata(linear)` where finite when `matrix_rank(anchor_xy - mean) == 2`;
/// a QhullError keeps the nearest values.
#[cfg(feature = "qhull")]
fn fill_values(anchor_xy: &[f64], anchor_z: &[f64], target: &[f64]) -> Result<Vec<f64>, String> {
    let na = anchor_z.len();
    let tree = crate::ckdtree::CKDTree::new(anchor_xy.to_vec(), na, 2, 16, true, true)?;
    let (_, idx) = tree.query(target, &[1], 0.0, f64::INFINITY)?;
    let mut values: Vec<f64> = idx.iter().map(|&i| anchor_z[i]).collect();
    // anchor_xy.mean(axis=0): sequential sums down each column, then / n
    let (mut s0, mut s1) = (0.0f64, 0.0f64);
    for p in anchor_xy.chunks(2) { s0 += p[0]; s1 += p[1]; }
    let (m0, m1) = (s0 / na as f64, s1 / na as f64);
    let centred: Vec<f64> = anchor_xy.chunks(2).flat_map(|p| [p[0] - m0, p[1] - m1]).collect();
    if crate::rbf_interp::matrix_rank(&centred, na, 2) == 2 {
        match crate::qhull::griddata(anchor_xy, na, 2, anchor_z, target, "linear") {
            Ok(linear) => for (v, l) in values.iter_mut().zip(linear) { if l.is_finite() { *v = l; } },
            Err(e) if e.starts_with("QhullError") => {}
            Err(e) => return Err(e),
        }
    }
    Ok(values)
}

/// `spatial_gas_seed.filter_spatial_seeds(raw, peak_sn, coords, sn_cut=, difference_kms=)`:
/// (seed, source, anchors, rejected, supported, local).
#[cfg(feature = "qhull")]
#[allow(clippy::type_complexity)]
pub fn filter_spatial_seeds(raw: &[f64], peak_sn: &[f64], coords: &[[f64; 2]], sn_cut: f64, difference_kms: f64)
    -> Result<(Vec<f64>, Vec<String>, Vec<bool>, Vec<bool>, Vec<bool>, Vec<f64>), String> {
    let n = raw.len();
    let valid: Vec<bool> = coords.iter().map(|c| c[0].is_finite() && c[1].is_finite()).collect();
    let measured: Vec<bool> = (0..n).map(|i| valid[i] && raw[i].is_finite()).collect();
    let anchors: Vec<bool> = (0..n).map(|i| measured[i] && peak_sn[i].is_finite() && peak_sn[i] >= sn_cut).collect();
    let mut seed: Vec<f64> = (0..n).map(|i| if measured[i] { raw[i] } else { f64::NAN }).collect();
    let mut source: Vec<String> = (0..n).map(|i| if measured[i] { "measured" } else { "unsupported" }.to_string()).collect();
    let mut rejected = vec![false; n];
    let mut supported = vec![false; n];
    let mut local = vec![f64::NAN; n];
    if anchors.iter().filter(|&&a| a).count() < 3 {
        return Ok((seed, source, anchors, rejected, supported, local));
    }
    let rows: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
    let xy = local_xy(coords, &rows);
    let sub: Vec<usize> = (0..rows.len()).filter(|&k| anchors[rows[k]]).collect();
    let anchor_xy: Vec<f64> = sub.iter().flat_map(|&k| [xy[2 * k], xy[2 * k + 1]]).collect();
    let anchor_z: Vec<f64> = (0..n).filter(|&i| anchors[i]).map(|i| raw[i]).collect();
    let na = anchor_z.len();
    let tree = crate::ckdtree::CKDTree::new(anchor_xy.clone(), na, 2, 16, true, true)?;
    let k6 = 6.min(na);
    let ks: Vec<usize> = (1..=k6).collect();
    let (dist, indices) = tree.query(&xy, &ks, 0.0, f64::INFINITY)?;
    let k7 = 7.min(rows.len());
    let all_tree = crate::ckdtree::CKDTree::new(xy.clone(), rows.len(), 2, 16, true, true)?;
    let ks7: Vec<usize> = (1..=k7).collect();
    let (d7, _) = all_tree.query(&xy, &ks7, 0.0, f64::INFINITY)?;
    for (k, &r) in rows.iter().enumerate() {
        let radius = 2.0 * d7[k * k7 + k7 - 1];
        let close: Vec<bool> = (0..k6).map(|j| dist[k * k6 + j] <= radius).collect();
        supported[r] = close.iter().filter(|&&c| c).count() >= 3;
        let vals: Vec<f64> = (0..k6).filter(|&j| close[j]).map(|j| anchor_z[indices[k * k6 + j]]).collect();
        local[r] = crate::npcompat::median_of(vals);
    }
    for i in 0..n {
        rejected[i] = measured[i] && !anchors[i] && supported[i] && ((raw[i] - local[i]).abs() * C_KMS > difference_kms);
    }
    let fill: Vec<usize> = rows.iter().copied().filter(|&r| (!measured[r] || rejected[r]) && supported[r]).collect();
    if !fill.is_empty() {
        let target: Vec<f64> = fill.iter().flat_map(|r| { let k = rows.binary_search(r).unwrap(); [xy[2 * k], xy[2 * k + 1]] }).collect();
        let values = fill_values(&anchor_xy, &anchor_z, &target)?;
        for (&r, v) in fill.iter().zip(values) { seed[r] = v; source[r] = "interpolated".into(); }
    }
    Ok((seed, source, anchors, rejected, supported, local))
}

/// The dict returned by `filter_joint_spatial_seeds`.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSeeds {
    pub z_gas_interpolated: Vec<f64>,
    pub source: Vec<String>,
    pub spatial_anchor: Vec<bool>,
    pub spatial_rejected: Vec<bool>,
    pub spatial_supported: Vec<bool>,
    pub neighbor_z: Vec<f64>,
    pub neighbor_peak_flux: Vec<f64>,
    pub neighbor_velocity_std: Vec<f64>,
    pub neighbor_peak_flux_std: Vec<f64>,
    pub spatial_rejected_iteration: Vec<i32>,
}

/// `spatial_gas_seed.filter_joint_spatial_seeds(raw, peak_flux, peak_sn, coords, sn_cut=, neighbors=,
/// velocity_n_sigma=, flux_n_sigma=, iterations=)`. The xyz vectors are astropy `SkyCoord(ra, dec, unit='deg')
/// .cartesian.xyz` (Longitude wrap, erfa s2c on radians).
#[cfg(feature = "qhull")]
#[allow(clippy::too_many_arguments)]
pub fn filter_joint_spatial_seeds(raw: &[f64], peak_flux: &[f64], peak_sn: &[f64], coords: &[[f64; 2]], sn_cut: f64,
                                  neighbors: usize, velocity_n_sigma: f64, flux_n_sigma: f64, iterations: usize)
    -> Result<JointSeeds, String> {
    const DEG: f64 = 0.017453292519943295;
    let n = raw.len();
    let valid: Vec<bool> = coords.iter().map(|c| c[0].is_finite() && c[1].is_finite()).collect();
    let measured: Vec<bool> = (0..n).map(|i| valid[i] && raw[i].is_finite() && peak_flux[i].is_finite()).collect();
    let reference: Vec<bool> = (0..n).map(|i| measured[i] && peak_sn[i].is_finite() && peak_sn[i] >= sn_cut).collect();
    let mut seed: Vec<f64> = (0..n).map(|i| if measured[i] { raw[i] } else { f64::NAN }).collect();
    let mut source: Vec<String> = (0..n).map(|i| if measured[i] { "measured" } else { "unsupported" }.to_string()).collect();
    let mut rejected = vec![false; n];
    let mut supported = vec![false; n];
    let (mut local_z, mut local_flux, mut std_z, mut std_flux) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
    let rows: Vec<usize> = (0..n).filter(|&i| valid[i]).collect();
    let mut rejected_iteration = vec![0i32; n];
    if reference.iter().filter(|&&r| r).count() >= neighbors {
        let mut lon: Vec<f64> = rows.iter().map(|&r| coords[r][0]).collect();
        let lat: Vec<f64> = rows.iter().map(|&r| coords[r][1]).collect();
        if lat.iter().any(|&b| !(-90.0..=90.0).contains(&b)) {
            return Err("ValueError: Latitude angle(s) must be within -90 deg <= angle <= 90 deg".into());
        }
        crate::two_component::wrap_at_360(&mut lon, 360.0);
        let xyz: Vec<f64> = lon.iter().zip(&lat).flat_map(|(&l, &b)| {
            let (l, b) = (l * DEG, b * DEG);
            let cp = b.cos();
            [l.cos() * cp, l.sin() * cp, b.sin()]
        }).collect();
        for iteration in 1..=iterations {
            let active: Vec<bool> = (0..n).map(|i| reference[i] && !rejected[i]).collect();
            let rf: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
            if rf.len() < neighbors { break; }
            let take = (neighbors + 1).min(rf.len());
            let pts: Vec<f64> = rows.iter().enumerate().filter(|(_, &r)| active[r]).flat_map(|(k, _)| xyz[3 * k..3 * k + 3].to_vec()).collect();
            let tree = crate::ckdtree::CKDTree::new(pts, rf.len(), 3, 16, true, true)?;
            let ks: Vec<usize> = (1..=take).collect();
            let (_, idx) = tree.query(&xyz, &ks, 0.0, f64::INFINITY)?;
            for i in 0..n { if !rejected[i] { supported[i] = false; } }
            for (k, &i) in rows.iter().enumerate() {
                if rejected[i] { continue; }
                let peers: Vec<usize> = idx[k * take..(k + 1) * take].iter().map(|&t| rf[t]).filter(|&c| c != i).take(neighbors).collect();
                if peers.len() < neighbors { continue; }
                let rz: Vec<f64> = peers.iter().map(|&p| raw[p]).collect();
                let rfl: Vec<f64> = peers.iter().map(|&p| peak_flux[p]).collect();
                local_z[i] = crate::npcompat::np_median(&rz);
                local_flux[i] = crate::npcompat::np_median(&rfl);
                std_z[i] = np_std_ddof1(&rz);
                std_flux[i] = np_std_ddof1(&rfl);
                supported[i] = true;
            }
            let new: Vec<bool> = (0..n).map(|i| measured[i] && !rejected[i] && supported[i]
                && (raw[i] - local_z[i]).abs() > velocity_n_sigma * std_z[i]
                && (peak_flux[i] - local_flux[i]).abs() > flux_n_sigma * std_flux[i]).collect();
            if !new.iter().any(|&b| b) { break; }
            for i in 0..n { if new[i] { rejected_iteration[i] = iteration as i32; rejected[i] = true; } }
        }
    }
    let anchors: Vec<bool> = (0..n).map(|i| measured[i] && !rejected[i]).collect();
    let missing: Vec<bool> = (0..n).map(|i| (!measured[i] || rejected[i]) && valid[i]).collect();
    for i in 0..n { if rejected[i] { seed[i] = f64::NAN; source[i] = "unsupported".into(); } }
    if anchors.iter().any(|&a| a) && missing.iter().any(|&m| m) {
        let xy = local_xy(coords, &rows);
        let pick = |m: &[bool]| -> Vec<f64> { rows.iter().enumerate().filter(|(_, &r)| m[r]).flat_map(|(k, _)| [xy[2 * k], xy[2 * k + 1]]).collect() };
        let (anchor_xy, target) = (pick(&anchors), pick(&missing));
        let az: Vec<f64> = (0..n).filter(|&i| anchors[i]).map(|i| raw[i]).collect();
        let values = fill_values(&anchor_xy, &az, &target)?;
        for (i, v) in (0..n).filter(|&i| missing[i]).zip(values) { seed[i] = v; source[i] = "interpolated".into(); }
    }
    Ok(JointSeeds {
        z_gas_interpolated: seed, source, spatial_anchor: anchors, spatial_rejected: rejected, spatial_supported: supported,
        neighbor_z: local_z, neighbor_peak_flux: local_flux, neighbor_velocity_std: std_z.iter().map(|v| v * C_KMS).collect(),
        neighbor_peak_flux_std: std_flux, spatial_rejected_iteration: rejected_iteration,
    })
}
