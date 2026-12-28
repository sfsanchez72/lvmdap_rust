//! Exact translation of the integrated redshift search of LVM-DAP 2.1.6:
//! `dap_core.estimate_integrated_redshift` with `pyFIT3D.common.tools.peak_finder`, `pyFIT3D.common.stats`
//! (`median_filter`, `hyperbolic_fit_par`, `round_up_to_odd`), the SciPy 1.17 fallback (`ndimage.median_filter`
//! size 3 'nearest', `signal.find_peaks` with height / distance / prominence), `optimize.linear_sum_assignment`
//! (`rectangular_lsap.cpp`), and `dap_tools` `velocity_residual`, `match_lines`, `refine_redshift`,
//! `redshift_to_velocity`, `find_redshift_weights`, `print_solution`.
use crate::decompose::{decompose_spectrum, Decomposition};
use crate::integrated::np_std;
use crate::npcompat::{nanstd_rows, np_interp, np_median, np_sum, py_fixed, py_repr_f64};

pub const C_KMS: f64 = 299792.458;

pub const REFERENCE_LINES: [(&str, f64); 18] = [
    ("[OII]3726", 3726.03), ("[OII]3729", 3728.82), ("Hepsilon", 3970.07), ("Hdelta", 4101.77),
    ("Hgamma", 4340.49), ("HeII4686", 4685.68), ("Hbeta", 4861.36), ("[OIII]4959", 4958.91),
    ("[OIII]5007", 5006.84), ("[NII]6548", 6548.05), ("Halpha", 6562.85), ("[NII]6583", 6583.45),
    ("HeI6678", 6678.15), ("[SII]6716", 6716.44), ("[SII]6731", 6730.82), ("[ArV]7006", 7005.67),
    ("[SIII]9069", 9068.62), ("[SIII]9531", 9530.62),
];
pub const LINE_WEIGHTS: [(&str, f64); 18] = [
    ("[OII]3726", 1.5), ("[OII]3729", 1.5), ("Hepsilon", 0.8), ("Hdelta", 1.0), ("Hgamma", 1.2),
    ("HeII4686", 1.0), ("Hbeta", 2.5), ("[OIII]4959", 2.0), ("[OIII]5007", 3.0), ("[NII]6548", 1.5),
    ("Halpha", 3.0), ("[NII]6583", 2.5), ("HeI6678", 0.8), ("[SII]6716", 1.8), ("[SII]6731", 1.8),
    ("[ArV]7006", 0.6), ("[SIII]9069", 1.8), ("[SIII]9531", 2.3),
];
pub const LINE_GROUPS: [(&str, &[&str], f64); 5] = [
    ("OII_doublet", &["[OII]3726", "[OII]3729"], 2.0),
    ("OIII_doublet", &["[OIII]4959", "[OIII]5007"], 3.0),
    ("Halpha_NII_complex", &["[NII]6548", "Halpha", "[NII]6583"], 4.0),
    ("SII_doublet", &["[SII]6716", "[SII]6731"], 2.5),
    ("SIII_doublet", &["[SIII]9069", "[SIII]9531"], 2.5),
];

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}
/// `np.float64 ** k` for a scalar: NumPy scalar math calls `npy_pow`, i.e. libm `pow`. The exponent goes
/// through `black_box` so the compiler cannot rewrite `pow(x, 2)` as `x*x`.
pub fn np_scalar_pow(x: f64, y: f64) -> f64 {
    unsafe { pow(x, std::hint::black_box(y)) }
}

/// Python `format(x, '.{p}g')`.
pub fn py_general(x: f64, p: usize) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let p = p.max(1);
    let e = format!("{:.*e}", p - 1, x);
    let (m, ex) = e.split_once('e').unwrap();
    let exp: i32 = ex.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
    };
    if exp < -4 || exp >= p as i32 {
        format!("{}e{}{:02}", strip(m), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - exp) as usize, x))
    }
}

// ---------------------------------------------------------------- pyFIT3D peak_finder

/// `pyFIT3D.common.stats.median_filter(box, x)`.
pub fn st_median_filter(boxw: usize, x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let box_size = {
        let b = 2 * boxw; // round_up_to_odd(int(np.ceil(2*box)))
        if b % 2 == 0 { b + 1 } else { b }
    };
    if box_size >= n {
        return x.to_vec();
    }
    let mut val = x.to_vec();
    for i in boxw..n - boxw {
        val[i] = np_median(&x[i - boxw..i + boxw]);
    }
    for i in 1..boxw {
        val[i] = np_median(&x[0..2 * i]);
    }
    for i in n - boxw..n - 1 {
        let s = 2 * i - n;
        val[i] = np_median(&x[s..s + 2 * (n - i)]);
    }
    val
}

/// `hyperbolic_fit_par(x, y)` for three points; returns `par` (0 when the denominator vanishes).
fn hyperbolic_fit_par(x: [f64; 3], y: [f64; 3]) -> f64 {
    let (a, b, c) = (x[0], x[1], x[2]);
    let (fa, fb, fc) = (y[0], y[1], y[2]);
    let delta_ba = b - a;
    let delta_fcb = fc - fb;
    let den = fa + fc - 2.0 * fb;
    if den != 0.0 { c - delta_ba * (delta_fcb / den + 0.5) } else { 0.0 }
}

/// Output of `peak_finder`: (i_peaks, wave_peaks, wave_hyperb_peaks, flux_peaks).
pub struct Peaks {
    pub i_peaks: Vec<usize>,
    pub wave_peaks: Vec<f64>,
    pub wave_hyperb: Vec<f64>,
    pub flux: Vec<f64>,
}

/// `peak_finder(wave, flux, nsearch, peak_threshold, dmin, plot=False, verbose)`. Python negative
/// indices (j - i - 1 < 0) wrap around to the end of the array, as in the reference. `print_verbose` lines go to
/// `log` when `verbose` is true.
pub fn peak_finder(wave: &[f64], flux: &[f64], nsearch: usize, peak_threshold: f64, dmin: i64, verbose: bool,
                   log: &mut Vec<String>) -> Peaks {
    let n = flux.len() as isize;
    let at = |v: &[f64], i: isize| v[(if i < 0 { i + n } else { i }) as usize];
    let sigma_to_fwhm = 2.0 * np_scalar_pow(2.0 * 2f64.ln(), 0.5);
    let boxw = (20.0 * sigma_to_fwhm) as usize;
    let med = st_median_filter(boxw, flux);
    let ff: Vec<f64> = flux.iter().zip(&med).map(|(a, b)| a - b).collect();
    let sigma = nanstd_rows(&ff, ff.len())[0];
    let nn: Vec<f64> = ff.iter().copied().filter(|v| !v.is_nan()).collect();
    let median = np_median(&nn);
    let top = median + peak_threshold * sigma;
    if verbose {
        log.push(format!("median_flux:{} sigma_flux:{}", py_fixed(median, 4), py_fixed(sigma, 4)));
    }
    let mut p = Peaks { i_peaks: vec![], wave_peaks: vec![], wave_hyperb: vec![], flux: vec![] };
    for j in 0..ff.len() {
        if !(ff[j] > top) {
            continue;
        }
        let ji = j as isize;
        let mut peak = true;
        if ji + nsearch as isize + 1 < n {
            for i in 0..nsearch as isize {
                if at(&ff, ji - i) < at(&ff, ji - i - 1) || at(&ff, ji + i) < at(&ff, ji + i + 1) {
                    peak = false;
                }
            }
        } else {
            peak = false;
        }
        if peak {
            if let Some(&last) = p.i_peaks.last() {
                if (j as i64 - last as i64) <= dmin {
                    peak = false;
                }
            }
        }
        if peak {
            p.i_peaks.push(j);
            p.wave_peaks.push(wave[j]);
            p.flux.push(ff[j]);
            let x = [at(wave, ji - 1), wave[j], wave[j + 1]];
            let y = [at(&ff, ji - 1), ff[j], ff[j + 1]];
            p.wave_hyperb.push(hyperbolic_fit_par(x, y));
        }
    }
    let np_ = p.wave_peaks.len();
    if np_ > 0 && verbose {
        log.push(format!("found {np_} peak{}!", if np_ > 1 { "s" } else { "" }));
    }
    p
}

// ---------------------------------------------------------------- SciPy fallback

/// `scipy.ndimage.median_filter(x, size=3, mode='nearest')` (selection only; no arithmetic).
pub fn median3_nearest(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let a = x[i.saturating_sub(1)];
            let b = x[i];
            let c = x[(i + 1).min(n - 1)];
            let mut v = [a, b, c];
            // NI_Select on three doubles returns the order statistic of rank 1; any NaN-free order gives it
            v.sort_by(|p, q| p.partial_cmp(q).unwrap());
            v[1]
        })
        .collect()
}

/// `scipy.signal.find_peaks(x, height=hmin, prominence=pmin, distance=d)`; returns the peak indices.
pub fn find_peaks(x: &[f64], hmin: f64, pmin: f64, distance: f64) -> Vec<usize> {
    // _local_maxima_1d
    let mut peaks = Vec::new();
    let n = x.len();
    if n >= 3 {
        let i_max = n - 1;
        let mut i = 1;
        while i < i_max {
            if x[i - 1] < x[i] {
                let mut ia = i + 1;
                while ia < i_max && x[ia] == x[i] {
                    ia += 1;
                }
                if x[ia] < x[i] {
                    peaks.push((i + ia - 1) / 2);
                    i = ia;
                }
            }
            i += 1;
        }
    }
    // height
    peaks.retain(|&p| hmin <= x[p]);
    // distance (_select_by_peak_distance, priority = heights)
    if !peaks.is_empty() {
        let d = distance.ceil() as i64;
        let pri: Vec<f64> = peaks.iter().map(|&p| x[p]).collect();
        // priority_to_position = np.argsort(priority) (default kind, float64): NumPy 2.3.5 AVX2 tie order (D8)
        let order: Vec<usize> = crate::np_argsort::np_argsort_f64(&pri);
        let mut keep = vec![true; peaks.len()];
        for &j in order.iter().rev() {
            if !keep[j] {
                continue;
            }
            let mut k = j as isize - 1;
            while k >= 0 && (peaks[j] as i64 - peaks[k as usize] as i64) < d {
                keep[k as usize] = false;
                k -= 1;
            }
            let mut k = j + 1;
            while k < peaks.len() && (peaks[k] as i64 - peaks[j] as i64) < d {
                keep[k] = false;
                k += 1;
            }
        }
        peaks = peaks.iter().zip(&keep).filter(|(_, &k)| k).map(|(&p, _)| p).collect();
    }
    // prominence (_peak_prominences with wlen = -1)
    peaks.retain(|&peak| {
        let xp = x[peak];
        let mut left_min = xp;
        let mut i = peak as isize;
        while i >= 0 && x[i as usize] <= xp {
            if x[i as usize] < left_min {
                left_min = x[i as usize];
            }
            i -= 1;
        }
        let mut right_min = xp;
        let mut i = peak;
        while i <= n - 1 && x[i] <= xp {
            if x[i] < right_min {
                right_min = x[i];
            }
            i += 1;
        }
        let prom = xp - if left_min > right_min { left_min } else { right_min };
        pmin <= prom
    });
    peaks
}

// ---------------------------------------------------------------- linear_sum_assignment

/// SciPy `rectangular_lsap.cpp` `solve` for nr <= nc, minimise; returns `col4row`.
pub fn linear_sum_assignment(nr: usize, nc: usize, cost: &[f64]) -> Result<Vec<usize>, String> {
    if nr == 0 || nc == 0 {
        return Ok(vec![]);
    }
    assert!(nr <= nc, "transposed LSAP not needed by the reference callers");
    if cost.iter().any(|&c| c.is_nan() || c == f64::NEG_INFINITY) {
        return Err("ValueError: matrix contains invalid numeric entries".into());
    }
    let mut u = vec![0.0f64; nr];
    let mut v = vec![0.0f64; nc];
    let mut spc = vec![0.0f64; nc];
    let mut path = vec![-1isize; nc];
    let mut col4row = vec![-1isize; nr];
    let mut row4col = vec![-1isize; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    let mut remaining = vec![0usize; nc];
    for cur_row in 0..nr {
        // augmenting_path
        let mut min_val = 0.0f64;
        let mut num_remaining = nc;
        for it in 0..nc {
            remaining[it] = nc - it - 1;
        }
        sr.iter_mut().for_each(|b| *b = false);
        sc.iter_mut().for_each(|b| *b = false);
        spc.iter_mut().for_each(|b| *b = f64::INFINITY);
        let mut sink: isize = -1;
        let mut i = cur_row;
        while sink == -1 {
            let mut index: isize = -1;
            let mut lowest = f64::INFINITY;
            sr[i] = true;
            for it in 0..num_remaining {
                let j = remaining[it];
                let r = min_val + cost[i * nc + j] - u[i] - v[j];
                if r < spc[j] {
                    path[j] = i as isize;
                    spc[j] = r;
                }
                if spc[j] < lowest || (spc[j] == lowest && row4col[j] == -1) {
                    lowest = spc[j];
                    index = it as isize;
                }
            }
            min_val = lowest;
            if min_val == f64::INFINITY {
                return Err("ValueError: cost matrix is infeasible".into());
            }
            let j = remaining[index as usize];
            if row4col[j] == -1 {
                sink = j as isize;
            } else {
                i = row4col[j] as usize;
            }
            sc[j] = true;
            num_remaining -= 1;
            remaining[index as usize] = remaining[num_remaining];
        }
        u[cur_row] += min_val;
        for i in 0..nr {
            if sr[i] && i != cur_row {
                u[i] += min_val - spc[col4row[i] as usize];
            }
        }
        for j in 0..nc {
            if sc[j] {
                v[j] -= min_val - spc[j];
            }
        }
        let mut j = sink;
        loop {
            let i = path[j as usize] as usize;
            row4col[j as usize] = i as isize;
            std::mem::swap(&mut col4row[i], &mut j);
            if i == cur_row {
                break;
            }
        }
    }
    Ok(col4row.iter().map(|&c| c as usize).collect())
}

// ---------------------------------------------------------------- dap_tools redshift solutions

#[derive(Clone, Debug)]
pub struct Match {
    pub name: &'static str,
    pub rest_wave: f64,
    pub observed_wave: f64,
    pub predicted_wave: f64,
    pub dv_kms: f64,
    pub z_line: f64,
}

#[derive(Clone, Debug)]
pub struct Solution {
    pub z: f64,
    pub velocity_kms: f64,
    pub n_matches: usize,
    pub score: f64,
    pub rms_velocity_kms: f64,
    pub matches: Vec<Match>,
    pub matched_weight: f64,
    pub group_bonus: f64,
    pub detected_groups: Vec<&'static str>,
    pub residual_penalty: f64,
}

pub fn velocity_residual(obs: f64, pred: f64) -> f64 {
    C_KMS * (obs / pred - 1.0)
}

/// One `match_lines` assignment by index: (rest index j, observed index i, predicted wave, dv_kms, z_line).
pub type IdxMatch = (usize, usize, f64, f64, f64);

/// `match_lines` on rest wavelengths only (names are attached by the callers): the LSAP over the cost matrix.
pub fn match_lines_idx(z: f64, rest: &[f64], obs: &[f64], vt: f64) -> Result<Vec<IdxMatch>, String> {
    let nref = rest.len();
    let nobs = obs.len();
    let predicted: Vec<f64> = rest.iter().map(|r| r * (1.0 + z)).collect();
    let nc = nref + nobs;
    let mut cost = vec![1000.0f64; nobs * nc];
    let mut vm = vec![0.0f64; nobs * nref];
    for (i, &o) in obs.iter().enumerate() {
        for (j, &p) in predicted.iter().enumerate() {
            let dv = velocity_residual(o, p);
            vm[i * nref + j] = dv;
            if dv.abs() <= vt {
                cost[i * nc + j] = 0.1 * np_scalar_pow(dv.abs() / vt, 2.0);
            }
        }
        cost[i * nc + nref + i] = 1.0;
    }
    let cols = linear_sum_assignment(nobs, nc, &cost)?;
    let mut out = Vec::new();
    for (i, &j) in cols.iter().enumerate() {
        if j < nref && cost[i * nc + j] < 1.0 {
            out.push((j, i, predicted[j], vm[i * nref + j], obs[i] / rest[j] - 1.0));
        }
    }
    Ok(out)
}

/// `match_lines(z, rest_waves, obs_waves, rest_names, velocity_tolerance)`.
pub fn match_lines(z: f64, rest: &[(&'static str, f64)], obs: &[f64], vt: f64) -> Result<Vec<Match>, String> {
    let rw: Vec<f64> = rest.iter().map(|r| r.1).collect();
    Ok(match_lines_idx(z, &rw, obs, vt)?.into_iter().map(|(j, i, p, dv, zl)| Match {
        name: rest[j].0, rest_wave: rest[j].1, observed_wave: obs[i], predicted_wave: p, dv_kms: dv, z_line: zl }).collect())
}

/// `refine_redshift(z, ..., max_iterations=10)` on rest wavelengths only.
pub fn refine_redshift_idx(z: f64, rest: &[f64], obs: &[f64], vt: f64) -> Result<(f64, Vec<IdxMatch>), String> {
    let mut cur = z;
    for _ in 0..10 {
        let m = match_lines_idx(cur, rest, obs, vt)?;
        if m.is_empty() {
            break;
        }
        let zl: Vec<f64> = m.iter().map(|x| x.4).collect();
        let nz = np_median(&zl);
        if (nz - cur).abs() < 1e-10 {
            cur = nz;
            break;
        }
        cur = nz;
    }
    let fm = match_lines_idx(cur, rest, obs, vt)?;
    Ok((cur, fm))
}

/// `refine_redshift(z, ..., max_iterations=10)`.
pub fn refine_redshift(z: f64, rest: &[(&'static str, f64)], obs: &[f64], vt: f64) -> Result<(f64, Vec<Match>), String> {
    let rw: Vec<f64> = rest.iter().map(|r| r.1).collect();
    let (cur, fm) = refine_redshift_idx(z, &rw, obs, vt)?;
    Ok((cur, fm.into_iter().map(|(j, i, p, dv, zl)| Match {
        name: rest[j].0, rest_wave: rest[j].1, observed_wave: obs[i], predicted_wave: p, dv_kms: dv, z_line: zl }).collect()))
}

pub fn redshift_to_velocity(z: f64) -> f64 {
    redshift_to_velocity_opt(z, true)
}

/// `redshift_to_velocity(z, relativistic)` for a Python float / NumPy float64 scalar z: `(1.0 + z) ** 2` is the
/// C `pow` call (not x*x); the non-relativistic branch is `z * C_KMS`.
pub fn redshift_to_velocity_opt(z: f64, relativistic: bool) -> f64 {
    if relativistic {
        let x = np_scalar_pow(1.0 + z, 2.0);
        let beta = (x - 1.0) / (x + 1.0);
        return beta * C_KMS;
    }
    z * C_KMS
}

/// The same for a Python `float` z: `float.__pow__` raises `OverflowError (34, 'Numerical result out of range')`
/// when a finite base overflows to infinity (NumPy float64 scalars return inf instead).
pub fn redshift_to_velocity_pyfloat(z: f64, relativistic: bool) -> Result<f64, String> {
    if relativistic {
        let b = 1.0 + z;
        let x = np_scalar_pow(b, 2.0);
        if b.is_finite() && x.is_infinite() {
            return Err("OverflowError: (34, 'Numerical result out of range')".into());
        }
    }
    Ok(redshift_to_velocity_opt(z, relativistic))
}

/// CPython 3.12 `sum()` of floats with an int start of 0: the first float is added to 0, then the improved
/// Kahan-Babuska (Neumaier) loop, with the compensation added at the end when non-zero and finite.
pub fn py_sum_floats(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0; // the int 0; callers convert
    }
    let mut f = 0.0 + v[0];
    let mut c = 0.0f64;
    for &x in &v[1..] {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// `find_redshift_weights(...)` with `relativistic_velocity=True`, `merge_velocity=50`, `residual_weight=0.5`,
/// `obs_sn=None`, the reference line tables, weights and groups.
pub fn find_redshift_weights(obs: &[f64], zmin: f64, zmax: f64, vt: f64, min_matches: usize) -> Result<Vec<Solution>, String> {
    let rest = &REFERENCE_LINES[..];
    let mut cands = Vec::new();
    for &o in obs {
        for r in rest {
            let z = o / r.1 - 1.0;
            if z >= zmin && z <= zmax {
                cands.push(z);
            }
        }
    }
    if cands.is_empty() {
        return Ok(vec![]);
    }
    let weight = |name: &str| LINE_WEIGHTS.iter().find(|w| w.0 == name).map(|w| w.1).unwrap_or(1.0);
    let mut raw: Vec<Solution> = Vec::new();
    for &z0 in &cands {
        let (z, matches) = refine_redshift(z0, rest, obs, vt)?;
        if !(zmin <= z && z <= zmax) {
            continue;
        }
        let nmatch = matches.len();
        if nmatch < min_matches {
            continue;
        }
        // sum over the set of matched names: the names are distinct (one-to-one assignment), so the set has the
        // same members as `matches`; CPython set iteration order is replaced by the match order (see
        // port/discrepancies.md D5 -- with Neumaier summation the order does not change the rounded sum here)
        let ws: Vec<f64> = matches.iter().map(|m| weight(m.name)).collect();
        let matched_weight = py_sum_floats(&ws);
        let mut group_bonus = 0.0f64;
        let mut groups = Vec::new();
        for (gname, members, bonus) in LINE_GROUPS.iter() {
            if members.iter().all(|mm| matches.iter().any(|m| m.name == *mm)) {
                group_bonus += bonus;
                groups.push(*gname);
            }
        }
        let dvs: Vec<f64> = matches.iter().map(|m| m.dv_kms).collect();
        let n = dvs.len() as f64;
        let sq: Vec<f64> = dvs.iter().map(|d| d * d).collect();
        let rms = (np_sum(&sq) / n).sqrt();
        let q: Vec<f64> = dvs.iter().map(|d| (d / vt) * (d / vt)).collect();
        let residual_penalty = np_sum(&q) / n;
        let score = matched_weight + group_bonus - 0.5 * residual_penalty;
        let velocity = redshift_to_velocity(z);
        raw.push(Solution { z, velocity_kms: velocity, n_matches: nmatch, score, rms_velocity_kms: rms, matches,
                            matched_weight, group_bonus, detected_groups: groups, residual_penalty });
    }
    // list.sort (stable) with key (-score, -n_matches, rms)
    raw.sort_by(|a, b| {
        (-a.score).partial_cmp(&-b.score).unwrap()
            .then((b.n_matches).cmp(&a.n_matches))
            .then(a.rms_velocity_kms.partial_cmp(&b.rms_velocity_kms).unwrap())
    });
    let mut unique: Vec<Solution> = Vec::new();
    for s in raw {
        let dup = unique.iter().any(|e| C_KMS * (s.z - e.z).abs() / (1.0 + e.z) < 50.0);
        if !dup {
            unique.push(s);
        }
    }
    Ok(unique)
}

/// `print_solution(solution, rank)`.
pub fn print_solution(s: &Solution, rank: usize, log: &mut Vec<String>) {
    let eq = "=".repeat(75);
    log.push(String::new());
    log.push(eq.clone());
    log.push(format!("SOLUTION {rank}"));
    log.push(eq);
    log.push(format!("z                  = {}", py_fixed(s.z, 8)));
    log.push(format!("velocity           = {} km/s", py_fixed(s.velocity_kms, 2)));
    log.push(format!("matched lines      = {}", s.n_matches));
    log.push(format!("velocity RMS       = {} km/s", py_fixed(s.rms_velocity_kms, 2)));
    log.push(format!("score              = {}", py_fixed(s.score, 3)));
    log.push(String::new());
    log.push(format!("{:12} {:>10} {:>12} {:>12} {:>10}", "Line", "Rest", "Observed", "Predicted", "dv km/s"));
    log.push("-".repeat(75));
    for m in &s.matches {
        log.push(format!("{:12} {:>10} {:>12} {:>12} {:>10}", m.name, py_fixed(m.rest_wave, 2), py_fixed(m.observed_wave, 2),
                         py_fixed(m.predicted_wave, 2), py_fixed(m.dv_kms, 2)));
    }
}

// ---------------------------------------------------------------- estimate_integrated_redshift

pub struct RedshiftArgs {
    pub n_narrow: i64,
    pub n_medium: i64,
    pub n_broad: i64,
    pub n_iter: i64,
    pub peak_threshold: f64,
    pub n_cut_peaks: f64,
    pub velocity_tolerance: f64,
    pub min_matches: i64,
    pub auto_redshift: bool,
    pub z_min: f64,
    pub z_max: f64,
    pub verbose: bool,
    /// `args.redshift` (4 entries); `redshift_is_np[i]` marks entries that became `np.float64`.
    pub redshift: Vec<f64>,
    pub redshift_is_np: Vec<bool>,
    /// `str(args.w_range_nl)`
    pub w_range_nl_str: String,
}

pub struct RedshiftResult {
    pub decomposition: Decomposition,
    pub solutions: Vec<Solution>,
    pub z_guess: f64,
    pub w_peaks: Vec<f64>,
    pub obs_waves: Vec<f64>,
}

fn np_repr(x: f64, is_np: bool) -> String {
    if is_np { format!("np.float64({})", py_repr_f64(x)) } else { py_repr_f64(x) }
}

/// `estimate_integrated_redshift(wl__w, int_flux_cw, e_flux, args, gas_region_only, wavelength_mask)` (plot off).
pub fn estimate_integrated_redshift(wl: &[f64], flux: &[f64], e_flux: &[f64], a: &mut RedshiftArgs, gas_region_only: bool,
                                    wavelength_mask: Option<&[bool]>, log: &mut Vec<String>) -> Result<RedshiftResult, String> {
    log.push("# Searching for the guess redshift using the integrated spectrum...".into());
    log.push(format!("# Using n_narrow={}, n_medium={}, n_broad={}, n_iter={}", a.n_narrow, a.n_medium, a.n_broad, a.n_iter));
    log.push("# Decomposing the integrated spectrum background and emission lines...".into());
    let n = wl.len();
    if flux.len() != n {
        return Err("ValueError: wl__w and int_flux_cw must be matching 1D arrays".into());
    }
    if !wl.iter().all(|w| w.is_finite()) || !wl.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err("ValueError: Peak detection requires finite increasing wavelengths".into());
    }
    let excluded = match wavelength_mask {
        None => vec![false; n],
        Some(m) => {
            if m.len() != n {
                return Err("ValueError: wavelength_mask must match the wavelength grid".into());
            }
            m.to_vec()
        }
    };
    let mut fz = flux.to_vec();
    for i in 0..n {
        if excluded[i] {
            fz[i] = f64::NAN;
        }
    }
    let valid_in: Vec<bool> = fz.iter().map(|v| v.is_finite()).collect();
    if valid_in.iter().filter(|&&b| b).count() < 3 {
        return Err("ValueError: Too few valid samples to estimate integrated redshift".into());
    }
    let n_inv = valid_in.iter().filter(|&&b| !b).count();
    let interp_fill = |v: &mut Vec<f64>, good: &[bool]| {
        let xs: Vec<f64> = (0..n).filter(|&i| !good[i]).map(|i| wl[i]).collect();
        let xp: Vec<f64> = (0..n).filter(|&i| good[i]).map(|i| wl[i]).collect();
        let fp: Vec<f64> = (0..n).filter(|&i| good[i]).map(|i| v[i]).collect();
        let r = np_interp(&xs, &xp, &fp);
        for (k, i) in (0..n).filter(|&i| !good[i]).enumerate() {
            v[i] = r[k];
        }
    };
    if n_inv > 0 {
        interp_fill(&mut fz, &valid_in);
        log.push(format!("# Redshift detection: interpolated {n_inv} invalid integrated-spectrum pixels (detection only)"));
    }
    let dec = decompose_spectrum(wl, &fz, a.n_narrow as f64, a.n_medium as f64, a.n_broad as f64, a.n_iter)?;
    for w in &dec.warnings {
        let _ = w; // warnings.warn goes to stderr, not to the log
    }
    log.push("# Decomposition finished. Searching for peaks in the emission-line spectrum...".into());
    let mut ez = dec.eline_only.clone();
    let valid_el: Vec<bool> = ez.iter().map(|v| v.is_finite()).collect();
    if valid_el.iter().filter(|&&b| b).count() < 3 {
        return Err("ValueError: Decomposed emission-line spectrum is not finite".into());
    }
    if !valid_el.iter().all(|&b| b) {
        interp_fill(&mut ez, &valid_el);
        log.push(format!("# Redshift detection: interpolated {} non-finite residual pixels", valid_el.iter().filter(|&&b| !b).count()));
    }
    let valid_centers: Vec<bool> = (0..n).map(|i| valid_in[i] && valid_el[i]).collect();
    let fin = ez.iter().filter(|v| v.is_finite()).count();
    let mx = ez.iter().copied().fold(f64::NEG_INFINITY, |m, v| if v > m || v.is_nan() { v } else { m });
    log.push(format!("# Redshift detection: finite emission spectrum={fin}/{n}, std={}, max={}", py_general(np_std(&ez), 5),
                     py_general(mx, 5)));
    let pk = peak_finder(wl, &ez, 2, a.peak_threshold, 0, a.verbose, log);
    let mut w_peaks = pk.wave_hyperb.clone();
    let mut f_peaks = pk.flux.clone();
    let min_matches = a.min_matches;
    if (w_peaks.len() as i64) < min_matches {
        let smooth = median3_nearest(&ez);
        let background = np_median(&smooth);
        let dev: Vec<f64> = smooth.iter().map(|s| (s - background).abs()).collect();
        let scatter = 1.4826 * np_median(&dev);
        let good: Vec<f64> = e_flux.iter().copied().filter(|e| e.is_finite() && *e > 0.0).collect();
        let noise = if good.is_empty() { 0.0 } else { np_median(&good) };
        let pymax = |v: &[f64]| { let mut m = v[0]; for &x in &v[1..] { if x > m { m = x; } } m };
        let threshold = pymax(&[a.peak_threshold * scatter, a.n_cut_peaks * noise, 0.0]);
        let prom = pymax(&[scatter, 0.25 * noise, 1e-12]);
        let mut cand = find_peaks(&smooth, background + threshold, prom, 2.0);
        if !cand.is_empty() {
            let diffs: Vec<f64> = wl.windows(2).map(|p| p[1] - p[0]).collect();
            let md = np_median(&diffs);
            let bounds: Vec<(f64, f64)> = REFERENCE_LINES.iter().map(|r| {
                let minw = r.1 * (1.0 + a.z_min);
                let maxw = r.1 * (1.0 + a.z_max);
                let margin = 2.0 * md + maxw * a.velocity_tolerance / 299792.458;
                (minw - margin, maxw + margin)
            }).collect();
            cand.retain(|&c| bounds.iter().any(|&(lo, hi)| wl[c] >= lo && wl[c] <= hi) && valid_centers[c]);
        }
        if !cand.is_empty() {
            let mut all: Vec<usize> = w_peaks.iter().map(|&w| {
                let i = if w.is_nan() { n } else { wl.partition_point(|&x| x < w) };
                i.min(n - 1)
            }).collect();
            all.extend(cand.iter().copied());
            all.sort_unstable();
            all.dedup();
            w_peaks = all.iter().map(|&i| wl[i]).collect();
            f_peaks = all.iter().map(|&i| ez[i]).collect();
        }
        log.push(format!("# Backup peak detection: {} additional candidate wavelengths", cand.len()));
    }
    let argmin_abs = |w: f64| -> usize {
        let mut best = 0usize;
        let mut bv = f64::INFINITY;
        for (i, &x) in wl.iter().enumerate() {
            let d = (x - w).abs();
            if d.is_nan() {
                return i; // np.argmin returns the first NaN
            }
            if d < bv {
                bv = d;
                best = i;
            }
        }
        best
    };
    let pidx: Vec<usize> = w_peaks.iter().map(|&w| argmin_abs(w)).collect();
    let good: Vec<bool> = (0..w_peaks.len()).map(|k| {
        let (w, f, i) = (w_peaks[k], f_peaks[k], pidx[k]);
        w.is_finite() && f.is_finite() && f > 0.0 && valid_centers[i] && e_flux[i].is_finite() && e_flux[i] > 0.0
            && f > e_flux[i] * a.n_cut_peaks
    }).collect();
    let n_good = good.iter().filter(|&&b| b).count();
    log.push(format!("# Found {} peaks, {} are above the threshold of {} times the error spectrum", w_peaks.len(), n_good,
                     py_repr_f64(a.n_cut_peaks)));
    let mut obs: Vec<f64> = (0..w_peaks.len()).filter(|&k| good[k]).map(|k| w_peaks[k]).collect();
    if gas_region_only {
        let lo = 6548.05 * (1.0 + a.z_min);
        let hi = 6730.82 * (1.0 + a.z_max);
        obs.retain(|&w| w >= lo && w <= hi);
        log.push(format!("# Gas search window: {} -- {} Angstrom; {} detected peaks", py_fixed(lo, 2), py_fixed(hi, 2), obs.len()));
    }
    log.push("# Searching for weighted redshift solutions...".into());
    log.push(format!("# Redshift interval: {}, {}", py_repr_f64(a.z_min), py_repr_f64(a.z_max)));
    log.push(format!("# Velocity tolerance: {} km/s", py_repr_f64(a.velocity_tolerance)));
    log.push(format!("# Minimum line matches: {}", a.min_matches));
    let sols = if obs.len() as i64 >= min_matches {
        find_redshift_weights(&obs, a.z_min, a.z_max, a.velocity_tolerance, min_matches.max(0) as usize)?
    } else {
        log.push("# Insufficient significant peaks for weighted redshift determination".into());
        vec![]
    };
    if a.verbose {
        log.push(format!("# Number of redshift solutions: {}", sols.len()));
        for (r, s) in sols.iter().take(5).enumerate() {
            print_solution(s, r + 1, log);
        }
    }
    let (z_guess, z_is_np);
    if let Some(b) = sols.first() {
        z_guess = b.z;
        z_is_np = true;
        log.push("# Best weighted solution:".into());
        log.push(format!("# Redshift = {}", py_repr_f64(b.z)));
        log.push(format!("# Velocity = {} km/s", py_repr_f64(b.velocity_kms)));
        log.push(format!("# RMS = {} km/s", py_repr_f64(b.rms_velocity_kms)));
    } else {
        z_guess = a.redshift[0];
        z_is_np = a.redshift_is_np[0];
        log.push(format!("# No weighted redshift solution found. Using input redshift: {}", py_repr_f64(z_guess)));
    }
    log.push(format!("# Guess redshift = {}", py_repr_f64(z_guess)));
    if a.auto_redshift {
        a.redshift[0] = z_guess;
        a.redshift_is_np[0] = z_is_np;
        let delta = a.redshift[3] - a.redshift[2];
        a.redshift[2] = z_guess - delta / 2.0;
        a.redshift[3] = z_guess + delta / 2.0;
        let np2 = z_is_np || a.redshift_is_np[2] || a.redshift_is_np[3];
        a.redshift_is_np[2] = np2;
        a.redshift_is_np[3] = np2;
        log.push(format!("# Adopted automatic redshift: {}", py_repr_f64(z_guess)));
        log.push(format!("# Updated redshift limits: [{}, {}]", np_repr(a.redshift[2], a.redshift_is_np[2]),
                         np_repr(a.redshift[3], a.redshift_is_np[3])));
        log.push(format!("# Updated NL wavelength range: {}", a.w_range_nl_str));
    } else {
        log.push(format!("# Automatic redshift disabled. Keeping input redshift: {}", py_repr_f64(a.redshift[0])));
    }
    Ok(RedshiftResult { decomposition: dec, solutions: sols, z_guess, w_peaks, obs_waves: obs })
}

// ---------------------------------------------------------------- pyFIT3D list_eml_compare

/// Python `float(token)` for a whitespace-free token: decimal/exponent literals with optional sign,
/// underscores only between digits, and case-insensitive inf/infinity/nan.
pub fn py_float_token(s: &str) -> Result<f64, String> {
    let err = || format!("ValueError: could not convert string to float: '{s}'");
    let low = s.to_ascii_lowercase();
    let body = low.trim_start_matches(['+', '-']);
    if low.len() - body.len() > 1 { return Err(err()); }
    if matches!(body, "inf" | "infinity" | "nan") {
        let v = if body == "nan" { f64::NAN } else { f64::INFINITY };
        return Ok(if low.starts_with('-') { -v } else { v });
    }
    let b = s.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' && !(i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()) {
            return Err(err());
        }
    }
    let t: String = s.chars().filter(|&c| c != '_').collect();
    if t.is_empty() || !t.chars().all(|c| c.is_ascii_digit() || "+-.eE".contains(c)) { return Err(err()); }
    t.parse::<f64>().map_err(|_| err())
}

/// `np.argsort(v)` (default kind) with NumPy 2.3.5's AVX2 tie order (D8; formerly refused, D7).
fn argsort_distinct(v: &[f64], _what: &str) -> Result<Vec<usize>, String> {
    Ok(crate::np_argsort::np_argsort_f64(v))
}

/// Result of `list_eml_compare`: (final_wave_arr, ifinal_assoc_peaks, final_assoc_peaks[, names]).
/// `names` is `Some` when every reference line had a name field (including an empty reference list).
#[derive(Debug, Clone, PartialEq)]
pub struct EmlCompare {
    pub final_wave: Vec<f64>,
    pub ifinal_assoc_peaks: Vec<i64>,
    pub final_assoc_peaks: Vec<f64>,
    pub names: Option<Vec<String>>,
}

/// `tools.list_eml_compare(wave_list, filename_list_ref, redshift, abs_max_dist_AA, plot=0, verbose)`.
/// Prints the reference `print_verbose` lines. Ties and NaN follow NumPy's argsort order on this host (D8).
pub fn list_eml_compare(wave_list: &[f64], filename_list_ref: &std::path::Path, redshift: f64, abs_max_dist_aa: f64,
                        verbose: i64) -> Result<EmlCompare, String> {
    use crate::dap_misc::{print_verbose, Verbose};
    let wave_arr_corr: Vec<f64> = wave_list.iter().map(|w| w / (1.0 + redshift)).collect();
    let i_s = argsort_distinct(wave_list, "wave_list")?;
    let wave_arr_sorted: Vec<f64> = i_s.iter().map(|&i| wave_list[i]).collect();
    let wcs: Vec<f64> = i_s.iter().map(|&i| wave_arr_corr[i]).collect();
    let bytes = std::fs::read(filename_list_ref).map_err(|e| format!("OSError: {e}"))?;
    let text = String::from_utf8(bytes).map_err(|_| "UnicodeDecodeError".to_string())?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let (mut wave_ref, mut names) = (Vec::new(), Vec::new());
    for line in text.split_inclusive('\n') {
        if line.starts_with('#') { continue; }
        let t: Vec<&str> = line.split_whitespace().collect();
        if !t.is_empty() {
            wave_ref.push(py_float_token(t[0])?);
            if t.len() > 1 { names.push(t[1].to_string()); }
        }
    }
    let iwr = argsort_distinct(&wave_ref, "the reference wavelengths")?;
    let wave_ref: Vec<f64> = iwr.iter().map(|&i| wave_ref[i]).collect();
    let named = names.len() == wave_ref.len();
    if named { names = iwr.iter().map(|&i| names[i].clone()).collect(); }
    let (nr, np_) = (wave_ref.len(), wcs.len());
    let abs_d: Vec<Vec<f64>> = wave_ref.iter().map(|r| wcs.iter().map(|w| (r - w).abs()).collect()).collect();
    let mut idist_wl = Vec::with_capacity(nr);
    let mut dist_wl = Vec::with_capacity(nr);
    for row in &abs_d {
        let ix = argsort_distinct(row, "a reference-to-peak distance row")?;
        dist_wl.push(ix.iter().map(|&i| row[i]).collect::<Vec<f64>>());
        idist_wl.push(ix);
    }
    let mut idist_wref = vec![vec![0usize; np_]; nr];
    let mut dist_wref = vec![vec![0f64; np_]; nr];
    for j in 0..np_ {
        let col: Vec<f64> = (0..nr).map(|i| dist_wl[i][j]).collect();
        let ix = argsort_distinct(&col, "a sorted-distance column")?;
        for (i, &k) in ix.iter().enumerate() { idist_wref[i][j] = k; dist_wref[i][j] = col[k]; }
    }
    let (mut fw, mut ifw, mut fa, mut ifa): (Vec<f64>, Vec<usize>, Vec<f64>, Vec<usize>) = Default::default();
    for i in 0..nr {
        for j in 0..np_ {
            if !(dist_wref[i][j] < abs_max_dist_aa) { continue; }
            let i_wref = idist_wref[i][j];
            let wref = wave_ref[i_wref];
            let i_assoc = idist_wl[i_wref][j];
            let assoc = wave_arr_sorted[i_assoc];
            if !(fw.contains(&wref) || fa.contains(&assoc)) {
                ifw.push(i_wref); fw.push(wref); ifa.push(i_assoc); fa.push(assoc);
                print_verbose(&format!("list_eml_compare: EML {} AA associated to peak {} AA",
                                       crate::npcompat::py_repr_f64(wref), crate::npcompat::py_repr_f64(assoc)),
                              Verbose::Int(verbose), 1, "\n").map_err(String::from)?;
            }
        }
    }
    let ifa: Vec<i64> = ifa.iter().map(|&i| i_s[i] as i64).collect();
    let ifws = argsort_distinct(&fw, "final_wave_arr")?;
    let out = EmlCompare {
        final_wave: ifws.iter().map(|&k| fw[k]).collect(),
        ifinal_assoc_peaks: ifws.iter().map(|&k| ifa[k]).collect(),
        final_assoc_peaks: ifws.iter().map(|&k| fa[k]).collect(),
        names: if named { Some(ifws.iter().map(|&k| names[ifw[k]].clone()).collect()) } else { None },
    };
    let txt = if out.final_assoc_peaks.is_empty() { "list_eml_compare: no peaks found".to_string() }
              else { format!("list_eml_compare: peaks found: {}", out.final_assoc_peaks.len()) };
    print_verbose(&txt, Verbose::Int(verbose), 1, "\n").map_err(String::from)?;
    Ok(out)
}

/// A `find_redshift_elines` solution: matches as (rest name, rest wave, observed, predicted, dv_kms, z_line).
#[derive(Clone, Debug)]
pub struct ElineSolution {
    pub z: f64,
    pub velocity_kms: f64,
    pub n_matches: usize,
    pub score: f64,
    pub rms_velocity_kms: f64,
    pub matches: Vec<(String, f64, f64, f64, f64, f64)>,
}

/// `find_redshift_elines(rest_waves, obs_waves, rest_names, zmin, zmax, velocity_tolerance, min_matches,
/// relativistic_velocity, merge_velocity)`.
/// - Candidate redshifts are every `obs/rest - 1` in [zmin, zmax], in observation-major order.
/// - Each candidate is refined with `refine_redshift`; there is no range re-check after refinement.
/// - score = `n - 0.25*mean((dv/vt)^2)`.
/// - Solutions are stable-sorted by (-n, rms, -score) and merged when within `merge_velocity` of an earlier one.
/// - Default names are `f"{w:.2f}"`.
#[allow(clippy::too_many_arguments)]
pub fn find_redshift_elines(rest: &[f64], obs: &[f64], names: Option<&[String]>, zmin: f64, zmax: f64, vt: f64,
                            min_matches: i64, relativistic: bool, merge_velocity: f64) -> Result<Vec<ElineSolution>, String> {
    let names: Vec<String> = match names {
        Some(n) => n.to_vec(),
        None => rest.iter().map(|&w| crate::npcompat::py_format_f(w, 2)).collect(),
    };
    let mut cands = Vec::new();
    for &o in obs {
        for &r in rest {
            let z = o / r - 1.0;
            if z >= zmin && z <= zmax { cands.push(z); }
        }
    }
    let mut raw: Vec<ElineSolution> = Vec::new();
    for &z0 in &cands {
        let (z, m) = refine_redshift_idx(z0, rest, obs, vt)?;
        let nmatch = m.len();
        if (nmatch as i64) < min_matches { continue; }
        let n = nmatch as f64;
        let sq: Vec<f64> = m.iter().map(|x| x.3 * x.3).collect();
        let rms = (np_sum(&sq) / n).sqrt();
        let q: Vec<f64> = m.iter().map(|x| { let t = x.3 / vt; t * t }).collect();
        let residual_penalty = np_sum(&q) / n;
        let score = n - 0.25 * residual_penalty;
        let velocity = redshift_to_velocity_opt(z, relativistic);
        let matches = m.iter().map(|&(j, i, p, dv, zl)| {
            let name = names.get(j).cloned().ok_or_else(|| format!("IndexError: list index out of range"))?;
            Ok((name, rest[j], obs[i], p, dv, zl))
        }).collect::<Result<Vec<_>, String>>()?;
        raw.push(ElineSolution { z, velocity_kms: velocity, n_matches: nmatch, score, rms_velocity_kms: rms, matches });
    }
    let key_cmp = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal);
    raw.sort_by(|a, b| b.n_matches.cmp(&a.n_matches)
        .then(key_cmp(a.rms_velocity_kms, b.rms_velocity_kms))
        .then(key_cmp(-a.score, -b.score)));
    let mut unique: Vec<ElineSolution> = Vec::new();
    for s in raw {
        let dup = unique.iter().any(|e| C_KMS * (s.z - e.z).abs() / (1.0 + e.z) < merge_velocity);
        if !dup { unique.push(s); }
    }
    Ok(unique)
}

/// A general `find_redshift_weights` solution (matches as in [`ElineSolution`]).
#[derive(Clone, Debug)]
pub struct WeightedSolution {
    pub z: f64,
    pub velocity_kms: f64,
    pub n_matches: usize,
    pub score: f64,
    pub rms_velocity_kms: f64,
    pub matches: Vec<(String, f64, f64, f64, f64, f64)>,
    pub matched_weight: f64,
    pub group_bonus: f64,
    pub detected_groups: Vec<String>,
    pub residual_penalty: f64,
}

/// Options of the general `find_redshift_weights`.
pub struct WeightOpts<'a> {
    pub names: Option<&'a [String]>,
    /// `line_weights` dict items in insertion order (`None`: 1.0 for every name). `.get(name, 1.0)` looks up the
    /// stored value (a dict keeps the last value of a repeated key, so pass the dict as built).
    pub line_weights: Option<&'a [(String, f64)]>,
    pub line_groups: &'a [(String, Vec<String>, f64)],
    pub zmin: f64,
    pub zmax: f64,
    pub velocity_tolerance: f64,
    pub min_matches: i64,
    pub relativistic: bool,
    pub merge_velocity: f64,
    pub residual_weight: f64,
    pub obs_sn: Option<&'a [f64]>,
}

/// `dap_tools.find_redshift_weights(rest_waves, obs_waves, rest_names, line_weights, line_groups, zmin, zmax,
/// velocity_tolerance, min_matches, relativistic_velocity, merge_velocity, residual_weight, obs_sn)` with
/// arbitrary line tables.
/// - Without `obs_sn`, `sum()` runs over the set of matched names (CPython Neumaier sum of exact floats). With
///   `obs_sn`, the np.float64 terms are added sequentially. CPython set order is
///   string-hash dependent, so the distinct names are summed in first-match order, as in the specialised port (D5).
/// - Groups are detected when every member is a matched name.
pub fn find_redshift_weights_general(rest: &[f64], obs: &[f64], o: &WeightOpts) -> Result<Vec<WeightedSolution>, String> {
    if let Some(sn) = o.obs_sn {
        if sn.len() != obs.len() || sn.iter().any(|x| !x.is_finite()) || sn.iter().any(|&x| x < 0.0) {
            return Err("ValueError: obs_sn must be finite, nonnegative and aligned with obs_waves".into());
        }
    }
    let names: Vec<String> = match o.names {
        Some(n) => n.to_vec(),
        None => rest.iter().map(|&w| crate::npcompat::py_format_f(w, 2)).collect(),
    };
    if names.len() != rest.len() { return Err("ValueError: rest_names and rest_waves must have the same length.".into()); }
    let weight = |name: &str| -> f64 {
        match o.line_weights {
            None => 1.0,
            Some(ws) => ws.iter().rev().find(|w| w.0 == name).map(|w| w.1).unwrap_or(1.0),
        }
    };
    let mut cands = Vec::new();
    for &ob in obs {
        for &r in rest {
            let z = ob / r - 1.0;
            if z >= o.zmin && z <= o.zmax { cands.push(z); }
        }
    }
    if cands.is_empty() { return Ok(vec![]); }
    let mut raw: Vec<WeightedSolution> = Vec::new();
    for &z0 in &cands {
        let (z, m) = refine_redshift_idx(z0, rest, obs, o.velocity_tolerance)?;
        if !(o.zmin <= z && z <= o.zmax) { continue; }
        let nmatch = m.len();
        if (nmatch as i64) < o.min_matches { continue; }
        let mnames: Vec<&str> = m.iter().map(|x| names[x.0].as_str()).collect();
        let mut distinct: Vec<&str> = Vec::new();
        for nm in &mnames { if !distinct.contains(nm) { distinct.push(nm); } }
        let matched_weight = match o.obs_sn {
            None => py_sum_floats(&distinct.iter().map(|nm| weight(nm)).collect::<Vec<_>>()),
            Some(sn) => {
                let terms: Vec<f64> = m.iter().zip(&mnames).map(|(x, nm)| {
                    let ow = obs[x.1];
                    // np.argmin(np.abs(obs_waves - observed_wave)): first minimum, a NaN wins
                    let d: Vec<f64> = obs.iter().map(|&v| (v - ow).abs()).collect();
                    let k = match d.iter().position(|v| v.is_nan()) {
                        Some(k) => k,
                        None => { let mut k = 0; for q in 1..d.len() { if d[q] < d[k] { k = q; } } k }
                    };
                    weight(nm) * sn[k]
                }).collect();
                // the terms are np.float64 (float * float64), not exact floats: CPython sum() skips the Neumaier
                // fast path and adds them in order from the int 0
                terms.iter().fold(0.0, |a, &t| a + t)
            }
        };
        let mut group_bonus = 0.0f64;
        let mut groups = Vec::new();
        for (gname, members, bonus) in o.line_groups {
            if members.iter().all(|mm| distinct.contains(&mm.as_str())) {
                group_bonus += bonus;
                groups.push(gname.clone());
            }
        }
        let n = nmatch as f64;
        let sq: Vec<f64> = m.iter().map(|x| x.3 * x.3).collect();
        let rms = (np_sum(&sq) / n).sqrt();
        let q: Vec<f64> = m.iter().map(|x| { let t = x.3 / o.velocity_tolerance; t * t }).collect();
        let residual_penalty = np_sum(&q) / n;
        let score = matched_weight + group_bonus - o.residual_weight * residual_penalty;
        let velocity = redshift_to_velocity_opt(z, o.relativistic);
        let matches = m.iter().map(|&(j, i, p, dv, zl)| (names[j].clone(), rest[j], obs[i], p, dv, zl)).collect();
        raw.push(WeightedSolution { z, velocity_kms: velocity, n_matches: nmatch, score, rms_velocity_kms: rms, matches,
                                    matched_weight, group_bonus, detected_groups: groups, residual_penalty });
    }
    let key_cmp = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal);
    raw.sort_by(|a, b| key_cmp(-a.score, -b.score)
        .then(b.n_matches.cmp(&a.n_matches))
        .then(key_cmp(a.rms_velocity_kms, b.rms_velocity_kms)));
    let mut unique: Vec<WeightedSolution> = Vec::new();
    for s in raw {
        let dup = unique.iter().any(|e| C_KMS * (s.z - e.z).abs() / (1.0 + e.z) < o.merge_velocity);
        if !dup { unique.push(s); }
    }
    Ok(unique)
}
