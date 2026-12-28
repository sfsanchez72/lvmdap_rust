//! `two_component.pick_pair`, `pick_cloud_pair` and `primary_component_choice` (exact replication).
//!
//! Replicated details: `np.argmin`/`np.argmax` (first NaN wins, else first extremum), `np.clip` with NaN
//! propagation (`_NPY_MIN(_NPY_MAX(x, lo), hi)`), `np.mean(bounds)` (pairwise sum from +0.0), libm `hypot`,
//! NumPy's `np.interp`, and Python's IndexError for `velocities[candidates[0]]` on an empty candidate list.
use crate::npcompat::{np_interp, np_sum};

const C_KMS: f64 = 299792.458; // component_scan.C_KMS
const HALPHA: f64 = 6562.85; // component_scan.HALPHA

/// (primary, secondary velocity, secondary kind, fallback).
pub type Pair = (f64, f64, bool, bool);
/// (primary, secondary, kind, fallback, code, limits).
pub type CloudPair = (f64, f64, bool, bool, i64, (f64, f64));

fn argmin(a: &[f64]) -> usize {
    if let Some(i) = a.iter().position(|x| x.is_nan()) { return i; }
    (1..a.len()).fold(0, |m, i| if a[i] < a[m] { i } else { m })
}

fn argmax(a: &[f64]) -> usize {
    if let Some(i) = a.iter().position(|x| x.is_nan()) { return i; }
    (1..a.len()).fold(0, |m, i| if a[i] > a[m] { i } else { m })
}

/// `np.clip(x, lo, hi)` for float64 scalars.
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let t = if x.is_nan() { x } else if x > lo { x } else { lo };
    if t.is_nan() { t } else if t < hi { t } else { hi }
}

fn width_at(primary: f64, wave: &[f64], lsf: &[f64]) -> Result<(f64, f64), String> {
    if wave.is_empty() {
        return Err("ValueError: array of sample points is empty".into());
    }
    let center = HALPHA * (1.0 + primary / C_KMS);
    let width = np_interp(&[center], wave, lsf)[0].hypot(center * 30.0 / C_KMS);
    Ok((center, width))
}

/// `pick_pair(velocities, kinds, scores, seed, wave, lsf, bounds)`.
#[allow(clippy::too_many_arguments)]
pub fn pick_pair(velocities: &[f64], kinds: &[bool], scores: &[f64], seed: f64, wave: &[f64], lsf: &[f64],
                 bounds: (f64, f64)) -> Result<Pair, String> {
    let valid: Vec<usize> = (0..velocities.len()).filter(|&i| velocities[i].is_finite()).collect();
    let candidates: Vec<usize> = valid.iter().copied().filter(|&i| velocities[i] >= bounds.0 && velocities[i] <= bounds.1).collect();
    let fallback = candidates.is_empty();
    let mut seed = seed;
    if !seed.is_finite() {
        if fallback {
            return Ok((f64::NAN, f64::NAN, false, true));
        }
        seed = if bounds.0.is_finite() && bounds.1.is_finite() { np_sum(&[bounds.0, bounds.1]) / 2.0 } else { velocities[candidates[0]] };
    }
    let seed = np_clip(seed, bounds.0, bounds.1);
    let primary = if fallback {
        seed
    } else {
        let d: Vec<f64> = candidates.iter().map(|&i| (velocities[i] - seed).abs()).collect();
        velocities[candidates[argmin(&d)]]
    };
    let (center, width) = width_at(primary, wave, lsf)?;
    let limit = 2.5 * width * C_KMS / center;
    let far: Vec<usize> = valid.iter().copied().filter(|&i| (velocities[i] - primary).abs() > limit).collect();
    if far.is_empty() {
        return Ok((primary, f64::NAN, false, fallback));
    }
    let s: Vec<f64> = far.iter().map(|&i| scores[i]).collect();
    let secondary = far[argmax(&s)];
    Ok((primary, velocities[secondary], kinds[secondary], fallback))
}

fn subset(v: &[f64], k: &[bool], s: &[f64], idx: &[usize]) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
    (idx.iter().map(|&i| v[i]).collect(), idx.iter().map(|&i| k[i]).collect(), idx.iter().map(|&i| s[i]).collect())
}

/// `pick_cloud_pair(velocities, kinds, scores, seed, wave, lsf, cloud, mw)`.
#[allow(clippy::too_many_arguments)]
pub fn pick_cloud_pair(velocities: &[f64], kinds: &[bool], scores: &[f64], seed: f64, wave: &[f64], lsf: &[f64],
                       cloud: (f64, f64), mw: (f64, f64)) -> Result<CloudPair, String> {
    let n = velocities.len();
    let in_cloud: Vec<bool> = velocities.iter().map(|&v| v >= cloud.0 && v <= cloud.1).collect();
    let in_mw: Vec<bool> = velocities.iter().map(|&v| v >= mw.0 && v <= mw.1).collect();
    if !(0..n).any(|i| in_cloud[i] || in_mw[i]) {
        let (p, s, o, f) = pick_pair(&[], &[], &[], seed, wave, lsf, cloud)?;
        return Ok((p, s, o, f, 0, cloud));
    }
    let choice: Vec<usize> = (0..n).filter(|&i| in_cloud[i] && !in_mw[i]).collect();
    if !choice.is_empty() {
        let d: Vec<f64> = choice.iter().map(|&i| (velocities[i] - seed).abs()).collect();
        let v = velocities[choice[argmin(&d)]];
        let (center, width) = width_at(v, wave, lsf)?;
        let limit = 2.5 * width * C_KMS / center;
        let remaining: Vec<usize> = (0..n).filter(|&i| in_mw[i] && (velocities[i] - v).abs() > limit).collect();
        if !remaining.is_empty() {
            let s: Vec<f64> = remaining.iter().map(|&i| scores[i]).collect();
            let j = remaining[argmax(&s)];
            return Ok((v, velocities[j], kinds[j], false, 2, cloud));
        }
        return Ok((v, f64::NAN, false, false, -1, cloud));
    }
    if !in_cloud.iter().any(|&b| b) {
        let idx: Vec<usize> = (0..n).filter(|&i| in_mw[i]).collect();
        let (v, k, s) = subset(velocities, kinds, scores, &idx);
        let (p, sec, o, f) = pick_pair(&v, &k, &s, seed, wave, lsf, cloud)?;
        return Ok((p, sec, o, f, if sec.is_finite() { 2 } else { -1 }, cloud));
    }
    let candidates: Vec<usize> = (0..n).filter(|&i| in_cloud[i] || in_mw[i]).collect();
    let s: Vec<f64> = candidates.iter().map(|&i| scores[i]).collect();
    let j = candidates[argmax(&s)];
    if candidates.len() > 1 {
        let limits = if in_cloud[j] { cloud } else { mw };
        let (v, k, sc) = subset(velocities, kinds, scores, &candidates);
        let (p, sec, o, f) = pick_pair(&v, &k, &sc, velocities[j], wave, lsf, limits)?;
        return Ok((p, sec, o, f, 0, limits));
    }
    Ok((velocities[j], f64::NAN, false, false, 0, cloud))
}

/// `primary_component_choice(velocities, kinds, scores, seed, wave, lsf, bounds, mw_bounds)`.
#[allow(clippy::too_many_arguments)]
pub fn primary_component_choice(velocities: &[f64], kinds: &[bool], scores: &[f64], seed: f64, wave: &[f64], lsf: &[f64],
                                bounds: (f64, f64), mw_bounds: Option<(f64, f64)>) -> Result<CloudPair, String> {
    match mw_bounds {
        None => {
            let (p, s, o, f) = pick_pair(velocities, kinds, scores, seed, wave, lsf, bounds)?;
            Ok((p, s, o, f, 0, bounds))
        }
        Some(mw) => pick_cloud_pair(velocities, kinds, scores, seed, wave, lsf, bounds, mw),
    }
}
