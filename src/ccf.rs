//! Stellar cross-correlation with the instrumental LSF, calibration and 50 mocks.
use crate::{
    rng::Generator,
    spectra::*,
    stellar::{correlation, main_lobe, Observation},
    C,
};
const X: [f64; 6] = [
    0.31424037625435913,
    0.9477883912401638,
    1.5976826351526048,
    2.2795070805010598,
    3.0206370251208896,
    3.889724897869782,
];
const W: [f64; 6] = [
    0.32166436151283,
    0.14696704804532998,
    0.02911668791236418,
    0.002203380687533198,
    4.8371849225906334e-05,
    1.4999271676371695e-07,
];
#[derive(Debug)]
pub struct Ccf {
    pub velocity: f64,
    pub error_v: f64,
    pub sigma: f64,
    pub error_s: f64,
    pub peak: f64,
    pub valid: u8,
    pub unresolved_limit: f64,
    pub velocities: Vec<f64>,
    pub curve: Vec<f64>,
    pub calibration_width: Vec<f64>,
    pub calibration_sigma: Vec<f64>,
}
pub fn measure_stellar_ccf(
    obs: Observation,
    tw: &[f64],
    tf: &[f64],
    z: f64,
    bounds: (f64, f64),
    window: (f64, f64),
    dw: f64,
    seed: u32,
    half: f64,
) -> Option<Ccf> {
    let wave = obs.wave;
    let n = wave.len();
    if n < 2
        || tw.len() != tf.len()
        || tw.len() < 2
        || !z.is_finite()
        || z <= -1.
        || half <= 0.
        || !half.is_finite()
        || wave[0] <= 0.
        || dw <= 0.
        || [
            obs.bad.len(),
            obs.flux.len(),
            obs.error.len(),
            obs.lsf.len(),
        ]
        .iter()
        .any(|&v| v != n)
        || wave.windows(2).chain(tw.windows(2)).any(|a| a[0] >= a[1])
    {
        return None;
    }
    let lo = (window.0 * (1. + z)).max(wave[0]);
    let hi = (window.1 * (1. + z)).min(wave[n - 1]);
    if lo <= 0. || hi <= lo {
        return None;
    }
    let step = 5. / C;
    let count = ((hi.ln() - lo.ln()) / step).ceil() as usize;
    if !(3..=1_000_000).contains(&count) {
        return None;
    }
    let ext = ((half / 5. / (1. + z)).ceil() as usize).min(count - 1);
    let vel: Vec<_> = (-(ext as isize)..=ext as isize)
        .map(|k| C * (z + (1. + z) * (k as f64 * step).exp_m1()))
        .collect();
    let search: Vec<_> = (0..vel.len())
        .filter(|&i| (vel[i] - C * z).abs() <= half)
        .collect();
    let velocities: Vec<_> = search.iter().map(|&i| vel[i]).collect();
    if velocities.len() < 3 {
        return None;
    }
    let log: Vec<_> = wave.iter().map(|x| x.ln()).collect();
    let logs: Vec<_> = (0..count)
        .map(|i| lo.ln() + i as f64 * ((lo.ln() + step) - lo.ln()))
        .collect();
    let grid: Vec<_> = logs.iter().map(|v| v.exp()).collect();
    let right: Vec<_> = logs
        .iter()
        .map(|v| log.partition_point(|x| x < v).clamp(1, n - 1))
        .collect();
    let start = right[0] - 1;
    let end = right[count - 1] + 1;
    let valid_lsf = |i: usize| obs.lsf[i].is_finite() && obs.lsf[i] > 0.;
    let mut temp = vec![];
    let mut valid = vec![];
    for i in start..end {
        let width = 2f64.sqrt() * obs.lsf[i];
        let l = wave[i];
        let val = (0..6)
            .map(|j| {
                W[j] * (interp(tw, tf, (l - X[j] * width) / (1. + z), false)
                    + interp(tw, tf, (l + X[j] * width) / (1. + z), false))
            })
            .sum::<f64>();
        temp.push(val);
        valid.push(
            valid_lsf(i)
                && (l - X[5] * width) / (1. + z) >= tw[0]
                && (l + X[5] * width) / (1. + z) <= tw[tw.len() - 1]
                && !obs.bad[i]
                && obs.flux[i].is_finite()
                && obs.error[i].is_finite()
                && obs.error[i] > 0.
                && val.is_finite(),
        );
    }
    let rebin = |values: &[f64]| {
        right
            .iter()
            .zip(&logs)
            .map(|(&j, x)| {
                let t = (x - log[j - 1]) / (log[j] - log[j - 1]);
                (1. - t) * values[j - 1 - start] + t * values[j - start]
            })
            .collect::<Vec<_>>()
    };
    let good: Vec<_> = right
        .iter()
        .map(|&j| valid[j - start] && valid[j - 1 - start])
        .collect();
    if good.iter().filter(|v| **v).count() < 3 {
        return None;
    }
    let weights: Vec<_> = (0..count)
        .map(|i| {
            let a = i.min(count - i - 1) as f64 / (count - 1) as f64;
            if !good[i] {
                0.
            } else if a >= 0.05 {
                1.
            } else {
                0.5 * (1. - (std::f64::consts::PI * a / 0.05).cos())
            }
        })
        .collect();
    let prepare = |values: &[f64]| {
        let a: Vec<_> = (0..count)
            .map(|i| if good[i] { values[i] } else { f64::NAN })
            .collect();
        let trend = median_spline(&grid, &a, dw);
        (0..count)
            .map(|i| {
                if a[i].is_finite() && trend[i] > 0. && trend[i].is_finite() {
                    a[i] / trend[i] - 1.
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>()
    };
    let reference = rebin(&temp);
    let t = prepare(&reference);
    if t.iter().all(|v| *v == 0.) {
        return None;
    }
    let curve_for = |a: &[f64]| {
        let p = prepare(a);
        let c = correlation(&p, &t, &weights, ext);
        search.iter().map(|&i| c[i]).collect::<Vec<_>>()
    };
    let data = &obs.flux[start..end];
    let curve = curve_for(&rebin(data));
    let raw = main_lobe(&velocities, &curve);
    let nan = f64::NAN;
    let mut out = Ccf {
        velocity: nan,
        error_v: nan,
        sigma: nan,
        error_s: nan,
        peak: raw.2,
        valid: 0,
        unresolved_limit: nan,
        velocities: velocities.clone(),
        curve,
        calibration_width: vec![],
        calibration_sigma: vec![],
    };
    let within = |v: f64| bounds.0 * C <= v && v <= bounds.1 * C;
    if raw.2 < 0.2 || !within(raw.0) {
        return Some(out);
    }
    let mut bias = vec![];
    for i in 0..=20 {
        let p = i as f64 * 4.;
        let mock = convolve_sigma(&reference, p, 16 * i);
        let (v, w, _) = main_lobe(&velocities, &curve_for(&mock));
        if !v.is_finite() || !w.is_finite() || out.calibration_width.last().is_some_and(|x| *x >= w)
        {
            break;
        }
        out.calibration_width.push(w);
        out.calibration_sigma.push(i as f64 * 20.);
        bias.push(v - z * C)
    }
    if bias.is_empty() {
        return None;
    }
    let widths = &out.calibration_width;
    let calibrate = |(mut v, w, peak): (f64, f64, f64)| {
        if peak < 0.2 || !within(v) {
            return (nan, nan);
        }
        let mut s = nan;
        if w < widths[0] {
            s = 0.;
            v -= bias[0]
        } else if widths.len() > 1 && w <= widths[widths.len() - 1] {
            s = interp(widths, &out.calibration_sigma, w, false);
            v -= interp(widths, &bias, w, false)
        }
        if within(v) {
            (v, s)
        } else {
            (nan, nan)
        }
    };
    let (v, s) = calibrate(raw);
    if !v.is_finite() {
        return Some(out);
    }
    out.velocity = v;
    out.sigma = s;
    out.valid = if s.is_finite() { 3 } else { 1 };
    if raw.1 < widths[0] {
        out.unresolved_limit = 20.
    }
    let mut rng = Generator::new(seed);
    let mut vs = vec![];
    let mut ss = vec![];
    for _ in 0..50 {
        let mock: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(i, f)| f + rng.normal() * if valid[i] { obs.error[i + start] } else { 0. })
            .collect();
        let (v, s) = calibrate(main_lobe(&velocities, &curve_for(&rebin(&mock))));
        if v.is_finite() {
            vs.push(v)
        }
        if s.is_finite() {
            ss.push(s)
        }
    }
    if vs.is_empty() {
        return None;
    }
    out.error_v = sample_std(&vs);
    if s.is_finite() {
        out.error_s = sample_std(&ss)
    }
    Some(out)
}
