//! Per-fiber masking and neighboring-fiber cleaning.
use crate::{
    gas::gradient,
    spectra::{interp, median},
};
#[derive(Clone, Copy)]
pub struct ArtifactOptions {
    pub spike: f64,
    pub shape: f64,
    pub support: f64,
    pub min_lsf_pixels: f64,
    pub window: usize,
}
impl Default for ArtifactOptions {
    fn default() -> Self {
        Self {
            spike: 8.,
            shape: 3.,
            support: 0.35,
            min_lsf_pixels: 1.1,
            window: 11,
        }
    }
}
pub fn detect_lvm_artifacts(
    flux: &[f64],
    error: &[f64],
    wave: &[f64],
    lsf: &[f64],
    bad: &[bool],
    p: ArtifactOptions,
) -> Result<Vec<bool>, &'static str> {
    let n = wave.len();
    if n < 7
        || [flux.len(), error.len(), lsf.len(), bad.len()]
            .iter()
            .any(|&v| v != n)
        || wave.windows(2).any(|w| w[1] <= w[0])
        || wave.iter().any(|x| !x.is_finite())
        || p.window < 7
        || p.window % 2 == 0
        || [p.spike, p.shape, p.support, p.min_lsf_pixels]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        || p.support >= 1.
    {
        return Err("invalid masking input");
    }
    let valid = |i: usize| !bad[i] && flux[i].is_finite() && error[i].is_finite() && error[i] > 0.;
    let mut extra = vec![false; n];
    let (xp, fp): (Vec<_>, Vec<_>) = (0..n)
        .filter(|&i| valid(i))
        .map(|i| (i as f64, flux[i]))
        .unzip();
    if xp.len() < p.window {
        return Ok(extra);
    }
    let filled: Vec<_> = (0..n).map(|i| interp(&xp, &fp, i as f64, false)).collect();
    let mut r = vec![];
    let mut sigma = vec![];
    for i in 0..n {
        let a: Vec<_> = (0..p.window)
            .map(|k| filled[(i + k).saturating_sub(p.window / 2).min(n - 1)])
            .collect();
        r.push(flux[i] - median(&a));
        sigma.push(lsf[i] / gradient(wave, i))
    }
    let usable = |i: usize| valid(i) && sigma[i].is_finite() && sigma[i] >= p.min_lsf_pixels;
    let isolated = |a: usize, b: usize, s: f64, peak: f64| {
        let pad = ((3. * s).ceil() as usize).min(n) + 2;
        !(a.saturating_sub(pad)..(b + 1 + pad).min(n))
            .any(|k| (k < a || k > b) && valid(k) && r[k].abs() >= peak)
    };
    for i in 2..n - 2 {
        if !(i - 1..=i + 1).all(usable) {
            continue;
        }
        let peak = r[i].abs();
        let s = sigma[i];
        let missing = 2. * (-0.5 / s.powi(2)).exp() * peak * p.support
            - r[i].signum() * (r[i - 1] + r[i + 1]);
        if peak >= p.spike * error[i]
            && missing >= p.shape * error[i - 1].hypot(error[i + 1])
            && missing > 0.
            && isolated(i, i, s, peak)
        {
            extra[i] = true
        }
    }
    for i in 2..n - 3 {
        if !(i - 1..=i + 2).all(usable) || r[i] * r[i + 1] <= 0. {
            continue;
        }
        let sign = r[i].signum();
        let s = sigma[i].min(sigma[i + 1]);
        let peak = r[i].abs().min(r[i + 1].abs());
        let wing = peak * p.support * (-1. / s.powi(2)).exp();
        if r[i].abs() >= p.spike * error[i]
            && r[i + 1].abs() >= p.spike * error[i + 1]
            && wing - sign * r[i - 1] >= p.shape * error[i - 1]
            && wing - sign * r[i + 2] >= p.shape * error[i + 2]
            && isolated(i, i + 1, s, peak)
        {
            extra[i] = true;
            extra[i + 1] = true;
        }
    }
    Ok(extra)
}
/// One wavelength column of the foreground estimator.
pub fn neighbor_statistics(
    f: &[f64],
    valid: &[bool],
    distance: Option<&[f64]>,
) -> (f64, f64, usize) {
    assert_eq!(f.len(), valid.len());
    assert!(distance.is_none_or(|d| d.len() == f.len()));
    let coincident = distance.is_some_and(|d| d.contains(&0.));
    let idx: Vec<_> = (0..f.len())
        .filter(|&i| valid[i] && (!coincident || distance.unwrap()[i] == 0.))
        .collect();
    let x: Vec<_> = idx.iter().map(|&i| f[i]).filter(|v| !v.is_nan()).collect();
    let m = median(&x);
    let mad = median(&x.iter().map(|v| (v - m).abs()).collect::<Vec<_>>());
    let mut center = m;
    if let Some(d) = distance {
        let mut w = 0.;
        let mut sum = 0.;
        for &i in &idx {
            let a = if coincident { 1. } else { 1. / d[i] };
            w += a;
            sum += a * f[i]
        }
        center = if w > 0. { sum / w } else { f64::NAN }
    }
    (center, 1.4826 * mad / (idx.len() as f64).sqrt(), idx.len())
}
/// Spectral part of bin_sframe, over active members at a single wavelength.
#[derive(Clone, Copy)]
pub struct Pixel {
    pub flux: f64,
    pub ivar: f64,
    pub mask: bool,
    pub lsf: f64,
    pub sky: f64,
}
pub fn bin_pixel(members: &[Pixel], size: usize) -> Pixel {
    assert!(!members.is_empty() && size >= members.len());
    let scale = size as f64 / members.len() as f64;
    let (mut f, mut var, mut lsf, mut sky, mut count) = (0., 0., 0., 0., 0);
    for p in members {
        if !p.mask && p.flux.is_finite() && p.ivar.is_finite() && p.ivar > 0. {
            f += p.flux;
            var += 1. / p.ivar;
            lsf += p.lsf;
            sky += p.sky;
            count += 1
        }
    }
    if count == 0 {
        let a: Vec<_> = members
            .iter()
            .map(|p| p.lsf)
            .filter(|v| !v.is_nan())
            .collect();
        lsf = a.iter().sum::<f64>() / a.len() as f64
    } else {
        lsf /= count as f64
    }
    Pixel {
        flux: f * scale,
        ivar: if var > 0. {
            1. / (var * scale * scale)
        } else {
            0.
        },
        mask: count < members.len(),
        lsf,
        sky: sky * scale,
    }
}
