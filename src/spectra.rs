use crate::{C, FWHM};
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let mut a = v.to_vec();
    a.sort_unstable_by(f64::total_cmp);
    let i = a.len() / 2;
    if a.len() % 2 == 1 {
        a[i]
    } else {
        (a[i] + a[i - 1]) / 2.
    }
}
pub fn sample_std(a: &[f64]) -> f64 {
    let x: Vec<_> = a.iter().copied().filter(|v| v.is_finite()).collect();
    if x.len() < 2 {
        return f64::NAN;
    }
    let m = x.iter().sum::<f64>() / x.len() as f64;
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}

pub fn pdl_stats(input: &[f64], ddof: usize, bad: f64) -> [f64; 7] {
    let x: Vec<_> = input.iter().copied().filter(|v| v.is_finite()).collect();
    if x.is_empty() {
        return [bad; 7];
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let ss = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    [
        mean,
        (ss / (n - ddof as f64)).sqrt(),
        median(&x),
        x.iter().copied().fold(f64::INFINITY, f64::min),
        x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        x.iter().map(|v| (v - mean).abs()).sum::<f64>() / n,
        (ss / n).sqrt(),
    ]
}
pub fn std_m(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.;
    }
    let m = median(x);
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}
pub fn round_up_to_odd(n: f64) -> usize {
    (n.ceil() as usize) | 1
}
pub fn median_filter(radius: usize, x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut result = x.to_vec();
    if radius == 0 || radius.saturating_mul(2).saturating_add(1) >= n {
        return result;
    }
    for (i, v) in result.iter_mut().enumerate().take(n - 1).skip(1) {
        let r = radius.min(i).min(n - i);
        *v = median(&x[i - r..i + r])
    }
    result
}
pub fn median_box(radius: usize, x: &[f64]) -> Vec<f64> {
    let r = radius | 1;
    (r..x.len().saturating_sub(r))
        .step_by(r.saturating_mul(2))
        .map(|i| median(&x[i - r..i + r]))
        .collect()
}
pub fn smooth_ratio(x: &[f64], sigma: f64, factor: Option<f64>) -> Vec<f64> {
    let a: Vec<_> = x
        .iter()
        .map(|&v| if v.is_finite() { v } else { 1. })
        .collect();
    let k = round_up_to_odd((factor.unwrap_or(7. * FWHM) * sigma.max(1.)).trunc());
    median_filter(k, &a)
        .into_iter()
        .map(|v| v.max(0.))
        .collect()
}
pub fn calc_chi_sq(obs: &[f64], model: &[f64], error: &[f64], ddof: usize) -> (f64, usize) {
    assert_eq!(obs.len(), model.len());
    assert_eq!(obs.len(), error.len());
    let mut ss = 0.;
    let mut n = 0;
    for i in 0..obs.len() {
        if error[i] != 0. {
            ss += ((obs[i] - model[i]) / error[i]).powi(2);
            n += 1
        }
    }
    (if n > ddof { ss / (n - ddof) as f64 } else { ss }, n)
}
pub fn hyperbolic_fit_par(x: &[f64], y: &[f64]) -> Option<(f64, Option<f64>)> {
    let [.., a, b, c] = *x else { return None };
    let [.., fa, fb, fc] = *y else { return None };
    let den = fa + fc - 2. * fb;
    let p = if den != 0. {
        c - (b - a) * ((fc - fb) / den + 0.5)
    } else {
        0.
    };
    let slope = (0.5 * (fc - fb) / (c - b)).abs() + (0.5 * (fb - fa) / (b - a)).abs();
    Some((p, (slope != 0.).then_some(0.01 * p / slope)))
}
pub fn convolve_sigma(flux: &[f64], sigma: f64, radius: usize) -> Vec<f64> {
    if sigma == 0. {
        return flux.to_vec();
    }
    let k: Vec<_> = (0..=2 * radius)
        .map(|j| (-0.5 * ((j as f64 - radius as f64) / sigma).powi(2)).exp())
        .collect();
    let sum = k.iter().sum::<f64>();
    (0..flux.len())
        .map(|i| {
            k.iter()
                .enumerate()
                .map(|(j, w)| w * flux[(i + j).saturating_sub(radius).min(flux.len() - 1)] / sum)
                .sum()
        })
        .collect()
}
pub fn interp(x: &[f64], y: &[f64], v: f64, extrapolate: bool) -> f64 {
    assert_eq!(x.len(), y.len());
    assert!(x.len() >= 2);
    let t = if extrapolate {
        v
    } else {
        v.clamp(x[0], x[x.len() - 1])
    };
    let i = x.partition_point(|a| *a < t).clamp(1, x.len() - 1);
    y[i - 1] + (y[i] - y[i - 1]) / (x[i] - x[i - 1]) * (t - x[i - 1])
}
/// sigma is in Angstrom for None, km/s for Some(instrumental width in Angstrom).
pub fn shift_convolve(
    obs: &[f64],
    wave: &[f64],
    flux: &[f64],
    z: f64,
    sigma: f64,
    inst: Option<f64>,
) -> Result<Vec<f64>, &'static str> {
    if wave.len() < 2
        || wave.len() != flux.len()
        || wave.windows(2).any(|p| p[1] <= p[0])
        || wave[0] <= 0.
        || z <= -1.
        || sigma < 0.
    {
        return Err("invalid template grid");
    }
    let input: Vec<_> = wave.iter().map(|l| l * (1. + z)).collect();
    let step = input[1] - input[0];
    let sample = |x: &[f64], f: &[f64], w: &[f64]| {
        w.iter().map(|&v| interp(x, f, v, true)).collect::<Vec<_>>()
    };
    let Some(inst) = inst else {
        let r = sigma / step;
        return Ok(sample(
            &input,
            &convolve_sigma(flux, r, 3.max((3. * r) as usize)),
            obs,
        ));
    };
    let n = ((input[input.len() - 1] - input[0]) / step).ceil() as usize;
    if !(2..=10_000_000).contains(&n) {
        return Err("invalid linear grid size");
    }
    let lin: Vec<_> = (0..n).map(|i| input[0] + step * i as f64).collect();
    let lo = lin[0].ln();
    let delta = (lin[1].ln() - lo) / 5.;
    let count = ((lin[n - 1].ln() - lo) / delta).ceil() as usize;
    if !(2..=50_000_000).contains(&count) {
        return Err("invalid logarithmic grid size");
    }
    let grid: Vec<_> = (0..count).map(|i| (lo + i as f64 * delta).exp()).collect();
    let mut f = sample(&input, flux, &lin);
    let r = inst / step;
    if r > 0.5 {
        f = convolve_sigma(&f, r, 3.max((6. * r) as usize))
    }
    let vel = if sigma == 0. { 1. } else { sigma };
    let out = convolve_sigma(
        &sample(&lin, &f, &grid),
        vel / C / delta,
        3.max((5. * (500. / C) / delta) as usize),
    );
    Ok(sample(&grid, &out, obs))
}

#[derive(Clone, Copy)]
pub enum Law {
    Cardelli,
    Calzetti,
}
pub fn cardelli_extlaw(lambda: f64, rv: f64) -> f64 {
    let x = 10000. / lambda;
    let (a, b) = if (8.0..=10.).contains(&x) {
        let t = x - 8.;
        (
            -1.073 + t * (-0.628 + t * (0.137 - 0.070 * t)),
            13.67 + t * (4.257 + t * (-0.42 + 0.374 * t)),
        )
    } else if (3.3..8.).contains(&x) {
        let t = (x - 5.9).max(0.);
        (
            1.752
                - 0.316 * x
                - 0.104 / ((x - 4.67).powi(2) + 0.341)
                - t * t * (0.04473 + 0.009779 * t),
            -3.09 + 1.825 * x + 1.206 / ((x - 4.62).powi(2) + 0.263) + t * t * (0.213 + 0.1207 * t),
        )
    } else if (1.1..3.3).contains(&x) {
        let t = x - 1.82;
        let poly = |c: &[f64]| c.iter().rev().fold(0., |s, v| s * t + v);
        (
            poly(&[
                1., 0.17699, -0.50447, -0.02427, 0.72085, 0.01979, -0.7753, 0.32999,
            ]),
            poly(&[
                0., 1.41338, 2.28305, 1.07233, -5.38434, -0.62251, 5.3026, -2.09002,
            ]),
        )
    } else if (0.3..1.1).contains(&x) {
        (0.574 * x.powf(1.61), -0.527 * x.powf(1.61))
    } else {
        (0., 0.)
    };
    a + b / rv
}
pub fn charlot_extlaw(lambda: f64, mu: f64) -> (f64, f64) {
    let y = (lambda / 5500.).powf(-0.7);
    (y, mu * y)
}
pub fn calzetti_extlaw(lambda: f64, rv: f64) -> f64 {
    let x = 10000. / lambda;
    if (6300.0..=22000.).contains(&lambda) {
        1. + 2.659 / rv * (-1.857 + 1.04 * x)
    } else if (1200.0..6300.).contains(&lambda) {
        1. + 2.659 / rv * (-2.156 + x * (1.509 + x * (-0.198 + x * 0.011)))
    } else {
        0.
    }
}
pub fn calc_extlaw(lambda: f64, rv: f64, law: Law) -> f64 {
    match law {
        Law::Cardelli => cardelli_extlaw(lambda, rv),
        Law::Calzetti => calzetti_extlaw(lambda, rv),
    }
}
pub fn spec_apply_dust(wave: &[f64], flux: &[f64], av: f64, rv: f64, law: Law) -> Vec<f64> {
    assert_eq!(wave.len(), flux.len());
    wave.iter()
        .zip(flux)
        .map(|(&l, &f)| f * 10f64.powf(-0.4 * av * calc_extlaw(l, rv, law)))
        .collect()
}
pub fn wls_invmat(
    y: &[f64],
    models: &[Vec<f64>],
    weight: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    use nalgebra::{DMatrix, DVector};
    if models.is_empty()
        || y.is_empty()
        || models.iter().any(|m| m.len() != y.len())
        || weight.is_some_and(|w| w.len() != y.len())
    {
        return Err("invalid WLS dimensions");
    }
    let a = DMatrix::from_fn(y.len(), models.len(), |i, j| models[j][i]);
    let atw = DMatrix::from_fn(models.len(), y.len(), |j, i| {
        models[j][i] * weight.map_or(1., |w| w[i])
    });
    let gram = &atw * &a;
    let rhs = atw * DVector::from_column_slice(y);
    let cutoff = gram.norm() * 1e-15;
    let p = gram.svd(true, true).solve(&rhs, cutoff)?;
    let f = a * &p;
    Ok((f.as_slice().to_vec(), p.as_slice().to_vec()))
}

/// Spline branch of median_fit_spectrum for increasing wavelengths, k=3 and s=0.
/// The boundary conditions match FITPACK's interpolating (not-a-knot) cubic.
pub fn median_spline(wave: &[f64], flux: &[f64], dw: f64) -> Vec<f64> {
    assert_eq!(wave.len(), flux.len());
    let missing = || vec![f64::NAN; wave.len()];
    let finite: Vec<_> = (0..wave.len())
        .filter(|&i| wave[i].is_finite() && flux[i].is_finite())
        .collect();
    if finite.len() < 2 || dw <= 0. {
        return missing();
    }
    let first = wave[finite[0]];
    let last = wave[*finite.last().unwrap()];
    let bins = ((last + dw - first) / dw).ceil() as usize;
    if bins > 10_000_000 {
        return missing();
    }
    let mut x = vec![];
    let mut y = vec![];
    let mut a = 0;
    for b in 1..bins {
        let end = first + b as f64 * ((first + dw) - first);
        let mut j = a;
        while j < finite.len() && wave[finite[j]] < end {
            j += 1
        }
        if j > a {
            let med = |v: &[f64]| median(&finite[a..j].iter().map(|&i| v[i]).collect::<Vec<_>>());
            x.push(med(wave));
            y.push(med(flux));
            a = j;
        }
    }
    let n = x.len();
    if n < 2 {
        return missing();
    }
    if n <= 3 {
        return wave
            .iter()
            .map(|v| {
                (0..n)
                    .map(|i| {
                        y[i] * (0..n)
                            .filter(|&j| j != i)
                            .map(|j| (v - x[j]) / (x[i] - x[j]))
                            .product::<f64>()
                    })
                    .sum()
            })
            .collect();
    }
    let h: Vec<_> = x.windows(2).map(|p| p[1] - p[0]).collect();
    let mut rhs = vec![0.; n];
    let mut diag = vec![0.; n];
    let mut up = vec![0.; n];
    // Eliminate the two end curvatures, then solve the remaining tridiagonal system.
    for i in 1..n - 1 {
        let l = h[i - 1];
        let r = h[i];
        let mut lower = l;
        diag[i] = 2. * (l + r);
        up[i] = r;
        rhs[i] = 6. * ((y[i + 1] - y[i]) / r - (y[i] - y[i - 1]) / l);
        if i == 1 {
            diag[i] += l * (l + r) / r;
            up[i] -= l * l / r
        }
        if i == n - 2 {
            diag[i] += r * (l + r) / l;
            lower -= r * r / l
        }
        if i > 1 {
            let factor = lower / diag[i - 1];
            diag[i] -= factor * up[i - 1];
            rhs[i] -= factor * rhs[i - 1]
        }
    }
    let mut m = vec![0.; n];
    for i in (1..n - 1).rev() {
        m[i] = (rhs[i] - up[i] * m[i + 1]) / diag[i]
    }
    m[0] = m[1] + h[0] / h[1] * (m[1] - m[2]);
    m[n - 1] = m[n - 2] + h[n - 2] / h[n - 3] * (m[n - 2] - m[n - 3]);
    wave.iter()
        .map(|&v| {
            let j = x.partition_point(|&w| w < v).clamp(1, n - 1);
            let i = j - 1;
            let b = (v - x[i]) / h[i];
            let a = 1. - b;
            a * y[i]
                + b * y[j]
                + ((a * a * a - a) * m[i] + (b * b * b - b) * m[j]) * h[i] * h[i] / 6.
        })
        .collect()
}
