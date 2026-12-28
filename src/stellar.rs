//! Stellar kinematics using the templates at their existing instrumental resolution.
use crate::{gas::bounded_coefficients, spectra::*, C};
use nalgebra::{DMatrix, DVector};
type Fit<T> = Result<T, &'static str>;
#[derive(Clone, Copy)]
pub struct Observation<'a> {
    pub wave: &'a [f64],
    pub flux: &'a [f64],
    pub error: &'a [f64],
    pub bad: &'a [bool],
    pub lsf: &'a [f64],
}
#[derive(Clone, Copy)]
pub struct Search {
    pub window: (f64, f64),
    pub z0: f64,
    pub redshifts: (f64, f64),
    pub dispersions: (f64, f64),
    pub av: f64,
    pub step_kms: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Estimate {
    pub value: f64,
    pub error: f64,
    pub edge: bool,
}
pub struct FitResult {
    pub z: Estimate,
    pub sigma: Estimate,
    pub chi2: f64,
    pub pixels: usize,
    pub coeffs: Vec<f64>,
    pub model: Vec<f64>,
    pub lines_masked: Vec<f64>,
}
fn axis((a, b): (f64, f64), step: f64, grid: bool) -> Vec<f64> {
    if b <= a {
        return vec![a];
    }
    let r = (b - a) / step;
    let n = if grid {
        (r.round_ties_even() as usize).max(2)
    } else {
        (r.floor() as usize).max(4)
    };
    (0..=n)
        .map(|i| {
            if i == n {
                b
            } else {
                a + i as f64 * ((b - a) / n as f64)
            }
        })
        .collect()
}
fn minimum(v: &[f64]) -> Fit<usize> {
    (0..v.len())
        .filter(|&i| v[i].is_finite())
        .min_by(|&i, &j| v[i].total_cmp(&v[j]))
        .ok_or("no finite minimum")
}
pub fn parabola(grid: &[f64], chi: &[f64], dof: usize) -> Fit<Estimate> {
    if grid.len() != chi.len() {
        return Err("grid mismatch");
    }
    let i = minimum(chi)?;
    let mut out = Estimate {
        value: grid[i],
        error: f64::NAN,
        edge: false,
    };
    if i > 0 && i + 1 < chi.len() && chi[i - 1..=i + 1].iter().all(|v| v.is_finite()) {
        let h = grid[1] - grid[0];
        let k = chi[i - 1] - 2. * chi[i] + chi[i + 1];
        if k > 0. {
            out.value += h * (chi[i - 1] - chi[i + 1]) / (2. * k);
            out.error = (chi[i].max(1e-12) * 2. * h * h / (k * dof as f64)).sqrt()
        }
    } else if grid.len() > 1 {
        out.edge = true;
        out.error = (grid[grid.len() - 1] - grid[0]) / 2.
    }
    Ok(out)
}
fn broaden(f: &[f64], s: f64, step: f64) -> Vec<f64> {
    let pix = s * 3975. / C / step;
    if pix <= 0. {
        return f.to_vec();
    }
    convolve_sigma(f, pix, (4. * pix + 0.5) as usize)
}
impl Observation<'_> {
    fn selection(&self, s: Search, grid: bool) -> Fit<(Vec<usize>, f64)> {
        let n = self.wave.len();
        if [
            self.flux.len(),
            self.error.len(),
            self.bad.len(),
            self.lsf.len(),
        ]
        .iter()
        .any(|&v| v != n)
            || !s.step_kms.is_finite()
            || s.step_kms <= 0.
            || s.redshifts.0 <= -1.
            || s.z0 <= -1.
            || s.dispersions.0 < 0.
            || ![
                s.av,
                s.redshifts.0,
                s.redshifts.1,
                s.dispersions.0,
                s.dispersions.1,
                s.z0,
            ]
            .iter()
            .all(|v| v.is_finite())
            || (s.redshifts.1 - s.redshifts.0) * C / s.step_kms > 1e5
            || (s.dispersions.1 - s.dispersions.0) / s.step_kms > 1e5
        {
            return Err("invalid search parameters");
        }
        let mut ok = vec![];
        let mut widths = vec![];
        for i in 0..n {
            let x = self.wave[i];
            if x < s.window.0 * (1. + s.z0) || x > s.window.1 * (1. + s.z0) {
                continue;
            }
            let good = !self.bad[i]
                && self.flux[i].is_finite()
                && self.error[i].is_finite()
                && self.error[i] > 0.;
            if good {
                ok.push(i)
            }
            if (!grid || good) && self.lsf[i] > 0. {
                widths.push(self.lsf[i])
            }
        }
        if ok.len() < 20 {
            return Err("fewer than 20 usable pixels");
        }
        let width = median(&widths);
        if !width.is_finite() {
            return Err("no valid LSF");
        }
        Ok((ok, width))
    }
}
pub fn detect_lines(
    obs: Observation,
    model: &[f64],
    lsf: f64,
    rest: &[f64],
    z: f64,
    tol: f64,
    window: (f64, f64),
) -> (Vec<bool>, Vec<f64>) {
    let mut mask = vec![false; obs.wave.len()];
    let mut found = vec![];
    for &line in rest {
        let c = line * (1. + z);
        if c <= window.0 - 10. || c >= window.1 + 10. {
            continue;
        }
        let near: Vec<_> = (0..obs.wave.len())
            .filter(|&i| (obs.wave[i] - c).abs() <= 3. * lsf + c * tol / C)
            .collect();
        let mut count = 0;
        let mut f = 0.;
        let mut var = 0.;
        for &i in &near {
            if !obs.bad[i]
                && obs.flux[i].is_finite()
                && obs.error[i].is_finite()
                && obs.error[i] > 0.
            {
                count += 1;
                f += obs.flux[i] - model[i];
                var += obs.error[i].powi(2)
            }
        }
        if count >= 3 && f > 3. * var.sqrt() {
            for i in near {
                mask[i] = true
            }
            found.push((line * 100.).round_ties_even() / 100.)
        }
    }
    (mask, found)
}
pub fn fit_stellar_kinematics_nnls(
    obs: Observation,
    tw: &[f64],
    templates: &[Vec<f64>],
    s: Search,
    sigma_step: f64,
    lines: Option<(&[f64], f64)>,
) -> Fit<FitResult> {
    fit_nnls_with_ratio(obs, tw, templates, s, sigma_step, lines, None)
}
pub fn fit_nnls_with_ratio(
    obs: Observation,
    tw: &[f64],
    templates: &[Vec<f64>],
    s: Search,
    sigma_step: f64,
    lines: Option<(&[f64], f64)>,
    ratio_dw: Option<f64>,
) -> Fit<FitResult> {
    let (mut ok, lsf) = obs.selection(s, false)?;
    if templates.is_empty()
        || templates.iter().any(|t| t.len() != tw.len())
        || tw.len() < 2
        || tw.windows(2).any(|p| p[1] <= p[0])
        || !sigma_step.is_finite()
        || sigma_step <= 0.
        || (s.dispersions.1 - s.dispersions.0) / sigma_step > 1e5
    {
        return Err("invalid basis or dispersion step");
    }
    let dt = tw[1] - tw[0];
    let zs = axis(s.redshifts, s.step_kms / C, false);
    let ss = axis(s.dispersions, sigma_step, false);
    let run = |ok: &[usize], start: f64| -> Fit<FitResult> {
        if ok.len() < 2 {
            return Err("insufficient unmasked samples");
        }
        let dof = ok.len() - 1;
        let b = DVector::from_iterator(ok.len(), ok.iter().map(|&i| obs.flux[i] / obs.error[i]));
        let broadened = |sig| {
            templates
                .iter()
                .map(|t| broaden(t, sig, dt))
                .collect::<Vec<_>>()
        };
        let fit = |z: f64, basis: &[Vec<f64>]| -> Fit<(f64, Vec<f64>, Vec<f64>)> {
            let rest: Vec<_> = obs.wave.iter().map(|l| l / (1. + z)).collect();
            let dust = spec_apply_dust(&rest, &vec![1.; rest.len()], s.av, 3.1, Law::Cardelli);
            let models = DMatrix::from_fn(rest.len(), basis.len(), |i, j| {
                interp(tw, &basis[j], rest[i], false) * dust[i]
            });
            let design = DMatrix::from_fn(ok.len(), basis.len(), |i, j| {
                models[(ok[i], j)] / obs.error[ok[i]]
            });
            let (coef, _) = bounded_coefficients(&design, &b, &vec![0.; basis.len()])?;
            let mut model = models * &coef;
            if let Some(dw) = ratio_dw.filter(|v| *v > 0.) {
                let x: Vec<_> = ok.iter().map(|&i| obs.wave[i]).collect();
                let ratio: Vec<_> = ok
                    .iter()
                    .map(|&i| {
                        if model[i] != 0. {
                            obs.flux[i] / model[i]
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                for (&i, factor) in ok.iter().zip(median_spline(&x, &ratio, dw)) {
                    if factor.is_finite() && factor > 0. {
                        model[i] *= factor
                    }
                }
            }
            let chi = ok
                .iter()
                .map(|&i| ((obs.flux[i] - model[i]) / obs.error[i]).powi(2))
                .sum::<f64>()
                / dof as f64;
            Ok((chi, coef.as_slice().to_vec(), model.as_slice().to_vec()))
        };
        let mut coarse: Vec<_> = (0..=6)
            .map(|i| i as f64 * 50.)
            .filter(|v| *v >= ss[0] && *v <= ss[ss.len() - 1])
            .collect();
        if coarse.is_empty() {
            coarse.push(ss[0])
        }
        let chi = coarse
            .iter()
            .map(|&v| fit(start, &broadened(v)).map(|r| r.0))
            .collect::<Fit<Vec<_>>>()?;
        let template = broadened(coarse[minimum(&chi)?]);
        let cz = zs
            .iter()
            .map(|&v| fit(v, &template).map(|r| r.0))
            .collect::<Fit<Vec<_>>>()?;
        let z = parabola(&zs, &cz, dof)?;
        let cs = ss
            .iter()
            .map(|&v| fit(z.value, &broadened(v)).map(|r| r.0))
            .collect::<Fit<Vec<_>>>()?;
        let sigma = parabola(&ss, &cs, dof)?;
        let (chi2, coeffs, model) = fit(z.value, &broadened(sigma.value))?;
        Ok(FitResult {
            z,
            sigma,
            chi2,
            coeffs,
            model,
            pixels: ok.len(),
            lines_masked: vec![],
        })
    };
    let mut result = run(&ok, s.z0)?;
    if let Some((rest, tol)) = lines {
        let (mask, found) = detect_lines(
            obs,
            &result.model,
            lsf,
            rest,
            result.z.value,
            tol,
            (s.window.0 * (1. + s.z0), s.window.1 * (1. + s.z0)),
        );
        ok.retain(|&i| !mask[i]);
        result = run(&ok, result.z.value)?;
        result.lines_masked = found;
    }
    Ok(result)
}
/// Weighted correlation on already prepared log-wavelength arrays.
pub fn correlation(data: &[f64], template: &[f64], w: &[f64], extent: usize) -> Vec<f64> {
    assert!(extent < data.len() && template.len() == data.len() && w.len() == data.len());
    let e = extent as isize;
    (-e..=e)
        .map(|lag| {
            let mut p = 0.;
            let mut q = 0.;
            let mut v = 0.;
            for i in lag.max(0) as usize..(data.len() as isize + lag.min(0)) as usize {
                let j = (i as isize - lag) as usize;
                let a = w[i] * w[j];
                p += data[i].powi(2) * a;
                q += template[j].powi(2) * a;
                v += data[i] * template[j] * a;
            }
            if p > 0. && q > 0. {
                v / (p.sqrt() * q.sqrt())
            } else {
                0.
            }
        })
        .collect()
}
pub fn main_lobe(velocity: &[f64], ccf: &[f64]) -> (f64, f64, f64) {
    assert_eq!(ccf.len(), velocity.len());
    let mut peak = f64::NEG_INFINITY;
    let mut i = 0;
    for (j, &v) in ccf.iter().enumerate() {
        if v > peak {
            peak = v;
            i = j
        }
    }
    if peak <= 0. {
        return (f64::NAN, f64::NAN, peak);
    }
    let mut a = i;
    let mut b = i + 1;
    while a > 0 && ccf[a - 1] > 0. {
        a -= 1
    }
    while b < ccf.len() && ccf[b] > 0. {
        b += 1
    }
    if b - a < 3 {
        return (f64::NAN, f64::NAN, peak);
    }
    let total = ccf[a..b].iter().sum::<f64>();
    let center = (a..b).map(|j| ccf[j] * velocity[j]).sum::<f64>() / total;
    let var = (a..b)
        .map(|j| ccf[j] * (velocity[j] - center).powi(2))
        .sum::<f64>()
        / total;
    (center, var.sqrt(), peak)
}
