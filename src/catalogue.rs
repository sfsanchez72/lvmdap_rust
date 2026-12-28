//! Catalogue grouping and a bounded Gaussian fallback for unstable moments.
//! Uses a projected damped Gauss-Newton solve instead of SciPy TRF.
use crate::{
    moments::*,
    rng::Generator,
    spectra::{median, sample_std},
    C, FWHM,
};
use nalgebra::{DMatrix as M, DVector as V};
use std::f64::consts::TAU;
type VecD = V<f64>;
type Mat = M<f64>;
type Res<T> = Result<T, &'static str>;
#[derive(Clone, Copy)]
pub struct Transition {
    pub rest: f64,
    pub blended: bool,
    pub mc: bool,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub velocity: f64,
    pub sigma: f64,
    pub velocity_range: f64,
    pub fixed: bool,
    pub refit: bool,
    pub options: Settings,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Unavailable,
    Moments,
    Template,
    Blend,
}
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub method: Method,
    pub data: [f64; 8],
}
impl Default for Entry {
    fn default() -> Self {
        Self {
            method: Method::Unavailable,
            data: [f64::NAN; 8],
        }
    }
}
struct Gaussian<'a> {
    x: Vec<f64>,
    error: Vec<f64>,
    lines: &'a [f64],
    cfg: Config,
}
impl Gaussian<'_> {
    fn velocity(&self, p: &VecD) -> f64 {
        if self.cfg.fixed {
            self.cfg.velocity
        } else {
            p[self.lines.len()]
        }
    }
    // Model and analytic Jacobian in error-weighted units.
    fn evaluate(&self, p: &VecD) -> (VecD, Mat) {
        let n = self.lines.len();
        let m = p.len() - 1;
        let s = p[m];
        let v = self.velocity(p);
        let mut jac = Mat::zeros(self.x.len(), p.len());
        let mut model = VecD::zeros(self.x.len());
        for (k, &l) in self.lines.iter().enumerate() {
            let c = l * (1. + v / C);
            for i in 0..self.x.len() {
                let u = (self.x[i] - c) / s;
                let a = (-0.5 * u * u).exp() / (TAU.sqrt() * s * self.error[i]);
                jac[(i, k)] = a;
                let value = p[k] * a;
                model[i] += value;
                if !self.cfg.fixed {
                    jac[(i, n)] += value * u * l / (C * s)
                }
                jac[(i, m)] += value * (u * u - 1.) / s;
            }
        }
        (model, jac)
    }
    fn initialize(&self, y: &VecD) -> Res<VecD> {
        let n = self.lines.len();
        let mut p = VecD::zeros(n + if self.cfg.fixed { 1 } else { 2 });
        if !self.cfg.fixed {
            p[n] = self.cfg.velocity
        }
        let last = p.len() - 1;
        p[last] = self.cfg.sigma;
        let a = self.evaluate(&p).1.columns(0, n).into_owned();
        let eps = a.norm() * f64::EPSILON * a.nrows() as f64;
        let x = a.svd(true, true).solve(y, eps)?;
        p.rows_mut(0, n).copy_from(&x);
        Ok(p)
    }
    fn fit(&self, mut p: VecD, y: &VecD, steps: usize) -> Res<VecD> {
        let cfg = self.cfg;
        let m = p.len() - 1;
        let mut lambda = 1e-3;
        for _ in 0..steps {
            let (model, j) = self.evaluate(&p);
            let residual = y - model;
            let ss = residual.norm_squared();
            let mut gram = j.transpose() * &j;
            let rhs = j.transpose() * residual;
            let bounds = |i: usize| {
                if i == m {
                    (0.6 * cfg.sigma, 1.8 * cfg.sigma)
                } else if i >= self.lines.len() {
                    (
                        cfg.velocity - cfg.velocity_range,
                        cfg.velocity + cfg.velocity_range,
                    )
                } else {
                    (f64::NEG_INFINITY, f64::INFINITY)
                }
            };
            let mut b = rhs;
            for i in 0..=m {
                gram[(i, i)] += lambda * gram[(i, i)].max(1e-24);
                let (lo, hi) = bounds(i);
                if (p[i] <= lo && b[i] < 0.) || (p[i] >= hi && b[i] > 0.) {
                    gram.row_mut(i).fill(0.);
                    gram.column_mut(i).fill(0.);
                    gram[(i, i)] = 1.;
                    b[i] = 0.;
                }
            }
            let change = gram.lu().solve(&b).ok_or("singular Gaussian fit")?;
            let mut trial = &p + change;
            for i in self.lines.len()..=m {
                let (lo, hi) = bounds(i);
                trial[i] = trial[i].clamp(lo, hi)
            }
            let new = (y - self.evaluate(&trial).0).norm_squared();
            if !new.is_finite() {
                return Err("nonfinite Gaussian fit");
            }
            if new <= ss {
                p = trial;
                lambda = (lambda / 3.).max(1e-12);
                if ss - new <= 1e-11 * ss.max(1.) {
                    return Ok(p);
                }
            } else {
                lambda *= 10.;
                if lambda > 1e18 {
                    return Err("Gaussian iteration stalled");
                }
            }
        }
        Err("Gaussian iteration limit")
    }
}
fn templates(spec: Spectrum, rest: &[f64], cfg: Config, rng: &mut Generator) -> Res<Vec<Entry>> {
    let n = rest.len();
    let lo = rest[0] * (1. + cfg.velocity / C) - 4.5 * cfg.sigma;
    let hi = rest[n - 1] * (1. + cfg.velocity / C) + 4.5 * cfg.sigma;
    let wave = |i: usize| spec.crval + spec.cdelt * i as f64;
    let gas = spec.gas;
    let good = |i: usize| !spec.mask.is_some_and(|m| m[i]) && gas[i].is_finite();
    let mut noise = f64::NAN;
    if spec.errors.is_none() {
        let a: Vec<_> = (0..gas.len())
            .filter(|&i| good(i))
            .map(|i| gas[i])
            .collect();
        if a.len() < 5 {
            return Ok(vec![Entry::default(); n]);
        }
        let m = median(&a);
        noise = (1.4826 * median(&a.iter().map(|v| (v - m).abs()).collect::<Vec<_>>())).max(1e-30)
    }
    let err = |i: usize| spec.errors.map_or(noise, |e| e[i]);
    let mut win = vec![];
    let mut side = vec![];
    let mut total = 0;
    for i in 0..gas.len() {
        let w = wave(i);
        let inside = w >= lo && w <= hi;
        if inside {
            total += 1
        }
        if !good(i) || !err(i).is_finite() || err(i) <= 0. {
            continue;
        }
        if inside {
            win.push(i)
        } else if (w >= lo - 35. && w < lo - 8.) || (w > hi + 8. && w <= hi + 35.) {
            side.push(i)
        }
    }
    if win.len() < (n * 4).max(6) || (win.len() as f64) < 0.65 * total as f64 {
        return Ok(vec![Entry::default(); n]);
    }
    let bg = if side.len() >= 8 {
        median(&side.iter().map(|&i| gas[i]).collect::<Vec<_>>())
    } else {
        0.
    };
    let g = Gaussian {
        x: win.iter().map(|&i| wave(i)).collect(),
        error: win.iter().map(|&i| err(i)).collect(),
        lines: rest,
        cfg,
    };
    let y = VecD::from_iterator(win.len(), win.iter().map(|&i| (gas[i] - bg) / err(i)));
    let best = g.fit(g.initialize(&y)?, &y, 90)?;
    let m = best.len() - 1;
    let mut errors = vec![f64::NAN; best.len()];
    let mut sims = vec![];
    if !cfg.options.analytic {
        let j = g.evaluate(&best).1;
        let pinv = j.clone().svd(true, true).pseudo_inverse(1e-15 * j.norm())?;
        let nd = cfg.options.draws.max(2);
        let draw_bg = |rng: &mut Generator| {
            if side.len() >= 8 {
                median(
                    &side
                        .iter()
                        .map(|&i| gas[i] + rng.normal() * err(i))
                        .collect::<Vec<_>>(),
                )
            } else {
                0.
            }
        };
        if cfg.refit {
            for _ in 0..nd {
                let eps = VecD::from_fn(win.len(), |_, _| rng.normal());
                let db = draw_bg(rng) - bg;
                let mock =
                    &y + eps - VecD::from_iterator(win.len(), g.error.iter().map(|e| db / e));
                if let Ok(p) = g.fit(best.clone(), &mock, 65) {
                    sims.push(p)
                }
            }
        } else {
            let mut draws: Vec<_> = (0..nd)
                .map(|_| VecD::from_fn(win.len(), |_, _| rng.normal()))
                .collect();
            for eps in &mut draws {
                let db = draw_bg(rng) - bg;
                for (v, e) in eps.iter_mut().zip(&g.error) {
                    *v -= db / e
                }
                let p = &best + &pinv * &*eps;
                if p.iter().all(|v| v.is_finite()) {
                    sims.push(p)
                }
            }
        }
        if sims.len() >= 2 {
            for k in 0..=m {
                errors[k] = sample_std(&sims.iter().map(|p| p[k]).collect::<Vec<_>>())
            }
        } else {
            let a = j.columns(0, n);
            let ata = a.transpose() * a;
            let cut = ata.norm() * 1e-15;
            let cov = ata.svd(true, true).pseudo_inverse(cut)?;
            for k in 0..n {
                errors[k] = cov[(k, k)].max(0.).sqrt()
            }
        }
    }
    let mut out = vec![];
    for k in 0..n {
        let mut data = [
            best[k],
            g.velocity(&best),
            best[m],
            f64::NAN,
            errors[k],
            if cfg.fixed { f64::NAN } else { errors[m - 1] },
            errors[m],
            f64::NAN,
        ];
        if let Some(ssp) = spec.continuum {
            let clean = |idx: &[usize]| {
                idx.iter()
                    .copied()
                    .filter(|&i| ssp[i].is_finite())
                    .collect::<Vec<_>>()
            };
            let mut ci = clean(&side);
            if ci.len() < 3 {
                ci = clean(&win)
            }
            let cont = median(&ci.iter().map(|&i| ssp[i]).collect::<Vec<_>>());
            if ci.len() >= 3 && cont.is_finite() && cont != 0. {
                data[3] = -best[k] / cont.abs();
                data[7] = if sims.len() >= 2 {
                    let e = spec
                        .continuum_error
                        .filter(|e| ci.iter().all(|&i| e[i].is_finite()));
                    sample_std(
                        &sims
                            .iter()
                            .map(|p| {
                                let c = if let Some(e) = e {
                                    median(
                                        &ci.iter()
                                            .map(|&i| ssp[i] + rng.normal() * e[i])
                                            .collect::<Vec<_>>(),
                                    )
                                } else {
                                    cont
                                };
                                -p[k] / c.abs().max(1e-30)
                            })
                            .collect::<Vec<_>>(),
                    )
                } else {
                    errors[k] / cont.abs()
                }
            }
        }
        out.push(Entry {
            method: if n == 1 {
                Method::Template
            } else {
                Method::Blend
            },
            data,
        })
    }
    Ok(out)
}
pub fn measure_catalogue(
    s: Spectrum,
    lines: &[Transition],
    cfg: Config,
    rng: &mut Generator,
) -> Res<Vec<Entry>> {
    let n = s.gas.len();
    if n < 3
        || !s.crval.is_finite()
        || !s.cdelt.is_finite()
        || s.cdelt <= 0.
        || [s.errors, s.continuum, s.continuum_error]
            .into_iter()
            .flatten()
            .any(|a| a.len() != n)
        || s.mask.is_some_and(|a| a.len() != n)
        || !(cfg.sigma > 0.
            && cfg.sigma.is_finite()
            && cfg.velocity.is_finite()
            && cfg.velocity_range >= 0.)
        || lines.iter().any(|l| !l.rest.is_finite() || l.rest <= 0.)
    {
        return Err("invalid catalogue inputs");
    }
    let bad: Vec<_> = (0..n)
        .map(|i| {
            s.mask.is_some_and(|m| m[i])
                || !s.gas[i].is_finite()
                || s.errors.is_some_and(|e| !e[i].is_finite() || e[i] <= 0.)
        })
        .collect();
    let spec = Spectrum {
        mask: Some(&bad),
        ..s
    };
    let mut order: Vec<_> = (0..lines.len()).collect();
    order.sort_by(|&i, &j| lines[i].rest.total_cmp(&lines[j].rest));
    let mut out = vec![Entry::default(); lines.len()];
    let mut a = 0;
    while a < order.len() {
        let mut b = a + 1;
        while b < order.len() {
            let p = lines[order[b - 1]];
            let q = lines[order[b]];
            if !p.blended || !q.blended || q.rest - p.rest >= 4. * cfg.sigma {
                break;
            }
            b += 1
        }
        let group = &order[a..b];
        a = b;
        let rest: Vec<_> = group.iter().map(|&i| lines[i].rest).collect();
        let opt = Settings {
            analytic: !group.iter().any(|&i| lines[i].mc),
            ..cfg.options
        };
        if group.len() == 1 {
            let c = rest[0] * (1. + cfg.velocity / C);
            let half = opt.width_fwhm * FWHM * cfg.sigma;
            if c - half < s.crval || c + half > s.crval + (n - 1) as f64 * s.cdelt {
                continue;
            }
            let m = momana_spec_wave_corrected(spec, rest[0], cfg.velocity, cfg.sigma, opt, rng)?;
            if !m.needs_template(rest[0], cfg.sigma) {
                let mut data = m.catalogue(rest[0]);
                if cfg.fixed {
                    data[1] = cfg.velocity;
                    data[5] = f64::NAN
                }
                out[group[0]] = Entry {
                    method: Method::Moments,
                    data,
                };
                continue;
            }
        }
        let fits = templates(
            spec,
            &rest,
            Config {
                options: opt,
                ..cfg
            },
            rng,
        )?;
        for (&id, mut fit) in group.iter().zip(fits) {
            if !lines[id].mc {
                let f = momana_spec_wave_corrected(
                    spec,
                    lines[id].rest,
                    cfg.velocity,
                    cfg.sigma,
                    Settings {
                        analytic: true,
                        flux_error_only: true,
                        ..opt
                    },
                    rng,
                )?
                .0[4];
                let d = &mut fit.data;
                let e = gaussian_kinematic_error(d[2], d[0], f);
                if d[0].is_finite() {
                    d[4] = f
                }
                d[5] = if cfg.fixed {
                    f64::NAN
                } else {
                    e * C / lines[id].rest
                };
                d[6] = e;
                d[7] = f64::NAN
            }
            out[id] = fit;
        }
    }
    Ok(out)
}
