//! Non-parametric isolated-line measurements from flux_elines_tools.py.
//! Input widths are in Angstrom. Only the catalogue adapter converts output widths.
use crate::{
    rng::Generator,
    spectra::{median, sample_std},
    C, FWHM,
};
use std::f64::consts::PI;
const NAN: f64 = f64::NAN;
#[derive(Clone, Copy)]
pub struct Spectrum<'a> {
    pub gas: &'a [f64],
    pub crval: f64,
    pub cdelt: f64,
    pub errors: Option<&'a [f64]>,
    pub mask: Option<&'a [bool]>,
    pub continuum: Option<&'a [f64]>,
    pub continuum_error: Option<&'a [f64]>,
}
#[derive(Clone, Copy)]
pub struct Settings {
    pub draws: usize,
    pub width_fwhm: f64,
    pub min_valid: f64,
    pub reject_core: bool,
    pub baseline: bool,
    pub sides: (f64, f64),
    pub analytic: bool,
    pub flux_error_only: bool,
    pub continuum_floor: f64,
    pub flux_fraction: f64,
    pub velocity_floor: f64,
    pub dispersion_floor: f64,
    pub stellar_fraction: f64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            draws: 200,
            width_fwhm: 1.5,
            min_valid: 0.9,
            reject_core: true,
            baseline: true,
            sides: (30., 60.),
            analytic: false,
            flux_error_only: false,
            continuum_floor: 0.,
            flux_fraction: 0.,
            velocity_floor: 0.,
            dispersion_floor: 0.,
            stellar_fraction: 0.,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Measurement(pub [f64; 8]);
impl Measurement {
    pub fn catalogue(self, rest: f64) -> [f64; 8] {
        let mut v = self.0;
        v[2] *= rest / C;
        v[6] *= rest / C;
        v
    }
    pub fn needs_template(self, rest: f64, width: f64) -> bool {
        let [f, v, s, _, ef, _, _, _] = self.catalogue(rest);
        !([f, v, s, ef].iter().all(|x| x.is_finite())
            && ef > 0.
            && s >= 0.5 * width
            && s <= 2. * width)
    }
}
pub fn gaussian_kinematic_error(width: f64, flux: f64, error: f64) -> f64 {
    if flux.is_finite() && flux != 0. {
        2. / 3f64.sqrt() * width * error / flux.abs()
    } else {
        NAN
    }
}
fn moments(x: &[f64], y: &[f64], bg: f64, step: f64, center: f64, rest: f64) -> [f64; 3] {
    let mut s = [0.; 3];
    for (&u, &v) in x.iter().zip(y) {
        let f = v - bg;
        s[0] += f;
        s[1] += f * u;
        s[2] += f * (u * u)
    }
    let total = s[0] * step;
    if total.is_finite() && total > 0. {
        let d = s[1] * step / total;
        let var = s[2] * step / total - d * d;
        if var.is_finite() && var > 0. {
            return [total, C * ((center + d) / rest - 1.), C * var.sqrt() / rest];
        }
    }
    [total, NAN, NAN]
}
pub fn momana_spec_wave_corrected(
    spec: Spectrum,
    rest: f64,
    vel: f64,
    sigma: f64,
    opt: Settings,
    rng: &mut Generator,
) -> Result<Measurement, &'static str> {
    let n = spec.gas.len();
    let mut out = [NAN; 8];
    if n < 3 {
        return Ok(Measurement(out));
    }
    let step = spec.cdelt;
    if ![rest, sigma, step, opt.width_fwhm, opt.min_valid]
        .iter()
        .all(|&x| x.is_finite() && x > 0.)
        || !vel.is_finite()
        || !spec.crval.is_finite()
        || opt.min_valid > 1.
        || !(opt.sides.0 >= 0. && opt.sides.0 < opt.sides.1)
        || (!opt.analytic && opt.draws < 2)
        || ![
            opt.continuum_floor,
            opt.flux_fraction,
            opt.velocity_floor,
            opt.dispersion_floor,
            opt.stellar_fraction,
        ]
        .iter()
        .all(|&x| x.is_finite() && x >= 0.)
    {
        return Err("invalid measurement settings");
    }
    if [spec.errors, spec.continuum, spec.continuum_error]
        .into_iter()
        .flatten()
        .any(|a| a.len() != n)
        || spec.mask.is_some_and(|m| m.len() != n)
    {
        return Err("spectral array lengths differ");
    }
    let center = rest * (1. + vel / C);
    let half = opt.width_fwhm * FWHM * sigma;
    let wave = |i: usize| spec.crval + step * i as f64;
    let clean = |i: usize| !spec.mask.is_some_and(|m| m[i]);
    let mut win = vec![];
    let mut sides = vec![];
    for i in 0..n {
        let l = wave(i);
        if l >= center - half && l <= center + half {
            win.push(i)
        }
        if (l >= center - half - opt.sides.1 && l <= center - half - opt.sides.0)
            || (l >= center + half + opt.sides.0 && l <= center + half + opt.sides.1)
        {
            sides.push(i)
        }
    }
    if win.is_empty() {
        return Ok(Measurement(out));
    }
    let flux = spec.gas;
    let mut noise = NAN;
    if spec.errors.is_none() {
        let side: Vec<_> = sides
            .iter()
            .copied()
            .filter(|&i| clean(i) && flux[i].is_finite())
            .map(|i| flux[i])
            .collect();
        if side.len() < 5 {
            return Ok(Measurement(out));
        }
        let med = median(&side);
        noise = 1.4826 * median(&side.iter().map(|v| (v - med).abs()).collect::<Vec<_>>());
        if !noise.is_finite() || noise <= 0. {
            return Ok(Measurement(out));
        }
    }
    let err = |i: usize| spec.errors.map_or(noise, |e| e[i]);
    let valid = |i: usize| clean(i) && flux[i].is_finite() && err(i).is_finite() && err(i) > 0.;
    let line: Vec<_> = win.iter().copied().filter(|&i| valid(i)).collect();
    let side: Vec<_> = sides.iter().copied().filter(|&i| valid(i)).collect();
    let use_bg = opt.baseline && side.len() >= 5;
    let nline = line.len() as f64;
    if opt.analytic && !line.is_empty() {
        let mut variance = line.iter().map(|&i| err(i).powi(2)).sum::<f64>();
        if use_bg {
            variance += nline * nline * PI / 2. * side.iter().map(|&i| err(i).powi(2)).sum::<f64>()
                / (side.len() as f64).powi(2)
        }
        out[4] = step * variance.sqrt();
    }
    if opt.flux_error_only
        || line.len() < 5
        || nline / (win.len() as f64) < opt.min_valid
        || (opt.reject_core
            && win
                .iter()
                .any(|&i| !valid(i) && (wave(i) - center).abs() <= sigma))
    {
        return Ok(Measurement(out));
    }
    let bg = if use_bg {
        median(&side.iter().map(|&i| flux[i]).collect::<Vec<_>>())
    } else {
        0.
    };
    let x: Vec<_> = line.iter().map(|&i| wave(i) - center).collect();
    let y: Vec<_> = line.iter().map(|&i| flux[i]).collect();
    let [f, v, d] = moments(&x, &y, bg, step, center, rest);
    if !d.is_finite() {
        return Ok(Measurement(out));
    }
    out[..3].copy_from_slice(&[f, v, d]);
    let mut flux_mc = vec![];
    if opt.analytic {
        out[5] = gaussian_kinematic_error(d, f, out[4]);
        out[6] = out[5]
    } else {
        // Preserve the NumPy array draw order across line, sidebands, floors and continuum.
        let nd = opt.draws;
        let size = nd.checked_mul(line.len()).ok_or("draw count overflow")?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(size)
            .map_err(|_| "cannot allocate line draws")?;
        for _ in 0..nd {
            for &i in &line {
                samples.push(flux[i] + rng.normal() * err(i))
            }
        }
        let mut offsets = vec![0.; nd];
        if use_bg {
            for b in &mut offsets {
                *b = median(
                    &side
                        .iter()
                        .map(|&i| flux[i] + rng.normal() * err(i))
                        .collect::<Vec<_>>(),
                )
            }
        }
        if opt.continuum_floor > 0. {
            for b in &mut offsets {
                *b += opt.continuum_floor * rng.normal()
            }
        }
        let mut vs = vec![];
        let mut ds = vec![];
        for (y, b) in samples.chunks_exact(line.len()).zip(offsets) {
            let [a, u, s] = moments(&x, y, b, step, center, rest);
            flux_mc.push(a);
            if u.is_finite() && s.is_finite() {
                vs.push(u);
                ds.push(s)
            }
        }
        out[4] = sample_std(&flux_mc).hypot(f.abs() * opt.flux_fraction);
        if vs.len() >= (nd / 2).max(2) {
            out[5] = sample_std(&vs).hypot(opt.velocity_floor);
            out[6] = sample_std(&ds).hypot(opt.dispersion_floor)
        }
    }
    if let Some(ssp) = spec.continuum {
        let ok = |i: usize| {
            clean(i)
                && ssp[i].is_finite()
                && spec
                    .continuum_error
                    .is_none_or(|e| e[i].is_finite() && e[i] >= 0.)
        };
        let mut ci: Vec<_> = sides.iter().copied().filter(|&i| ok(i)).collect();
        if ci.len() < 5 {
            ci = win.iter().copied().filter(|&i| ok(i)).collect()
        }
        if ci.len() >= 3 {
            let c = median(&ci.iter().map(|&i| ssp[i]).collect::<Vec<_>>());
            if c.is_finite() && c != 0. {
                out[3] = -f / c.abs();
                if !opt.analytic {
                    let mut cs = vec![c; opt.draws];
                    if let Some(e) = spec.continuum_error {
                        for b in &mut cs {
                            *b = median(
                                &ci.iter()
                                    .map(|&i| ssp[i] + rng.normal() * e[i])
                                    .collect::<Vec<_>>(),
                            )
                        }
                    }
                    if opt.stellar_fraction > 0. {
                        for b in &mut cs {
                            *b *= 1. + rng.normal() * opt.stellar_fraction
                        }
                    }
                    let ew: Vec<_> = flux_mc.iter().zip(cs).map(|(f, c)| -f / c.abs()).collect();
                    out[7] = sample_std(&ew).hypot(out[3].abs() * opt.flux_fraction)
                }
            }
        }
    }
    Ok(Measurement(out))
}
