//! `_cmdline/cube_gen.py`: `resample_frame` (the heliocentric-shifted linear resampling of one SFrame's FLUX, IVAR,
//! MASK, LSF and SKY onto the cube wavelengths) and `reconstruct_block` (Gaussian-kernel accumulation of every fibre
//! into the cube spaxels).
//!
//! NumPy dtype details replicated:
//! - **Images.** They are read in their stored dtype (`section[:, begin:end][rows]`).
//! - **Variance.** It is `np.divide(factor**2, ivar, out=float64, where=valid)`, computed in the IVAR dtype (float32
//!   for LVM frames) and then widened. All other arithmetic is float64.
//! - **Python powers.** Python-float `**` uses C `pow`.
//! - **Flux units.** `frame.flux_unit.to(unit)` is 1.0 for the identical unit. Other unit pairs need astropy.units
//!   conversion, which is not ported (refused).
use crate::pyfits::{read_hdus_raw, Header, Value};

extern "C" { fn pow(x: f64, y: f64) -> f64; }
fn cpow(x: f64, y: f64) -> f64 { unsafe { pow(x, std::hint::black_box(y)) } }

pub const FIBER_RADIUS: f64 = 35.3 / 2.0;
const SPECTRAL_IMAGES: [&str; 5] = ["FLUX", "IVAR", "MASK", "LSF", "SKY"];

/// The `Frame` fields used here (`read_frame` output). `flux_unit` is `str(u.Unit(BUNIT))`.
#[derive(Clone, Debug)]
pub struct CubeFrame { pub path: String, pub rows: Vec<usize>, pub wave: Vec<f64>, pub shift: f64, pub flux_unit: String }

/// `(good, flux, variance, width_sq, sky)`, each (n_rows, n_wave).
pub type Resampled = (Vec<Vec<bool>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// One image section: values widened to f64, and whether the stored dtype is float32.
struct Section { v: Vec<Vec<f64>>, f32: bool }

fn read_section(h: &Header, raw: &[u8], rows: &[usize], begin: usize, end: usize) -> Result<Section, String> {
    let int = |k: &str| match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v), _ => Err(format!("Unsupported: {k}")) };
    if h.contains("BZERO") || h.contains("BSCALE") { return Err("Unsupported: scaled image".into()); }
    let (bitpix, ncol) = (int("BITPIX")?, int("NAXIS1")? as usize);
    let size = (bitpix.unsigned_abs() / 8) as usize;
    let get = |r: usize, c: usize| -> f64 {
        let o = (r * ncol + c) * size;
        let b = &raw[o..o + size];
        match bitpix {
            -32 => f32::from_be_bytes(b.try_into().unwrap()) as f64,
            -64 => f64::from_be_bytes(b.try_into().unwrap()),
            8 => b[0] as f64,
            16 => i16::from_be_bytes(b.try_into().unwrap()) as f64,
            32 => i32::from_be_bytes(b.try_into().unwrap()) as f64,
            _ => i64::from_be_bytes(b.try_into().unwrap()) as f64,
        }
    };
    if ![-32, -64, 8, 16, 32, 64].contains(&bitpix) { return Err(format!("Unsupported: BITPIX {bitpix}")); }
    Ok(Section { v: rows.iter().map(|&r| (begin..end).map(|c| get(r, c)).collect()).collect(), f32: bitpix == -32 })
}

/// `resample_frame(frame, wave, unit)`.
pub fn resample_frame(frame: &CubeFrame, wave: &[f64], unit: &str) -> Result<Resampled, String> {
    let sw: Vec<f64> = frame.wave.iter().map(|w| w * frame.shift).collect();
    let n = sw.len();
    let nw = wave.len();
    if n < 2 || nw == 0 { return Err("Unsupported: degenerate wavelength grids".into()); }
    let inside: Vec<bool> = wave.iter().map(|&w| w >= sw[0] && w <= sw[n - 1]).collect();
    let right: Vec<usize> = wave.iter().map(|&w| sw.partition_point(|&x| x <= w).clamp(1, n - 1)).collect();
    let left: Vec<usize> = right.iter().map(|r| r - 1).collect();
    let fraction: Vec<f64> = (0..nw).map(|j| if inside[j] { (wave[j] - sw[left[j]]) / (sw[right[j]] - sw[left[j]]) } else { 0.0 }).collect();
    let begin = *left.iter().min().unwrap();
    let end = *right.iter().max().unwrap() + 1;
    let hdus = read_hdus_raw(std::path::Path::new(&frame.path)).map_err(|e| format!("Unsupported: FITS read: {e:?}"))?;
    let find = |name: &str| hdus.iter().skip(1).find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(name)))
        .ok_or_else(|| format!("KeyError: \"Extension '{name}' not found.\""));
    let mut secs = Vec::new();
    for name in SPECTRAL_IMAGES { let (h, raw) = find(name)?; secs.push(read_section(h, raw, &frame.rows, begin, end)?); }
    let (flux, ivar, mask, lsf, sky) = (&secs[0], &secs[1], &secs[2], &secs[3], &secs[4]);
    if frame.flux_unit != unit { return Err("Unsupported: flux unit conversion (astropy.units) is not ported".into()); }
    let factor = 1.0f64;
    let nr = frame.rows.len();
    let ncols = end - begin;
    let valid: Vec<Vec<bool>> = (0..nr).map(|i| (0..ncols).map(|c| {
        let (f, iv) = (flux.v[i][c], ivar.v[i][c]);
        mask.v[i][c] == 0.0 && f.is_finite() && iv.is_finite() && iv > 0.0
    }).collect()).collect();
    let f2 = cpow(factor, 2.0);
    let variance: Vec<Vec<f64>> = (0..nr).map(|i| (0..ncols).map(|c| {
        if !valid[i][c] { 0.0 } else if ivar.f32 { ((f2 as f32) / (ivar.v[i][c] as f32)) as f64 } else { f2 / ivar.v[i][c] }
    }).collect()).collect();
    let (l, r): (Vec<usize>, Vec<usize>) = (left.iter().map(|x| x - begin).collect(), right.iter().map(|x| x - begin).collect());
    let good: Vec<Vec<bool>> = (0..nr).map(|i| (0..nw).map(|j| inside[j] && (fraction[j] == 1.0 || valid[i][l[j]]) && (fraction[j] == 0.0 || valid[i][r[j]])).collect()).collect();
    let interp = |values: &Vec<Vec<f64>>, independent: bool| -> Vec<Vec<f64>> {
        (0..nr).map(|i| (0..nw).map(|j| {
            let (mut a, mut b) = (1.0 - fraction[j], fraction[j]);
            if independent { a = a * a; b = b * b; }
            let va = if a > 0.0 { values[i][l[j]] } else { 0.0 };
            let vb = if b > 0.0 { values[i][r[j]] } else { 0.0 };
            a * va + b * vb
        }).collect()).collect()
    };
    let width_sq: Vec<Vec<f64>> = lsf.v.iter().map(|row| row.iter().map(|&x| if x > 0.0 { let t = x * frame.shift; t * t } else { f64::NAN }).collect()).collect();
    let scale = |m: Vec<Vec<f64>>| m.into_iter().map(|row| row.into_iter().map(|x| x * factor).collect()).collect::<Vec<Vec<f64>>>();
    Ok((good, scale(interp(&flux.v, false)), interp(&variance, true), interp(&width_sq, false), scale(interp(&sky.v, false))))
}

/// `(flux, ivar, mask, lsf, sky)`, each (n_wave, ny, nx), flattened C-order.
pub type CubeBlock = (Vec<f64>, Vec<f64>, Vec<bool>, Vec<f64>, Vec<f64>);

/// `reconstruct_block(frames, footprints, wave, shape, pixel_size)`. `footprints[f][i]` holds the (flat pixel
/// indices, spatial weights) of fibre `i` of frame `f`, as `fiber_footprints` yields them.
pub fn reconstruct_block(frames: &[CubeFrame], footprints: &[Vec<(Vec<usize>, Vec<f64>)>], wave: &[f64], ny: usize, nx: usize,
                         pixel_size: f64) -> Result<CubeBlock, String> {
    let np_ = ny * nx;
    let nw = wave.len();
    let z = || vec![0.0f64; np_ * nw];
    let (mut flux_sum, mut variance_sum, mut weights, mut lsf_sum, mut lsf_weights, mut sky_sum, mut sky_weights) = (z(), z(), z(), z(), z(), z(), z());
    let unit = frames.first().ok_or("IndexError: list index out of range")?.flux_unit.clone();
    for (frame, fps) in frames.iter().zip(footprints) {
        let (good, flux, variance, lsf, sky) = resample_frame(frame, wave, &unit)?;
        for (i, (pixels, spatial)) in fps.iter().enumerate() {
            if i >= good.len() { return Err("IndexError: index out of bounds".into()); }
            for (&p, &w) in pixels.iter().zip(spatial) {
                let o = p * nw;
                for j in 0..nw {
                    let valid = good[i][j];
                    let weight = w * (valid as u8 as f64);
                    let k = o + j;
                    flux_sum[k] += weight * if valid { flux[i][j] } else { 0.0 };
                    variance_sum[k] += weight * weight * if valid { variance[i][j] } else { 0.0 };
                    weights[k] += weight;
                    let lv = valid && lsf[i][j].is_finite() && lsf[i][j] > 0.0;
                    lsf_sum[k] += w * if lv { lsf[i][j] } else { 0.0 };
                    lsf_weights[k] += w * (lv as u8 as f64);
                    let sv = valid && sky[i][j].is_finite();
                    sky_sum[k] += w * if sv { sky[i][j] } else { 0.0 };
                    sky_weights[k] += w * (sv as u8 as f64);
                }
            }
        }
    }
    let area = cpow(pixel_size, 2.0) / (std::f64::consts::PI * cpow(FIBER_RADIUS, 2.0));
    let area2 = cpow(area, 2.0);
    let mut out: CubeBlock = (vec![0.0; np_ * nw], vec![0.0; np_ * nw], vec![false; np_ * nw], vec![0.0; np_ * nw], vec![0.0; np_ * nw]);
    for p in 0..np_ {
        for j in 0..nw {
            let k = p * nw + j;
            let t = j * np_ + p;
            let covered = weights[k] > 0.0 && variance_sum[k] > 0.0;
            out.0[t] = if covered { (area * flux_sum[k]) / weights[k] } else { f64::NAN };
            out.1[t] = if covered { (weights[k] * weights[k]) / (variance_sum[k] * area2) } else { 0.0 };
            out.2[t] = !covered;
            out.3[t] = (if lsf_weights[k] > 0.0 { lsf_sum[k] / lsf_weights[k] } else { 0.0 }).sqrt();
            out.4[t] = if sky_weights[k] > 0.0 { (area * sky_sum[k]) / sky_weights[k] } else { f64::NAN };
        }
    }
    Ok(out)
}
