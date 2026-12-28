//! Exact translation of `lvmdap/component_scan.py` and `lvmdap/multicomp_continuum.py` (LVM-DAP 2.1.6), plus
//! the `print_progress_bar` output of `pek_tools.py`.
//!
//! Matrix-vector products go through `npcompat::dgemv_t_haswell` (NumPy `@` on OpenBLAS 0.3.30, Haswell, one
//! thread). Row sums use NumPy pairwise summation; sums over axis 0 are sequential over rows, as NumPy reduces a
//! C-contiguous array along its outer axis.
use crate::npcompat::{matvec_forder, median_filter_rows, nanmedian_axis0, np_interp, np_median, np_sum};

pub const C_KMS: f64 = 299792.458;
pub const HALPHA: f64 = 6562.85;

/// `MASK_DEFAULTS` and the resolved settings passed to `make_masks`.
#[derive(Clone, Debug)]
pub struct MaskSettings {
    pub scan_half_range_kms: f64,
    pub scan_sn_cut: f64,
    pub peak_nsigma: f64,
    pub mask_nsigma: f64,
    pub sigma_int_kms: f64,
}

impl Default for MaskSettings {
    fn default() -> Self {
        MaskSettings { scan_half_range_kms: 400.0, scan_sn_cut: 5.0, peak_nsigma: 3.0, mask_nsigma: 3.0, sigma_int_kms: 30.0 }
    }
}

/// Captures what `print_progress_bar` writes to stdout.
#[derive(Default)]
pub struct Stdout(pub String);

impl Stdout {
    /// `print_progress_bar(i, total, label, bar_width=40)`.
    pub fn progress(&mut self, i: usize, total: usize, label: &str) {
        if total == 0 {
            return;
        }
        let fraction = f64::min(1.0, (i + 1) as f64 / total as f64);
        let percent = 100.0 * fraction;
        let filled = (40.0 * fraction) as usize;
        let bar: String = "█".repeat(filled) + &"░".repeat(40 - filled);
        self.0.push_str(&format!("\r### {label}: |{bar}| {:>5}% ({}/{})", format!("{percent:.1}"), i + 1, total));
        if i + 1 >= total {
            self.0.push('\n');
        }
    }
}

/// `np.interp(x, xp, fp, left, right)` for scalar `x` (NaN-default variants used by the scan).
pub fn interp_lr(x: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    let n = xp.len();
    if x.is_nan() {
        return x;
    }
    if x > xp[n - 1] {
        return right;
    }
    if x < xp[0] {
        return left;
    }
    np_interp(&[x], xp, fp)[0]
}

fn hypot(a: f64, b: f64) -> f64 {
    a.hypot(b)
}

/// `np.searchsorted(a, v, side)` on an increasing float64 array.
fn searchsorted(a: &[f64], v: f64, right: bool) -> usize {
    if right { a.partition_point(|&x| x <= v) } else { a.partition_point(|&x| x < v) }
}

/// `np.argmax` (first maximum; a NaN is the maximum).
fn argmax(v: &[f64]) -> usize {
    let mut j = 0;
    for i in 1..v.len() {
        if v[j].is_nan() {
            return j;
        }
        if v[i].is_nan() || v[i] > v[j] {
            j = i;
        }
    }
    j
}

/// `residual_error_floor(gas, errors, bad, median_model)` with a zero median model of one row (the call made by
/// `scan_before_continuum`). Arrays are (nrow, ncol) C-contiguous.
pub fn residual_error_floor(gas: &[f64], errors: &[f64], bad: &[bool], model: &[f64], ncol: usize) -> Vec<f64> {
    let nrow = gas.len() / ncol;
    let mut eff = errors.to_vec();
    let mut start = 0;
    while start < ncol {
        let end = (start + 256).min(ncol);
        for c in start..end {
            let resid: Vec<f64> = (0..nrow).map(|r| gas[r * ncol + c] - model[c]).collect();
            let valid: Vec<bool> = (0..nrow).map(|r| !bad[r * ncol + c] && resid[r].is_finite()).collect();
            if valid.iter().filter(|&&v| v).count() < 20 {
                continue;
            }
            let values: Vec<f64> = (0..nrow).map(|r| if valid[r] { resid[r] } else { f64::NAN }).collect();
            // np.nanmedian(values, axis=0) on one column of the (nrow, n_supported) block
            let med = nanmedian_axis0(&values, 1)[0];
            let dev: Vec<f64> = values.iter().map(|&v| (v - med).abs()).collect();
            let mad = 1.4826 * nanmedian_axis0(&dev, 1)[0];
            for r in 0..nrow {
                let b = eff[r * ncol + c];
                // np.maximum propagates NaN
                eff[r * ncol + c] = if b.is_nan() || mad.is_nan() { f64::NAN } else if b >= mad { b } else { mad };
            }
        }
        start = end;
    }
    eff
}

/// `matched_line_grid(wave, signal, error, valid, lsf, rest, grid)` -> (flux, uncertainty), each (nrest, ngrid).
pub fn matched_line_grid(wave: &[f64], signal: &[f64], error: &[f64], valid: &[bool], lsf: &[f64], rest: &[f64],
                         grid: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let ng = grid.len();
    let mut flux = vec![f64::NAN; rest.len() * ng];
    let mut unc = flux.clone();
    let sq2pi = (2.0 * std::f64::consts::PI).sqrt();
    for (j, &wl) in rest.iter().enumerate() {
        let centers: Vec<f64> = grid.iter().map(|&g| wl * (1.0 + g / C_KMS)).collect();
        let inst: Vec<f64> = centers.iter().map(|&c| interp_lr(c, wave, lsf, f64::NAN, f64::NAN)).collect();
        let sigmas: Vec<f64> = centers.iter().zip(&inst).map(|(&c, &s)| hypot(s, c * 20.0 / C_KMS)).collect();
        let usable: Vec<usize> = (0..ng).filter(|&g| inst[g].is_finite() && inst[g] > 0.0).collect();
        if usable.is_empty() {
            continue;
        }
        let lo = usable.iter().map(|&g| centers[g] - 5.0 * sigmas[g]).fold(f64::INFINITY, |a, b| if b < a || b.is_nan() { b } else { a });
        let hi = usable.iter().map(|&g| centers[g] + 5.0 * sigmas[g]).fold(f64::NEG_INFINITY, |a, b| if b > a || b.is_nan() { b } else { a });
        let core: Vec<usize> = (0..wave.len()).filter(|&w| wave[w] >= lo && wave[w] <= hi).collect();
        let side: Vec<usize> = (0..wave.len())
            .filter(|&w| valid[w] && ((wave[w] >= lo - 40.0 && wave[w] < lo) || (wave[w] > hi && wave[w] <= hi + 40.0)))
            .collect();
        if side.is_empty() {
            continue;
        }
        let keep: Vec<usize> = core.iter().copied().filter(|&w| valid[w]).collect();
        let nc = core.len();
        let nu = usable.len();
        // template (nu, nc)
        let mut template = vec![0.0f64; nu * nc];
        for (u, &g) in usable.iter().enumerate() {
            let norm = sq2pi * sigmas[g];
            for (k, &w) in core.iter().enumerate() {
                let q = (wave[w] - centers[g]) / sigmas[g];
                template[u * nc + k] = (-0.5 * (q * q)).exp() / norm;
            }
        }
        let square: Vec<f64> = template.iter().map(|t| t * t).collect();
        let keep_pos: Vec<usize> = core.iter().enumerate().filter(|(_, &w)| valid[w]).map(|(k, _)| k).collect();
        let nk = keep.len();
        let weights: Vec<f64> = keep.iter().map(|&w| 1.0 / (error[w] * error[w])).collect();
        let sq_keep: Vec<f64> = (0..nu).flat_map(|u| keep_pos.iter().map(move |&k| (u, k))).map(|(u, k)| square[u * nc + k]).collect();
        let denom = matvec(&sq_keep, nu, nk, &weights);
        let good: Vec<usize> = (0..nu)
            .filter(|&u| {
                let cov_keep = np_sum(&sq_keep[u * nk..(u + 1) * nk]);
                let cov_all = np_sum(&square[u * nc..(u + 1) * nc]);
                cov_keep >= 0.6 * cov_all && denom[u].is_finite() && denom[u] > 0.0
            })
            .collect();
        let side_vals: Vec<f64> = side.iter().map(|&w| signal[w]).collect();
        let med = np_median(&side_vals);
        let values: Vec<f64> = keep.iter().map(|&w| signal[w] - med).collect();
        let vw: Vec<f64> = values.iter().zip(&weights).map(|(v, w)| v * w).collect();
        let tg: Vec<f64> = good.iter().flat_map(|&u| keep_pos.iter().map(move |&k| (u, k))).map(|(u, k)| template[u * nc + k]).collect();
        let num = matvec(&tg, good.len(), nk, &vw);
        for (q, &u) in good.iter().enumerate() {
            let g = usable[u];
            flux[j * ng + g] = num[q] / denom[u];
            unc[j * ng + g] = 1.0 / denom[u].sqrt();
        }
    }
    (flux, unc)
}

/// NumPy `A @ v` where A is `square[:, keep]` or `template[good][:, keep]`: boolean column indexing returns an
/// F-ordered array, which NumPy's matmul passes to OpenBLAS as RowMajor/Trans (`dgemv_n`).
fn matvec(a: &[f64], k: usize, m: usize, v: &[f64]) -> Vec<f64> {
    matvec_forder(a, k, m, v)
}

/// `doublet_consistency(rest, flux, error)`.
pub fn doublet_consistency(rest: &[f64], flux: &[f64], err: &[f64], ng: usize) -> Vec<bool> {
    let mut valid = vec![true; ng];
    for (weak, strong, ratio) in [(6548.05, 6583.45, 3.05), (4958.91, 5006.84, 2.98)] {
        let w = rest.iter().position(|&r| (r - weak).abs() < 0.05);
        let s = rest.iter().position(|&r| (r - strong).abs() < 0.05);
        if let (Some(w), Some(s)) = (w, s) {
            for g in 0..ng {
                let excess = flux[w * ng + g] - flux[s * ng + g] / ratio;
                let sigma = hypot(err[w * ng + g], err[s * ng + g] / ratio);
                valid[g] &= !(excess > 3.0 * sigma);
            }
        }
    }
    valid
}

/// `_pick_components(grid, score, eligible, wave, lsf, output, exclude, scores, partitions)`.
fn pick_components(grid: &[f64], score: &[f64], eligible: &mut [bool], wave: &[f64], lsf: &[f64], output: &mut [f64],
                   exclude: &[f64], scores: &mut [f64], partitions: &Option<Vec<Vec<bool>>>) {
    let outside = |v: f64| -> Vec<bool> {
        let center = HALPHA * (1.0 + v / C_KMS);
        let width = hypot(np_interp(&[center], wave, lsf)[0], center * 20.0 / C_KMS);
        grid.iter().map(|&g| (g - v).abs() > 2.5 * width * C_KMS / center).collect()
    };
    for &v in exclude.iter().filter(|v| v.is_finite()) {
        let o = outside(v);
        for (e, oo) in eligible.iter_mut().zip(o) {
            *e &= oo;
        }
    }
    let parts: Vec<Vec<bool>> = match partitions {
        Some(p) => p.clone(),
        None => vec![vec![true; eligible.len()]; output.len()],
    };
    let mut j = 0;
    for part in parts.iter() {
        let cand: Vec<bool> = eligible.iter().zip(part).map(|(&e, &p)| e && p).collect();
        if !cand.iter().any(|&c| c) {
            continue;
        }
        let masked: Vec<f64> = (0..score.len()).map(|g| if cand[g] { score[g] } else { f64::NEG_INFINITY }).collect();
        let best = argmax(&masked);
        output[j] = grid[best];
        scores[j] = score[best];
        let o = outside(grid[best]);
        for (e, oo) in eligible.iter_mut().zip(o) {
            *e &= oo;
        }
        j += 1;
        if j == output.len() {
            break;
        }
    }
}

/// Result of `scan_components(..., return_halpha_only=True, return_scores=...)`.
pub struct ScanResult {
    pub components: Vec<f64>,
    pub halpha_only: Vec<f64>,
    pub scores: Vec<f64>,
    pub ha_scores: Vec<f64>,
}

/// `scan_components(wave, gas, errors, bad, lsf, rest, prior, median_model, half_range, halpha_sn,
/// return_halpha_only=True, windows)`. `gas`, `errors`, `bad`, `lsf` are (nrow, ncol).
#[allow(clippy::too_many_arguments)]
pub fn scan_components(wave: &[f64], gas: &[f64], errors: &[f64], bad: &[bool], lsf: &[f64], rest: &[f64], prior: f64,
                       model: &[f64], half_range: f64, halpha_sn: f64, windows: Option<((f64, f64), (f64, f64))>,
                       out: &mut Stdout) -> Result<ScanResult, String> {
    let ncol = wave.len();
    let nrow = gas.len() / ncol;
    if !(half_range.is_finite() && half_range >= 10.0 && prior.is_finite() && halpha_sn.is_finite() && halpha_sn > 0.0) {
        return Err("ValueError: Invalid strong-line scan prior, range or Halpha threshold".into());
    }
    let mut res = ScanResult { components: vec![f64::NAN; nrow * 3], halpha_only: vec![f64::NAN; nrow * 3],
                               scores: vec![f64::NAN; nrow * 3], ha_scores: vec![f64::NAN; nrow * 3] };
    let ha = match rest.iter().position(|&r| (r - HALPHA).abs() < 0.05) {
        Some(h) => h,
        None => return Ok(res),
    };
    let mut half_range = half_range;
    if let Some(((a, b), (c, d))) = windows {
        let m = [a, b, c, d].iter().map(|&x| (x - prior).abs()).fold(f64::NEG_INFINITY, f64::max);
        let cand = 15.0 + m;
        half_range = if cand > half_range { cand } else { half_range };
    }
    let nh = (half_range / 5.0) as i64;
    let grid: Vec<f64> = (-nh..=nh).map(|k| prior + (5 * k) as f64).collect();
    let ng = grid.len();
    let partitions = windows.map(|((cl, ch), (ml, mh))| {
        let cloud: Vec<bool> = grid.iter().map(|&g| g >= cl && g <= ch).collect();
        let mw: Vec<bool> = grid.iter().map(|&g| g >= ml && g <= mh).collect();
        let p0: Vec<bool> = (0..ng).map(|g| cloud[g] && !mw[g]).collect();
        let p1: Vec<bool> = (0..ng).map(|g| mw[g] && !cloud[g]).collect();
        let p2: Vec<bool> = (0..ng).map(|g| cloud[g] && mw[g]).collect();
        let p3: Vec<bool> = (0..ng).map(|g| cloud[g] || mw[g]).collect();
        vec![p0, p1, p2, p3.clone(), p3]
    });
    let invalid: Vec<bool> = (0..gas.len())
        .map(|i| bad[i] || !gas[i].is_finite() || !errors[i].is_finite() || errors[i] <= 0.0 || !lsf[i].is_finite() || lsf[i] <= 0.0)
        .collect();
    let eff = residual_error_floor(gas, errors, &invalid, model, ncol);
    for i in 0..nrow {
        let row = i * ncol..(i + 1) * ncol;
        let valid: Vec<bool> = invalid[row.clone()].iter().map(|&b| !b).collect();
        let (flux, err) = matched_line_grid(wave, &gas[row.clone()], &eff[row.clone()], &valid, &lsf[row.clone()], rest, &grid);
        let nl = rest.len();
        let sn: Vec<f64> = flux.iter().zip(&err).map(|(f, e)| f / e).collect();
        let sig: Vec<bool> = sn.iter().map(|&s| s >= 3.0).collect();
        let dc = doublet_consistency(rest, &flux, &err, ng);
        let mut eligible: Vec<bool> = (0..ng)
            .map(|g| {
                let has_other = (0..nl).filter(|&l| l != ha).any(|l| sig[l * ng + g]);
                sn[ha * ng + g] >= halpha_sn && has_other && dc[g]
            })
            .collect();
        for g in 0..ng.min(2) {
            eligible[g] = false;
        }
        for g in ng.saturating_sub(2)..ng {
            eligible[g] = false;
        }
        // score = sum over lines (axis 0, sequential over rows) of where(sig, sn, 0)**2
        let mut score = vec![0.0f64; ng];
        for l in 0..nl {
            for g in 0..ng {
                let v = if sig[l * ng + g] { sn[l * ng + g] } else { 0.0 };
                score[g] = if l == 0 { v * v } else { score[g] + v * v };
            }
        }
        for g in 0..ng {
            let prev = if g == 0 { f64::INFINITY } else { score[g - 1] };
            let next = if g + 1 == ng { f64::INFINITY } else { score[g + 1] };
            eligible[g] &= score[g] >= prev && score[g] >= next;
        }
        let lsf_i = &lsf[row.clone()];
        let (mut comp, mut sc) = ([f64::NAN; 3], [f64::NAN; 3]);
        pick_components(&grid, &score, &mut eligible, wave, lsf_i, &mut comp, &[], &mut sc, &partitions);
        let ha_score: Vec<f64> = (0..ng).map(|g| { let s = sn[ha * ng + g]; if s.is_finite() { s } else { f64::NEG_INFINITY } }).collect();
        let mut el2: Vec<bool> = (0..ng)
            .map(|g| {
                let prev = if g == 0 { f64::INFINITY } else { ha_score[g - 1] };
                let next = if g + 1 == ng { f64::INFINITY } else { ha_score[g + 1] };
                ha_score[g] >= halpha_sn && ha_score[g] >= prev && ha_score[g] >= next
            })
            .collect();
        for g in 0..ng.min(2) {
            el2[g] = false;
        }
        for g in ng.saturating_sub(2)..ng {
            el2[g] = false;
        }
        let (mut only, mut hsc) = ([f64::NAN; 3], [f64::NAN; 3]);
        pick_components(&grid, &ha_score, &mut el2, wave, lsf_i, &mut only, &comp, &mut hsc, &partitions);
        res.components[i * 3..i * 3 + 3].copy_from_slice(&comp);
        res.scores[i * 3..i * 3 + 3].copy_from_slice(&sc);
        res.halpha_only[i * 3..i * 3 + 3].copy_from_slice(&only);
        res.ha_scores[i * 3..i * 3 + 3].copy_from_slice(&hsc);
        out.progress(i, nrow, "Strong-line component scan");
    }
    Ok(res)
}

/// `scan_before_continuum(wave, spectra, errors, bad, lsf, strong, prior, half_range, halpha_sn,
/// return_scores, negate=False, windows)` -> (signal, scan result).
#[allow(clippy::too_many_arguments)]
pub fn scan_before_continuum(wave: &[f64], spectra: &[f64], errors: &[f64], bad: &[bool], lsf: &[f64], strong: &[f64],
                             prior: f64, half_range: f64, halpha_sn: f64, windows: Option<((f64, f64), (f64, f64))>,
                             out: &mut Stdout) -> Result<(Vec<f64>, ScanResult), String> {
    scan_before_continuum_negate(wave, spectra, errors, bad, lsf, strong, prior, half_range, halpha_sn, windows, false, out)
}

/// `scan_before_continuum(..., negate=negate)`: with `negate`, each spectrum is sign-reversed before the scan.
#[allow(clippy::too_many_arguments)]
pub fn scan_before_continuum_negate(wave: &[f64], spectra: &[f64], errors: &[f64], bad: &[bool], lsf: &[f64], strong: &[f64],
                                    prior: f64, half_range: f64, halpha_sn: f64, windows: Option<((f64, f64), (f64, f64))>,
                                    negate: bool, out: &mut Stdout) -> Result<(Vec<f64>, ScanResult), String> {
    let ncol = wave.len();
    let nrow = spectra.len() / ncol;
    let diffs: Vec<f64> = wave.windows(2).map(|w| w[1] - w[0]).collect();
    let window = 2 * ((100.0 / np_median(&diffs) / 2.0).ceil() as i64) + 1;
    let mut signal = vec![f64::NAN; spectra.len()];
    for i in 0..nrow {
        let neg: Vec<f64>;
        let s: &[f64] = if negate { neg = spectra[i * ncol..(i + 1) * ncol].iter().map(|x| -x).collect(); &neg } else { &spectra[i * ncol..(i + 1) * ncol] };
        let valid: Vec<bool> = (0..ncol).map(|c| s[c].is_finite() && !bad[i * ncol + c]).collect();
        if valid.iter().filter(|&&v| v).count() < 2 {
            continue;
        }
        let xp: Vec<f64> = (0..ncol).filter(|&c| valid[c]).map(|c| wave[c]).collect();
        let fp: Vec<f64> = (0..ncol).filter(|&c| valid[c]).map(|c| s[c]).collect();
        let finite = np_interp(wave, &xp, &fp);
        let med = median_filter_rows(&finite, ncol, window as usize);
        for c in 0..ncol {
            if valid[c] {
                signal[i * ncol + c] = s[c] - med[c];
            }
        }
    }
    let model = vec![0.0f64; ncol];
    let r = scan_components(wave, &signal, errors, bad, lsf, strong, prior, &model, half_range, halpha_sn, windows, out)?;
    Ok((signal, r))
}

/// `line_windows(wave, lsf, centers, nsigma, sigma_int)`.
pub fn line_windows(wave: &[f64], lsf: &[f64], centers: &[f64], nsigma: f64, sigma_int: f64) -> Vec<bool> {
    let mut mask = vec![false; wave.len()];
    for &c in centers {
        let inst = interp_lr(c, wave, lsf, f64::NAN, f64::NAN);
        if inst.is_finite() && inst > 0.0 {
            let width = hypot(inst, c * sigma_int / C_KMS);
            let lo = searchsorted(wave, c - nsigma * width, false);
            let hi = searchsorted(wave, c + nsigma * width, true);
            for m in mask.iter_mut().take(hi).skip(lo) {
                *m = true;
            }
        }
    }
    mask
}

/// `line_windows` for float32 centres: `center * sigma_int / C_KMS` is evaluated in float32 (np.float32 scalar
/// with Python floats), everything else in float64.
pub fn line_windows_f32(wave: &[f64], lsf: &[f64], centers: &[f32], nsigma: f64, sigma_int: f64) -> Vec<bool> {
    let mut mask = vec![false; wave.len()];
    for &c in centers {
        let c64 = c as f64;
        let inst = interp_lr(c64, wave, lsf, f64::NAN, f64::NAN);
        if inst.is_finite() && inst > 0.0 {
            let width = hypot(inst, ((c * sigma_int as f32) / C_KMS as f32) as f64);
            let lo = searchsorted(wave, c64 - nsigma * width, false);
            let hi = searchsorted(wave, c64 + nsigma * width, true);
            for m in mask.iter_mut().take(hi).skip(lo) {
                *m = true;
            }
        }
    }
    mask
}

/// `_cloud_scan_windows(args)` (dap.py): `source`, secondary bounds and half range as given in the arguments.
pub fn cloud_scan_windows(source: Option<&str>, min_kms: Option<f64>, max_kms: Option<f64>, gas_prior_z: f64,
                          half_range: f64) -> Result<Option<((f64, f64), (f64, f64))>, String> {
    if !matches!(source, Some("LMC") | Some("SMC") | Some("MagBridge")) {
        return Ok(None);
    }
    let (lo, hi) = match (min_kms, max_kms) {
        (None, None) => return Ok(None),
        (Some(a), Some(b)) => (a, b),
        _ => return Err("TypeError: float() argument must be a string or a real number, not 'NoneType'".into()),
    };
    if !(lo.is_finite() && hi.is_finite()) || lo >= hi {
        return Err("ValueError: Cloud secondary bounds must be finite and increasing".into());
    }
    let center = gas_prior_z * 299792.458;
    Ok(Some(((center - half_range, center + half_range), (lo, hi))))
}

/// `np.mean(LSF_rss, axis=0)` for float32: sequential float32 sums over rows, divided by the row count as an
/// `np.intp` scalar (float64 loop, cast back to float32).
pub fn lsf_mean_f32(lsf: &[f32], ncol: usize) -> Vec<f32> {
    let nrow = lsf.len() / ncol;
    if nrow == 0 {
        return vec![f32::NAN; ncol];
    }
    (0..ncol)
        .map(|c| {
            let mut acc = 0.0f32; // reduction identity +0.0, then every row in order
            for r in 0..nrow {
                acc += lsf[r * ncol + c];
            }
            ((acc as f64) / (nrow as f64)) as f32
        })
        .collect()
}

/// `np.where(np.isfinite(LSF_rss) & (LSF_rss > 0), LSF_rss, lsf_mean)` (float32).
pub fn mask_lsf_f32(lsf: &[f32], mean: &[f32]) -> Vec<f32> {
    let ncol = mean.len();
    lsf.iter().enumerate().map(|(i, &v)| if v.is_finite() && v > 0.0 { v } else { mean[i % ncol] }).collect()
}

/// `continuum_mask(wave, signal, error, bad, lsf, rest, components, peak_nsigma, nsigma, sigma_int)`.
#[allow(clippy::too_many_arguments)]
pub fn continuum_mask(wave: &[f64], signal: &[f64], error: &[f64], bad: &[bool], lsf: &[f64], rest32: &[f32],
                      components: &[f64], peak_nsigma: f64, nsigma: f64, sigma_int: f64) -> Vec<bool> {
    let v: Vec<f64> = components.iter().copied().filter(|x| x.is_finite()).collect();
    let centers: Vec<f64> = rest32.iter().flat_map(|&r| v.iter().map(move |&vv| r as f64 * (1.0 + vv / C_KMS))).collect();
    let known = line_windows(wave, lsf, &centers, nsigma, sigma_int);
    let n = wave.len();
    let high: Vec<bool> = (0..n)
        .map(|c| !bad[c] && signal[c].is_finite() && error[c].is_finite() && error[c] > 0.0 && signal[c] >= peak_nsigma * error[c])
        .collect();
    let mut bounds = Vec::new();
    let mut prev = false;
    for c in 0..=n {
        let cur = if c < n { high[c] } else { false };
        if cur != prev {
            bounds.push(c);
        }
        prev = cur;
    }
    let mut unidentified = Vec::new();
    for p in bounds.chunks(2) {
        let (a, b) = (p[0], p[1]);
        if b - a < 2 {
            continue;
        }
        let peak = a + argmax(&signal[a..b]);
        let width = hypot(lsf[peak], wave[peak] * sigma_int / C_KMS);
        if !known[peak] && wave[b - 1] - wave[a] <= 6.0 * width {
            unidentified.push(wave[peak]);
        }
    }
    let extra = line_windows(wave, lsf, &unidentified, nsigma, sigma_int);
    known.iter().zip(extra).map(|(&k, e)| k || e).collect()
}

/// `catalogue_prior_mask(wave, lsf, rest, redshift)`.
pub fn catalogue_prior_mask(wave: &[f64], lsf: &[f64], rest32: &[f32], z: f64) -> Vec<bool> {
    let mut sel = vec![false; wave.len()];
    if !z.is_finite() {
        return sel;
    }
    for &r in rest32 {
        let center = r as f64 * (1.0 + z);
        let width = interp_lr(center, wave, lsf, f64::NAN, f64::NAN);
        if width.is_finite() && width > 0.0 {
            for (s, &w) in sel.iter_mut().zip(wave) {
                *s |= (w - center).abs() <= 3.0 * width;
            }
        }
    }
    sel
}

/// Output of `make_masks(..., return_scan_metadata=True)`.
pub struct Masks {
    pub masks: Vec<bool>,
    pub reference: Vec<bool>,
    pub components: Vec<f64>,
    pub kinds: Vec<bool>,
    pub ranks: Vec<f64>,
}

/// `make_masks(wave, spectra, errors, bad, lsf, rest, strong, stellar_z, gas_z, settings,
/// return_scan_metadata=True, windows)`. `rest32`/`strong32` are the float32 line-list column.
#[allow(clippy::too_many_arguments)]
pub fn make_masks(wave: &[f64], spectra: &[f64], errors: &[f64], bad: &[bool], lsf: &[f64], rest32: &[f32],
                  strong32: &[f32], stellar_z: f64, gas_z: Option<f64>, s: &MaskSettings,
                  windows: Option<((f64, f64), (f64, f64))>, out: &mut Stdout) -> Result<Masks, String> {
    let ncol = wave.len();
    let nrow = spectra.len() / ncol;
    let prior = gas_z.unwrap_or(stellar_z);
    let strong: Vec<f64> = strong32.iter().map(|&x| x as f64).collect();
    let (signal, r) = scan_before_continuum(wave, spectra, errors, bad, lsf, &strong, prior * C_KMS,
                                            s.scan_half_range_kms, s.scan_sn_cut, windows, out)?;
    let mut m = Masks { masks: vec![false; nrow * ncol], reference: vec![false; nrow * ncol],
                        components: vec![f64::NAN; nrow * 3], kinds: vec![false; nrow * 3], ranks: vec![f64::NAN; nrow * 3] };
    for i in 0..nrow {
        let row = i * ncol..(i + 1) * ncol;
        let cand: Vec<f64> = r.components[i * 3..i * 3 + 3].iter().chain(&r.halpha_only[i * 3..i * 3 + 3]).copied().collect();
        let rank_src: Vec<f64> = r.scores[i * 3..i * 3 + 3].iter().copied()
            .chain(r.ha_scores[i * 3..i * 3 + 3].iter().map(|x| x * x)).collect();
        let selected: Vec<usize> = (0..6).filter(|&k| cand[k].is_finite()).take(3).collect();
        let values: Vec<f64> = selected.iter().map(|&k| cand[k]).collect();
        for (q, &k) in selected.iter().enumerate() {
            m.kinds[i * 3 + q] = k >= 3;
            m.ranks[i * 3 + q] = rank_src[k];
            m.components[i * 3 + q] = values[q];
        }
        let inst = &lsf[row.clone()];
        let reference = catalogue_prior_mask(wave, inst, rest32, stellar_z);
        let cm = continuum_mask(wave, &signal[row.clone()], &errors[row.clone()], &bad[row.clone()], inst, rest32, &values,
                                s.peak_nsigma, s.mask_nsigma, s.sigma_int_kms);
        let mut mask: Vec<bool> = reference.iter().zip(&cm).map(|(&a, &b)| a || b).collect();
        if let Some(gz) = gas_z {
            if gz != stellar_z {
                // np.asarray(rest) * (1 + gas_z): float32 array times a Python float stays float32 (NEP 50)
                let f = (1.0 + gz) as f32;
                let centers: Vec<f32> = rest32.iter().map(|&x| x * f).collect();
                let lw = line_windows_f32(wave, inst, &centers, s.mask_nsigma, s.sigma_int_kms);
                for (a, b) in mask.iter_mut().zip(lw) {
                    *a |= b;
                }
            }
        }
        m.reference[row.clone()].copy_from_slice(&reference);
        m.masks[row.clone()].copy_from_slice(&mask);
        out.progress(i, nrow, "Multi-component continuum masks");
    }
    assert_mask_superset(&m.reference, &m.masks)?;
    Ok(m)
}

/// `multicomp_continuum.assert_mask_superset(reference, actual)` for equal-shape boolean masks.
pub fn assert_mask_superset(reference: &[bool], actual: &[bool]) -> Result<i64, String> {
    let lost = reference.iter().zip(actual).filter(|(&r, &a)| r && !a).count();
    if lost > 0 {
        return Err(format!("RuntimeError: Multi-component continuum mask lost {lost} V0 exclusions"));
    }
    Ok(lost as i64)
}
