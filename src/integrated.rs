//! Exact translation of the integrated-spectrum stage of LVM-DAP 2.1.6: `dap_core.create_integrated_spectra`,
//! `_mean_valid_spectra`, `dap_tools.nanaverage`, `prepare_integrated_spectrum` and `dap.py:550-614`.
//!
//! Reduction orders follow NumPy for these layouts:
//! - `np.sum(x, axis=0)` on a C-ordered (nrow, ncol) array adds rows sequentially to the identity `+0.0`.
//! - `np.nanmean(x[:, mask], axis=1)`: boolean column indexing yields an F-ordered array, so the reduction
//!   along axis 1 is also sequential (inner loop over the contiguous axis 0), from `+0.0`.
//! - `np.median`/`np.std` over a contiguous 1-D or (1, n) array use pairwise summation (`np_sum`).
use crate::npcompat::{median_filter_rows, median_of, np_median, np_sum};

/// Python formatting of a `SN_threshold` given as int or float (`{SN_threshold}` in an f-string).
#[derive(Clone, Copy, Debug)]
pub enum PyNum {
    Int(i64),
    Float(f64),
}

impl PyNum {
    pub fn value(self) -> f64 {
        match self {
            PyNum::Int(i) => i as f64,
            PyNum::Float(x) => x,
        }
    }
    pub fn py_str(self) -> String {
        match self {
            PyNum::Int(i) => i.to_string(),
            PyNum::Float(x) => crate::npcompat::py_repr_f64(x),
        }
    }
}

/// Result dictionary of `create_integrated_spectra`.
#[derive(Clone, Debug)]
pub struct Integrated {
    pub int_flux: Vec<f64>,
    pub int_eflux: Vec<f64>,
    pub int_flux_we: Vec<f64>,
    pub int_eflux_we: Vec<f64>,
    pub int_flux_cw: Vec<f64>,
    pub int_eflux_cw: Vec<f64>,
    pub int_cw_fallback: bool,
    pub int_flux_mean: Vec<f64>,
    pub int_eflux_mean: Vec<f64>,
    pub int_nvalid: Vec<i64>,
    pub int_flux_w_ce: Vec<f64>,
    pub rat_flux_cw: Vec<f64>,
    pub int_lsf: Vec<f64>,
    pub sn_map: Vec<f64>,
    pub high_sn_mask: Vec<bool>,
    pub we: Vec<f64>,
    pub cw: Vec<f64>,
}

/// `np.sum(x, axis=0)` for C-ordered (nrow, ncol): sequential over rows from `+0.0`; `where` skips entries.
fn sum_axis0(nrow: usize, ncol: usize, f: impl Fn(usize, usize) -> Option<f64>) -> Vec<f64> {
    let mut out = vec![0.0f64; ncol];
    for r in 0..nrow {
        for (c, o) in out.iter_mut().enumerate() {
            if let Some(v) = f(r, c) {
                *o += v;
            }
        }
    }
    out
}

/// `np.nanmean(x[:, cols], axis=1)` with the F-ordered slice: sequential sum of non-NaN values from `+0.0`,
/// divided by the count (`true_divide` by an intp array, float64 loop); 0/0 gives NaN.
fn nanmean_cols_forder(x: &[f64], ncol: usize, cols: &[usize]) -> Vec<f64> {
    x.chunks_exact(ncol)
        .map(|row| {
            let mut tot = 0.0f64;
            let mut cnt = 0usize;
            for &c in cols {
                let v = row[c];
                tot += if v.is_nan() { 0.0 } else { v };
                cnt += !v.is_nan() as usize;
            }
            tot / cnt as f64
        })
        .collect()
}

/// `np.nanmedian(x[:, cols], axis=1)`: masked path (`np.ma.median`) when `len(cols) < 600`, else
/// `_nanmedian1d` (`np.median` of the non-NaN values); an all-NaN row gives NaN.
fn nanmedian_cols(x: &[f64], ncol: usize, cols: &[usize]) -> Vec<f64> {
    x.chunks_exact(ncol)
        .map(|row| {
            let v: Vec<f64> = cols.iter().map(|&c| row[c]).filter(|v| !v.is_nan()).collect();
            if cols.len() < 600 { median_of(v) } else { np_median(&v) }
        })
        .collect()
}

/// `np.where(np.isfinite(v), np.maximum(v, 0.0), 0.0)`.
fn clip_nonneg(v: &[f64]) -> Vec<f64> {
    v.iter().map(|&x| if x.is_finite() { if x >= 0.0 { x } else { 0.0 } } else { 0.0 }).collect()
}

/// `_mean_valid_spectra(flux, error, valid, weights)` with per-fibre weights `w[r]` (broadcast) or none.
pub fn mean_valid_spectra(flux: &[f64], error: &[f64], valid: &[bool], ncol: usize, weights: Option<&[f64]>)
    -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let nrow = flux.len() / ncol;
    let idx = |r: usize, c: usize| r * ncol + c;
    let count: Vec<i64> = (0..ncol).map(|c| (0..nrow).filter(|&r| valid[idx(r, c)]).count() as i64).collect();
    let (denominator, summed, variance) = match weights {
        None => {
            let den: Vec<f64> = count.iter().map(|&n| n as f64).collect();
            let s = sum_axis0(nrow, ncol, |r, c| if valid[idx(r, c)] { Some(flux[idx(r, c)]) } else { None });
            let v = sum_axis0(nrow, ncol, |r, c| {
                let e = if valid[idx(r, c)] { error[idx(r, c)] } else { 0.0 };
                Some(e * e)
            });
            (den, s, v)
        }
        Some(w) => {
            let den = sum_axis0(nrow, ncol, |r, c| if valid[idx(r, c)] { Some(w[r]) } else { None });
            let s = sum_axis0(nrow, ncol, |r, c| Some(w[r] * (if valid[idx(r, c)] { flux[idx(r, c)] } else { 0.0 })));
            let v = sum_axis0(nrow, ncol, |r, c| {
                let t = w[r] * (if valid[idx(r, c)] { error[idx(r, c)] } else { 0.0 });
                Some(t * t)
            });
            (den, s, v)
        }
    };
    let mean: Vec<f64> = (0..ncol).map(|c| if denominator[c] > 0.0 { summed[c] / denominator[c] } else { f64::NAN }).collect();
    let unc: Vec<f64> =
        (0..ncol).map(|c| if denominator[c] > 0.0 { variance[c].sqrt() / denominator[c] } else { f64::NAN }).collect();
    (mean, unc, count)
}

/// `create_integrated_spectra(wl, rss_flux, rss_eflux, LSF_rss, auto_z_min, auto_z_max, SN_threshold,
/// we_range, cw_range, bad_pixels, z_guess, ha_width=100.0)`; `log` receives the printed lines.
#[allow(clippy::too_many_arguments)]
pub fn create_integrated_spectra(wl: &[f64], flux: &[f64], eflux: &[f64], lsf: &[f32], auto_z_min: f64,
                                 auto_z_max: f64, sn_threshold: PyNum, cw_range: (f64, f64), bad: &[bool],
                                 z_guess: f64, ha_width: f64, log: &mut Vec<String>) -> Result<Integrated, String> {
    let ncol = wl.len();
    let nrow = flux.len() / ncol;
    if bad.len() != flux.len() {
        return Err("ValueError: bad_pixels shape must match rss_flux".into());
    }
    let valid: Vec<bool> = (0..flux.len())
        .map(|i| !bad[i] && flux[i].is_finite() && eflux[i].is_finite() && eflux[i] > 0.0)
        .collect();
    let masked: Vec<f64> = (0..flux.len()).map(|i| if valid[i] { flux[i] } else { f64::NAN }).collect();
    let w0 = 6530.0 * (1.0 + auto_z_min);
    let w1 = 6650.0 * (1.0 + auto_z_max);
    let line_cols: Vec<usize> = (0..ncol).filter(|&c| wl[c] > w0 && wl[c] < w1).collect();
    if line_cols.is_empty() && nrow > 0 {
        return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into());
    }
    let sn_map: Vec<f64> = (0..nrow)
        .map(|r| {
            line_cols.iter().map(|&c| {
                let i = r * ncol + c;
                if valid[i] { flux[i] / eflux[i] } else { f64::NEG_INFINITY }
            }).fold(f64::NEG_INFINITY, |a: f64, b: f64| if a.is_nan() { a } else if b.is_nan() || b > a { b } else { a })
        })
        .collect();
    let thr = sn_threshold.value();
    let high: Vec<bool> = sn_map.iter().map(|&s| s > thr).collect();
    let n_high = high.iter().filter(|&&h| h).count();
    log.push(format!("# Fibers with peak S/N > {}: {}", sn_threshold.py_str(), n_high));
    let rows: Vec<usize> = if n_high < 3 {
        log.push("# Fewer than 3 fibers; using all fibers".into());
        (0..nrow).collect()
    } else {
        (0..nrow).filter(|&r| high[r]).collect()
    };
    // weights over the selected rows
    let ns = rows.len();
    let sel = |k: usize, c: usize| rows[k] * ncol + c;
    let svalid = |k: usize, c: usize| valid[sel(k, c)];
    let weights = |k: usize, c: usize| {
        let e = eflux[sel(k, c)];
        if svalid(k, c) { 1.0 / (e * e) } else { 0.0 }
    };
    let sum_weights = sum_axis0(ns, ncol, |k, c| Some(weights(k, c)));
    let weighted_flux = sum_axis0(ns, ncol, |k, c| Some(weights(k, c) * (if svalid(k, c) { flux[sel(k, c)] } else { 0.0 })));
    let int_flux: Vec<f64> =
        (0..ncol).map(|c| if sum_weights[c] > 0.0 { weighted_flux[c] / sum_weights[c] } else { f64::NAN }).collect();
    let int_eflux: Vec<f64> =
        (0..ncol).map(|c| if sum_weights[c] > 0.0 { (1.0 / sum_weights[c]).sqrt() } else { f64::NAN }).collect();
    let ha_center = 6562.85 * (1.0 + z_guess);
    let hw = ha_width / 2.0;
    let cwid = hw;
    let we_cols: Vec<usize> = (0..ncol).filter(|&c| wl[c] >= ha_center - hw && wl[c] <= ha_center + hw).collect();
    let blue_cols: Vec<usize> = (0..ncol).filter(|&c| wl[c] >= ha_center - hw - cwid && wl[c] < ha_center - hw).collect();
    let red_cols: Vec<usize> = (0..ncol).filter(|&c| wl[c] > ha_center + hw && wl[c] <= ha_center + hw + cwid).collect();
    if we_cols.is_empty() || blue_cols.is_empty() || red_cols.is_empty() {
        return Err("ValueError: Halpha or adjacent continuum band is outside the spectrum".into());
    }
    let ha_flux = nanmean_cols_forder(&masked, ncol, &we_cols);
    let blue = nanmedian_cols(&masked, ncol, &blue_cols);
    let red = nanmedian_cols(&masked, ncol, &red_cols);
    let we_raw: Vec<f64> = (0..nrow).map(|r| ha_flux[r] - 0.5 * (blue[r] + red[r])).collect();
    let mut we = clip_nonneg(&we_raw);
    if !we.iter().any(|&x| x > 0.0) {
        we = vec![1.0; nrow];
    }
    // nanaverage(masked_flux, we_spec, axis=0)
    let num = sum_axis0(nrow, ncol, |r, c| {
        let v = masked[r * ncol + c] * we[r];
        Some(if v.is_nan() { 0.0 } else { v })
    });
    let den = sum_axis0(nrow, ncol, |r, c| Some((if masked[r * ncol + c].is_nan() { 0.0 } else { 1.0 }) * we[r]));
    let int_flux_we: Vec<f64> = (0..ncol).map(|c| num[c] / den[c]).collect();
    // valid_we equals valid (all fibres)
    let sum_we = sum_axis0(nrow, ncol, |r, c| Some(if valid[r * ncol + c] { we[r] } else { 0.0 }));
    let sq = sum_axis0(nrow, ncol, |r, c| {
        let i = r * ncol + c;
        let t = (if valid[i] { we[r] } else { 0.0 }) * (if valid[i] { eflux[i] } else { 0.0 });
        Some(t * t)
    });
    let int_eflux_we: Vec<f64> = (0..ncol).map(|c| if sum_we[c] > 0.0 { sq[c].sqrt() / sum_we[c] } else { f64::NAN }).collect();
    let cw_cols: Vec<usize> = (0..ncol).filter(|&c| wl[c] > cw_range.0 && wl[c] < cw_range.1).collect();
    let mut cw = clip_nonneg(&nanmean_cols_forder(&masked, ncol, &cw_cols));
    let cw_fallback = !cw.iter().any(|&x| x > 0.0);
    if cw_fallback {
        cw = vec![1.0; nrow];
    }
    let (int_flux_cw, int_eflux_cw, _) = mean_valid_spectra(flux, eflux, &valid, ncol, Some(&cw));
    let (int_flux_mean, int_eflux_mean, int_nvalid) = mean_valid_spectra(flux, eflux, &valid, ncol, None);
    let valid_lsf: Vec<bool> = (0..flux.len()).map(|i| valid[i] && lsf[i].is_finite() && lsf[i] > 0.0).collect();
    let sum_lsf_w = sum_axis0(nrow, ncol, |r, c| if valid_lsf[r * ncol + c] { Some(cw[r]) } else { None });
    // np.where(valid_lsf, LSF_rss, 0.0) stays float32 (NEP 50); the product with cw_spec is float64
    let num_lsf = sum_axis0(nrow, ncol, |r, c| {
        let i = r * ncol + c;
        Some(cw[r] * (if valid_lsf[i] { lsf[i] as f64 } else { 0.0 }))
    });
    let int_lsf: Vec<f64> = (0..ncol).map(|c| if sum_lsf_w[c] > 0.0 { num_lsf[c] / sum_lsf_w[c] } else { f64::NAN }).collect();
    let rat_flux_cw: Vec<f64> = (0..ncol).map(|c| int_flux_we[c] / int_flux_cw[c]).collect();
    let int_flux_w_ce: Vec<f64> = (0..ncol).map(|c| int_flux_cw[c] - int_flux_we[c]).collect();
    Ok(Integrated {
        int_flux, int_eflux, int_flux_we, int_eflux_we, int_flux_cw, int_eflux_cw, int_cw_fallback: cw_fallback,
        int_flux_mean, int_eflux_mean, int_nvalid, int_flux_w_ce, rat_flux_cw, int_lsf, sn_map, high_sn_mask: high, we, cw,
    })
}

/// `np.nanmedian` of a 1-D array (`_nanmedian1d`): `np.median` of the non-NaN values; NaN if none.
fn nanmedian_1d(v: &[f64]) -> f64 {
    let k: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    if k.is_empty() { f64::NAN } else { np_median(&k) }
}

/// Output of `prepare_integrated_spectrum`.
pub struct PreparedIntegrated {
    pub m_flux: Vec<f64>,
    pub e_flux: Vec<f64>,
    pub s_flux: Vec<f64>,
    pub m_flux_sn: f64,
}

/// `prepare_integrated_spectrum(m_flux, e_flux, smooth_box)`.
pub fn prepare_integrated_spectrum(m: &[f64], e: &[f64], smooth_box: usize, log: &mut Vec<String>) -> PreparedIntegrated {
    let mut m_flux = m.to_vec();
    let mut e_flux = e.to_vec();
    let mm = nanmedian_1d(&m_flux);
    for x in m_flux.iter_mut().filter(|x| !x.is_finite()) {
        *x = mm;
    }
    let me = nanmedian_1d(&e_flux);
    for x in e_flux.iter_mut().filter(|x| !x.is_finite()) {
        *x = me;
    }
    for i in 0..m_flux.len() {
        if m_flux[i] < 0.0 {
            m_flux[i] = e_flux[i] / 1000000.0;
        }
    }
    let n = m_flux.len();
    let i0 = (0.25 * n as f64) as usize;
    let i1 = (0.35 * n as f64) as usize;
    let fm = nanmedian_1d(&m_flux[i0.min(n)..i1.min(n)]);
    let fe = nanmedian_1d(&e_flux[i0.min(n)..i1.min(n)]);
    let sn = fm / fe;
    let p = crate::npcompat::py_repr_f64;
    log.push(format!("# m_flux: {}, m_eflux: {} => {}", p(fm), p(fe), p(sn)));
    let s_flux = median_filter_rows(&m_flux, n, smooth_box);
    log.push(format!("# Number of spectral pixels : {n}"));
    PreparedIntegrated { m_flux, e_flux, s_flux, m_flux_sn: sn }
}

/// `np.std(a)` (ddof=0) over a contiguous array: pairwise mean, squared deviations, pairwise sum.
pub fn np_std(a: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean = np_sum(a) / n;
    let x: Vec<f64> = a.iter().map(|&v| (v - mean) * (v - mean)).collect();
    (np_sum(&x) / n).sqrt()
}
