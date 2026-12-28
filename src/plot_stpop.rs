//! `StPopSynt.plot_best(ssp, coeffs, sel, filename=None)` (pyFIT3D modelling/stellar.py, LVM-DAP 2.1.6): what it hands
//! to matplotlib, given the model `get_best_model_from_coeffs(ssp, coeffs)` already computed by the caller. Drawn with
//! kuva through `plot_spectra_ax::render_ax` (owner decision of 24 Dec 2026, feature `plots`).
//!
//! Replicated from the Python, in order:
//! - Nothing when `self.plot` is falsy (the model is not even computed).
//! - `chi_sq, _ = calc_chi_sq(raw_flux[sel], model[sel], raw_sigma_flux[sel], ssp.n_models + 1)`.
//! - Title `'$BEST \chi^2={:f}$ A$_V$={:f} z={:f} $\sigma=${:f}'` (best_AV, best_redshift, best_sigma).
//! - `xlim = [nanmin(wv[sel])*0.95, nanmax(wv[sel])*1.05]`: an empty selection raises the NumPy fmin ValueError
//!   whatever the plot mode; an all-NaN selection gives NaN limits.
//! - Lines: obs, model, `msk res` (wave and residual masked by `~sel`: masked samples are NaN in what matplotlib
//!   draws), `res`; alpha [0.3, 0.7, 1, 0.3], lw 1, seaborn colorblind, legend `loc=2`.
//! - `ylim=(ymin, ymax)` with `ymax = 1.15*max_flux`, `ymin = 0.75*min_flux` (no finite patch here, unlike plot_last).
//! - `plot == 1` draws interactively (`plt.cla()`, `plt.pause`): refused (Unsupported). `plot == 2` with a filename
//!   makes a `_figsize_default` figure saved at `_plot_dpi` = 300; non-finite limits raise matplotlib's
//!   `ValueError: Axis limits cannot be NaN or Inf` (xlim first). Any other truthy mode, or no filename, saves nothing.

use crate::fit3d_gas::calc_chi_sq;
use crate::plot_spectra_ax::{spectra_ax_spec, AxSpec, PerSpec, SpectraAxOpts};

/// `_figsize_default = (2*_latex_column_width, 2*_latex_column_width/_golden_mean)`.
pub fn figsize_default() -> (f64, f64) {
    let w = 240.0_f64 / 72.0;
    let golden = 0.5 * (1. + 5f64.powf(0.5));
    (2. * w, 2. * w / golden)
}

/// Python `'{:f}'.format(x)`.
pub fn pf(x: f64) -> String {
    if x.is_nan() { "nan".into() } else if x.is_infinite() { if x > 0. { "inf".into() } else { "-inf".into() } } else { format!("{x:.6}") }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BestFigure { pub filename: String, pub figsize: (f64, f64), pub dpi: f64, pub ax: AxSpec }

/// `np.nanmin`/`np.nanmax` of `x` (empty: the NumPy reduction ValueError; all NaN: NaN).
fn nan_min_max(x: &[f64]) -> Result<(f64, f64), String> {
    if x.is_empty() { return Err("ValueError: zero-size array to reduction operation fmin which has no identity".into()); }
    let f: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if f.is_empty() { return Ok((f64::NAN, f64::NAN)); }
    Ok((f.iter().copied().fold(f64::INFINITY, f64::min), f.iter().copied().fold(f64::NEG_INFINITY, f64::max)))
}

/// The figure `plot_best` saves, if any.
#[allow(clippy::too_many_arguments)]
pub fn plot_best_figure(plot: i64, filename: Option<&str>, wave: &[f64], flux: &[f64], sigma: &[f64], model: &[f64], sel: &[bool],
                        n_models: usize, best_av: f64, best_redshift: f64, best_sigma: f64, max_flux: f64, min_flux: f64)
                        -> Result<Option<BestFigure>, String> {
    if plot == 0 { return Ok(None); }
    let pick = |a: &[f64]| -> Vec<f64> { a.iter().zip(sel).filter(|t| *t.1).map(|t| *t.0).collect() };
    let (chi_sq, _) = calc_chi_sq(&pick(flux), &pick(model), &pick(sigma), n_models as i64 + 1);
    let title = format!("$BEST \\chi^2={}$ A$_V$={} z={} $\\sigma=${}", pf(chi_sq), pf(best_av), pf(best_redshift), pf(best_sigma));
    let (lo, hi) = nan_min_max(&pick(wave))?;
    let xlim = (lo * 0.95, hi * 1.05);
    let masked = |a: &[f64]| -> Vec<f64> { a.iter().zip(sel).map(|(&v, &s)| if s { v } else { f64::NAN }).collect() };
    let msk_wave = masked(wave);
    let msk_res = masked(&flux.iter().zip(model).map(|(f, m)| f - m).collect::<Vec<_>>());
    let res: Vec<f64> = flux.iter().zip(model).map(|(f, m)| f - m).collect();
    let ylim = (0.75 * min_flux, 1.15 * max_flux);
    if plot == 1 { return Err("Unsupported: interactive plot_best (plot == 1)".into()); }
    let Some(filename) = filename.filter(|_| plot == 2) else { return Ok(None) };
    let opts = SpectraAxOpts {
        title, labels_list: Some(["obs", "model", "msk res", "res"].map(String::from).to_vec()), color: PerSpec::None, cmap: None,
        ylim: Some(ylim), xlim: Some(xlim), alpha: PerSpec::List(vec![0.3, 0.7, 1.0, 0.3]), lw: PerSpec::List(vec![1.0; 4]),
    };
    let ax = spectra_ax_spec(&[wave.to_vec(), wave.to_vec(), msk_wave, wave.to_vec()], &[flux.to_vec(), model.to_vec(), msk_res, res], &opts)?;
    for (a, b) in [xlim, ylim] {
        if !a.is_finite() || !b.is_finite() { return Err("ValueError: Axis limits cannot be NaN or Inf".into()); }
    }
    Ok(Some(BestFigure { filename: filename.into(), figsize: figsize_default(), dpi: 300.0, ax }))
}

/// `StPopSynt.plot_last(model, sel, chi_sq, redshift, sigma, AV, filename=None)`: the figure it saves, if any, and
/// the patched `(max_flux, min_flux)` (the side effect, also replicated by `synthesis.rs::plot_last_check`).
///
/// Replicated: `wvm = raw_wave[sel]` and `xlim = (nanmin(wvm)*0.95, nanmax(wvm)*1.05)` before the `self.plot` test
/// (an empty selection raises whatever the mode); with `self.plot` truthy, the title
/// `'$\chi^2={:f}$ z={:f} $\sigma=${:f} A$_V$={:f}'`; lines obs, model, `msk res` (wave and `msk_flux - msk_model`
/// masked by `~sel`, NaN where masked), `res`, alpha [0.3, 0.7, 1, 0.3], lw [1, 2, 2, 1], seaborn colorblind,
/// legend `loc=2`; non-finite `max_flux` becomes 1000.0 and non-finite `min_flux` -10.0 (kept on `self`);
/// `ylim = (0.75*min_flux, 1.15*max_flux)`; `plot == 1` (interactive) refused; `plot == 2` with a filename saves a
/// `_figsize_default` figure at dpi 300 (non-finite xlim raises matplotlib's ValueError); otherwise nothing.
#[allow(clippy::too_many_arguments)]
pub fn plot_last_figure(plot: i64, filename: Option<&str>, wave: &[f64], flux: &[f64], model: &[f64], sel: &[bool], chi_sq: f64,
                        redshift: f64, sigma: f64, av: f64, max_flux: f64, min_flux: f64)
                        -> Result<(Option<BestFigure>, (f64, f64)), String> {
    let pick = |a: &[f64]| -> Vec<f64> { a.iter().zip(sel).filter(|t| *t.1).map(|t| *t.0).collect() };
    let (lo, hi) = nan_min_max(&pick(wave))?;
    let xlim = (lo * 0.95, hi * 1.05);
    if plot == 0 { return Ok((None, (max_flux, min_flux))); }
    let title = format!("$\\chi^2={}$ z={} $\\sigma=${} A$_V$={}", pf(chi_sq), pf(redshift), pf(sigma), pf(av));
    let masked = |a: &[f64]| -> Vec<f64> { a.iter().zip(sel).map(|(&v, &s)| if s { v } else { f64::NAN }).collect() };
    let msk_wave = masked(wave);
    let msk_res = masked(&flux.iter().zip(model).map(|(f, m)| f - m).collect::<Vec<_>>());
    let res: Vec<f64> = flux.iter().zip(model).map(|(f, m)| f - m).collect();
    let max_flux = if max_flux.is_finite() { max_flux } else { 1000.0 };
    let min_flux = if min_flux.is_finite() { min_flux } else { -10.0 };
    let ylim = (0.75 * min_flux, 1.15 * max_flux);
    if plot == 1 { return Err("Unsupported: interactive plot_last (plot == 1)".into()); }
    let Some(filename) = filename.filter(|_| plot == 2) else { return Ok((None, (max_flux, min_flux))) };
    let opts = SpectraAxOpts {
        title, labels_list: Some(["obs", "model", "msk res", "res"].map(String::from).to_vec()), color: PerSpec::None, cmap: None,
        ylim: Some(ylim), xlim: Some(xlim), alpha: PerSpec::List(vec![0.3, 0.7, 1.0, 0.3]), lw: PerSpec::List(vec![1.0, 2.0, 2.0, 1.0]),
    };
    let ax = spectra_ax_spec(&[wave.to_vec(), wave.to_vec(), msk_wave, wave.to_vec()], &[flux.to_vec(), model.to_vec(), msk_res, res], &opts)?;
    for (a, b) in [xlim, ylim] {
        if !a.is_finite() || !b.is_finite() { return Err("ValueError: Axis limits cannot be NaN or Inf".into()); }
    }
    Ok((Some(BestFigure { filename: filename.into(), figsize: figsize_default(), dpi: 300.0, ax }), (max_flux, min_flux)))
}
