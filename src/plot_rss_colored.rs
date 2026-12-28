//! `dap_tools.plot_rss_spectrum_colored`: the pinned function cannot draw. Its module never imports `Normalize` or
//! `LineCollection`, so every call that passes the argument checks and the percentile step stops with
//! `NameError: name 'Normalize' is not defined`, before any figure exists. This port replicates that outcome and
//! the exceptions raised before it, in order:
//! 1. `rss.ndim != 2`;
//! 2. `rss.shape[1] != wave.size`;
//! 3. an unknown `mean_method` (the nanmean/nanmedian spectrum itself only warns);
//! 4. `vmin, vmax = np.nanpercentile(rss[good], percentile)`:
//!    - percentiles outside [0, 100] (NaN included);
//!    - no finite pixel: `nanpercentile` returns the scalar `nanmean` of the empty array, and unpacking it fails;
//!    - a percentile sequence of length != 2.

/// The exception text of `plot_rss_spectrum_colored(wave, rss, percentile=..., mean_method=...)`. `rss_shape` is the
/// NumPy shape of `rss` (C order in `rss`), `wave_size` is `np.asarray(wave).size`.
pub fn plot_rss_spectrum_colored(wave_size: usize, rss_shape: &[usize], rss: &[f64], percentile: &[f64], mean_method: &str) -> String {
    if rss_shape.len() != 2 { return "ValueError: rss must have shape (n_spec, n_wave)".into(); }
    if rss_shape[1] != wave_size { return format!("ValueError: rss.shape[1]={}, wave.size={}", rss_shape[1], wave_size); }
    if mean_method != "mean" && mean_method != "median" { return "ValueError: mean_method must be 'mean' or 'median'".into(); }
    if !percentile.iter().all(|&q| { let x = q / 100.0; (0.0..=1.0).contains(&x) }) {
        return "ValueError: Percentiles must be in the range [0, 100]".into();
    }
    if !rss.iter().any(|v| v.is_finite()) { return "TypeError: cannot unpack non-iterable numpy.float64 object".into(); }
    match percentile.len() {
        2 => "NameError: name 'Normalize' is not defined".into(),
        n if n < 2 => format!("ValueError: not enough values to unpack (expected 2, got {n})"),
        _ => "ValueError: too many values to unpack (expected 2)".into(),
    }
}
