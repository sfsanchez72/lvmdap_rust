//! `dap_tools.map_plot_DAP(tab_DAP, line, vmin=0, vmax=0, title=None, filename='junk', cmap='Spectral', fsize=5,
//! figs_dir='.', fig_type='png', gamma=1.0, sf=1.0, tab_pt=None, bin_size=1, include_nonpositive=False)` (LVM-DAP
//! 2.1.6) with its `scatter` helper class. [`map_figure`] returns what the routine hands to matplotlib; [`render`]
//! draws it with kuva (owner decision of 24 Dec 2026, feature `plots`).
//!
//! Replicated from the Python, in order:
//! - `X, Y, C` are the masked columns filled with NaN (the caller passes them so); `on_sky = isfinite(X) & isfinite(Y)`,
//!   `visible = on_sky & isfinite(C)`; title defaults to `line.replace('_', ' ')`.
//! - `vmin == vmax`: for `flux_*` columns without `include_nonpositive` also `C > 0`; no visible value prints
//!   `# Map skipped: no usable values for {line}` and returns; otherwise `_map_display_limits(C[visible])`
//!   (dap_misc). Then no visible value returns silently; `C = np.clip(C, vmin, vmax)`.
//! - Figure `fsize x fsize`; aspect `_sky_map_aspect(Y)` (adjustable box: limits unchanged).
//! - `_map_marker_diameter(ax, X[on_sky], Y[on_sky], bin_size, sf)` (dap_misc), including its `update_datalim` corners.
//! - The scatter of the visible points with `c = C[visible]`, the colormap and `PowerNorm(vmin, vmax, gamma)`; the
//!   `scatter` class sizes the markers to the diameter in data units (`size_data`), converted to points by the
//!   renderer (that conversion is matplotlib layout, not data: kuva gets the data-unit diameter).
//!   Face colours: matplotlib 3.11 `PowerNorm.__call__` (`(C - vmin) / (vmax - vmin)`, positive values raised to
//!   gamma) and `Colormap._get_rgba_and_mask` (`x * N`, `N -> N - 1`, truncation, under/over/bad) on the tabulated
//!   lookup table (mpl_cmaps: plasma and Spectral, the two the callers use).
//! - Limits: `update_datalim(on_sky)`, `autoscale_view()` (data limits of the finite values, `Locator.nonsingular`
//!   expander 0.05, margins 0.05 on the linear scale, `view_limits` nonsingular 1e-12/1e-13), then
//!   `set_xlim(xx[1], xx[0])` (RA increasing to the left).
//! - Labels `Ra [deg]`, `Dec [deg]`, colorbar label `title`; saved as `{figs_dir}/{filename}.{fig_type}`.
//! Refused: `tab_pt` (not used by any caller; its loop passes whole columns to `ax.text`), colormaps without a table,
//! `vmin > vmax` (PowerNorm raises at draw time).

use crate::dap_misc::{map_display_limits, map_marker_diameter};
use crate::local_candidates::_sky_map_aspect::_sky_map_aspect;
use crate::mpl_cmaps;

#[derive(Clone, Debug, PartialEq)]
pub struct MapFigure {
    pub filename: String,
    pub figsize: (f64, f64),
    pub aspect: f64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// `C[visible]` after the clip (the scatter array).
    pub c: Vec<f64>,
    pub rgba: Vec<[f64; 4]>,
    /// Marker diameter in data units (`scatter.size_data`).
    pub diameter: f64,
    pub vmin: f64,
    pub vmax: f64,
    pub gamma: f64,
    pub cmap: String,
    pub xlim: (f64, f64),
    pub ylim: (f64, f64),
    pub xlabel: String,
    pub ylabel: String,
    pub cbar_label: String,
}

/// What the call prints and the figure it saves, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct MapOutcome { pub printed: Vec<String>, pub fig: Option<MapFigure> }

/// `matplotlib.transforms._nonsingular`.
fn nonsingular(mut vmin: f64, mut vmax: f64, expander: f64, tiny: f64) -> (f64, f64) {
    if !vmin.is_finite() || !vmax.is_finite() { return (-expander, expander); }
    if vmax < vmin { std::mem::swap(&mut vmin, &mut vmax); }
    let maxabs = vmin.abs().max(vmax.abs());
    if maxabs < (1e6 / tiny) * f64::MIN_POSITIVE {
        vmin = -expander; vmax = expander;
    } else if vmax - vmin <= maxabs * tiny {
        if vmax == 0.0 && vmin == 0.0 { vmin = -expander; vmax = expander; } else { vmin -= expander * vmin.abs(); vmax += expander * vmax.abs(); }
    }
    (vmin, vmax)
}

/// `autoscale_view` for one linear axis with no sticky edges, margin 0.05, `autolimit_mode = 'data'`.
fn autoscale(values: &[f64]) -> (f64, f64) {
    let fin: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let (x0, x1) = if fin.is_empty() { (f64::NEG_INFINITY, f64::INFINITY) }
                   else { (fin.iter().copied().fold(f64::INFINITY, f64::min), fin.iter().copied().fold(f64::NEG_INFINITY, f64::max)) };
    let (x0, x1) = nonsingular(x0, x1, 0.05, 1e-15);
    let mut delta = (x1 - x0) * 0.05;
    if !delta.is_finite() { delta = 0.0; }
    nonsingular(x0 - delta, x1 + delta, 1e-12, 1e-13)
}

/// NumPy 2 `np.clip(x, lo, hi)` for float64 with finite bounds: `x` is kept on ties and NaN passes
/// (`clip(-0.0, 0.0, 1.0)` is -0.0, `clip(0.0, -0.0, 1.0)` is 0.0; checked on NumPy 2.4.6).
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let a = if x < lo { lo } else { x };
    if a > hi { hi } else { a }
}

/// matplotlib `PowerNorm(vmin, vmax, gamma)` then `Colormap` lookup.
fn colours(c: &[f64], vmin: f64, vmax: f64, gamma: f64, lut: &[[u64; 4]; 256]) -> Vec<[f64; 4]> {
    let n = mpl_cmaps::N as f64;
    c.iter().map(|&v| {
        let x = if vmin == vmax { 0.0 } else {
            let r = (v - vmin) / (vmax - vmin);
            if r > 0.0 { r.powf(gamma) } else { r }
        };
        let idx = if x.is_nan() { None } else {
            let mut xa = x * n;
            if xa == n { xa = n - 1.0; }
            if xa < 0.0 { Some(0) } else if xa >= n { Some(mpl_cmaps::N - 1) } else { Some(xa as usize) }
        };
        match idx { None => [0.0; 4], Some(i) => lut[i].map(f64::from_bits) }
    }).collect()
}

/// The figure of `map_plot_DAP`. `ra`, `dec`, `c` are the `ra`, `dec` and `line` columns (masked entries NaN).
#[allow(clippy::too_many_arguments)]
pub fn map_figure(ra: &[f64], dec: &[f64], c: &[f64], line: &str, vmin: f64, vmax: f64, title: Option<&str>, filename: &str,
                  cmap: &str, fsize: f64, figs_dir: &str, fig_type: &str, gamma: f64, sf: f64, bin_size: f64,
                  include_nonpositive: bool) -> Result<MapOutcome, String> {
    let n = ra.len();
    let on_sky: Vec<bool> = (0..n).map(|i| ra[i].is_finite() && dec[i].is_finite()).collect();
    let mut visible: Vec<bool> = (0..n).map(|i| on_sky[i] && c[i].is_finite()).collect();
    let title = title.map(String::from).unwrap_or_else(|| line.replace('_', " "));
    let (mut vmin, mut vmax) = (vmin, vmax);
    if vmin == vmax {
        if line.starts_with("flux_") && !include_nonpositive {
            for i in 0..n { visible[i] = visible[i] && c[i] > 0.0; }
        }
        if !visible.iter().any(|&v| v) {
            return Ok(MapOutcome { printed: vec![format!("# Map skipped: no usable values for {line}")], fig: None });
        }
        let cv: Vec<f64> = (0..n).filter(|&i| visible[i]).map(|i| c[i]).collect();
        (vmin, vmax) = map_display_limits(&cv).map_err(|e| format!("{e:?}"))?;
    }
    if !visible.iter().any(|&v| v) { return Ok(MapOutcome { printed: vec![], fig: None }); }
    if vmin > vmax { return Err("Unsupported: vmin > vmax (PowerNorm raises at draw time)".into()); }
    let lut = mpl_cmaps::lut(cmap).ok_or_else(|| format!("Unsupported: colormap {cmap:?} not tabulated"))?;
    // np.clip(C, vmin, vmax): NaN stays NaN
    let cc: Vec<f64> = c.iter().map(|&v| np_clip(v, vmin, vmax)).collect();
    let aspect = _sky_map_aspect(dec);
    let ra_s: Vec<f64> = (0..n).filter(|&i| on_sky[i]).map(|i| ra[i]).collect();
    let dec_s: Vec<f64> = (0..n).filter(|&i| on_sky[i]).map(|i| dec[i]).collect();
    let md = map_marker_diameter(&ra_s, &dec_s, bin_size, sf)?;
    let x: Vec<f64> = (0..n).filter(|&i| visible[i]).map(|i| ra[i]).collect();
    let y: Vec<f64> = (0..n).filter(|&i| visible[i]).map(|i| dec[i]).collect();
    let cvis: Vec<f64> = (0..n).filter(|&i| visible[i]).map(|i| cc[i]).collect();
    let rgba = colours(&cvis, vmin, vmax, gamma, lut);
    // data limits: marker corners, scatter offsets, on-sky points
    let (mut xs, mut ys) = (ra_s.clone(), dec_s.clone());
    if let Some([[a, b], [c2, d]]) = md.datalim { xs.extend([a, c2]); ys.extend([b, d]); }
    let (x0, x1) = autoscale(&xs);
    let ylim = autoscale(&ys);
    Ok(MapOutcome { printed: vec![], fig: Some(MapFigure {
        filename: format!("{figs_dir}/{filename}.{fig_type}"), figsize: (fsize, fsize), aspect, x, y, c: cvis, rgba,
        diameter: md.diameter, vmin, vmax, gamma, cmap: cmap.into(), xlim: (x1, x0), ylim,
        xlabel: "Ra [deg]".into(), ylabel: "Dec [deg]".into(), cbar_label: title,
    }) })
}

/// kuva SVG of a [`MapFigure`]: one coloured point per visible fibre (the per-point face colours), RA increasing to the
/// left through the reversed limits.
#[cfg(feature = "plots")]
pub fn render_kuva(f: &MapFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::scatter::ScatterPlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let hex = |c: &[f64; 4]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let pts: Vec<(f64, f64)> = f.x.iter().zip(&f.y).map(|(&a, &b)| (a, b)).collect();
    let plots = vec![Plot::Scatter(ScatterPlot::new().with_data(pts).with_colors(f.rgba.iter().map(hex)).with_size(4.0))];
    let layout = Layout::auto_from_plots(&plots).with_title(f.cbar_label.clone()).with_x_label(f.xlabel.clone())
        .with_y_label(f.ylabel.clone()).with_x_axis_min(f.xlim.1).with_x_axis_max(f.xlim.0)
        .with_y_axis_min(f.ylim.0).with_y_axis_max(f.ylim.1);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render(f: &MapFigure) -> String {
    crate::plot_dispatch!(render_kuva(f), render_rizzma(f))
}

/// Axes rectangle (left, bottom, width, height in figure fractions) of a Rizzma map figure. Rizzma 1.14.1 has only an
/// equal aspect, so matplotlib's `set_aspect(aspect, adjustable='box')` (anchor 'C') is emulated by shrinking the
/// 0.80 x 0.80 rectangle at (0.12, 0.12) to height/width = aspect * yrange / xrange, centred. `aspect` None is
/// matplotlib 'auto' (the full rectangle). With `_sky_map_aspect` = 1/cos(median Dec) the map has equal angular
/// scales on the sky; an equal aspect in degrees compresses RA by cos(Dec) (a factor of 2.9 at Dec -70).
#[cfg(feature = "rizzma")]
fn rizzma_map_box(figsize: (f64, f64), xlim: (f64, f64), ylim: (f64, f64), aspect: Option<f64>) -> (f64, f64, f64, f64) {
    let (l0, b0, s) = MAP_RECT;
    let (w, h) = (s * figsize.0, s * figsize.1);
    let (xs, ys) = ((xlim.1 - xlim.0).abs(), (ylim.1 - ylim.0).abs());
    let a = match aspect { Some(a) if a.is_finite() && a > 0.0 && xs > 0.0 && ys > 0.0 => a, _ => return (l0, b0, s, s) };
    let ratio = a * ys / xs;
    let (bw, bh) = if ratio > h / w { (h / ratio, h) } else { (w, w * ratio) };
    let (fw, fh) = (bw / figsize.0, bh / figsize.1);
    (l0 + (s - fw) / 2.0, b0 + (s - fh) / 2.0, fw, fh)
}

/// Left, bottom and side (figure fractions) of the largest map rectangle. 31 Dec 2026: margins for the 20 pt map
/// fonts (before: 0.12, 0.12, 0.80 with the 10 pt Rizzma default).
#[cfg(feature = "rizzma")]
const MAP_RECT: (f64, f64, f64) = (0.17, 0.12, 0.78);

/// Map fonts (owner decision of 2026-12-31): title, axis labels and tick labels at [`crate::plot_backend::map_fontsize`]
/// points (default 20; YAML key `map_fontsize`).
#[cfg(feature = "rizzma")]
fn set_map_fonts(figure: &mut rizzma::Figure) {
    let fs = crate::plot_backend::map_fontsize();
    let mut rc = figure.rcparams().clone();
    rc.font_size = fs;
    rc.axes_titlesize = fs;
    rc.axes_labelsize = fs;
    rc.xtick_labelsize = fs;
    rc.ytick_labelsize = fs;
    figure.set_rcparams(rc);
}

/// Marker diameter in points for a diameter in data (Dec) units inside the axes rectangle `bx` of [`rizzma_map_box`].
#[cfg(feature = "rizzma")]
fn rizzma_marker_points(diameter: f64, figsize: (f64, f64), ylim: (f64, f64), bx: (f64, f64, f64, f64)) -> f64 {
    let ys = (ylim.1 - ylim.0).abs();
    if !(diameter.is_finite() && ys > 0.0) { return 4.0; }
    diameter * bx.3 * figsize.1 * 72.0 / ys
}

/// The axis labels at the map font size (Rizzma does not take them from rcParams).
#[cfg(feature = "rizzma")]
fn set_map_axis_label_size(ax: &mut rizzma::figure::Axes) {
    use rizzma::axis::axis::{Axis, AxisSide};
    let fs = crate::plot_backend::map_fontsize();
    let x = std::mem::replace(ax.xaxis_mut(), Axis::new(AxisSide::Bottom)).with_axis_label_size(fs);
    *ax.xaxis_mut() = x;
    let y = std::mem::replace(ax.yaxis_mut(), Axis::new(AxisSide::Left)).with_axis_label_size(fs);
    *ax.yaxis_mut() = y;
}

/// Rizzma SVG of a [`MapFigure`].
#[cfg(feature = "rizzma")]
pub fn render_rizzma(f: &MapFigure) -> String {
    use rizzma::{core::color::Rgba, Figure};
    let hex = |c: &[f64; 4]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let colors: Vec<Rgba> = f.rgba.iter().map(|c| Rgba::from_hex(hex(c).as_str()).expect("hexadecimal colour")).collect();
    let mut figure = Figure::new(f.figsize.0, f.figsize.1);
    set_map_fonts(&mut figure);
    let bx = rizzma_map_box(f.figsize, f.xlim, f.ylim, Some(f.aspect));
    let ax = figure.add_axes(bx.0, bx.1, bx.2, bx.3);
    ax.set_title(f.cbar_label.as_str());
    ax.set_xlabel(f.xlabel.as_str());
    ax.set_ylabel(f.ylabel.as_str());
    set_map_axis_label_size(ax);
    ax.set_xlim(f.xlim.0, f.xlim.1);
    ax.set_ylim(f.ylim.0, f.ylim.1);
    // Binned frames: the marker covers the bin aperture (Python `_map_marker_diameter` with `size_data`).
    ax.scatter(&f.x, &f.y).set_sizes(vec![rizzma_marker_points(f.diameter, f.figsize, f.ylim, bx)]).set_facecolors(colors);
    crate::plot_backend::rizzma_svg(&figure)
}

/// NumPy `x ** gamma` for a float64 array and a Python float exponent (`fast_scalar_power`: 1, -1, 0, 0.5 and 2 are
/// copy, reciprocal, ones, sqrt and square; any other exponent is `np.power`).
fn np_scalar_pow(x: f64, gamma: f64) -> f64 {
    if gamma == 1.0 { x } else if gamma == -1.0 { 1.0 / x } else if gamma == 0.0 { 1.0 } else if gamma == 0.5 { x.sqrt() }
    else if gamma == 2.0 { x * x } else { x.powf(gamma) }
}

/// What `map_plot_DAP_rgb` hands to matplotlib.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbFigure {
    pub filename: String,
    pub figsize: (f64, f64),
    /// `_sky_map_aspect(Y)` when `equal`, else None (matplotlib 'auto').
    pub aspect: Option<f64>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// The scatter `color` rows (RGB in [0, 1]; alpha 1).
    pub colors: Vec<[f64; 3]>,
    pub diameter: f64,
    pub xlim: (f64, f64),
    pub ylim: (f64, f64),
    pub xlabel: String,
    pub ylabel: String,
    /// `(x, y)` in axes coordinates, text, colour name and fontsize of each channel title.
    pub texts: Vec<(f64, f64, String, String, f64)>,
}

/// Display-only scaling for the final BEST-line composite.
pub(crate) fn normalize_final_rgb(ra: &[f64], dec: &[f64], rgb: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, String> {
    if ra.len() != rgb.len() || dec.len() != rgb.len() {
        return Err("RGB flux and sky positions must have the same length".into());
    }
    let on_sky = |i: usize| ra[i].is_finite() && dec[i].is_finite();
    let mut high = [0.0; 3];
    for (channel, limit) in high.iter_mut().enumerate() {
        let values: Vec<f64> = rgb.iter().enumerate()
            .filter_map(|(i, row)| (on_sky(i) && row[channel].is_finite()).then_some(row[channel]))
            .collect();
        if !values.is_empty() {
            *limit = crate::dap_misc::np_percentile_linear(&values, &[99.0])
                .map_err(|err| format!("{err:?}"))?[0];
        }
    }
    Ok(rgb.iter().enumerate().map(|(i, row)| std::array::from_fn(|c| {
        let value = row[c];
        if !on_sky(i) || !value.is_finite() {
            f64::NAN
        } else if high[c].is_finite() && high[c] > 0.0 {
            (value / high[c]).clamp(0.0, 1.0)
        } else {
            0.0
        }
    })).collect())
}

/// `dap_tools.map_plot_DAP_rgb(tab_DAP, rgb_key, rgb_scale, vmin, vmax, titles, filename, fsize, figs_dir, fig_type,
/// gamma, sf, tab_pt=None, fs, equal, bin_size, include_nonpositive)`. `rgb` holds the three `rgb_key` columns
/// (masked entries NaN), one row per fibre. Replicated in order:
/// - `rgb = column_stack(...) * rgb_scale`; `visible = on_sky & any(isfinite(rgb), axis=1)`.
/// - `vmin == vmax` with `include_nonpositive` and a visible fibre: `_map_display_limits` of the finite visible
///   values, then `min(0.0, vmin)`, `max(0.0, vmax)`. Otherwise with `vmin == vmax`: `positive = isfinite & > 0 &
///   on_sky`; none prints `# RGB map skipped: no positive channel fluxes`; else `vmin, vmax = 0.0,
///   np.percentile(rgb[positive], 98)` and `visible = any(positive, axis=1)`.
/// - Non-finite limits, `vmax <= vmin` or no visible fibre print `# RGB map skipped: no usable flux dynamic range`.
/// - Non-finite channels become `vmin`; `colors = clip((rgb - vmin) / (vmax - vmin), 0, 1) ** gamma`.
/// - Figure `fsize x 0.95 fsize`; marker diameter, limits (with `invert_xaxis`) as in [`map_figure`]; the three
///   channel titles at `(.03, .97 - .075 j)` in tomato / forestgreen / steelblue, fontsize `fs * (fsize / 5)`.
/// Refused: `tab_pt`.
#[allow(clippy::too_many_arguments)]
pub fn rgb_figure(ra: &[f64], dec: &[f64], rgb: &[[f64; 3]], rgb_scale: [f64; 3], vmin: f64, vmax: f64, titles: &[String],
                  filename: &str, fsize: f64, figs_dir: &str, fig_type: &str, gamma: f64, sf: f64, fs: f64, equal: bool,
                  bin_size: f64, include_nonpositive: bool) -> Result<MapOutcome2, String> {
    let n = ra.len();
    let on_sky: Vec<bool> = (0..n).map(|i| ra[i].is_finite() && dec[i].is_finite()).collect();
    let rgb: Vec<[f64; 3]> = rgb.iter().map(|r| [r[0] * rgb_scale[0], r[1] * rgb_scale[1], r[2] * rgb_scale[2]]).collect();
    let mut visible: Vec<bool> = (0..n).map(|i| on_sky[i] && rgb[i].iter().any(|v| v.is_finite())).collect();
    let skip = |m: &str| Ok(MapOutcome2 { printed: vec![m.to_string()], fig: None });
    let (mut vmin, mut vmax) = (vmin, vmax);
    if vmin == vmax && include_nonpositive && visible.iter().any(|&v| v) {
        let fin: Vec<f64> = (0..n).filter(|&i| visible[i]).flat_map(|i| rgb[i]).filter(|v| v.is_finite()).collect();
        let (lo, hi) = map_display_limits(&fin).map_err(|e| format!("{e:?}"))?;
        vmin = if lo < 0.0 { lo } else { 0.0 };
        vmax = if hi > 0.0 { hi } else { 0.0 };
    } else if vmin == vmax {
        let pos = |i: usize, k: usize| rgb[i][k].is_finite() && rgb[i][k] > 0.0 && on_sky[i];
        let vals: Vec<f64> = (0..n).flat_map(|i| (0..3).filter(move |&k| pos(i, k)).map(move |k| (i, k))).map(|(i, k)| rgb[i][k]).collect();
        if vals.is_empty() { return skip("# RGB map skipped: no positive channel fluxes"); }
        vmin = 0.0;
        vmax = crate::dap_misc::np_percentile_linear(&vals, &[crate::plot_backend::map_percentiles().1]).map_err(|e| format!("{e:?}"))?[0];
        visible = (0..n).map(|i| (0..3).any(|k| pos(i, k))).collect();
    }
    if !(vmin.is_finite() && vmax.is_finite() && vmax > vmin && visible.iter().any(|&v| v)) {
        return skip("# RGB map skipped: no usable flux dynamic range");
    }
    let colors: Vec<[f64; 3]> = (0..n).filter(|&i| visible[i]).map(|i| rgb[i].map(|v| {
        let v = if v.is_finite() { v } else { vmin };
        np_scalar_pow(np_clip((v - vmin) / (vmax - vmin), 0.0, 1.0), gamma)
    })).collect();
    let aspect = if equal { Some(_sky_map_aspect(dec)) } else { None };
    let ra_s: Vec<f64> = (0..n).filter(|&i| on_sky[i]).map(|i| ra[i]).collect();
    let dec_s: Vec<f64> = (0..n).filter(|&i| on_sky[i]).map(|i| dec[i]).collect();
    let md = map_marker_diameter(&ra_s, &dec_s, bin_size, sf)?;
    let x: Vec<f64> = (0..n).filter(|&i| visible[i]).map(|i| ra[i]).collect();
    let y: Vec<f64> = (0..n).filter(|&i| visible[i]).map(|i| dec[i]).collect();
    let (mut xs, mut ys) = (ra_s, dec_s);
    if let Some([[a, b], [c2, d]]) = md.datalim { xs.extend([a, c2]); ys.extend([b, d]); }
    let (x0, x1) = autoscale(&xs);
    let ylim = autoscale(&ys);
    let texts = titles.iter().zip(["tomato", "forestgreen", "steelblue"]).enumerate()
        .map(|(j, (t, c))| (0.03, 0.97 - 0.075 * j as f64, t.clone(), c.to_string(), fs * (fsize / 5.0))).collect();
    Ok(MapOutcome2 { printed: vec![], fig: Some(RgbFigure {
        filename: format!("{figs_dir}/{filename}.{fig_type}"), figsize: (fsize, fsize * 0.95), aspect, x, y, colors,
        diameter: md.diameter, xlim: (x1, x0), ylim, xlabel: "Ra [deg]".into(), ylabel: "Dec [deg]".into(), texts,
    }) })
}

/// What `map_plot_DAP_rgb` prints and the figure it saves, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct MapOutcome2 { pub printed: Vec<String>, pub fig: Option<RgbFigure> }

/// kuva SVG of an [`RgbFigure`].
#[cfg(feature = "plots")]
pub fn render_rgb_kuva(f: &RgbFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::scatter::ScatterPlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let hex = |c: &[f64; 3]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let pts: Vec<(f64, f64)> = f.x.iter().zip(&f.y).map(|(&a, &b)| (a, b)).collect();
    let plots = vec![Plot::Scatter(ScatterPlot::new().with_data(pts).with_colors(f.colors.iter().map(hex)).with_size(4.0))];
    let title = f.texts.iter().map(|t| t.2.clone()).collect::<Vec<_>>().join(" / ");
    let layout = Layout::auto_from_plots(&plots).with_title(title).with_x_label(f.xlabel.clone()).with_y_label(f.ylabel.clone())
        .with_x_axis_min(f.xlim.1).with_x_axis_max(f.xlim.0).with_y_axis_min(f.ylim.0).with_y_axis_max(f.ylim.1);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render_rgb(f: &RgbFigure) -> String {
    crate::plot_dispatch!(render_rgb_kuva(f), render_rgb_rizzma(f))
}

/// Rizzma SVG of an [`RgbFigure`].
#[cfg(feature = "rizzma")]
pub fn render_rgb_rizzma(f: &RgbFigure) -> String {
    use rizzma::{core::color::Rgba, Figure};
    let hex = |c: &[f64; 3]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let colors: Vec<Rgba> = f.colors.iter().map(|c| Rgba::from_hex(hex(c).as_str()).expect("hexadecimal colour")).collect();
    let title = f.texts.iter().map(|t| t.2.clone()).collect::<Vec<_>>().join(" / ");
    let mut figure = Figure::new(f.figsize.0, f.figsize.1);
    set_map_fonts(&mut figure);
    let bx = rizzma_map_box(f.figsize, f.xlim, f.ylim, f.aspect);
    let ax = figure.add_axes(bx.0, bx.1, bx.2, bx.3);
    ax.set_title(title.as_str());
    ax.set_xlabel(f.xlabel.as_str());
    ax.set_ylabel(f.ylabel.as_str());
    set_map_axis_label_size(ax);
    ax.set_xlim(f.xlim.0, f.xlim.1);
    ax.set_ylim(f.ylim.0, f.ylim.1);
    // Binned frames: the marker covers the bin aperture (Python `_map_marker_diameter` with `size_data`).
    ax.scatter(&f.x, &f.y).set_sizes(vec![rizzma_marker_points(f.diameter, f.figsize, f.ylim, bx)]).set_facecolors(colors);
    crate::plot_backend::rizzma_svg(&figure)
}

/// What `dap_tools.plotty(line_dict, vmin, vmax, title, filename, size=30)` hands to matplotlib.
///
/// Replicated: `figure(figsize=(8, 8))`; `plt.scatter(ra_fib, dec_fib, c=line, s=size, vmin=vmin, vmax=vmax)` with the
/// default colormap (rcParams `image.cmap` = viridis) and a linear `Normalize` (None limits from `c.min()`/`c.max()`;
/// `vmin == vmax` maps every value to 0; under/over take the first/last colour); title, `Ra [deg]` / `Dec [deg]`
/// labels; `plt.colorbar()`, whose `_process_values` runs `norm.vmin, norm.vmax = _nonsingular(vmin, vmax,
/// expander=0.1)` on the shared norm before `plt.draw()` computes the face colours ([`colorbar_norm`]: each limit
/// that changes fires the norm callback, which re-enters `_process_values` on the intermediate state; equal limits
/// widen by 10%, and reversed limits (a, b) end as (b - 0.1|b|, a)), and whose axis limits are `norm.inverse([0, 1])` =
/// `(vmin, vmin + 1*(vmax - vmin))`; `xlim` reversed from the scatter autoscale (offsets only, 0.05 margins); aspect
/// 'equal' with adjustable 'box'; `plt.show()` (no-op under Agg); `savefig('figs/' + filename + '.png')`.
/// Refused: non-finite coordinates or colour values (scatter's `plotnonfinite=False` masking), empty input.
#[derive(Clone, Debug, PartialEq)]
pub struct PlottyFigure {
    pub path: String, pub figsize: (f64, f64), pub x: Vec<f64>, pub y: Vec<f64>, pub c: Vec<f64>, pub rgba: Vec<[f64; 4]>,
    pub size: f64, pub vmin: f64, pub vmax: f64, pub title: String, pub xlim: (f64, f64), pub ylim: (f64, f64),
    pub xlabel: String, pub ylabel: String, pub cbar_ylim: (f64, f64),
}

/// The norm limits after `Colorbar._process_values`: `norm.vmin, norm.vmax = _nonsingular(norm.vmin, norm.vmax,
/// expander=0.1)`, where the `Normalize.vmin`/`vmax` setters call `_changed()` only when the value changes, and the
/// callback (`Colorbar.update_normal` -> `_draw_all` -> `_process_values`) repeats the assignment on the state left
/// by the first setter.
fn colorbar_norm(vmin: f64, vmax: f64) -> (f64, f64) {
    fn process(st: &mut (f64, f64)) {
        let (n0, n1) = nonsingular(st.0, st.1, 0.1, 1e-15);
        if n0 != st.0 { st.0 = n0; process(st); }
        if n1 != st.1 { st.1 = n1; process(st); }
    }
    let mut st = (vmin, vmax);
    process(&mut st);
    st
}

/// The figure of `plotty`.
pub fn plotty_figure(ra: &[f64], dec: &[f64], line: &[f64], vmin: Option<f64>, vmax: Option<f64>, title: &str, filename: &str,
                     size: f64) -> Result<PlottyFigure, String> {
    if ra.is_empty() || ra.len() != dec.len() || ra.len() != line.len() { return Err("Unsupported: empty or ragged input".into()); }
    if ra.iter().chain(dec).chain(line).any(|v| !v.is_finite()) { return Err("Unsupported: non-finite values".into()); }
    let vmin = vmin.unwrap_or_else(|| line.iter().copied().fold(f64::INFINITY, f64::min));
    let vmax = vmax.unwrap_or_else(|| line.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let (vmin, vmax) = colorbar_norm(vmin, vmax);
    let rgba = colours(line, vmin, vmax, 1.0, &mpl_cmaps::VIRIDIS);
    let (x0, x1) = autoscale(ra);
    Ok(PlottyFigure {
        path: format!("figs/{filename}.png"), figsize: (8.0, 8.0), x: ra.to_vec(), y: dec.to_vec(), c: line.to_vec(), rgba, size, vmin,
        vmax, title: title.into(), xlim: (x1, x0), ylim: autoscale(dec), xlabel: "Ra [deg]".into(), ylabel: "Dec [deg]".into(),
        cbar_ylim: (vmin, vmin + 1.0 * (vmax - vmin)),
    })
}

/// kuva SVG of a [`PlottyFigure`].
#[cfg(feature = "plots")]
pub fn render_plotty_kuva(f: &PlottyFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::scatter::ScatterPlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let hex = |c: &[f64; 4]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let pts: Vec<(f64, f64)> = f.x.iter().zip(&f.y).map(|(&a, &b)| (a, b)).collect();
    let plots = vec![Plot::Scatter(ScatterPlot::new().with_data(pts).with_colors(f.rgba.iter().map(hex)).with_size(4.0))];
    let layout = Layout::auto_from_plots(&plots).with_title(f.title.clone()).with_x_label(f.xlabel.clone())
        .with_y_label(f.ylabel.clone()).with_x_axis_min(f.xlim.1).with_x_axis_max(f.xlim.0)
        .with_y_axis_min(f.ylim.0).with_y_axis_max(f.ylim.1);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render_plotty(f: &PlottyFigure) -> String {
    crate::plot_dispatch!(render_plotty_kuva(f), render_plotty_rizzma(f))
}

/// Rizzma SVG of a [`PlottyFigure`].
#[cfg(feature = "rizzma")]
pub fn render_plotty_rizzma(f: &PlottyFigure) -> String {
    use rizzma::{core::color::Rgba, Figure};
    let hex = |c: &[f64; 4]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let colors: Vec<Rgba> = f.rgba.iter().map(|c| Rgba::from_hex(hex(c).as_str()).expect("hexadecimal colour")).collect();
    let mut figure = Figure::new(f.figsize.0, f.figsize.1);
    let ax = figure.add_axes(0.12, 0.12, 0.80, 0.80);
    ax.set_title(f.title.as_str());
    ax.set_xlabel(f.xlabel.as_str());
    ax.set_ylabel(f.ylabel.as_str());
    ax.set_xlim(f.xlim.0, f.xlim.1);
    ax.set_ylim(f.ylim.0, f.ylim.1);
    ax.set_aspect_equal();
    // matplotlib `s` is the marker area in points squared; Rizzma takes the diameter in points.
    ax.scatter(&f.x, &f.y).set_sizes(vec![f.size.sqrt()]).set_facecolors(colors);
    crate::plot_backend::rizzma_svg(&figure)
}

#[cfg(all(test, feature = "rizzma"))]
mod rizzma_map_box_tests {
    use super::*;

    #[test]
    fn sky_aspect_makes_a_square_box_for_a_round_field() {
        // a field 0.46 deg in Dec and 0.46/cos(-71 deg) in RA is round on the sky
        let a = 1.0 / (-71.0f64).to_radians().cos();
        let bx = rizzma_map_box((8.0, 8.0), (10.0 + 0.46 * a, 10.0), (-71.23, -70.77), Some(a));
        assert!((bx.2 - bx.3).abs() < 1e-9, "{bx:?}");
        assert!((bx.0 - MAP_RECT.0).abs() < 1e-9 && (bx.1 - MAP_RECT.1).abs() < 1e-9);
        // 'auto' keeps the full rectangle
        assert_eq!(rizzma_map_box((8.0, 8.0), (1.0, 0.0), (0.0, 3.0), None), (MAP_RECT.0, MAP_RECT.1, MAP_RECT.2, MAP_RECT.2));
    }

    /// Draw a map from `LVMDAP_MAP_CSV` (ra,dec,value) into `LVMDAP_MAP_OUT` (binned, bin_size 19) as PNG and SVG.
    #[test]
    #[ignore]
    fn draw_map_from_csv() {
        let (Ok(csv), Ok(out)) = (std::env::var("LVMDAP_MAP_CSV"), std::env::var("LVMDAP_MAP_OUT")) else { return };
        let (mut ra, mut dec, mut c) = (vec![], vec![], vec![]);
        for l in std::fs::read_to_string(csv).unwrap().lines() {
            let v: Vec<f64> = l.split(',').map(|x| x.trim().parse().unwrap_or(f64::NAN)).collect();
            ra.push(v[0]); dec.push(v[1]); c.push(v[2]);
        }
        let o = map_figure(&ra, &dec, &c, "flux_Halpha_6562.85", 0.0, 0.0, None, "map_test", "plasma", 8.0, &out, "png",
                           0.3, 1.0, 19.0, false).unwrap();
        let f = o.fig.unwrap();
        crate::plot_backend::set_png(true);
        let svg = render_rizzma(&f);
        crate::plot_backend::write_figure(&f.filename, &svg).unwrap();
        std::fs::write(std::path::Path::new(&f.filename).with_extension("svg"), svg).unwrap();
    }
}
