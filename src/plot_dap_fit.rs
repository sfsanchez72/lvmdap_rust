//! Rust 2021 port of `lvmdap/analysis/plotting.py::plot_dap_fit`
//! for kuva 0.6 with the SVG backend.
//!
//! The FITS-like containers and the small numerical helpers below are the
//! counterparts of the helpers used by the Python routine (`get_wave_from_header`,
//! `weighted_pdf`, `normalize_to_pdf`, `get_nth_moment`,
//! `get_nth_percentile`). If those have already been ported elsewhere in the
//! crate, replace the local definitions by the corresponding imports without
//! changing the calls in `plot_dap_fit`.

use std::collections::HashMap;
use std::sync::Arc;

use kuva::plot::colormap::ColorMap;
use kuva::backend::svg::SvgBackend;
use kuva::plot::heatmap::Heatmap;
use kuva::plot::line::LinePlot;
use kuva::render::layout::{Layout, TickFormat};
use kuva::plot::annotations::ShadedRegion;
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;

const FIG_W: f64 = 2200.0; // 22 in at 100 dpi
const FIG_H: f64 = 900.0;  // 9 in at 100 dpi
const GRID_N: usize = 10;

#[derive(Clone, Debug)]
pub enum HeaderValue {
    Str(String),
    I64(i64),
    F64(f64),
}

#[derive(Clone, Debug, Default)]
pub struct Header(pub HashMap<String, HeaderValue>);

impl Header {
    pub fn insert_str(&mut self, k: impl Into<String>, v: impl Into<String>) {
        self.0.insert(k.into(), HeaderValue::Str(v.into()));
    }
    pub fn insert_i64(&mut self, k: impl Into<String>, v: i64) {
        self.0.insert(k.into(), HeaderValue::I64(v));
    }
    pub fn insert_f64(&mut self, k: impl Into<String>, v: f64) {
        self.0.insert(k.into(), HeaderValue::F64(v));
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        match self.0.get(key)? {
            HeaderValue::F64(v) => Some(*v),
            HeaderValue::I64(v) => Some(*v as f64),
            HeaderValue::Str(_) => None,
        }
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        match self.0.get(key)? {
            HeaderValue::I64(v) => Some(*v),
            HeaderValue::F64(v) => Some(*v as i64),
            HeaderValue::Str(_) => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.0.get(key)? {
            HeaderValue::Str(v) => Some(v.as_str()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Data {
    /// One-dimensional array.
    D1(Vec<f64>),
    /// Two-dimensional array, `data[row][column]`.
    D2(Vec<Vec<f64>>),
    /// Three-dimensional array, `data[a][b][c]`.
    D3(Vec<Vec<Vec<f64>>>),
}

#[derive(Clone, Debug)]
pub struct ImageHDU {
    pub header: Header,
    pub data: Data,
}

/// A single rendered diagonal panel.
#[derive(Clone, Debug)]
struct DiagData {
    scale: Vec<f64>,
    pdf_norm: Vec<f64>,
    mean: f64,
    p16: f64,
    p84: f64,
    true_value: Option<f64>,
}

/// A single rendered lower-triangle heat-map panel.
#[derive(Clone, Debug)]
struct HeatCell {
    wpdf: Vec<Vec<f64>>,
    x_scale: Vec<f64>,
    y_scale: Vec<f64>,
    x_key: String,
    y_key: String,
}

fn get_wave_from_header(header: &Header) -> Result<Vec<f64>, String> {
    use crate::pyfits::{get_wave_from_header, Header as FitsHeader, Value, Wave};

    let mut fits_header = FitsHeader::default();
    for key in ["NAXIS1", "CRVAL1", "CDELT1", "CRPIX1"] {
        let value = match header.0.get(key) {
            Some(HeaderValue::I64(value)) => Value::Int(*value),
            Some(HeaderValue::F64(value)) => Value::Float(*value),
            _ => return Err(format!("Missing numeric spectral WCS keyword {key}")),
        };
        fits_header.setitem(key, value).map_err(|err| format!("{err:?}"))?;
    }
    match get_wave_from_header(&fits_header, None).map_err(|err| format!("{err:?}"))? {
        Wave::Int(values) => Ok(values.into_iter().map(|v| v as f64).collect()),
        Wave::Float(values) => Ok(values),
    }
}

fn spectral_row(
    data: &Data,
    row: usize,
    rss_voxel: Option<usize>,
) -> Result<Vec<f64>, String> {
    match (data, rss_voxel) {
        (Data::D2(rows), None) => rows
            .get(row)
            .cloned()
            .ok_or_else(|| format!("spectral data has no row {row}")),
        (Data::D3(rows), Some(voxel)) => rows
            .get(row)
            .and_then(|r| r.get(voxel))
            .cloned()
            .ok_or_else(|| format!("spectral data has no row {row}, voxel {voxel}")),
        _ => Err("spectral data dimensionality does not match rss_voxel".to_string()),
    }
}

fn weighted_pdf(
    stellar_param: &[ImageHDU],
    ihdu: usize,
    coeffs: &[f64],
) -> Result<(Vec<Vec<f64>>, Vec<f64>, Vec<f64>), String> {
    let hdu = stellar_param
        .get(ihdu)
        .ok_or_else(|| format!("stellar_param has no HDU {ihdu}"))?;

    let cube = match &hdu.data {
        Data::D3(v) => v,
        _ => {
            return Err(format!(
                "stellar_param[{ihdu}] must be a 3-D (cluster, y, x) array"
            ))
        }
    };

    if cube.is_empty() {
        return Err(format!("stellar_param[{ihdu}] has no clusters"));
    }

    let ny = cube[0].len();
    let nx = cube[0].first().map(|r| r.len()).unwrap_or(0);
    if ny == 0 || nx == 0 {
        return Err(format!("stellar_param[{ihdu}] has an empty parameter grid"));
    }

    if coeffs.len() != cube.len()
        || cube.iter().any(|map| map.len() != ny || map.iter().any(|row| row.len() != nx))
    {
        return Err("weighted_pdf: coefficients or cluster-grid dimensions disagree".into());
    }
    let h = &hdu.header;
    let coordinate = |key| h.get_f64(key).ok_or_else(|| format!("Missing PDF coordinate {key}"));
    let data: Vec<f64> = cube.iter().flatten().flatten().copied().collect();
    let (wpdf, x_scale, y_scale) = crate::analysis_stats::weighted_pdf(
        &data, [nx, ny, cube.len()],
        [coordinate("CRVAL1")?, coordinate("CRVAL2")?],
        [coordinate("CDELT1")?, coordinate("CDELT2")?], coeffs,
    );
    Ok((wpdf.chunks_exact(nx).map(<[f64]>::to_vec).collect(), x_scale, y_scale))
}

fn diagonal_statistics(pdf: &[f64], support: &[f64], true_value: Option<f64>) -> DiagData {
    use crate::analysis_stats::{get_nth_moment, get_nth_percentile, normalize_to_pdf};
    let normalized = normalize_to_pdf(pdf, support).unwrap_or_else(|| vec![f64::NAN; pdf.len()]);
    let max = normalized.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let pdf_norm = normalized.iter().map(|v| v / max).collect();
    let mean = get_nth_moment(support, &normalized, 1, None).unwrap_or(f64::NAN);
    let percentile = |percent| {
        get_nth_percentile(support, &normalized, &[percent])
            .map_or(f64::NAN, |bounds| bounds[0])
    };
    DiagData {
        scale: support.to_vec(), pdf_norm, mean,
        p16: percentile(16.0), p84: percentile(84.0), true_value,
    }
}

fn diag_from_x(
    wpdf: &[Vec<f64>],
    x_scale: &[f64],
    cdelt2: f64,
    true_value: Option<f64>,
) -> DiagData {
    let nx = x_scale.len();
    let mut mpdf = vec![0.0_f64; nx];
    for row in wpdf {
        for (x, v) in row.iter().enumerate().take(nx) {
            mpdf[x] += *v * cdelt2;
        }
    }

    diagonal_statistics(&mpdf, x_scale, true_value)
}

fn diag_from_y(
    wpdf: &[Vec<f64>],
    y_scale: &[f64],
    cdelt1: f64,
    true_value: Option<f64>,
) -> DiagData {
    let ny = y_scale.len();
    let mut mpdf = vec![0.0_f64; ny];
    for (y, row) in wpdf.iter().enumerate().take(ny) {
        mpdf[y] = row.iter().map(|v| v * cdelt1).sum();
    }

    diagonal_statistics(&mpdf, y_scale, true_value)
}

fn min_max(vals: &[f64]) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        Some((lo, hi))
    } else {
        None
    }
}

fn autoscale_range<I>(vals: I) -> Option<(f64, f64)>
where
    I: Iterator<Item = f64>,
{
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }
    let span = hi - lo;
    let pad = if span > 0.0 {
        0.05 * span
    } else if lo == 0.0 {
        0.05
    } else {
        0.05 * lo.abs()
    };
    Some((lo - pad, hi + pad))
}

// Keep Kuva's pixel transforms increasing in data space. A sign flip
// implements an inverted physical axis and the formatter restores its units.
fn display_range((lo, hi): (f64, f64), inverted: bool) -> (f64, f64) {
    if inverted { (-hi, -lo) } else { (lo, hi) }
}

fn inverted_tick_format() -> TickFormat {
    TickFormat::Custom(Arc::new(|v| TickFormat::Auto.format(if v == 0.0 { 0.0 } else { -v })))
}

fn mesh_edges(scale: &[f64]) -> (f64, f64) {
    let first = scale[0];
    let last = scale[scale.len() - 1];
    let half_step = scale.get(1).map_or(0.0, |next| (next - first).abs() / 2.0);
    (first.min(last) - half_step, first.max(last) + half_step)
}

/// Matplotlib's default `step(..., where="pre")`: the value y[i] applies on
/// (x[i-1], x[i]], i.e. the jump is drawn at x[i-1].
fn step_pre_data(x: &[f64], y: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len().min(y.len());
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(2 * n);
    out.push((x[0], y[0]));
    for i in 1..n {
        out.push((x[i - 1], y[i]));
        out.push((x[i], y[i]));
    }
    out
}

fn layout_for(
    title: &str,
    x_label: &str,
    y_label: &str,
    width: f64,
    height: f64,
    x_range: Option<(f64, f64)>,
    y_range: Option<(f64, f64)>,
    hide_x_ticks: bool,
    hide_y_ticks: bool,
) -> Layout {
    let mut layout = Layout::new(x_range.unwrap_or((0.0, 1.0)), y_range.unwrap_or((0.0, 1.0)))
        .with_title(title).with_x_label(x_label).with_y_label(y_label)
        .with_width(width).with_height(height).with_show_grid(false);
    if let Some((lo, hi)) = x_range {
        layout = layout.with_x_axis_min(lo).with_x_axis_max(hi);
    }
    if let Some((lo, hi)) = y_range {
        layout = layout.with_y_axis_min(lo).with_y_axis_max(hi);
    }
    layout.suppress_x_ticks = hide_x_ticks;
    layout.suppress_y_ticks = hide_y_ticks;
    layout
}

fn line_segment(x1: f64, y1: f64, x2: f64, y2: f64, color: &str, width: f64) -> Plot {
    Plot::Line(
        LinePlot::new()
            .with_data(vec![(x1, y1), (x2, y2)])
            .with_color(color)
            .with_stroke_width(width),
    )
}

fn label_for(labels: &HashMap<String, String>, key: &str) -> Result<String, String> {
    labels
        .get(key)
        .cloned()
        .ok_or_else(|| format!("no plotting label for parameter key {key:?}"))
}

fn svg_inner(svg: &str) -> &str {
    let start = match svg.find("<svg") {
        Some(i) => match svg[i..].find('>') {
            Some(j) => i + j + 1,
            None => 0,
        },
        None => 0,
    };
    let end = svg.rfind("</svg>").unwrap_or(svg.len());
    if start <= end {
        &svg[start..end]
    } else {
        svg
    }
}

/// Prefix clipPath/gradient IDs because several kuva renderings are embedded
/// in one outer SVG.
fn prefixed_inner(svg: &str, prefix: &str) -> String {
    let s = svg_inner(svg).to_string();
    let s = s.replace("id=\"", &format!("id=\"{prefix}_"));
    let s = s.replace("url(#", &format!("url(#{prefix}_"));
    let s = s.replace("href=\"#", &format!("href=\"#{prefix}_"));
    s
}

fn embed_panel(
    svg: &str,
    prefix: &str,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> String {
    let inner = prefixed_inner(svg, prefix);
    format!(
        "<svg x=\"{x:.3}\" y=\"{y:.3}\" width=\"{width:.3}\" height=\"{height:.3}\" \
         viewBox=\"0 0 {width:.3} {height:.3}\" preserveAspectRatio=\"none\">\
         {inner}</svg>"
    )
}

#[cfg(feature = "rizzma")]
fn rizzma_rgba(color: &str) -> rizzma::core::color::Rgba {
    use rizzma::core::color::Rgba;

    let hex = match color {
        "red" => "#ff0000",
        "black" => "#000000",
        "white" => "#ffffff",
        "blue" => "#0000ff",
        "green" => "#008000",
        "yellow" => "#ffff00",
        "cyan" => "#00ffff",
        "magenta" => "#ff00ff",
        "orange" => "#ffa500",
        "purple" => "#800080",
        "gray" | "grey" => "#808080",
        other => other,
    };
    Rgba::from_hex(hex).expect("valid hexadecimal color")
}

#[cfg(feature = "rizzma")]
fn rizzma_rgba_alpha(color: &str, alpha: f64) -> rizzma::core::color::Rgba {
    let mut rgba = rizzma_rgba(color);
    rgba.a = alpha;
    rgba
}

/// Reproduces `plot_dap_fit(...)`.
///
/// Returns the complete SVG document. Original Python returned
/// `(fig, ax0, axs)`; kuva 0.6 has no mutable artist/axes handles, so the SVG
/// string is the closest equivalent.
pub fn plot_dap_fit_kuva(
    spec_hdu: &ImageHDU,
    weights: &[f64],
    stellar_param: &[ImageHDU],
    labels: &HashMap<String, String>,
    cmap: ColorMap,
    color: &str,
    true_param: Option<&[f64]>,
    rss_voxel: Option<usize>,
) -> Result<String, String> {
    let npars = labels.len();
    if npars < 2 || npars >= GRID_N {
        return Err(format!(
            "plot_dap_fit requires 2 <= npars < {GRID_N}, got {npars}"
        ));
    }
    if stellar_param.is_empty() {
        return Err("stellar_param is empty".to_string());
    }
    if true_param.is_some_and(|params| params.len() < npars) {
        return Err("true_param is shorter than the parameter labels".to_string());
    }

    // ---------------------------------------------------------------------
    // Spectral panel
    // ---------------------------------------------------------------------
    let wavelength = get_wave_from_header(&spec_hdu.header)?;
    let observed = spectral_row(&spec_hdu.data, 0, rss_voxel)?;
    let model = spectral_row(&spec_hdu.data, 2, rss_voxel)?;

    if wavelength.len() != observed.len() || wavelength.len() != model.len() {
        return Err(format!(
            "wavelength/spectrum length mismatch: {}, {}, {}",
            wavelength.len(),
            observed.len(),
            model.len()
        ));
    }

    let x_range = autoscale_range(wavelength.iter().copied());
    let y_range = autoscale_range(observed.iter().chain(model.iter()).copied());

    let spec_plots = vec![
        Plot::Line(
            LinePlot::new()
                .with_data(step_pre_data(&wavelength, &observed))
                .with_color("red")
                .with_stroke_width(1.0),
        ),
        Plot::Line(
            LinePlot::new()
                .with_data(step_pre_data(&wavelength, &model))
                .with_color(color)
                .with_stroke_width(1.0),
        ),
    ];

    let left_cols = GRID_N - npars;
    let left_w = FIG_W * (left_cols as f64) / (GRID_N as f64);

    let spec_layout = layout_for(
        "",
        "λ (Å)",
        "f_λ",
        left_w,
        FIG_H,
        x_range,
        y_range,
        false,
        false,
    );
    let spec_svg = SvgBackend.render_scene(&render_multiple(spec_plots, spec_layout));

    let mut embedded = Vec::new();
    let mut panel_index = 0usize;
    embedded.push(embed_panel(
        &spec_svg,
        &format!("p{panel_index}"),
        0.0,
        0.0,
        left_w,
        FIG_H,
    ));
    panel_index += 1;

    // ---------------------------------------------------------------------
    // Stellar-parameter triangle
    // ---------------------------------------------------------------------
    let nproj = stellar_param.len().saturating_sub(1);

    let mut pairs = Vec::new();
    for i in 0..npars {
        for j in (i + 1)..npars {
            pairs.push((i, j));
        }
    }

    let mut diags: Vec<Option<DiagData>> = (0..npars).map(|_| None).collect();
    let mut heat: Vec<Option<HeatCell>> = (0..npars * npars).map(|_| None).collect();
    let mut column_ranges = vec![None; npars];

    for ((i, j), ihdu) in pairs.into_iter().zip(1..=nproj) {
        let coeffs: &[f64] = if let Some(voxel) = rss_voxel {
            let ncluster = stellar_param[0]
                .header
                .get_i64("NCLUSTER")
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "stellar_param[0] header has invalid NCLUSTER".to_string())?;
            let a = ncluster
                .checked_mul(voxel)
                .ok_or_else(|| "rss_voxel * NCLUSTER overflow".to_string())?;
            let b = a
                .checked_add(ncluster)
                .ok_or_else(|| "rss_voxel * NCLUSTER overflow".to_string())?;
            weights.get(a..b).ok_or_else(|| {
                format!(
                    "weights slice [{a}:{b}] is outside weights (len {})",
                    weights.len()
                )
            })?
        } else {
            weights
        };

        let (wpdf, x_scale, y_scale) = weighted_pdf(stellar_param, ihdu, coeffs)?;

        let hdr = &stellar_param[ihdu].header;
        let cdelt1 = hdr
            .get_f64("CDELT1")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CDELT1"))?;
        let cdelt2 = hdr
            .get_f64("CDELT2")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CDELT2"))?;
        let x_name = hdr
            .get_str("CTYPE1")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CTYPE1"))?
            .to_string();
        let y_name = hdr
            .get_str("CTYPE2")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CTYPE2"))?
            .to_string();

        // Present in the Python routine; intentionally unused there as well.
        let _mask_x: Vec<bool> = (0..x_scale.len())
            .map(|x| {
                (0..wpdf.len()).any(|y| {
                    let v = wpdf.get(y).and_then(|r| r.get(x)).copied().unwrap_or(0.0);
                    !(v.abs() <= 1e-8)
                })
            })
            .collect();
        let _mask_y: Vec<bool> = (0..y_scale.len())
            .map(|y| {
                wpdf.get(y)
                    .map(|r| r.iter().any(|v| !(v.abs() <= 1e-8)))
                    .unwrap_or(false)
            })
            .collect();

        // Diagonal for parameter i, if it has not been constructed yet.
        if diags[i].is_none() {
            let tv = true_param.and_then(|p| p.get(i).copied());
            diags[i] = Some(diag_from_x(&wpdf, &x_scale, cdelt2, tv));
        }

        // Diagonal for parameter j, if it has not been constructed yet.
        if diags[j].is_none() {
            let tv = true_param.and_then(|p| p.get(j).copied());
            diags[j] = Some(diag_from_y(&wpdf, &y_scale, cdelt1, tv));
        }

        // set_xlim applies to every axis sharing the column. In projection
        // order, the last call in a column determines its shared limits.
        column_ranges[i] = min_max(&x_scale);
        // Lower-triangle panel: row = j, column = i.
        heat[j * npars + i] = Some(HeatCell {
            wpdf,
            x_scale,
            y_scale,
            x_key: x_name,
            y_key: y_name,
        });
    }

    // Right part of the 10-column GridSpec: every matrix column is 1/10 of
    // the figure width, independently of npars.
    let matrix_cell_w = FIG_W / (GRID_N as f64);
    let matrix_cell_h = FIG_H / (npars as f64);

    for row in 0..npars {
        for col in 0..npars {
            // triu(..., k=1) hidden.
            if col > row {
                continue;
            }

            let cell_x = left_w + (col as f64) * matrix_cell_w;
            let cell_y = (row as f64) * matrix_cell_h;

            if row == col {
                // ---------------------------------------------------------
                // Diagonal marginal PDF panel
                // ---------------------------------------------------------
                let Some(diag) = diags[row].as_ref() else {
                    continue;
                };

                let (y0, y1) = autoscale_range(diag.pdf_norm.iter().copied())
                    .unwrap_or((-0.05, 1.05));
                let x_inverted = col < 2;
                let x_sign = if x_inverted { -1.0 } else { 1.0 };
                let xr = column_ranges[col].or_else(|| {
                    autoscale_range(diag.scale.iter().copied().chain([
                        diag.mean, diag.p16, diag.p84,
                    ]).chain(diag.true_value))
                }).unwrap_or((0.0, 1.0));
                let xr = display_range(xr, x_inverted);
                let pdf_data: Vec<(f64, f64)> = diag
                    .scale
                    .iter()
                    .map(|x| x * x_sign)
                    .zip(diag.pdf_norm.iter().copied())
                    .collect();

                let mut plots = Vec::new();

                // PDF curve.
                plots.push(Plot::Line(
                    LinePlot::new()
                        .with_data(pdf_data)
                        .with_color(color)
                        .with_stroke_width(1.5),
                ));

                if diag.mean.is_finite() {
                    let mean = diag.mean * x_sign;
                    plots.push(line_segment(mean, y0, mean, y1, color, 1.5));
                }
                if let Some(t) = diag.true_value {
                    let t = t * x_sign;
                    plots.push(line_segment(t, y0, t, y1, "red", 1.5));
                }

                let mut layout = layout_for(
                    "", "", "", matrix_cell_w, matrix_cell_h, Some(xr), Some((y0, y1)),
                    false, true,
                );
                if x_inverted {
                    layout.x_tick_format = inverted_tick_format();
                }
                let (p16, p84) = (diag.p16 * x_sign, diag.p84 * x_sign);
                if p16.is_finite() && p84.is_finite() {
                    layout = layout.with_shaded_region(
                        ShadedRegion::vertical(p16.min(p84), p16.max(p84))
                            .with_color(color)
                            .with_opacity(0.5),
                    );
                }

                let svg = SvgBackend.render_scene(&render_multiple(plots, layout));
                embedded.push(embed_panel(
                    &svg,
                    &format!("p{panel_index}"),
                    cell_x,
                    cell_y,
                    matrix_cell_w,
                    matrix_cell_h,
                ));
                panel_index += 1;
            } else if row > col {
                // ---------------------------------------------------------
                // Lower-triangle pcolormesh panel
                // ---------------------------------------------------------
                let Some(cell) = heat[row * npars + col].as_ref() else {
                    continue;
                };

                let x_base = column_ranges[col].unwrap_or((0.0, 1.0));
                let y_base = min_max(&cell.y_scale).unwrap_or((0.0, 1.0));
                let x_inverted = col < 2;
                let y_inverted = row == 1 && col == 0;
                let x_sign = if x_inverted { -1.0 } else { 1.0 };
                let y_sign = if y_inverted { -1.0 } else { 1.0 };
                let xr = display_range(x_base, x_inverted);
                let yr = display_range(y_base, y_inverted);

                let mut heat_data = cell.wpdf.clone();
                if cell.y_scale[0] * y_sign > cell.y_scale[cell.y_scale.len() - 1] * y_sign {
                    heat_data.reverse();
                }
                if cell.x_scale[0] * x_sign > cell.x_scale[cell.x_scale.len() - 1] * x_sign {
                    for row in &mut heat_data {
                        row.reverse();
                    }
                }

                // pcolormesh(shading="auto") treats support values as
                // centers. The explicit axis limits clip the outer cells.
                let x_edges = display_range(mesh_edges(&cell.x_scale), x_inverted);
                let y_edges = display_range(mesh_edges(&cell.y_scale), y_inverted);
                let heatmap = Heatmap::new()
                    .with_data(heat_data)
                    .with_color_map(cmap.clone())
                    .with_cell_size(1.0)
                    .with_x_range(x_edges.0, x_edges.1)
                    .with_y_range(y_edges.0, y_edges.1);

                let mut plots = vec![Plot::Heatmap(heatmap)];

                if let Some(tp) = true_param {
                    // Order in the Python routine: axhline first, then axvline.
                    if let Some(&ty) = tp.get(row) {
                        plots.push(line_segment(
                            xr.0,
                            ty * y_sign,
                            xr.1,
                            ty * y_sign,
                            "red",
                            1.5,
                        ));
                    }
                    if let Some(&tx) = tp.get(col) {
                        plots.push(line_segment(
                            tx * x_sign,
                            yr.0,
                            tx * x_sign,
                            yr.1,
                            "red",
                            1.5,
                        ));
                    }
                }

                let x_label = if row == npars - 1 {
                    label_for(labels, &cell.x_key)?
                } else {
                    String::new()
                };

                let y_label = if col == 0 {
                    label_for(labels, &cell.y_key)?
                } else {
                    String::new()
                };

                // sharex reuses the physical limits and ticker. The
                // reference leaves x tick labels visible in every panel.
                let mut layout = layout_for(
                    "", &x_label, &y_label, matrix_cell_w, matrix_cell_h,
                    Some(xr), Some(yr), false, col != 0,
                );
                if x_inverted {
                    layout.x_tick_format = inverted_tick_format();
                }
                if y_inverted {
                    layout.y_tick_format = inverted_tick_format();
                }

                let svg = SvgBackend.render_scene(&render_multiple(plots, layout));
                embedded.push(embed_panel(
                    &svg,
                    &format!("p{panel_index}"),
                    cell_x,
                    cell_y,
                    matrix_cell_w,
                    matrix_cell_h,
                ));
                panel_index += 1;
            }
        }
    }

    let body = embedded.join("\n");
    Ok(format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{FIG_W:.0}\" height=\"{FIG_H:.0}\" \
         viewBox=\"0 0 {FIG_W:.0} {FIG_H:.0}\">\n\
         <rect x=\"0\" y=\"0\" width=\"{FIG_W:.0}\" height=\"{FIG_H:.0}\" fill=\"white\"/>\n\
         {body}\n\
         </svg>"
    ))
}

pub fn plot_dap_fit(
    spec_hdu: &ImageHDU,
    weights: &[f64],
    stellar_param: &[ImageHDU],
    labels: &HashMap<String, String>,
    cmap: ColorMap,
    color: &str,
    true_param: Option<&[f64]>,
    rss_voxel: Option<usize>,
) -> Result<String, String> {
    crate::plot_dispatch!(plot_dap_fit_kuva(spec_hdu, weights, stellar_param, labels, cmap, color, true_param, rss_voxel), plot_dap_fit_rizzma(spec_hdu, weights, stellar_param, labels, cmap, color, true_param, rss_voxel))
}

/// Rizzma twin of `plot_dap_fit`.
#[cfg(feature = "rizzma")]
pub fn plot_dap_fit_rizzma(
    spec_hdu: &ImageHDU,
    weights: &[f64],
    stellar_param: &[ImageHDU],
    labels: &HashMap<String, String>,
    cmap: kuva::plot::colormap::ColorMap,
    color: &str,
    true_param: Option<&[f64]>,
    rss_voxel: Option<usize>,
) -> Result<String, String> {
    use rizzma::{axis::ticker::FuncFormatter, Figure};

    // NOTE(rizzma): Rizzma exposes colormaps by name, but the available API
    // does not map Kuva's `ColorMap` type to a Rizzma colormap name.
    let _ = cmap;

    let npars = labels.len();
    if npars < 2 || npars >= GRID_N {
        return Err(format!(
            "plot_dap_fit requires 2 <= npars < {GRID_N}, got {npars}"
        ));
    }
    if stellar_param.is_empty() {
        return Err("stellar_param is empty".to_string());
    }
    if true_param.is_some_and(|params| params.len() < npars) {
        return Err("true_param is shorter than the parameter labels".to_string());
    }

    // ---------------------------------------------------------------------
    // Spectral panel
    // ---------------------------------------------------------------------
    let wavelength = get_wave_from_header(&spec_hdu.header)?;
    let observed = spectral_row(&spec_hdu.data, 0, rss_voxel)?;
    let model = spectral_row(&spec_hdu.data, 2, rss_voxel)?;

    if wavelength.len() != observed.len() || wavelength.len() != model.len() {
        return Err(format!(
            "wavelength/spectrum length mismatch: {}, {}, {}",
            wavelength.len(),
            observed.len(),
            model.len()
        ));
    }

    let x_range = autoscale_range(wavelength.iter().copied());
    let y_range = autoscale_range(observed.iter().chain(model.iter()).copied());

    let left_cols = GRID_N - npars;
    let left_w = FIG_W * (left_cols as f64) / (GRID_N as f64);

    let mut embedded = Vec::new();
    let mut panel_index = 0usize;

    {
        let panel_w = left_w;
        let panel_h = FIG_H;
        let margin_l = 70.0_f64;
        let margin_b = 55.0_f64;
        let margin_r = 20.0_f64;
        let margin_t = 20.0_f64;

        let mut figure = Figure::new(panel_w / 100.0, panel_h / 100.0);
        let ax = figure.add_axes(
            margin_l / panel_w,
            margin_b / panel_h,
            (panel_w - margin_l - margin_r) / panel_w,
            (panel_h - margin_b - margin_t) / panel_h,
        );
        ax.set_title("").set_xlabel("λ (Å)").set_ylabel("f_λ");

        let (x0, x1) = x_range.unwrap_or((0.0, 1.0));
        let (y0, y1) = y_range.unwrap_or((0.0, 1.0));
        ax.set_xlim(x0, x1);
        ax.set_ylim(y0, y1);

        let (sx, sy): (Vec<f64>, Vec<f64>) =
            step_pre_data(&wavelength, &observed).into_iter().unzip();
        ax.plot(&sx, &sy)
            .set_color(rizzma_rgba("#ff0000"))
            .set_linewidth(1.0);

        let (sx, sy): (Vec<f64>, Vec<f64>) =
            step_pre_data(&wavelength, &model).into_iter().unzip();
        ax.plot(&sx, &sy)
            .set_color(rizzma_rgba(color))
            .set_linewidth(1.0);

        let svg = crate::plot_backend::rizzma_svg(&figure);
        embedded.push(embed_panel(
            &svg,
            &format!("p{panel_index}"),
            0.0,
            0.0,
            left_w,
            FIG_H,
        ));
        panel_index += 1;
    }

    // ---------------------------------------------------------------------
    // Stellar-parameter triangle
    // ---------------------------------------------------------------------
    let nproj = stellar_param.len().saturating_sub(1);

    let mut pairs = Vec::new();
    for i in 0..npars {
        for j in (i + 1)..npars {
            pairs.push((i, j));
        }
    }

    let mut diags: Vec<Option<DiagData>> = (0..npars).map(|_| None).collect();
    let mut heat: Vec<Option<HeatCell>> = (0..npars * npars).map(|_| None).collect();
    let mut column_ranges = vec![None; npars];

    for ((i, j), ihdu) in pairs.into_iter().zip(1..=nproj) {
        let coeffs: &[f64] = if let Some(voxel) = rss_voxel {
            let ncluster = stellar_param[0]
                .header
                .get_i64("NCLUSTER")
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "stellar_param[0] header has invalid NCLUSTER".to_string())?;
            let a = ncluster
                .checked_mul(voxel)
                .ok_or_else(|| "rss_voxel * NCLUSTER overflow".to_string())?;
            let b = a
                .checked_add(ncluster)
                .ok_or_else(|| "rss_voxel * NCLUSTER overflow".to_string())?;
            weights.get(a..b).ok_or_else(|| {
                format!(
                    "weights slice [{a}:{b}] is outside weights (len {})",
                    weights.len()
                )
            })?
        } else {
            weights
        };

        let (wpdf, x_scale, y_scale) = weighted_pdf(stellar_param, ihdu, coeffs)?;

        let hdr = &stellar_param[ihdu].header;
        let cdelt1 = hdr
            .get_f64("CDELT1")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CDELT1"))?;
        let cdelt2 = hdr
            .get_f64("CDELT2")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CDELT2"))?;
        let x_name = hdr
            .get_str("CTYPE1")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CTYPE1"))?
            .to_string();
        let y_name = hdr
            .get_str("CTYPE2")
            .ok_or_else(|| format!("stellar_param[{ihdu}] is missing CTYPE2"))?
            .to_string();

        // Present in the Python routine; intentionally unused there as well.
        let _mask_x: Vec<bool> = (0..x_scale.len())
            .map(|x| {
                (0..wpdf.len()).any(|y| {
                    let v = wpdf.get(y).and_then(|r| r.get(x)).copied().unwrap_or(0.0);
                    !(v.abs() <= 1e-8)
                })
            })
            .collect();
        let _mask_y: Vec<bool> = (0..y_scale.len())
            .map(|y| {
                wpdf.get(y)
                    .map(|r| r.iter().any(|v| !(v.abs() <= 1e-8)))
                    .unwrap_or(false)
            })
            .collect();

        if diags[i].is_none() {
            let tv = true_param.and_then(|p| p.get(i).copied());
            diags[i] = Some(diag_from_x(&wpdf, &x_scale, cdelt2, tv));
        }

        if diags[j].is_none() {
            let tv = true_param.and_then(|p| p.get(j).copied());
            diags[j] = Some(diag_from_y(&wpdf, &y_scale, cdelt1, tv));
        }

        column_ranges[i] = min_max(&x_scale);
        heat[j * npars + i] = Some(HeatCell {
            wpdf,
            x_scale,
            y_scale,
            x_key: x_name,
            y_key: y_name,
        });
    }

    let matrix_cell_w = FIG_W / (GRID_N as f64);
    let matrix_cell_h = FIG_H / (npars as f64);

    for row in 0..npars {
        for col in 0..npars {
            if col > row {
                continue;
            }

            let cell_x = left_w + (col as f64) * matrix_cell_w;
            let cell_y = (row as f64) * matrix_cell_h;

            if row == col {
                let Some(diag) = diags[row].as_ref() else {
                    continue;
                };

                let (y0, y1) = autoscale_range(diag.pdf_norm.iter().copied())
                    .unwrap_or((-0.05, 1.05));
                let x_inverted = col < 2;
                let x_sign = if x_inverted { -1.0 } else { 1.0 };
                let xr = column_ranges[col].or_else(|| {
                    autoscale_range(diag.scale.iter().copied().chain([
                        diag.mean, diag.p16, diag.p84,
                    ]).chain(diag.true_value))
                }).unwrap_or((0.0, 1.0));
                let xr = display_range(xr, x_inverted);

                let pdf_x: Vec<f64> = diag.scale.iter().map(|x| x * x_sign).collect();

                let panel_w = matrix_cell_w;
                let panel_h = matrix_cell_h;
                let margin_l = 5.0_f64;
                let margin_b = 25.0_f64;
                let margin_r = 5.0_f64;
                let margin_t = 5.0_f64;

                let mut figure = Figure::new(panel_w / 100.0, panel_h / 100.0);
                let ax = figure.add_axes(
                    margin_l / panel_w,
                    margin_b / panel_h,
                    (panel_w - margin_l - margin_r) / panel_w,
                    (panel_h - margin_b - margin_t) / panel_h,
                );
                ax.set_title("").set_xlabel("").set_ylabel("");
                ax.set_xlim(xr.0, xr.1);
                ax.set_ylim(y0, y1);

                if x_inverted {
                    let inverted = || {
                        Box::new(FuncFormatter::from_fn(|v, _| {
                            let shown = if v == 0.0 { 0.0 } else { -v };
                            format!("{shown}")
                        }))
                    };
                    ax.xaxis_mut().set_formatter(inverted());
                }

                // Clearing the tick locations suppresses the y ticks.
                ax.set_yticks(&[]);

                let (p16, p84) = (diag.p16 * x_sign, diag.p84 * x_sign);
                if p16.is_finite() && p84.is_finite() {
                    let xmin = p16.min(p84);
                    let xmax = p16.max(p84);
                    ax.fill_between_with_color(
                        &[xmin, xmax],
                        &[y0, y0],
                        &[y1, y1],
                        rizzma_rgba_alpha(color, 0.5),
                    );
                }

                ax.plot(&pdf_x, &diag.pdf_norm)
                    .set_color(rizzma_rgba(color))
                    .set_linewidth(1.5);

                if diag.mean.is_finite() {
                    let mean = diag.mean * x_sign;
                    ax.plot(&[mean, mean], &[y0, y1])
                        .set_color(rizzma_rgba(color))
                        .set_linewidth(1.5);
                }
                if let Some(t) = diag.true_value {
                    let t = t * x_sign;
                    ax.plot(&[t, t], &[y0, y1])
                        .set_color(rizzma_rgba("#ff0000"))
                        .set_linewidth(1.5);
                }

                let svg = crate::plot_backend::rizzma_svg(&figure);
                embedded.push(embed_panel(
                    &svg,
                    &format!("p{panel_index}"),
                    cell_x,
                    cell_y,
                    matrix_cell_w,
                    matrix_cell_h,
                ));
                panel_index += 1;
            } else if row > col {
                let Some(cell) = heat[row * npars + col].as_ref() else {
                    continue;
                };

                let x_base = column_ranges[col].unwrap_or((0.0, 1.0));
                let y_base = min_max(&cell.y_scale).unwrap_or((0.0, 1.0));
                let x_inverted = col < 2;
                let y_inverted = row == 1 && col == 0;
                let x_sign = if x_inverted { -1.0 } else { 1.0 };
                let y_sign = if y_inverted { -1.0 } else { 1.0 };
                let xr = display_range(x_base, x_inverted);
                let yr = display_range(y_base, y_inverted);

                let mut heat_data = cell.wpdf.clone();
                if cell.y_scale[0] * y_sign > cell.y_scale[cell.y_scale.len() - 1] * y_sign {
                    heat_data.reverse();
                }
                if cell.x_scale[0] * x_sign > cell.x_scale[cell.x_scale.len() - 1] * x_sign {
                    for row in &mut heat_data {
                        row.reverse();
                    }
                }

                let x_edges = display_range(mesh_edges(&cell.x_scale), x_inverted);
                let y_edges = display_range(mesh_edges(&cell.y_scale), y_inverted);

                let x_label = if row == npars - 1 {
                    label_for(labels, &cell.x_key)?
                } else {
                    String::new()
                };

                let y_label = if col == 0 {
                    label_for(labels, &cell.y_key)?
                } else {
                    String::new()
                };

                let panel_w = matrix_cell_w;
                let panel_h = matrix_cell_h;
                let margin_l = if col == 0 { 55.0_f64 } else { 5.0_f64 };
                let margin_b = if x_label.is_empty() { 25.0_f64 } else { 55.0_f64 };
                let margin_r = 5.0_f64;
                let margin_t = 5.0_f64;

                let mut figure = Figure::new(panel_w / 100.0, panel_h / 100.0);
                let ax = figure.add_axes(
                    margin_l / panel_w,
                    margin_b / panel_h,
                    (panel_w - margin_l - margin_r) / panel_w,
                    (panel_h - margin_b - margin_t) / panel_h,
                );
                ax.set_title("").set_xlabel(x_label).set_ylabel(y_label);

                // The Kuva heatmap uses mesh-edge extents and then clips to
                // the shared physical axis limits.
                ax.set_xlim(x_edges.0, x_edges.1);
                ax.set_ylim(y_edges.0, y_edges.1);

                let values: Vec<f64> = heat_data.iter().rev().flatten().copied().collect();
                // NOTE(rizzma): No mapping from Kuva's `ColorMap` to a
                // Rizzma colormap name is available in the provided API.
                ax.imshow(&values, heat_data.len(), heat_data[0].len())
                    .cmap("viridis");

                ax.set_xlim(xr.0, xr.1);
                ax.set_ylim(yr.0, yr.1);

                if x_inverted {
                    let inverted = || {
                        Box::new(FuncFormatter::from_fn(|v, _| {
                            let shown = if v == 0.0 { 0.0 } else { -v };
                            format!("{shown}")
                        }))
                    };
                    ax.xaxis_mut().set_formatter(inverted());
                }
                if y_inverted {
                    let inverted = || {
                        Box::new(FuncFormatter::from_fn(|v, _| {
                            let shown = if v == 0.0 { 0.0 } else { -v };
                            format!("{shown}")
                        }))
                    };
                    ax.yaxis_mut().set_formatter(inverted());
                }

                if col != 0 {
                    // Clearing the tick locations suppresses the y ticks.
                    ax.set_yticks(&[]);
                }

                if let Some(tp) = true_param {
                    if let Some(&ty) = tp.get(row) {
                        ax.plot(&[xr.0, xr.1], &[ty * y_sign, ty * y_sign])
                            .set_color(rizzma_rgba("#ff0000"))
                            .set_linewidth(1.5);
                    }
                    if let Some(&tx) = tp.get(col) {
                        ax.plot(&[tx * x_sign, tx * x_sign], &[yr.0, yr.1])
                            .set_color(rizzma_rgba("#ff0000"))
                            .set_linewidth(1.5);
                    }
                }

                let svg = crate::plot_backend::rizzma_svg(&figure);
                embedded.push(embed_panel(
                    &svg,
                    &format!("p{panel_index}"),
                    cell_x,
                    cell_y,
                    matrix_cell_w,
                    matrix_cell_h,
                ));
                panel_index += 1;
            }
        }
    }

    let body = embedded.join("\n");
    Ok(format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{FIG_W:.0}\" height=\"{FIG_H:.0}\" \
         viewBox=\"0 0 {FIG_W:.0} {FIG_H:.0}\">\n\
         <rect x=\"0\" y=\"0\" width=\"{FIG_W:.0}\" height=\"{FIG_H:.0}\" fill=\"white\"/>\n\
         {body}\n\
         </svg>"
    ))
}
