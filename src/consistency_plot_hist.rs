//! Port of `consistency_plot_hist` to Rust 2021 + Kuva 0.6.0 (feature `plots`).
//!
//! Adapter boundary:
//!   * The Python function receives a pandas DataFrame and selects
//!     `f"{column} {labelx}"` / `f"{column} {labely}"`.  This module uses
//!     `ComparisonTable` (named columns with equal row order).  The caller is
//!     responsible for converting a DataFrame/HDU-derived table into that pure
//!     typed input.
//!   * Numerical figure data (`HistogramFigureData`) is computed separately from
//!     SVG rendering (`render_consistency_plot_hist_svg`).
//!   * `lims` is `Option<[f64; 2]>`; `None` preserves the Python default.
//!   * `ConsistencyPlotOptions::default()` preserves Python defaults, including
//!     the unused `dashed_color`.  The pinned excerpt references
//!     `MASTAR_COLOR`/`LIGHT_COLOR` without their literal values; these constants
//!     are adapter-overridable site defaults.
//!
//! Unsupported by the verified Kuva 0.6.0 API and therefore reported here:
//!   * Exact seaborn `jointplot` panel composition.  This module renders three
//!     single-panel SVGs and returns explicit panel geometry for external SVG
//!     composition.
//!   * Kuva histogram `stat="probability"`, explicit bin edges, weights, alpha,
//!     or per-histogram color.  Probability-normalized bins are in
//!     `HistogramFigureData`; SVG marginal histograms use raw pairwise-complete
//!     samples through `Histogram::with_data`.
//!   * Kuva heatmap color mapping/limits and line dash/width controls.  Guide
//!     coordinates are computed exactly in `GuideLines`; SVG overlay uses
//!     available `LinePlot` color only and maps joint guides into heatmap-cell
//!     coordinates.
//!   * Matplotlib text annotations and horizontal orientation of the y marginal
//!     axis.  Text strings are retained in `HistogramFigureData`; the y
//!     marginal is rendered as a vertical Kuva histogram.
//!   * No RGB routine is part of `consistency_plot_hist`; none is introduced.

use kuva::backend::svg::SvgBackend;
use kuva::plot::heatmap::Heatmap;
use kuva::plot::line::LinePlot;
use kuva::render::layout::Layout;
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;

#[cfg(feature = "rizzma")]
use rizzma::{axis::ticker::FuncFormatter, core::color::Rgba, Figure};

/// Site color defaults referenced by the Python code.
/// The pinned excerpt does not include the literal constants.
pub const MASTAR_COLOR: &str = "#4c78a8";
pub const LIGHT_COLOR: &str = "#d3d3d3";

#[derive(Debug, Clone, PartialEq)]
pub struct NamedColumn {
    pub name: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComparisonTable {
    pub columns: Vec<NamedColumn>,
}

impl ComparisonTable {
    pub fn get(&self, name: &str) -> Result<&[f64], String> {
        self.columns
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.values.as_slice())
            .ok_or_else(|| format!("KeyError: column {name:?} not found"))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsistencyPlotOptions {
    pub filled_color: String,
    /// Unused by the pinned Python routine, but part of its public defaults.
    pub dashed_color: String,
    pub guide_color: String,
    pub margins_color: String,
}

impl Default for ConsistencyPlotOptions {
    fn default() -> Self {
        Self {
            filled_color: MASTAR_COLOR.to_string(),
            dashed_color: LIGHT_COLOR.to_string(),
            guide_color: "w".to_string(),
            margins_color: MASTAR_COLOR.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSummary {
    pub count: usize,
    pub mean: f64,
    pub std: f64,
    pub p01: f64,
    pub p99: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Histogram2D {
    pub x_edges: Vec<f64>,
    pub y_edges: Vec<f64>,
    /// Indexed `[y_bin][x_bin]`.
    pub counts: Vec<Vec<u64>>,
    /// Counts divided by the number of pairwise-complete samples.
    pub probabilities: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarginalHistogram {
    pub edges: Vec<f64>,
    pub counts: Vec<u64>,
    pub probabilities: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GuideLines {
    pub identity: Vec<(f64, f64)>,
    pub plus: Vec<(f64, f64)>,
    pub minus: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextAnnotation {
    pub axes_x: f64,
    pub axes_y: f64,
    pub text: String,
    pub ha_right: bool,
    pub size_small: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanelGeometry {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointPlotGeometry {
    pub total_width: f64,
    pub total_height: f64,
    pub joint: PanelGeometry,
    pub marginal_x: PanelGeometry,
    pub marginal_y: PanelGeometry,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HistogramFigureData {
    pub x_label: String,
    pub y_label: String,
    pub unit: String,
    pub is_logscale: bool,
    pub x_range: [f64; 2],
    pub summary_x: ColumnSummary,
    pub summary_y: ColumnSummary,
    pub joint: Histogram2D,
    pub marginal_x: MarginalHistogram,
    pub marginal_y: MarginalHistogram,
    pub guides: GuideLines,
    pub annotations: Vec<TextAnnotation>,
    pub colors: ConsistencyPlotOptions,
    /// Pairwise-complete samples in original row order (NaN pairs dropped).
    pub pairwise_samples_x: Vec<f64>,
    pub pairwise_samples_y: Vec<f64>,
    pub geometry: JointPlotGeometry,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderedPanels {
    pub joint_svg: String,
    pub marginal_x_svg: String,
    pub marginal_y_svg: String,
    pub geometry: JointPlotGeometry,
}

/// Python-compatible entry point using Python's default colors.
pub fn consistency_plot_hist_with_defaults(
    table: &ComparisonTable,
    column: &str,
    unit: &str,
    is_logscale: bool,
    labelx: &str,
    labely: &str,
    lims: Option<[f64; 2]>,
) -> Result<HistogramFigureData, String> {
    let options = ConsistencyPlotOptions::default();
    consistency_plot_hist(
        table,
        column,
        unit,
        is_logscale,
        labelx,
        labely,
        lims,
        &options,
    )
}

/// Pure numerical computation for `consistency_plot_hist`.
pub fn consistency_plot_hist(
    table: &ComparisonTable,
    column: &str,
    unit: &str,
    is_logscale: bool,
    labelx: &str,
    labely: &str,
    lims: Option<[f64; 2]>,
    options: &ConsistencyPlotOptions,
) -> Result<HistogramFigureData, String> {
    let x_name = format!("{column} {labelx}");
    let y_name = format!("{column} {labely}");
    let x_values = table.get(&x_name)?;
    let y_values = table.get(&y_name)?;

    if x_values.len() != y_values.len() {
        return Err(format!(
            "ValueError: columns {x_name:?} and {y_name:?} have different lengths ({} and {})",
            x_values.len(),
            y_values.len()
        ));
    }

    reject_infinite(&x_name, x_values)?;
    reject_infinite(&y_name, y_values)?;

    // pandas describe() is column-wise and ignores NaN.
    let summary_x = column_summary(x_values, &x_name)?;
    let summary_y = column_summary(y_values, &y_name)?;

    let x_range = if let Some(lims) = lims {
        if !lims[0].is_finite() || !lims[1].is_finite() {
            return Err("ValueError: lims must contain two finite values".to_string());
        }
        lims
    } else {
        let candidates = [
            summary_x.p01,
            summary_x.p99,
            summary_y.p01,
            summary_y.p99,
        ];
        if candidates.iter().any(|v| !v.is_finite()) {
            return Err("ValueError: percentile range is not finite".to_string());
        }
        let mut lo = candidates[0];
        let mut hi = candidates[0];
        for &v in &candidates[1..] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        [lo, hi]
    };

    // jointplot(dropna=True) drops rows where either selected column is NaN.
    let mut pairwise_x = Vec::new();
    let mut pairwise_y = Vec::new();
    for (&x, &y) in x_values.iter().zip(y_values.iter()) {
        if !x.is_nan() && !y.is_nan() {
            pairwise_x.push(x);
            pairwise_y.push(y);
        }
    }
    if pairwise_x.is_empty() {
        return Err("ValueError: no pairwise-complete samples for histogram".to_string());
    }

    let x_edges = auto_bin_edges(&pairwise_x)?;
    let y_edges = auto_bin_edges(&pairwise_y)?;
    let nx = x_edges.len().saturating_sub(1);
    let ny = y_edges.len().saturating_sub(1);
    if nx == 0 || ny == 0 {
        return Err("ValueError: histogram produced zero bins".to_string());
    }

    let mut joint_counts = vec![vec![0u64; nx]; ny];
    let mut x_counts = vec![0u64; nx];
    let mut y_counts = vec![0u64; ny];

    for (&x, &y) in pairwise_x.iter().zip(pairwise_y.iter()) {
        let ix = bin_index(&x_edges, x);
        let iy = bin_index(&y_edges, y);
        joint_counts[iy][ix] += 1;
        x_counts[ix] += 1;
        y_counts[iy] += 1;
    }

    let total = pairwise_x.len() as f64;
    let joint_probabilities: Vec<Vec<f64>> = joint_counts
        .iter()
        .map(|row| row.iter().map(|&c| c as f64 / total).collect())
        .collect();
    let marginal_x_probabilities: Vec<f64> =
        x_counts.iter().map(|&c| c as f64 / total).collect();
    let marginal_y_probabilities: Vec<f64> =
        y_counts.iter().map(|&c| c as f64 / total).collect();

    let joint = Histogram2D {
        x_edges: x_edges.clone(),
        y_edges: y_edges.clone(),
        counts: joint_counts,
        probabilities: joint_probabilities,
    };
    let marginal_x = MarginalHistogram {
        edges: x_edges,
        counts: x_counts,
        probabilities: marginal_x_probabilities,
    };
    let marginal_y = MarginalHistogram {
        edges: y_edges,
        counts: y_counts,
        probabilities: marginal_y_probabilities,
    };

    let guides = build_guides(
        x_range,
        is_logscale,
        summary_x.mean,
        summary_x.std,
        summary_y.mean,
        summary_y.std,
    )?;

    let annotations = vec![
        TextAnnotation {
            axes_x: 0.95,
            axes_y: 0.10,
            text: format!(
                "{} $\\mu,\\sigma={},{}\\,${}",
                labelx,
                fmt_python_2(summary_x.mean),
                fmt_python_2(summary_x.std),
                unit
            ),
            ha_right: true,
            size_small: true,
        },
        TextAnnotation {
            axes_x: 0.95,
            axes_y: 0.05,
            text: format!(
                "{} $\\mu,\\sigma={},{}\\,${}",
                labely,
                fmt_python_2(summary_y.mean),
                fmt_python_2(summary_y.std),
                unit
            ),
            ha_right: true,
            size_small: true,
        },
    ];

    Ok(HistogramFigureData {
        x_label: labelx.to_string(),
        y_label: labely.to_string(),
        unit: unit.to_string(),
        is_logscale,
        x_range,
        summary_x,
        summary_y,
        joint,
        marginal_x,
        marginal_y,
        guides,
        annotations,
        colors: options.clone(),
        pairwise_samples_x: pairwise_x,
        pairwise_samples_y: pairwise_y,
        geometry: default_joint_geometry(),
    })
}

fn reject_infinite(name: &str, values: &[f64]) -> Result<(), String> {
    for (i, &v) in values.iter().enumerate() {
        if v.is_infinite() {
            return Err(format!(
                "ValueError: non-finite value in column {name:?} at row {i}"
            ));
        }
    }
    Ok(())
}

fn column_summary(values: &[f64], name: &str) -> Result<ColumnSummary, String> {
    let mut finite_or_nan: Vec<f64> = values
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .collect();

    if finite_or_nan.is_empty() {
        return Err(format!(
            "ValueError: column {name:?} has no non-NaN values"
        ));
    }

    let n = finite_or_nan.len();
    let mean = finite_or_nan.iter().sum::<f64>() / n as f64;

    let std = if n > 1 {
        let ss = finite_or_nan
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>();
        (ss / (n - 1) as f64).sqrt()
    } else {
        f64::NAN
    };

    finite_or_nan.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p01 = percentile_linear(&finite_or_nan, 0.01);
    let p99 = percentile_linear(&finite_or_nan, 0.99);

    Ok(ColumnSummary {
        count: n,
        mean,
        std,
        p01,
        p99,
    })
}

fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let h = (sorted.len() - 1) as f64 * q;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn auto_bin_edges(values: &[f64]) -> Result<Vec<f64>, String> {
    if values.is_empty() {
        return Err("ValueError: cannot build histogram bins from empty data".to_string());
    }

    let mut min_v = values[0];
    let mut max_v = values[0];
    for &v in &values[1..] {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }

    // NumPy expands a constant range by +/-0.5 and uses one bin for the
    // constant-data degenerate auto case.
    if min_v == max_v {
        return Ok(vec![min_v - 0.5, max_v + 0.5]);
    }

    let n = values.len();
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // NumPy 'auto' = max(sturges bins, freedman-diaconis bins), at least 1.
    let sturges = ((n as f64).log2().ceil() as usize).saturating_add(1);
    let q1 = percentile_linear(&sorted, 0.25);
    let q3 = percentile_linear(&sorted, 0.75);
    let iqr = q3 - q1;
    let fd_bins = if iqr > 0.0 {
        let width = 2.0 * iqr * (n as f64).powf(-1.0 / 3.0);
        if width > 0.0 && width.is_finite() {
            (((max_v - min_v) / width).ceil() as usize).max(1)
        } else {
            1
        }
    } else {
        1
    };
    let nbins = sturges.max(fd_bins).max(1);

    let step = (max_v - min_v) / nbins as f64;
    let mut edges = Vec::with_capacity(nbins + 1);
    for i in 0..=nbins {
        if i == nbins {
            edges.push(max_v);
        } else {
            edges.push(min_v + step * i as f64);
        }
    }
    Ok(edges)
}

fn bin_index(edges: &[f64], value: f64) -> usize {
    let n = edges.len().saturating_sub(1);
    if n == 0 {
        return 0;
    }
    if value <= edges[0] {
        return 0;
    }
    let last = *edges.last().unwrap();
    if value >= last {
        return n - 1;
    }
    let idx = edges.partition_point(|&e| e <= value);
    idx.saturating_sub(1).min(n - 1)
}

fn build_guides(
    x_range: [f64; 2],
    is_logscale: bool,
    _mu_x: f64,
    _sigma_x: f64,
    _mu_y: f64,
    _sigma_y: f64,
) -> Result<GuideLines, String> {
    let [a, b] = x_range;
    let identity = vec![(a, a), (b, b)];

    if is_logscale {
        let start = 10.0_f64.powf(a);
        let stop = 10.0_f64.powf(b);
        if !start.is_finite() || !stop.is_finite() || start <= 0.0 || stop <= 0.0 {
            return Err("ValueError: log-scale guide range cannot be exponentiated".to_string());
        }

        let linear = linspace(start, stop, 50);
        let mut plus = Vec::with_capacity(linear.len());
        let mut minus = Vec::with_capacity(linear.len());

        for v in linear {
            if v <= 0.0 || !v.is_finite() {
                return Err("ValueError: non-positive value in log-scale guide".to_string());
            }
            let xscale = v.log10();

            // Match Python: np.log10(10**xscale * 1.1) and / 1.1.
            let pow10 = 10.0_f64.powf(xscale);
            let y_plus = (pow10 * 1.1).log10();
            let y_minus = (pow10 / 1.1).log10();
            plus.push((xscale, y_plus));
            minus.push((xscale, y_minus));
        }

        Ok(GuideLines {
            identity,
            plus,
            minus,
        })
    } else {
        let plus = vec![
            (a, a + (0.1 * a).abs()),
            (b, b + (0.1 * b).abs()),
        ];
        let minus = vec![
            (a, a - (0.1 * a).abs()),
            (b, b - (0.1 * b).abs()),
        ];
        Ok(GuideLines {
            identity,
            plus,
            minus,
        })
    }
}

fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![start];
    }
    let mut out = Vec::with_capacity(count);
    let denom = (count - 1) as f64;
    for i in 0..count {
        if i == count - 1 {
            out.push(stop);
        } else {
            out.push(start + (stop - start) * (i as f64) / denom);
        }
    }
    out
}

fn fmt_python_2(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        format!("{v:.2}")
    }
}

fn default_joint_geometry() -> JointPlotGeometry {
    // Python height=7 inches; ratio=5, space=0.2 inches.  Use 100 px/inch.
    const TOTAL: f64 = 700.0;
    const SPACE: f64 = 20.0;
    let marginal = (TOTAL - SPACE) / 6.0;
    let joint = 5.0 * marginal;

    JointPlotGeometry {
        total_width: TOTAL,
        total_height: TOTAL,
        joint: PanelGeometry {
            x: 0.0,
            y: marginal + SPACE,
            width: joint,
            height: joint,
        },
        marginal_x: PanelGeometry {
            x: 0.0,
            y: 0.0,
            width: joint,
            height: marginal,
        },
        marginal_y: PanelGeometry {
            x: joint + SPACE,
            y: marginal + SPACE,
            width: marginal,
            height: joint,
        },
    }
}


/// Render the numerical figure data as three single-panel Kuva SVGs.
/// Explicit panel geometry is returned for an external SVG compositor.
pub fn render_consistency_plot_hist_svg_kuva(
    fig: &HistogramFigureData,
) -> Result<RenderedPanels, String> {
    let joint_svg = render_joint_panel_kuva(fig);
    let marginal_x_svg = render_marginal_x_panel_kuva(fig);
    let marginal_y_svg = render_marginal_y_panel_kuva(fig);

    Ok(RenderedPanels {
        joint_svg,
        marginal_x_svg,
        marginal_y_svg,
        geometry: fig.geometry,
    })
}

pub fn render_consistency_plot_hist_svg(
    fig: &HistogramFigureData,
) -> Result<RenderedPanels, String> {
    crate::plot_dispatch!(render_consistency_plot_hist_svg_kuva(fig), render_consistency_plot_hist_svg_rizzma(fig))
}

/// Render the numerical figure data as three single-panel Rizzma SVGs.
/// Explicit panel geometry is returned for an external SVG compositor.
#[cfg(feature = "rizzma")]
pub fn render_consistency_plot_hist_svg_rizzma(
    fig: &HistogramFigureData,
) -> Result<RenderedPanels, String> {
    let joint_svg = render_joint_panel_rizzma(fig);
    let marginal_x_svg = render_marginal_x_panel_rizzma(fig);
    let marginal_y_svg = render_marginal_y_panel_rizzma(fig);

    Ok(RenderedPanels {
        joint_svg,
        marginal_x_svg,
        marginal_y_svg,
        geometry: fig.geometry,
    })
}

fn histogram_outline(edges: &[f64], heights: impl Iterator<Item = f64>) -> Vec<(f64, f64)> {
    let mut points = vec![(edges[0], 0.0)];
    for (bin, height) in edges.windows(2).zip(heights) {
        points.extend([(bin[0], height), (bin[1], height)]);
    }
    points.push((edges[edges.len() - 1], 0.0));
    points
}

fn render_joint_panel_kuva(fig: &HistogramFigureData) -> String {
    let x = &fig.joint.x_edges;
    let y = &fig.joint.y_edges;
    let heatmap = Heatmap::new()
        .with_data(fig.joint.probabilities.clone())
        .with_cell_size(1.0)
        .with_x_range(x[0], x[x.len() - 1])
        .with_y_range(y[0], y[y.len() - 1]);
    let mut plots = vec![Plot::Heatmap(heatmap)];
    for (index, guide) in [&fig.guides.identity, &fig.guides.plus, &fig.guides.minus].into_iter().enumerate() {
        let line = LinePlot::new().with_data(guide.clone())
            .with_color(fig.colors.guide_color.as_str());
        plots.push(Plot::Line(if index == 0 { line } else { line.with_dashed() }));
    }
    let [lo, hi] = fig.x_range;
    let subtitle = format!(
        "{}: μ={:.2}, σ={:.2}; {}: μ={:.2}, σ={:.2} {}",
        fig.x_label, fig.summary_x.mean, fig.summary_x.std,
        fig.y_label, fig.summary_y.mean, fig.summary_y.std, fig.unit,
    );
    let layout = Layout::auto_from_plots(&plots)
        .with_subtitle(subtitle)
        .with_x_axis_min(lo).with_x_axis_max(hi)
        .with_y_axis_min(lo).with_y_axis_max(hi)
        .with_x_label(fig.x_label.as_str()).with_y_label(fig.y_label.as_str());
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_joint_panel(fig: &HistogramFigureData) -> String {
    crate::plot_dispatch!(render_joint_panel_kuva(fig), render_joint_panel_rizzma(fig))
}

#[cfg(feature = "rizzma")]
fn render_joint_panel_rizzma(fig: &HistogramFigureData) -> String {
    let x_edges = &fig.joint.x_edges;
    let y_edges = &fig.joint.y_edges;
    let nx = x_edges.len().saturating_sub(1).max(1);
    let ny = y_edges.len().saturating_sub(1).max(1);
    let x0 = x_edges[0];
    let x1 = x_edges[x_edges.len() - 1];
    let y0 = y_edges[0];
    let y1 = y_edges[y_edges.len() - 1];

    // Rizzma's imshow row order is opposite Kuva's heatmap row order.
    let values: Vec<f64> = fig
        .joint
        .probabilities
        .iter()
        .rev()
        .flat_map(|row| row.iter().copied())
        .collect();

    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in &values {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    if !vmin.is_finite() {
        vmin = 0.0;
    }
    if !vmax.is_finite() {
        vmax = 1.0;
    }

    let mut figure = Figure::new(6.4, 4.8);
    let ax = figure.add_axes(0.14, 0.14, 0.80, 0.76);
    ax.set_xlabel(fig.x_label.as_str())
        .set_ylabel(fig.y_label.as_str());

    ax.imshow(&values, ny, nx)
        .cmap("viridis")
        .vmin(vmin)
        .vmax(vmax)
        .set_extent([x0, x1, y0, y1]);

    let [lo, hi] = fig.x_range;
    ax.set_xlim(lo, hi);
    ax.set_ylim(lo, hi);

    ax.xaxis_mut()
        .set_formatter(Box::new(FuncFormatter::from_fn(|value, _| {
            format_rizzma_tick(value)
        })));
    ax.yaxis_mut()
        .set_formatter(Box::new(FuncFormatter::from_fn(|value, _| {
            format_rizzma_tick(value)
        })));

    for (index, guide) in [
        &fig.guides.identity,
        &fig.guides.plus,
        &fig.guides.minus,
    ]
        .into_iter()
        .enumerate()
    {
        let (gx, gy): (Vec<f64>, Vec<f64>) = guide.iter().copied().unzip();
        let line = ax.plot(&gx, &gy);
        line.set_color(rizzma_color(fig.colors.guide_color.as_str()));
        let lw = 1.5;
        line.set_linewidth(lw);
        let style = if index == 0 { "-" } else { "--" };
        line.set_dashes(rizzma_dash_pattern(style, lw));
    }

    let subtitle = format!(
        "{}: μ={:.2}, σ={:.2}; {}: μ={:.2}, σ={:.2} {}",
        fig.x_label, fig.summary_x.mean, fig.summary_x.std,
        fig.y_label, fig.summary_y.mean, fig.summary_y.std, fig.unit,
    );
    // NOTE(rizzma): Rizzma 1.14.1 exposes no subtitle setter in the provided
    // signatures; set_title is used as the closest available call.
    ax.set_title(subtitle);

    crate::plot_backend::rizzma_svg(&figure)
}

#[cfg(feature = "rizzma")]
fn rizzma_dash_pattern(style: &str, lw: f64) -> Option<(f64, Vec<f64>)> {
    match style {
        "--" | "dashed" => Some((0.0, vec![3.7 * lw, 1.6 * lw])),
        ":" | "dotted" => Some((0.0, vec![1.0 * lw, 1.65 * lw])),
        "-." | "dashdot" => Some((
            0.0,
            vec![6.4 * lw, 1.6 * lw, 1.0 * lw, 1.6 * lw],
        )),
        "-" | "solid" => None,
        _ => None,
    }
}

fn render_marginal_x_panel_kuva(fig: &HistogramFigureData) -> String {
    render_marginal_kuva(&fig.marginal_x, &fig.summary_x, &fig.x_label, fig.x_range)
}

fn render_marginal_x_panel(fig: &HistogramFigureData) -> String {
    crate::plot_dispatch!(render_marginal_x_panel_kuva(fig), render_marginal_x_panel_rizzma(fig))
}

#[cfg(feature = "rizzma")]
fn render_marginal_x_panel_rizzma(fig: &HistogramFigureData) -> String {
    render_marginal_rizzma(&fig.marginal_x, &fig.summary_x, &fig.x_label, fig.x_range)
}

fn render_marginal_y_panel_kuva(fig: &HistogramFigureData) -> String {
    // The separate panel uses the measurement as its horizontal axis.
    render_marginal_kuva(&fig.marginal_y, &fig.summary_y, &fig.y_label, fig.x_range)
}

fn render_marginal_y_panel(fig: &HistogramFigureData) -> String {
    crate::plot_dispatch!(render_marginal_y_panel_kuva(fig), render_marginal_y_panel_rizzma(fig))
}

#[cfg(feature = "rizzma")]
fn render_marginal_y_panel_rizzma(fig: &HistogramFigureData) -> String {
    // The separate panel uses the measurement as its horizontal axis.
    render_marginal_rizzma(&fig.marginal_y, &fig.summary_y, &fig.y_label, fig.x_range)
}

fn render_marginal_kuva(hist: &MarginalHistogram, summary: &ColumnSummary, label: &str, limits: [f64; 2]) -> String {
    let outline = histogram_outline(&hist.edges, hist.probabilities.iter().copied());
    let mut plots = vec![Plot::Line(LinePlot::new().with_data(outline))];
    let top = hist.probabilities.iter().copied().fold(0.0, f64::max);
    for x in [summary.mean, summary.mean - summary.std, summary.mean + summary.std] {
        if x >= limits[0] && x <= limits[1] {
            plots.push(Plot::Line(LinePlot::new().with_data(vec![(x, 0.0), (x, top)])));
        }
    }
    let layout = Layout::auto_from_plots(&plots)
        .with_x_axis_min(limits[0]).with_x_axis_max(limits[1])
        .with_x_label(label).with_y_label("Probability");
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_marginal(hist: &MarginalHistogram, summary: &ColumnSummary, label: &str, limits: [f64; 2]) -> String {
    crate::plot_dispatch!(render_marginal_kuva(hist, summary, label, limits), render_marginal_rizzma(hist, summary, label, limits))
}

#[cfg(feature = "rizzma")]
fn render_marginal_rizzma(
    hist: &MarginalHistogram,
    summary: &ColumnSummary,
    label: &str,
    limits: [f64; 2],
) -> String {
    let outline = histogram_outline(&hist.edges, hist.probabilities.iter().copied());
    let (x, y): (Vec<f64>, Vec<f64>) = outline.into_iter().unzip();

    let mut figure = Figure::new(6.4, 4.8);
    let ax = figure.add_axes(0.14, 0.14, 0.80, 0.76);
    ax.set_xlabel(label).set_ylabel("Probability");
    ax.set_xlim(limits[0], limits[1]);
    ax.plot(&x, &y);

    let top = hist.probabilities.iter().copied().fold(0.0, f64::max);
    for xv in [
        summary.mean,
        summary.mean - summary.std,
        summary.mean + summary.std,
    ] {
        if xv >= limits[0] && xv <= limits[1] {
            let vx = [xv, xv];
            let vy = [0.0, top];
            ax.plot(&vx, &vy);
        }
    }

    crate::plot_backend::rizzma_svg(&figure)
}

#[cfg(feature = "rizzma")]
fn rizzma_color(spec: &str) -> Rgba {
    let spec = spec.trim();
    match spec {
        "w" | "white" => Rgba {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        },
        "k" | "black" => Rgba {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        },
        _ => {
            if let Some(color) = Rgba::from_hex(spec) {
                color
            } else {
                // NOTE(rizzma): the provided Rgba API exposes channels and hex
                // parsing but no general CSS named-color parser; unknown names
                // fall back to opaque black.
                Rgba {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                }
            }
        }
    }
}

#[cfg(feature = "rizzma")]
fn format_rizzma_tick(value: f64) -> String {
    if value == 0.0 {
        "0".to_string()
    } else if !value.is_finite() {
        format!("{value}")
    } else if value.abs() >= 1.0e4 || value.abs() < 1.0e-2 {
        format!("{value:.2e}")
    } else {
        let mut s = format!("{value:.3}");
        while s.contains('.') && s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {b} vs {a} within {tol}"
        );
    }

    fn table(x: Vec<f64>, y: Vec<f64>) -> ComparisonTable {
        ComparisonTable {
            columns: vec![
                NamedColumn {
                    name: "flux x".to_string(),
                    values: x,
                },
                NamedColumn {
                    name: "flux y".to_string(),
                    values: y,
                },
            ],
        }
    }

    #[test]
    fn compares_2d_histogram_edges_counts_and_marginals() {
        let t = table(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0]);
        let fig = consistency_plot_hist_with_defaults(
            &t,
            "flux",
            "mag",
            false,
            "x",
            "y",
            None,
        )
        .unwrap();

        assert_eq!(fig.joint.x_edges, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(fig.joint.y_edges, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(fig.joint.counts.len(), 3);
        assert_eq!(fig.joint.counts[0].len(), 3);
        assert_eq!(fig.joint.counts[0][0], 1);
        assert_eq!(fig.joint.counts[1][1], 1);
        assert_eq!(fig.joint.counts[2][2], 2);
        assert_eq!(fig.joint.counts[0][1], 0);

        assert_eq!(fig.marginal_x.counts, vec![1, 1, 2]);
        assert_eq!(fig.marginal_y.counts, vec![1, 1, 2]);
        assert_eq!(fig.marginal_x.probabilities, vec![0.25, 0.25, 0.5]);
        approx(fig.joint.probabilities[2][2], 0.5, 1e-12);
        approx(
            fig.joint.probabilities.iter().flatten().sum::<f64>(),
            1.0,
            1e-12,
        );

        assert!(fig.annotations[0].text.contains("mag"));
        assert!(fig.annotations[0].text.contains("1.50"));
        assert!(fig.annotations[0].text.contains("1.29"));
    }

    #[test]
    fn linear_and_log_guides_match_python_formulas() {
        let t = table(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0]);

        let linear = consistency_plot_hist_with_defaults(
            &t,
            "flux",
            "u",
            false,
            "x",
            "y",
            Some([0.0, 10.0]),
        )
        .unwrap();
        assert_eq!(linear.guides.identity, vec![(0.0, 0.0), (10.0, 10.0)]);
        assert_eq!(linear.guides.plus, vec![(0.0, 0.0), (10.0, 11.0)]);
        assert_eq!(linear.guides.minus, vec![(0.0, 0.0), (10.0, 9.0)]);

        let log = consistency_plot_hist_with_defaults(
            &t,
            "flux",
            "u",
            true,
            "x",
            "y",
            Some([0.0, 2.0]),
        )
        .unwrap();
        assert_eq!(log.guides.plus.len(), 50);
        assert_eq!(log.guides.minus.len(), 50);

        let d = 1.1_f64.log10();
        approx(log.guides.plus[0].0, 0.0, 1e-12);
        approx(log.guides.plus[0].1, d, 1e-12);
        approx(log.guides.minus[0].1, -d, 1e-12);
        approx(log.guides.plus[49].0, 2.0, 1e-12);
        approx(log.guides.plus[49].1, 2.0 + d, 1e-12);
        approx(log.guides.minus[49].1, 2.0 - d, 1e-12);
    }

    #[test]
    fn zero_values_are_finite_and_keep_shape() {
        let t = table(vec![0.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 0.0]);
        let fig = consistency_plot_hist_with_defaults(
            &t,
            "flux",
            "u",
            false,
            "x",
            "y",
            None,
        )
        .unwrap();

        assert_eq!(fig.x_range, [0.0, 0.0]);
        assert_eq!(fig.joint.counts, vec![vec![4]]);
        assert_eq!(fig.marginal_x.counts, vec![4]);
        assert_eq!(fig.marginal_y.counts, vec![4]);
        assert!(fig.joint.x_edges.iter().all(|v| v.is_finite()));
        assert!(fig.joint.y_edges.iter().all(|v| v.is_finite()));
        assert!(fig.guides.identity.iter().all(|(x, y)| x.is_finite() && y.is_finite()));
    }

    #[test]
    fn nan_is_dropped_pairwise_and_input_order_is_preserved() {
        let t = table(
            vec![0.0, f64::NAN, 1.0],
            vec![0.0, 1.0, 2.0],
        );
        let fig = consistency_plot_hist_with_defaults(
            &t,
            "flux",
            "u",
            false,
            "x",
            "y",
            None,
        )
        .unwrap();

        assert_eq!(fig.pairwise_samples_x, vec![0.0, 1.0]);
        assert_eq!(fig.pairwise_samples_y, vec![0.0, 2.0]);
        assert_eq!(fig.summary_x.count, 2);
        assert_eq!(fig.summary_y.count, 3);
    }

    #[test]
    fn infinity_and_missing_columns_are_errors() {
        let inf_table = table(vec![0.0, f64::INFINITY], vec![0.0, 1.0]);
        let err = consistency_plot_hist_with_defaults(
            &inf_table,
            "flux",
            "u",
            false,
            "x",
            "y",
            None,
        )
        .unwrap_err();
        assert!(err.contains("non-finite"));

        let empty = ComparisonTable::default();
        let err = consistency_plot_hist_with_defaults(
            &empty,
            "flux",
            "u",
            false,
            "x",
            "y",
            None,
        )
        .unwrap_err();
        assert!(err.starts_with("KeyError:"));
    }
}
