//! `delta_plot` port for Rust 2021 using Kuva 0.6.0 (`plots` feature).
//!
//! Adapter boundary
//! ----------------
//! Python receives a `comparison_table` and selects
//! `f"{column} {labelx}"` and `f"{delta_prefix}{column}"`. This module instead
//! accepts `DeltaTable { x_values, delta_values, ... }`, already extracted in
//! original row order. The adapter is responsible for:
//!   * resolving table/column names and producing the Python `KeyError` when a
//!     column is absent;
//!   * extracting values without reordering rows;
//!   * converting the selected columns to `f64`.
//! All numerical figure construction and Kuva rendering below use only typed
//! values.
//!
//! Unsupported or approximated Kuva 0.6.0 features
//! ------------------------------------------------
//! * Kuva has no jointplot/SharedAxes primitive. The joint, top-marginal, and
//!   right-marginal panels are rendered as separate single-panel scenes and
//!   composed with explicit geometry.
//! * The source-verified `Heatmap` API has no physical extent or axis-limit
//!   control. The joint histogram is therefore drawn as a cell-index heatmap;
//!   physical y-guide positions on the joint panel are mapped to bin
//!   coordinates only when they lie inside the histogram's occupied y range.
//!   Exact continuous axis limits and guide placement over the 2D histogram
//!   cannot be guaranteed by the verified Kuva API.
//! * `Layout` has no source-verified explicit x/y limit methods. Limits and all
//!   guide positions are preserved in `DeltaFigureData`, but the rendered Kuva
//!   panels use `Layout::auto_from_plots`.
//! * `Histogram` has no source-verified orientation, color, opacity, or explicit
//!   bin-edge method. The right marginal is rendered vertically and rotated
//!   during SVG composition. The marginal/right histogram colors and opacity
//!   are retained in figure data but not applied.
//! * `Heatmap` has no source-verified color-map control; `filled_color` is
//!   retained in figure data but not applied.
//! * `LinePlot` exposes color and data in the verified surface, but no
//!   line-style or line-width method. Guide line styles/widths are retained in
//!   figure data; only their positions and available color are rendered.
//! * `dashed_color` is unused in the pinned Python function itself; it is
//!   retained for signature/default compatibility.
//! * NumPy/seaborn's exact 2D auto-bin edge tie-breaking is not part of a
//!   source-verified seaborn API here. Auto uses the documented NumPy
//!   max(Sturges, Freedman–Diaconis) rule; callers needing exact regression
//!   edges can use `BinRule::Fixed`.
//! * No RGB rasterizer is part of `delta_plot`, and dependencies are not
//!   allowed. `render_delta_svg_bytes` preserves a byte-returning boundary for
//!   UTF-8 SVG bytes; it does not fabricate a raw RGB buffer.
//!
//! Project color constants `MASTAR_COLOR` and `LIGHT_COLOR` are not numerically
//! specified in the supplied source excerpt, so defaults preserve them
//! symbolically as `ColorSpec::MastaColor` and `ColorSpec::LightColor`.

use kuva::backend::svg::SvgBackend;
use kuva::plot::heatmap::Heatmap;
use kuva::plot::line::LinePlot;
use kuva::render::layout::Layout;
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;

#[cfg(feature = "rizzma")]
use rizzma::{core::color::Rgba, Figure};

/// Default Python `guide_color="w"`, kept symbolically and mapped to CSS
/// `white` only at the Kuva color boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColorSpec {
    MastaColor,
    LightColor,
    Named(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinRule {
    Auto,
    Sturges,
    FreedmanDiaconis,
    Fixed(usize),
}

impl Default for BinRule {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaTable {
    /// Original table column name, e.g. `"mass~(kg)"`.
    pub column: String,
    /// Unit used in annotation and removal of the `~(unit)` suffix.
    pub unit: String,
    /// `labelx` from Python; x label becomes `"{column} {label_x}"`.
    pub label_x: String,
    /// Selected `f"{column} {labelx}"` values in original row order.
    pub x_values: Vec<f64>,
    /// Selected `f"{delta_prefix}{column}"` values in original row order.
    pub delta_values: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaOptions {
    pub delta_prefix: String,
    pub lim_x: Option<[f64; 2]>,
    pub lim_y: Option<[f64; 2]>,
    pub filled_color: ColorSpec,
    pub dashed_color: ColorSpec,
    pub guide_color: ColorSpec,
    pub margins_color: ColorSpec,
    pub bins_x: BinRule,
    pub bins_y: BinRule,
}

impl Default for DeltaOptions {
    fn default() -> Self {
        Self {
            delta_prefix: "$\\delta$".to_owned(),
            lim_x: None,
            lim_y: None,
            filled_color: ColorSpec::MastaColor,
            dashed_color: ColorSpec::LightColor,
            guide_color: ColorSpec::Named("w".to_owned()),
            margins_color: ColorSpec::MastaColor,
            bins_x: BinRule::Auto,
            bins_y: BinRule::Auto,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SummaryStats {
    pub count: usize,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub p01: f64,
    pub p50: f64,
    pub p99: f64,
    pub max: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineStyle {
    Dotted,
    Solid,
    Dashed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Guide {
    pub y: f64,
    pub style: LineStyle,
    pub width: f64,
    pub color: ColorSpec,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaStyle {
    pub filled_color: ColorSpec,
    pub dashed_color: ColorSpec,
    pub guide_color: ColorSpec,
    pub margins_color: ColorSpec,
    pub marginal_alpha: f64,
    pub height_inches: f64,
    pub ratio: f64,
    pub space: f64,
}

impl DeltaStyle {
    fn from_options(options: &DeltaOptions) -> Self {
        Self {
            filled_color: options.filled_color.clone(),
            dashed_color: options.dashed_color.clone(),
            guide_color: options.guide_color.clone(),
            margins_color: options.margins_color.clone(),
            marginal_alpha: 1.0,
            height_inches: 7.0,
            ratio: 4.0,
            space: 0.2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PanelGeometry {
    pub figure_width: f64,
    pub figure_height: f64,
    pub joint: PanelRect,
    pub top_marginal: PanelRect,
    pub right_marginal: PanelRect,
}

impl PanelGeometry {
    /// Explicit composition geometry derived from the Python call's
    /// `height=7`, with seaborn JointGrid's default `ratio=4`, `space=0.2`.
    /// A 100 px/inch logical SVG size and a 56 px outer pad are used here;
    /// these are composition constants, not a claim about Matplotlib's exact
    /// internal subplot parameters.
    pub fn jointplot(height_inches: f64, ratio: f64, space: f64) -> Self {
        let figure = height_inches * 100.0;
        let pad = 56.0_f64.min(figure * 0.08);
        let denominator = ratio + 1.0 + space;
        let unit = (figure - 2.0 * pad) / denominator;
        let gap = unit * space;
        let joint_side = unit * ratio;

        let top = PanelRect {
            x: pad,
            y: pad,
            width: joint_side,
            height: unit,
        };
        let joint = PanelRect {
            x: pad,
            y: pad + unit + gap,
            width: joint_side,
            height: joint_side,
        };
        let right = PanelRect {
            x: pad + joint_side + gap,
            y: pad + unit + gap,
            width: unit,
            height: joint_side,
        };

        Self {
            figure_width: figure,
            figure_height: figure,
            joint,
            top_marginal: top,
            right_marginal: right,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaFigureData {
    pub column: String,
    pub column_name: String,
    pub unit: String,
    pub delta_prefix: String,
    pub x_label: String,
    pub y_label: String,

    /// Raw selected inputs, retained exactly in caller order.
    pub x_values: Vec<f64>,
    pub delta_values: Vec<f64>,

    pub x_summary: SummaryStats,
    pub delta_summary: SummaryStats,

    pub x_limits: [f64; 2],
    pub y_limits: [f64; 2],
    pub mean: f64,
    pub sigma: f64,

    pub joint_guides: Vec<Guide>,
    pub y_marginal_guides: Vec<Guide>,
    pub annotation: String,
    /// Matplotlib `ax_joint.transAxes` coordinates `(0.05, 0.05)`.
    pub annotation_fraction: [f64; 2],

    /// Histograms are computed from finite paired rows in original pair order.
    pub plot_x_samples: Vec<f64>,
    pub plot_delta_samples: Vec<f64>,

    /// Equal-width edges and counts. `joint_counts` is indexed `[y][x]`.
    pub joint_x_edges: Vec<f64>,
    pub joint_y_edges: Vec<f64>,
    pub joint_counts: Vec<Vec<u64>>,
    pub x_marginal_counts: Vec<u64>,
    pub y_marginal_counts: Vec<u64>,

    pub style: DeltaStyle,
    pub panels: PanelGeometry,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaError {
    RowCountMismatch { x: usize, delta: usize },
    NoFinitePairedRows,
    InvalidFixedBins(usize),
    NonFiniteAxisLimits,
}

impl std::fmt::Display for DeltaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RowCountMismatch { x, delta } => write!(
                f,
                "ValueError: selected x/delta columns have different lengths ({x} vs {delta})"
            ),
            Self::NoFinitePairedRows => {
                write!(f, "ValueError: no finite paired x/delta rows")
            }
            Self::InvalidFixedBins(n) => {
                write!(f, "ValueError: fixed histogram bin count must be positive, got {n}")
            }
            Self::NonFiniteAxisLimits => {
                write!(f, "ValueError: computed axis limits are not finite")
            }
        }
    }
}

impl std::error::Error for DeltaError {}

fn describe(values: &[f64]) -> SummaryStats {
    let mut finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();

    if finite.is_empty() {
        return SummaryStats {
            count: 0,
            mean: f64::NAN,
            std: f64::NAN,
            min: f64::NAN,
            p01: f64::NAN,
            p50: f64::NAN,
            p99: f64::NAN,
            max: f64::NAN,
        };
    }

    finite.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = finite.len();
    let mean = finite.iter().copied().sum::<f64>() / n as f64;
    let std = if n > 1 {
        let ss = finite
            .iter()
            .map(|v| {
                let d = *v - mean;
                d * d
            })
            .sum::<f64>();
        (ss / (n - 1) as f64).sqrt()
    } else {
        f64::NAN
    };

    SummaryStats {
        count: n,
        mean,
        std,
        min: finite[0],
        p01: percentile_sorted(&finite, 0.01),
        p50: percentile_sorted(&finite, 0.50),
        p99: percentile_sorted(&finite, 0.99),
        max: finite[n - 1],
    }
}

/// NumPy's default linear percentile interpolation.
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let h = q * (sorted.len() - 1) as f64;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let t = h - lo as f64;
        sorted[lo] + t * (sorted[hi] - sorted[lo])
    }
}

fn choose_bin_count(data: &[f64], rule: BinRule) -> Result<usize, DeltaError> {
    match rule {
        BinRule::Fixed(0) => Err(DeltaError::InvalidFixedBins(0)),
        BinRule::Fixed(n) => Ok(n),
        BinRule::Sturges => Ok(sturges_count(data.len())),
        BinRule::FreedmanDiaconis => Ok(fd_count(data)),
        BinRule::Auto => {
            let sturges = sturges_count(data.len());
            let fd = fd_count(data);
            Ok(sturges.max(fd).max(1))
        }
    }
}

fn sturges_count(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        ((n as f64).log2() + 1.0).ceil().max(1.0) as usize
    }
}

fn fd_count(data: &[f64]) -> usize {
    let n = data.len();
    if n <= 1 {
        return 1;
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = sorted[0];
    let max = sorted[n - 1];
    let span = max - min;
    if span == 0.0 || !span.is_finite() {
        return sturges_count(n);
    }

    let q25 = percentile_sorted(&sorted, 0.25);
    let q75 = percentile_sorted(&sorted, 0.75);
    let iqr = q75 - q25;
    let width = 2.0 * iqr * (n as f64).powf(-1.0 / 3.0);
    if width > 0.0 && width.is_finite() {
        (span / width).ceil().max(1.0) as usize
    } else {
        sturges_count(n)
    }
}

fn bin_edges(data: &[f64], rule: BinRule) -> Result<Vec<f64>, DeltaError> {
    let n_bins = choose_bin_count(data, rule)?;
    let min = data
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max = data
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    // NumPy expands a zero-width range by 0.5 on each side.
    let (lo, hi) = if min == max {
        (min - 0.5, max + 0.5)
    } else {
        (min, max)
    };

    let mut edges = Vec::with_capacity(n_bins + 1);
    edges.push(lo);
    for i in 1..n_bins {
        let t = i as f64 / n_bins as f64;
        edges.push(lo + (hi - lo) * t);
    }
    edges.push(hi);
    Ok(edges)
}

/// Right-open bins except the last, matching NumPy histogram edge convention.
fn bin_index(value: f64, edges: &[f64]) -> usize {
    let n_bins = edges.len() - 1;
    if value <= edges[0] {
        return 0;
    }
    if value >= edges[n_bins] {
        return n_bins - 1;
    }

    let mut lo = 0usize;
    let mut hi = edges.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if edges[mid] <= value {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.saturating_sub(1).min(n_bins - 1)
}

/// Numerical figure construction only; no SVG rendering occurs here.
pub fn delta_plot(
    table: &DeltaTable,
    options: &DeltaOptions,
) -> Result<DeltaFigureData, DeltaError> {
    if table.x_values.len() != table.delta_values.len() {
        return Err(DeltaError::RowCountMismatch {
            x: table.x_values.len(),
            delta: table.delta_values.len(),
        });
    }

    let x_summary = describe(&table.x_values);
    let delta_summary = describe(&table.delta_values);

    // Histograms use finite paired rows, preserving original pair order.
    let mut plot_x_samples = Vec::new();
    let mut plot_delta_samples = Vec::new();
    for (&x, &d) in table.x_values.iter().zip(table.delta_values.iter()) {
        if x.is_finite() && d.is_finite() {
            plot_x_samples.push(x);
            plot_delta_samples.push(d);
        }
    }
    if plot_x_samples.is_empty() {
        return Err(DeltaError::NoFinitePairedRows);
    }

    let mut x_limits = match options.lim_x {
        Some(v) => v,
        None => [
            x_summary.p01.min(delta_summary.p01),
            x_summary.p99.max(delta_summary.p99),
        ],
    };

    let mut y_limits = match options.lim_y {
        Some(v) => v,
        None => [delta_summary.p01, delta_summary.p99],
    };
    // Matches Python: yrange[1] *= 1.5 unconditionally.
    y_limits[1] *= 1.5;

    if !x_limits.iter().all(|v| v.is_finite()) || !y_limits.iter().all(|v| v.is_finite()) {
        return Err(DeltaError::NonFiniteAxisLimits);
    }

    let x_edges = bin_edges(&plot_x_samples, options.bins_x)?;
    let y_edges = bin_edges(&plot_delta_samples, options.bins_y)?;
    let nx = x_edges.len() - 1;
    let ny = y_edges.len() - 1;

    let mut joint_counts = vec![vec![0_u64; nx]; ny];
    for (&x, &d) in plot_x_samples.iter().zip(plot_delta_samples.iter()) {
        let xi = bin_index(x, &x_edges);
        let yi = bin_index(d, &y_edges);
        joint_counts[yi][xi] += 1;
    }

    let mut x_marginal_counts = vec![0_u64; nx];
    let mut y_marginal_counts = vec![0_u64; ny];
    for (yi, row) in joint_counts.iter().enumerate() {
        for (xi, &count) in row.iter().enumerate() {
            x_marginal_counts[xi] += count;
            y_marginal_counts[yi] += count;
        }
    }

    let mean = delta_summary.mean;
    let sigma = delta_summary.std;

    let make_guide = |y: f64, style: LineStyle| Guide {
        y,
        style,
        width: 0.7,
        color: options.guide_color.clone(),
    };

    // Python call order:
    //   axhline( default y=0, ls=":" )
    //   axhline( mu,        ls="-" )
    //   axhline( mu-sigma,  ls="--" )
    //   axhline( mu+sigma,  ls="--" )
    let joint_guides = vec![
        make_guide(0.0, LineStyle::Dotted),
        make_guide(mean, LineStyle::Solid),
        make_guide(mean - sigma, LineStyle::Dashed),
        make_guide(mean + sigma, LineStyle::Dashed),
    ];
    // The same four lines are applied to ax_marg_y.
    let y_marginal_guides = joint_guides.clone();

    let column_name = if table.unit.is_empty() {
        table.column.clone()
    } else {
        table
            .column
            .replace(&format!("~({})", table.unit), "")
    };

    let x_label = format!("{} {}", table.column, table.label_x);
    let y_label = format!("{}{}", options.delta_prefix, table.column);

    let annotation = format!(
        "{}{}$\\,={:.2}\\pm~{:.2}\\,${}",
        options.delta_prefix, column_name, mean, sigma, table.unit
    );

    let style = DeltaStyle::from_options(options);
    let panels = PanelGeometry::jointplot(
        style.height_inches,
        style.ratio,
        style.space,
    );

    Ok(DeltaFigureData {
        column: table.column.clone(),
        column_name,
        unit: table.unit.clone(),
        delta_prefix: options.delta_prefix.clone(),
        x_label,
        y_label,
        x_values: table.x_values.clone(),
        delta_values: table.delta_values.clone(),
        x_summary,
        delta_summary,
        x_limits,
        y_limits,
        mean,
        sigma,
        joint_guides,
        y_marginal_guides,
        annotation,
        annotation_fraction: [0.05, 0.05],
        plot_x_samples,
        plot_delta_samples,
        joint_x_edges: x_edges,
        joint_y_edges: y_edges,
        joint_counts,
        x_marginal_counts,
        y_marginal_counts,
        style,
        panels,
    })
}

fn kuva_color(color: &ColorSpec) -> Option<&str> {
    match color {
        ColorSpec::Named(name) if name == "w" => Some("white"),
        ColorSpec::Named(name) => Some(name.as_str()),
        ColorSpec::MastaColor | ColorSpec::LightColor => None,
    }
}

fn histogram_outline(edges: &[f64], heights: impl Iterator<Item = f64>) -> Vec<(f64, f64)> {
    let mut points = vec![(edges[0], 0.0)];
    for (bin, height) in edges.windows(2).zip(heights) {
        points.extend([(bin[0], height), (bin[1], height)]);
    }
    points.push((edges[edges.len() - 1], 0.0));
    points
}

fn styled_guide(line: LinePlot, guide: &Guide) -> LinePlot {
    let line = if let Some(color) = kuva_color(&guide.color) {
        line.with_color(color)
    } else {
        line
    };
    match guide.style {
        LineStyle::Solid => line,
        LineStyle::Dashed => line.with_dashed(),
        LineStyle::Dotted => line.with_dotted(),
    }
}

fn render_joint_panel_kuva(fig: &DeltaFigureData) -> String {
    let x = &fig.joint_x_edges;
    let y = &fig.joint_y_edges;
    let rows: Vec<Vec<f64>> = fig.joint_counts.iter()
        .map(|row| row.iter().map(|&count| count as f64).collect()).collect();
    let heatmap = Heatmap::new().with_data(rows).with_cell_size(1.0)
        .with_x_range(x[0], x[x.len() - 1])
        .with_y_range(y[0], y[y.len() - 1]);
    let mut plots = vec![Plot::Heatmap(heatmap)];
    for guide in &fig.joint_guides {
        if guide.y >= fig.y_limits[0] && guide.y <= fig.y_limits[1] {
            let line = LinePlot::new().with_data(vec![
                (fig.x_limits[0], guide.y), (fig.x_limits[1], guide.y)]);
            plots.push(Plot::Line(styled_guide(line, guide)));
        }
    }
    let layout = Layout::auto_from_plots(&plots)
        .with_x_axis_min(fig.x_limits[0]).with_x_axis_max(fig.x_limits[1])
        .with_y_axis_min(fig.y_limits[0]).with_y_axis_max(fig.y_limits[1])
        .with_x_label(fig.x_label.as_str()).with_y_label(fig.y_label.as_str());
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_joint_panel(fig: &DeltaFigureData) -> String {
    crate::plot_dispatch!(render_joint_panel_kuva(fig), render_joint_panel_rizzma(fig))
}

#[cfg(feature = "rizzma")]
fn rizzma_color(color: &ColorSpec) -> Option<Rgba> {
    let hex = match color {
        ColorSpec::MastaColor | ColorSpec::LightColor => return None,
        ColorSpec::Named(name) => match name.as_str() {
            "w" | "white" => "#ffffff",
            "k" | "black" => "#000000",
            "r" | "red" => "#ff0000",
            "g" | "green" => "#008000",
            "b" | "blue" => "#0000ff",
            "c" | "cyan" => "#00ffff",
            "m" | "magenta" => "#ff00ff",
            "y" | "yellow" => "#ffff00",
            other if other.starts_with('#') => other,
            _ => {
                // NOTE(rizzma): no named CSS-colour constructor is exposed; unknown names fall back to the Rizzma default colour.
                return None;
            }
        },
    };
    Some(Rgba::from_hex(hex).expect("constant hexadecimal color"))
}

#[cfg(feature = "rizzma")]
fn rizzma_dashes(style: LineStyle, linewidth: f64) -> Option<(f64, Vec<f64>)> {
    match style {
        LineStyle::Solid => None,
        LineStyle::Dashed => Some((0.0, vec![3.7 * linewidth, 1.6 * linewidth])),
        LineStyle::Dotted => Some((0.0, vec![1.0 * linewidth, 1.65 * linewidth])),
    }
}

#[cfg(feature = "rizzma")]
fn render_joint_panel_rizzma(fig: &DeltaFigureData) -> String {
    let x = &fig.joint_x_edges;
    let y = &fig.joint_y_edges;
    let ncols = x.len().saturating_sub(1);
    let nrows = y.len().saturating_sub(1);

    // Rizzma image rows run from bottom to top, while the Kuva heatmap's
    // first row is rendered at the top; reverse only the drawing order.
    let rows: Vec<f64> = fig
        .joint_counts
        .iter()
        .rev()
        .flat_map(|row| row.iter().map(|&count| count as f64))
        .collect();

    let mut figure = Figure::new(8.0, 6.0);
    {
        let ax = figure.add_axes(0.12, 0.14, 0.84, 0.80);
        ax.set_xlabel(fig.x_label.as_str())
            .set_ylabel(fig.y_label.as_str());
        ax.set_xlim(fig.x_limits[0], fig.x_limits[1]);
        ax.set_ylim(fig.y_limits[0], fig.y_limits[1]);

        for guide in &fig.joint_guides {
            if guide.y >= fig.y_limits[0] && guide.y <= fig.y_limits[1] {
                let xs = [fig.x_limits[0], fig.x_limits[1]];
                let ys = [guide.y, guide.y];
                if let Some(color) = rizzma_color(&guide.color) {
                    ax.plot(&xs, &ys)
                        .set_color(color)
                        .set_linewidth(guide.width)
                        .set_zorder(10.0)
                        .set_dashes(rizzma_dashes(guide.style, guide.width));
                } else {
                    ax.plot(&xs, &ys)
                        .set_linewidth(guide.width)
                        .set_zorder(10.0)
                        .set_dashes(rizzma_dashes(guide.style, guide.width));
                }
            }
        }
    }

    let extent = [x[0], x[x.len() - 1], y[0], y[y.len() - 1]];
    figure.axes_mut()[0]
        .imshow(&rows, nrows, ncols)
        .set_extent(extent)
        .cmap("viridis");
    crate::plot_backend::rizzma_svg(&figure)
}

fn render_top_marginal(fig: &DeltaFigureData) -> String {
    render_marginal(&fig.joint_x_edges, &fig.x_marginal_counts, fig.x_limits, &[])
}

fn render_right_marginal(fig: &DeltaFigureData) -> String {
    render_marginal(&fig.joint_y_edges, &fig.y_marginal_counts, fig.y_limits, &fig.y_marginal_guides)
}

fn render_marginal_kuva(edges: &[f64], counts: &[u64], limits: [f64; 2], guides: &[Guide]) -> String {
    let outline = histogram_outline(edges, counts.iter().map(|&count| count as f64));
    let mut plots = vec![Plot::Line(LinePlot::new().with_data(outline))];
    let top = counts.iter().copied().max().unwrap_or(1) as f64;
    for guide in guides {
        if guide.y >= limits[0] && guide.y <= limits[1] {
            let line = LinePlot::new().with_data(vec![(guide.y, 0.0), (guide.y, top)]);
            plots.push(Plot::Line(styled_guide(line, guide)));
        }
    }
    let layout = Layout::auto_from_plots(&plots)
        .with_x_axis_min(limits[0]).with_x_axis_max(limits[1]);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_marginal(edges: &[f64], counts: &[u64], limits: [f64; 2], guides: &[Guide]) -> String {
    crate::plot_dispatch!(render_marginal_kuva(edges, counts, limits, guides), render_marginal_rizzma(edges, counts, limits, guides))
}

#[cfg(feature = "rizzma")]
fn render_marginal_rizzma(edges: &[f64], counts: &[u64], limits: [f64; 2], guides: &[Guide]) -> String {
    let outline = histogram_outline(edges, counts.iter().map(|&count| count as f64));
    let outline_x: Vec<f64> = outline.iter().map(|&(x, _)| x).collect();
    let outline_y: Vec<f64> = outline.iter().map(|&(_, y)| y).collect();
    let top = counts.iter().copied().max().unwrap_or(1) as f64;

    let mut figure = Figure::new(8.0, 6.0);
    let ax = figure.add_axes(0.12, 0.14, 0.84, 0.80);
    ax.set_xlim(limits[0], limits[1]);
    ax.plot(&outline_x, &outline_y);

    for guide in guides {
        if guide.y >= limits[0] && guide.y <= limits[1] {
            let xs = [guide.y, guide.y];
            let ys = [0.0, top];
            if let Some(color) = rizzma_color(&guide.color) {
                ax.plot(&xs, &ys)
                    .set_color(color)
                    .set_linewidth(guide.width)
                    .set_dashes(rizzma_dashes(guide.style, guide.width));
            } else {
                ax.plot(&xs, &ys)
                    .set_linewidth(guide.width)
                    .set_dashes(rizzma_dashes(guide.style, guide.width));
            }
        }
    }

    crate::plot_backend::rizzma_svg(&figure)
}

#[derive(Clone, Debug)]
pub struct DeltaSvgPanels {
    pub joint_svg: String,
    pub top_svg: String,
    pub right_svg: String,
    pub geometry: PanelGeometry,
    pub annotation: String,
    pub annotation_fraction: [f64; 2],
}

/// Renders only Kuva single-panel scenes. Composition is kept explicit.
pub fn render_delta_svg_panels(fig: &DeltaFigureData) -> DeltaSvgPanels {
    DeltaSvgPanels {
        joint_svg: render_joint_panel(fig),
        top_svg: render_top_marginal(fig),
        right_svg: render_right_marginal(fig),
        geometry: fig.panels.clone(),
        annotation: format!(
            "{}{} = {:.2} ± {:.2} {}", fig.delta_prefix.replace(r"$\delta$", "δ"),
            fig.column_name, fig.mean, fig.sigma, fig.unit,
        ),
        annotation_fraction: fig.annotation_fraction,
    }
}

fn svg_fragment(svg: &str) -> &str {
    match svg.find("<svg") {
        Some(index) => &svg[index..],
        None => svg,
    }
}

fn parse_svg_length_attr(open_tag: &str, name: &str) -> Option<f64> {
    let needle = format!("{}=\"", name);
    let start = open_tag.find(&needle)? + needle.len();
    let rest = &open_tag[start..];
    let end = rest.find('"')?;
    let raw = rest[..end].trim().trim_end_matches("px");
    raw.parse::<f64>().ok().filter(|v| *v > 0.0)
}

fn intrinsic_size(svg: &str) -> (f64, f64) {
    let fragment = svg_fragment(svg);
    let open_end = fragment.find('>').unwrap_or(fragment.len());
    let open_tag = &fragment[..open_end];
    (
        parse_svg_length_attr(open_tag, "width").unwrap_or(800.0),
        parse_svg_length_attr(open_tag, "height").unwrap_or(600.0),
    )
}

fn embed_svg(svg: &str, rect: PanelRect) -> String {
    let fragment = svg_fragment(svg);
    let (w, h) = intrinsic_size(svg);
    let sx = rect.width / w;
    let sy = rect.height / h;
    format!(
        "<g transform=\"translate({:.4} {:.4}) scale({:.6} {:.6})\">{}</g>",
        rect.x, rect.y, sx, sy, fragment
    )
}

/// Rotates a vertical histogram by -90 degrees so its value axis becomes the
/// shared vertical delta axis.
fn embed_svg_rotated_ccw(svg: &str, rect: PanelRect) -> String {
    let fragment = svg_fragment(svg);
    let (w, h) = intrinsic_size(svg);
    let sx = rect.height / w;
    let sy = rect.width / h;
    format!(
        "<g transform=\"translate({:.4} {:.4}) rotate(-90) scale({:.6} {:.6})\">{}</g>",
        rect.x,
        rect.y + rect.height,
        sx,
        sy,
        fragment
    )
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Explicit three-panel SVG composition. The joint and top panels are placed
/// normally; the right marginal is rotated from Kuva's vertical Histogram.
pub fn compose_delta_svg(panels: &DeltaSvgPanels) -> String {
    let g = &panels.geometry;

    let top = embed_svg(&panels.top_svg, g.top_marginal);
    let joint = embed_svg(&panels.joint_svg, g.joint);
    let right = embed_svg_rotated_ccw(&panels.right_svg, g.right_marginal);

    // Matplotlib transAxes has (0, 0) at the lower-left of the joint axes.
    let text_x = g.joint.x + panels.annotation_fraction[0] * g.joint.width;
    let text_y = g.joint.y
        + (1.0 - panels.annotation_fraction[1]) * g.joint.height;

    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{:.0}\" height=\"{:.0}\" viewBox=\"0 0 {:.0} {:.0}\">\
         <rect x=\"0\" y=\"0\" width=\"{:.0}\" height=\"{:.0}\" fill=\"white\"/>\
         {}{}{}\
         <text x=\"{:.3}\" y=\"{:.3}\" text-anchor=\"start\" font-family=\"sans-serif\" \
               font-size=\"10\" fill=\"black\">{}</text>\
         </svg>",
        g.figure_width,
        g.figure_height,
        g.figure_width,
        g.figure_height,
        g.figure_width,
        g.figure_height,
        top,
        joint,
        right,
        text_x,
        text_y,
        xml_escape(&panels.annotation)
    )
}

pub fn render_delta_svg(fig: &DeltaFigureData) -> String {
    let panels = render_delta_svg_panels(fig);
    compose_delta_svg(&panels)
}

/// Preserves a byte-returning API boundary without introducing a rasterizer
/// dependency. The bytes are UTF-8 SVG, not RGB pixels.
pub fn render_delta_svg_bytes(fig: &DeltaFigureData) -> Vec<u8> {
    render_delta_svg(fig).into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nonsymmetric_table() -> DeltaTable {
        DeltaTable {
            column: "mass~(kg)".to_owned(),
            unit: "kg".to_owned(),
            label_x: "px".to_owned(),
            // Deliberately not sorted; delta has both signs and skew.
            x_values: vec![2.0, 1.0, 7.0, 3.0, 9.0, 4.0, 8.0, 5.0],
            delta_values: vec![-4.0, -1.0, 6.0, 0.0, 9.0, 2.0, -3.0, 1.0],
        }
    }

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ~= {b} within {eps}"
        );
    }

    #[test]
    fn defaults_input_order_and_delta_sign_are_preserved() {
        let table = nonsymmetric_table();
        let fig = delta_plot(&table, &DeltaOptions::default()).unwrap();

        assert_eq!(fig.x_values, table.x_values);
        assert_eq!(fig.delta_values, table.delta_values);

        // Delta sign sequence in original input order.
        assert!(fig.delta_values[0] < 0.0);
        assert!(fig.delta_values[1] < 0.0);
        assert!(fig.delta_values[2] > 0.0);
        assert_eq!(fig.delta_values[3], 0.0);
        assert!(fig.delta_values[4] > 0.0);
        assert!(fig.delta_values[5] > 0.0);
        assert!(fig.delta_values[6] < 0.0);
        assert!(fig.delta_values[7] > 0.0);

        assert_close(fig.delta_summary.min, -4.0, 1e-12);
        assert_close(fig.delta_summary.max, 9.0, 1e-12);
        assert_close(fig.delta_summary.mean, 1.25, 1e-12);

        let defaults = DeltaOptions::default();
        assert_eq!(defaults.delta_prefix, "$\\delta$");
        assert_eq!(defaults.lim_x, None);
        assert_eq!(defaults.lim_y, None);
        assert_eq!(defaults.filled_color, ColorSpec::MastaColor);
        assert_eq!(defaults.dashed_color, ColorSpec::LightColor);
        assert_eq!(defaults.guide_color, ColorSpec::Named("w".to_owned()));
        assert_eq!(defaults.margins_color, ColorSpec::MastaColor);
        assert_eq!(fig.style.marginal_alpha, 1.0);
        assert_eq!(fig.style.height_inches, 7.0);
    }

    #[test]
    fn joint_and_marginal_bin_populations_match_fixed_bins() {
        let table = nonsymmetric_table();
        let options = DeltaOptions {
            bins_x: BinRule::Fixed(2),
            bins_y: BinRule::Fixed(3),
            ..DeltaOptions::default()
        };

        let fig = delta_plot(&table, &options).unwrap();

        // Shape: 3 y-bins x 2 x-bins.
        assert_eq!(fig.joint_counts.len(), 3);
        assert!(fig.joint_counts.iter().all(|row| row.len() == 2));

        // y rows: [-4, 1/3), [1/3, 14/3), [14/3, 9]
        // x bins: [1, 5), [5, 9]
        assert_eq!(
            fig.joint_counts,
            vec![
                vec![3, 1],
                vec![1, 1],
                vec![0, 2],
            ]
        );

        // Marginals must be consistent sums of the joint populations.
        assert_eq!(fig.x_marginal_counts, vec![4, 4]);
        assert_eq!(fig.y_marginal_counts, vec![4, 2, 2]);
        assert_eq!(fig.joint_counts.iter().map(|r| r.iter().sum::<u64>()).sum::<u64>(), 8);

        // Negative/zero deltas occupy the lowest y bin; the highest positive
        // deltas occupy the highest y bin.
        assert_eq!(fig.y_marginal_counts[0], 4);
        assert_eq!(fig.y_marginal_counts[2], 2);
    }

    #[test]
    fn axis_limits_guides_units_and_annotation_match_python() {
        let table = nonsymmetric_table();
        let fig = delta_plot(&table, &DeltaOptions::default()).unwrap();

        // n=8 linear percentiles:
        // x p01=1.07, p99=8.93; delta p01=-3.93, p99=8.79.
        // xlim combines x and delta percentiles; ymax is 1.5 * delta p99.
        assert_close(fig.x_limits[0], -3.93, 1e-12);
        assert_close(fig.x_limits[1], 8.93, 1e-12);
        assert_close(fig.y_limits[0], -3.93, 1e-12);
        assert_close(fig.y_limits[1], 13.185, 1e-12);

        let sigma_expected = (135.5_f64 / 7.0).sqrt();
        assert_close(fig.sigma, sigma_expected, 1e-12);

        // Guide order and styles: 0 dotted, mu solid, mu-sigma dashed,
        // mu+sigma dashed; duplicated on the y marginal.
        assert_eq!(fig.joint_guides.len(), 4);
        assert_eq!(fig.joint_guides, fig.y_marginal_guides);

        assert_close(fig.joint_guides[0].y, 0.0, 1e-12);
        assert_eq!(fig.joint_guides[0].style, LineStyle::Dotted);

        assert_close(fig.joint_guides[1].y, 1.25, 1e-12);
        assert_eq!(fig.joint_guides[1].style, LineStyle::Solid);

        assert_close(fig.joint_guides[2].y, 1.25 - sigma_expected, 1e-12);
        assert_eq!(fig.joint_guides[2].style, LineStyle::Dashed);

        assert_close(fig.joint_guides[3].y, 1.25 + sigma_expected, 1e-12);
        assert_eq!(fig.joint_guides[3].style, LineStyle::Dashed);

        assert!(fig.joint_guides.iter().all(|g| g.width == 0.7));
        assert!(fig
            .joint_guides
            .iter()
            .all(|g| g.color == ColorSpec::Named("w".to_owned())));

        // Unit removal, labels, and annotation text.
        assert_eq!(fig.column_name, "mass");
        assert_eq!(fig.x_label, "mass~(kg) px");
        assert_eq!(fig.y_label, "$\\delta$mass~(kg)");
        assert_eq!(
            fig.annotation,
            r"$\delta$mass$\,=1.25\pm~4.40\,$kg"
        );
        assert_eq!(fig.annotation_fraction, [0.05, 0.05]);
    }

    #[test]
    fn explicit_limits_keep_x_and_scale_only_ymax() {
        let table = nonsymmetric_table();
        let options = DeltaOptions {
            lim_x: Some([0.0, 10.0]),
            lim_y: Some([-2.0, 4.0]),
            ..DeltaOptions::default()
        };

        let fig = delta_plot(&table, &options).unwrap();
        assert_eq!(fig.x_limits, [0.0, 10.0]);
        assert_eq!(fig.y_limits[0], -2.0);
        assert_close(fig.y_limits[1], 6.0, 1e-12);
    }

    #[test]
    fn errors_are_explicit() {
        let mut bad_len = nonsymmetric_table();
        bad_len.delta_values.pop();
        assert!(matches!(
            delta_plot(&bad_len, &DeltaOptions::default()),
            Err(DeltaError::RowCountMismatch { .. })
        ));

        let no_finite = DeltaTable {
            column: "mass".to_owned(),
            unit: String::new(),
            label_x: "px".to_owned(),
            x_values: vec![f64::NAN, f64::INFINITY],
            delta_values: vec![f64::NAN, 1.0],
        };
        assert_eq!(
            delta_plot(&no_finite, &DeltaOptions::default()),
            Err(DeltaError::NoFinitePairedRows)
        );

        let options = DeltaOptions {
            bins_x: BinRule::Fixed(0),
            ..DeltaOptions::default()
        };
        assert_eq!(
            delta_plot(&nonsymmetric_table(), &options),
            Err(DeltaError::InvalidFixedBins(0))
        );

        let options = DeltaOptions {
            lim_x: Some([f64::NAN, 1.0]),
            ..DeltaOptions::default()
        };
        assert_eq!(
            delta_plot(&nonsymmetric_table(), &options),
            Err(DeltaError::NonFiniteAxisLimits)
        );
    }
}
