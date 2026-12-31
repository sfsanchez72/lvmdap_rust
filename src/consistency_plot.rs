//! Port of `consistency_plot` to Rust 2021 using Kuva 0.6.0.
//!
//! Adapter boundary:
//! - Python accepts a pandas-like `comparison_table`. This module accepts only the pure typed
//!   [`ComparisonTable`], whose columns are `Vec<Option<f64>>` in row order. An external adapter
//!   must build that table from a DataFrame/HDU and map missing values to `None`.
//! - The function looks up columns named `"{column} {labelx}"` and `"{column} {labely}"`,
//!   matching the Python string construction.
//! - [`rgb_bytes`] is the RGB boundary and returns `[u8; 3]` bytes.
//!
//! SciPy/Seaborn parity gap:
//! - No SciPy `gaussian_kde` is available. This module implements a Scott-bandwidth Gaussian
//!   KDE on a fixed grid, marginal Gaussian KDEs, and marching-squares contours. Grid placement,
//!   covariance/bandwidth details, boundary handling, and iso-proportion thresholding are not
//!   bit-identical to SciPy/Seaborn.
//! - Verified Kuva APIs do not expose filled contour polygons, marginal area fills, dashed
//!   strokes, text annotations, or a custom heatmap color extent. Filled KDE levels are retained
//!   numerically and rendered as palette-colored contour boundaries; dashed strokes are emulated
//!   by segmented line plots. Text annotations are retained in figure data but are not rendered.
//! - Explicit panel geometry is retained for SVG composition, using Kuva single-panel rendering
//!   and string-level SVG placement.

use std::cmp::Ordering;
use std::f64::consts::PI;
use std::fmt;

/// RGB/CSS color boundary. Named colors are static; dynamic colors must use RGB bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Rgb([u8; 3]),
    Named(&'static str),
}

impl Color {
    pub fn as_kuva_color(&self) -> String {
        match self {
            Color::Rgb([r, g, b]) => format!("#{:02x}{:02x}{:02x}", r, g, b),
            Color::Named(name) => (*name).to_string(),
        }
    }
}

/// Preserves the RGB API boundary: returns bytes, not a CSS string.
pub fn rgb_bytes(color: &Color) -> [u8; 3] {
    match color {
        Color::Rgb(rgb) => *rgb,
        Color::Named(name) => parse_named_rgb(name),
    }
}

fn parse_named_rgb(name: &str) -> [u8; 3] {
    let trimmed = name.trim();
    if let Some(hex) = trimmed.strip_prefix('#') {
        if hex.len() == 6 && hex.is_ascii() {
            let r = u8::from_str_radix(&hex[0..2], 16);
            let g = u8::from_str_radix(&hex[2..4], 16);
            let b = u8::from_str_radix(&hex[4..6], 16);
            if let (Ok(r), Ok(g), Ok(b)) = (r, g, b) {
                return [r, g, b];
            }
        }
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "white" | "w" => [255, 255, 255],
        "black" | "k" => [0, 0, 0],
        "red" => [255, 0, 0],
        "green" => [0, 128, 0],
        "blue" => [0, 0, 255],
        "gray" | "grey" => [128, 128, 128],
        "lightgray" | "lightgrey" => [211, 211, 211],
        "transparent" => [0, 0, 0],
        _ => [0, 0, 0],
    }
}

// Source excerpt does not define the project palette constants. These fallbacks preserve the
// named roles and default level/modal behavior; an adapter may override them in options.
pub const QUARTILE_PALETTE: [Color; 4] = [
    Color::Rgb([8, 48, 107]),
    Color::Rgb([33, 113, 181]),
    Color::Rgb([107, 174, 214]),
    Color::Rgb([198, 219, 239]),
];
pub const LIGHT_COLOR: Color = Color::Named("lightgray");
pub const MASTAR_COLOR: Color = Color::Rgb([31, 119, 180]);

#[derive(Debug, Clone, PartialEq)]
pub enum ConsistencyError {
    MissingColumn(String),
    ColumnLengthMismatch { x: usize, y: usize },
    InsufficientValues { column: String, count: usize },
    TooFewPairedValues(usize),
    NonFiniteLimits(f64, f64),
    DegenerateRange(f64, f64),
    InvalidLevel(f64),
    InvalidGridSize(usize),
    SingularCovariance,
    EmptyDensityGrid,
}

impl fmt::Display for ConsistencyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConsistencyError::MissingColumn(name) => {
                write!(f, "missing required column: {name}")
            }
            ConsistencyError::ColumnLengthMismatch { x, y } => {
                write!(f, "x/y column length mismatch: {x} != {y}")
            }
            ConsistencyError::InsufficientValues { column, count } => {
                write!(f, "column {column} has insufficient finite values: {count}")
            }
            ConsistencyError::TooFewPairedValues(count) => {
                write!(f, "too few finite paired values: {count}")
            }
            ConsistencyError::NonFiniteLimits(a, b) => {
                write!(f, "non-finite limits: ({a}, {b})")
            }
            ConsistencyError::DegenerateRange(a, b) => {
                write!(f, "degenerate range: ({a}, {b})")
            }
            ConsistencyError::InvalidLevel(level) => {
                write!(f, "invalid KDE probability level: {level}")
            }
            ConsistencyError::InvalidGridSize(size) => {
                write!(f, "invalid grid size: {size}")
            }
            ConsistencyError::SingularCovariance => {
                write!(f, "singular covariance/bandwidth")
            }
            ConsistencyError::EmptyDensityGrid => {
                write!(f, "density grid has no positive mass")
            }
        }
    }
}

impl std::error::Error for ConsistencyError {}

/// Pure typed replacement for the pandas-like comparison table.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComparisonTable {
    pub columns: Vec<(String, Vec<Option<f64>>)>,
}

impl ComparisonTable {
    pub fn new() -> Self {
        Self { columns: Vec::new() }
    }

    pub fn add_column(&mut self, name: impl Into<String>, values: Vec<Option<f64>>) {
        self.columns.push((name.into(), values));
    }

    pub fn column(&self, name: &str) -> Option<&[Option<f64>]> {
        self.columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, values)| values.as_slice())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FigureGeometry {
    pub width: f64,
    pub height: f64,
    pub joint: Rect,
    pub marginal_x: Rect,
    pub marginal_y: Rect,
}

impl Default for FigureGeometry {
    fn default() -> Self {
        // Seaborn jointplot(height=7) is treated as 700x700 px at 100 dpi.
        Self {
            width: 700.0,
            height: 700.0,
            joint: Rect { x: 80.0, y: 80.0, width: 540.0, height: 540.0 },
            marginal_x: Rect { x: 80.0, y: 20.0, width: 540.0, height: 50.0 },
            marginal_y: Rect { x: 630.0, y: 80.0, width: 50.0, height: 540.0 },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsistencyOptions {
    pub lims: Option<(f64, f64)>,
    pub filled_levels: Vec<f64>,
    pub dashed_levels: Vec<f64>,
    pub filled_palette: Vec<Color>,
    pub dashed_color: Color,
    pub guide_color: Color,
    pub margins_color: Color,
    pub grid_size: usize,
    pub marginal_grid_size: usize,
    pub geometry: FigureGeometry,
}

impl Default for ConsistencyOptions {
    fn default() -> Self {
        Self {
            lims: None,
            filled_levels: vec![0.25, 0.50, 0.75, 1.00],
            dashed_levels: vec![0.05],
            filled_palette: QUARTILE_PALETTE.to_vec(),
            dashed_color: LIGHT_COLOR,
            guide_color: Color::Named("white"),
            margins_color: MASTAR_COLOR,
            grid_size: 200,
            marginal_grid_size: 200,
            geometry: FigureGeometry::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisMode {
    Linear,
    Log10Guides,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineStyle {
    Solid,
    Dashed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DensityGrid {
    pub nx: usize,
    pub ny: usize,
    pub x0: f64,
    pub y0: f64,
    pub dx: f64,
    pub dy: f64,
    /// Row-major: `values[iy * nx + ix]`.
    pub values: Vec<f64>,
}

impl DensityGrid {
    pub fn new(
        nx: usize,
        ny: usize,
        x0: f64,
        y0: f64,
        dx: f64,
        dy: f64,
        values: Vec<f64>,
    ) -> Self {
        Self { nx, ny, x0, y0, dx, dy, values }
    }

    pub fn value(&self, ix: usize, iy: usize) -> f64 {
        self.values[iy * self.nx + ix]
    }

    pub fn total_mass(&self) -> f64 {
        self.values.iter().sum::<f64>() * self.dx * self.dy
    }

    pub fn max_value(&self) -> f64 {
        self.values
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, |a, b| a.max(b))
    }

    pub fn mass_at_least(&self, threshold: f64) -> f64 {
        let area = self.dx * self.dy;
        self.values
            .iter()
            .filter(|&&v| v >= threshold)
            .map(|&v| v * area)
            .sum()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContourLevel {
    pub probability: f64,
    pub threshold: f64,
    pub polylines: Vec<Vec<(f64, f64)>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointKdeData {
    pub grid: DensityGrid,
    pub filled_levels: Vec<ContourLevel>,
    pub dashed_levels: Vec<ContourLevel>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarginalKdeData {
    pub grid: Vec<f64>,
    pub density: Vec<f64>,
    pub bandwidth: f64,
    pub mean: f64,
    pub sigma: f64,
    pub sample_size: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GuideLine {
    pub points: Vec<(f64, f64)>,
    pub style: LineStyle,
    pub width: f64,
    pub color: Color,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerticalGuide {
    pub x: f64,
    pub style: LineStyle,
    pub width: f64,
    pub color: Color,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HorizontalGuide {
    pub y: f64,
    pub style: LineStyle,
    pub width: f64,
    pub color: Color,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChartAnnotation {
    pub text: String,
    pub axes_x: f64,
    pub axes_y: f64,
    pub horizontal_align: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FigureLabels {
    pub x: String,
    pub y: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FigureStyle {
    pub filled_palette: Vec<Color>,
    pub dashed_color: Color,
    pub guide_color: Color,
    pub margins_color: Color,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConsistencyFigure {
    pub labels: FigureLabels,
    pub unit: String,
    pub axis_mode: AxisMode,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
    pub geometry: FigureGeometry,
    pub style: FigureStyle,
    pub joint: JointKdeData,
    pub marginal_x: MarginalKdeData,
    pub marginal_y: MarginalKdeData,
    pub guides: Vec<GuideLine>,
    pub marginal_x_guides: Vec<VerticalGuide>,
    pub marginal_y_guides: Vec<HorizontalGuide>,
    pub annotations: Vec<ChartAnnotation>,
}

#[derive(Debug, Clone, Copy)]
struct Summary {
    mean: f64,
    sigma: f64,
    p01: f64,
    p99: f64,
}

fn finite_values(column: &[Option<f64>]) -> Vec<f64> {
    let mut out = Vec::new();
    for value in column {
        if let Some(x) = *value {
            if x.is_finite() {
                out.push(x);
            }
        }
    }
    out
}

fn extract_finite_pairs(xs: &[Option<f64>], ys: &[Option<f64>]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let n = xs.len().min(ys.len());
    for i in 0..n {
        if let (Some(x), Some(y)) = (xs[i], ys[i]) {
            if x.is_finite() && y.is_finite() {
                out.push((x, y));
            }
        }
    }
    out
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (sorted.len() - 1) as f64 * q.clamp(0.0, 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize(values: &[f64], column: &str) -> Result<Summary, ConsistencyError> {
    if values.len() < 2 {
        return Err(ConsistencyError::InsufficientValues {
            column: column.to_string(),
            count: values.len(),
        });
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|v| {
            let d = *v - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    let sigma = variance.sqrt();
    if !sigma.is_finite() {
        return Err(ConsistencyError::SingularCovariance);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    Ok(Summary {
        mean,
        sigma,
        p01: quantile_sorted(&sorted, 0.01),
        p99: quantile_sorted(&sorted, 0.99),
    })
}

fn sorted_range(range: (f64, f64)) -> (f64, f64) {
    if range.0 <= range.1 {
        range
    } else {
        (range.1, range.0)
    }
}

fn compute_bivariate_kde(
    points: &[(f64, f64)],
    grid_size: usize,
) -> Result<DensityGrid, ConsistencyError> {
    if grid_size < 2 {
        return Err(ConsistencyError::InvalidGridSize(grid_size));
    }
    if points.len() < 2 {
        return Err(ConsistencyError::TooFewPairedValues(points.len()));
    }
    let n_usize = points.len();
    let n = n_usize as f64;
    let mx = points.iter().map(|p| p.0).sum::<f64>() / n;
    let my = points.iter().map(|p| p.1).sum::<f64>() / n;

    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for &(x, y) in points {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let denom = (n_usize - 1) as f64;
    let cov_xx = sxx / denom;
    let cov_yy = syy / denom;
    let cov_xy = sxy / denom;

    // Scott's rule for d=2: n^(-1/(d+4)) = n^(-1/6).
    let factor = n.powf(-1.0 / 6.0);
    let factor2 = factor * factor;
    let cxx = cov_xx * factor2;
    let cyy = cov_yy * factor2;
    let cxy = cov_xy * factor2;
    let det = cxx * cyy - cxy * cxy;
    if !det.is_finite() || det <= 0.0 {
        return Err(ConsistencyError::SingularCovariance);
    }
    let inv_xx = cyy / det;
    let inv_yy = cxx / det;
    let inv_xy = -cxy / det;
    let norm = 1.0 / (n * 2.0 * PI * det.sqrt());

    let (xmin, xmax, ymin, ymax) = points.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY),
        |(xmin, xmax, ymin, ymax), &(x, y)| (xmin.min(x), xmax.max(x), ymin.min(y), ymax.max(y)),
    );
    // Seaborn evaluates the joint density three kernel widths beyond the data.
    let cut_x = 3.0 * cxx.sqrt();
    let cut_y = 3.0 * cyy.sqrt();
    let x0 = xmin - cut_x;
    let y0 = ymin - cut_y;
    let dx = (xmax + cut_x - x0) / (grid_size - 1) as f64;
    let dy = (ymax + cut_y - y0) / (grid_size - 1) as f64;

    let mut values = Vec::with_capacity(grid_size * grid_size);
    for iy in 0..grid_size {
        let y = y0 + iy as f64 * dy;
        for ix in 0..grid_size {
            let x = x0 + ix as f64 * dx;
            let mut sum = 0.0;
            for &(px, py) in points {
                let zx = x - px;
                let zy = y - py;
                let q = zx * zx * inv_xx
                    + 2.0 * zx * zy * inv_xy
                    + zy * zy * inv_yy;
                sum += (-0.5 * q).exp();
            }
            values.push(sum * norm);
        }
    }

    Ok(DensityGrid::new(
        grid_size,
        grid_size,
        x0,
        y0,
        dx,
        dy,
        values,
    ))
}

fn compute_marginal_kde(
    values: &[f64],
    range: (f64, f64),
    grid_size: usize,
    guide_mean: f64,
    guide_sigma: f64,
) -> Result<MarginalKdeData, ConsistencyError> {
    if grid_size < 2 {
        return Err(ConsistencyError::InvalidGridSize(grid_size));
    }
    if values.len() < 2 {
        return Err(ConsistencyError::TooFewPairedValues(values.len()));
    }
    let (lo, hi) = sorted_range(range);
    if !(hi > lo) {
        return Err(ConsistencyError::DegenerateRange(lo, hi));
    }
    let n_usize = values.len();
    let n = n_usize as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|v| {
            let d = *v - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    let sd = variance.sqrt();
    if !sd.is_finite() || sd <= 0.0 {
        return Err(ConsistencyError::SingularCovariance);
    }
    // Scott's rule for d=1: n^(-1/5).
    let bandwidth = sd * n.powf(-1.0 / 5.0);
    if !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err(ConsistencyError::SingularCovariance);
    }

    let dx = (hi - lo) / grid_size as f64;
    let x0 = lo + 0.5 * dx;
    let mut grid = Vec::with_capacity(grid_size);
    let mut density = Vec::with_capacity(grid_size);
    let kernel_norm = 1.0 / (n * bandwidth * (2.0 * PI).sqrt());
    for i in 0..grid_size {
        let x = x0 + i as f64 * dx;
        let mut sum = 0.0;
        for &v in values {
            let z = (x - v) / bandwidth;
            sum += (-0.5 * z * z).exp();
        }
        grid.push(x);
        density.push(sum * kernel_norm);
    }

    Ok(MarginalKdeData {
        grid,
        density,
        bandwidth,
        mean: guide_mean,
        sigma: guide_sigma,
        sample_size: values.len(),
    })
}

fn threshold_for_mass(
    grid: &DensityGrid,
    probability: f64,
) -> Result<f64, ConsistencyError> {
    if !probability.is_finite() || probability < 0.0 || probability > 1.0 {
        return Err(ConsistencyError::InvalidLevel(probability));
    }
    if probability == 0.0 {
        return Ok(grid.max_value());
    }
    let total = grid.total_mass();
    if !total.is_finite() || total <= 0.0 {
        return Err(ConsistencyError::EmptyDensityGrid);
    }
    if probability >= 1.0 {
        let min = grid
            .values
            .iter()
            .cloned()
            .fold(f64::INFINITY, |a, b| a.min(b));
        return Ok(min);
    }

    let area = grid.dx * grid.dy;
    let mut cells: Vec<(f64, f64)> = grid
        .values
        .iter()
        .map(|&density| (density, density * area))
        .collect();
    cells.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let target = probability * total;
    let mut accumulated = 0.0;
    for (density, mass) in cells {
        accumulated += mass;
        if accumulated >= target {
            return Ok(density);
        }
    }
    Ok(grid
        .values
        .iter()
        .cloned()
        .fold(f64::INFINITY, |a, b| a.min(b)))
}

fn edge_crossing(
    x1: f64,
    y1: f64,
    v1: f64,
    x2: f64,
    y2: f64,
    v2: f64,
    threshold: f64,
) -> Option<(f64, f64)> {
    let a = v1 - threshold;
    let b = v2 - threshold;
    if (a < 0.0) == (b < 0.0) {
        return None;
    }
    let denom = v2 - v1;
    if denom.abs() < f64::EPSILON {
        return None;
    }
    let t = (threshold - v1) / denom;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    Some((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
}

fn marching_squares(
    grid: &DensityGrid,
    threshold: f64,
) -> Vec<Vec<(f64, f64)>> {
    let mut segments = Vec::new();
    if grid.nx < 2 || grid.ny < 2 {
        return segments;
    }
    for iy in 0..grid.ny - 1 {
        for ix in 0..grid.nx - 1 {
            let x00 = grid.x0 + ix as f64 * grid.dx;
            let y00 = grid.y0 + iy as f64 * grid.dy;
            let x10 = x00 + grid.dx;
            let y10 = y00;
            let x11 = x00 + grid.dx;
            let y11 = y00 + grid.dy;
            let x01 = x00;
            let y01 = y00 + grid.dy;

            let v00 = grid.value(ix, iy);
            let v10 = grid.value(ix + 1, iy);
            let v11 = grid.value(ix + 1, iy + 1);
            let v01 = grid.value(ix, iy + 1);

            let mut pts = Vec::with_capacity(4);
            if let Some(p) = edge_crossing(
                x00, y00, v00, x10, y10, v10, threshold,
            ) {
                pts.push(p);
            }
            if let Some(p) = edge_crossing(
                x10, y10, v10, x11, y11, v11, threshold,
            ) {
                pts.push(p);
            }
            if let Some(p) = edge_crossing(
                x11, y11, v11, x01, y01, v01, threshold,
            ) {
                pts.push(p);
            }
            if let Some(p) = edge_crossing(
                x01, y01, v01, x00, y00, v00, threshold,
            ) {
                pts.push(p);
            }

            match pts.len() {
                2 => segments.push(vec![pts[0], pts[1]]),
                4 => {
                    segments.push(vec![pts[0], pts[1]]);
                    segments.push(vec![pts[2], pts[3]]);
                }
                3 => segments.push(vec![pts[0], pts[1]]),
                _ => {}
            }
        }
    }
    segments
}

fn build_joint_guides(
    range: (f64, f64),
    mode: AxisMode,
    color: Color,
) -> Vec<GuideLine> {
    let (a, b) = range;
    let diagonal = GuideLine {
        points: vec![(a, a), (b, b)],
        style: LineStyle::Solid,
        width: 1.0,
        color,
    };

    let (plus_a, plus_b, minus_a, minus_b) = match mode {
        AxisMode::Linear => (
            a + (0.1 * a).abs(),
            b + (0.1 * b).abs(),
            a - (0.1 * a).abs(),
            b - (0.1 * b).abs(),
        ),
        AxisMode::Log10Guides => {
            let delta = 1.1_f64.log10();
            (a + delta, b + delta, a - delta, b - delta)
        }
    };

    let plus = GuideLine {
        points: vec![(a, plus_a), (b, plus_b)],
        style: LineStyle::Dashed,
        width: 0.7,
        color,
    };
    let minus = GuideLine {
        points: vec![(a, minus_a), (b, minus_b)],
        style: LineStyle::Dashed,
        width: 0.7,
        color,
    };

    vec![diagonal, plus, minus]
}

fn build_vertical_guides(
    mean: f64,
    sigma: f64,
    color: Color,
) -> Vec<VerticalGuide> {
    vec![
        VerticalGuide { x: mean, style: LineStyle::Solid, width: 0.7, color },
        VerticalGuide { x: mean - sigma, style: LineStyle::Dashed, width: 0.7, color },
        VerticalGuide { x: mean + sigma, style: LineStyle::Dashed, width: 0.7, color },
    ]
}

fn build_horizontal_guides(
    mean: f64,
    sigma: f64,
    color: Color,
) -> Vec<HorizontalGuide> {
    vec![
        HorizontalGuide { y: mean, style: LineStyle::Solid, width: 0.7, color },
        HorizontalGuide { y: mean - sigma, style: LineStyle::Dashed, width: 0.7, color },
        HorizontalGuide { y: mean + sigma, style: LineStyle::Dashed, width: 0.7, color },
    ]
}

/// Computes the numerical figure data. Rendering is separate in
/// [`render_consistency_svg`].
pub fn consistency_plot(
    comparison_table: &ComparisonTable,
    column: &str,
    unit: &str,
    is_logscale: bool,
    labelx: &str,
    labely: &str,
    options: &ConsistencyOptions,
) -> Result<ConsistencyFigure, ConsistencyError> {
    let x_key = format!("{column} {labelx}");
    let y_key = format!("{column} {labely}");

    let xs = comparison_table
        .column(&x_key)
        .ok_or_else(|| ConsistencyError::MissingColumn(x_key.clone()))?;
    let ys = comparison_table
        .column(&y_key)
        .ok_or_else(|| ConsistencyError::MissingColumn(y_key.clone()))?;

    if xs.len() != ys.len() {
        return Err(ConsistencyError::ColumnLengthMismatch {
            x: xs.len(),
            y: ys.len(),
        });
    }

    let x_finite = finite_values(xs);
    let y_finite = finite_values(ys);
    let summary_x = summarize(&x_finite, &x_key)?;
    let summary_y = summarize(&y_finite, &y_key)?;

    let pairs = extract_finite_pairs(xs, ys);
    if pairs.len() < 2 {
        return Err(ConsistencyError::TooFewPairedValues(pairs.len()));
    }
    let x_paired: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let y_paired: Vec<f64> = pairs.iter().map(|p| p.1).collect();

    let x_range = match options.lims {
        Some((a, b)) => {
            if !a.is_finite() || !b.is_finite() {
                return Err(ConsistencyError::NonFiniteLimits(a, b));
            }
            if a == b {
                return Err(ConsistencyError::DegenerateRange(a, b));
            }
            (a, b)
        }
        None => {
            let lo = summary_x
                .p01
                .min(summary_x.p99)
                .min(summary_y.p01)
                .min(summary_y.p99);
            let hi = summary_x
                .p01
                .max(summary_x.p99)
                .max(summary_y.p01)
                .max(summary_y.p99);
            if !lo.is_finite() || !hi.is_finite() {
                return Err(ConsistencyError::NonFiniteLimits(lo, hi));
            }
            if lo == hi {
                return Err(ConsistencyError::DegenerateRange(lo, hi));
            }
            (lo, hi)
        }
    };

    let y_range = x_range;
    let grid_xy_range = sorted_range(x_range);

    let joint_grid = compute_bivariate_kde(&pairs, options.grid_size)?;

    let mut filled_levels = Vec::with_capacity(options.filled_levels.len());
    for &probability in &options.filled_levels {
        let threshold = threshold_for_mass(&joint_grid, 1.0 - probability)?;
        let polylines = marching_squares(&joint_grid, threshold);
        filled_levels.push(ContourLevel {
            probability,
            threshold,
            polylines,
        });
    }

    let mut dashed_levels = Vec::with_capacity(options.dashed_levels.len());
    for &probability in &options.dashed_levels {
        let threshold = threshold_for_mass(&joint_grid, 1.0 - probability)?;
        let polylines = marching_squares(&joint_grid, threshold);
        dashed_levels.push(ContourLevel {
            probability,
            threshold,
            polylines,
        });
    }

    let marginal_x = compute_marginal_kde(
        &x_paired,
        grid_xy_range,
        options.marginal_grid_size,
        summary_x.mean,
        summary_x.sigma,
    )?;
    let marginal_y = compute_marginal_kde(
        &y_paired,
        grid_xy_range,
        options.marginal_grid_size,
        summary_y.mean,
        summary_y.sigma,
    )?;

    let axis_mode = if is_logscale {
        AxisMode::Log10Guides
    } else {
        AxisMode::Linear
    };

    let guides = build_joint_guides(x_range, axis_mode, options.guide_color);
    let marginal_x_guides =
        build_vertical_guides(summary_x.mean, summary_x.sigma, options.guide_color);
    let marginal_y_guides =
        build_horizontal_guides(summary_y.mean, summary_y.sigma, options.guide_color);

    let annotations = vec![
        ChartAnnotation {
            text: format!(
                "{} $\\mu,\\sigma={:.2},{:.2}\\,${}",
                labelx, summary_x.mean, summary_x.sigma, unit
            ),
            axes_x: 0.95,
            axes_y: 0.10,
            horizontal_align: "right",
        },
        ChartAnnotation {
            text: format!(
                "{} $\\mu,\\sigma={:.2},{:.2}\\,${}",
                labely, summary_y.mean, summary_y.sigma, unit
            ),
            axes_x: 0.95,
            axes_y: 0.05,
            horizontal_align: "right",
        },
    ];

    Ok(ConsistencyFigure {
        labels: FigureLabels {
            x: x_key,
            y: y_key,
        },
        unit: unit.to_string(),
        axis_mode,
        x_range,
        y_range,
        geometry: options.geometry,
        style: FigureStyle {
            filled_palette: options.filled_palette.clone(),
            dashed_color: options.dashed_color,
            guide_color: options.guide_color,
            margins_color: options.margins_color,
        },
        joint: JointKdeData {
            grid: joint_grid,
            filled_levels,
            dashed_levels,
        },
        marginal_x,
        marginal_y,
        guides,
        marginal_x_guides,
        marginal_y_guides,
        annotations,
    })
}

fn push_line(
    plots: &mut Vec<kuva::render::plots::Plot>,
    points: Vec<(f64, f64)>,
    color: Color,
    width: f64,
) {
    if points.len() < 2 {
        return;
    }
    use kuva::plot::line::LinePlot;
    use kuva::render::plots::Plot;
    let plot = LinePlot::new()
        .with_data(points)
        .with_color(color.as_kuva_color())
        .with_stroke_width(width);
    plots.push(Plot::Line(plot));
}

fn dash_polyline(
    points: &[(f64, f64)],
    dash_len: f64,
    gap_len: f64,
) -> Vec<Vec<(f64, f64)>> {
    if points.len() < 2 {
        return Vec::new();
    }
    let dash = dash_len.max(1e-12);
    let gap = gap_len.max(1e-12);
    let mut out = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();
    let mut drawing = true;
    let mut remaining = dash;

    for pair in points.windows(2) {
        let (x0, y0) = pair[0];
        let (x1, y1) = pair[1];
        let total = ((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)).sqrt();
        if total <= 1e-15 {
            continue;
        }
        let ux = (x1 - x0) / total;
        let uy = (y1 - y0) / total;
        let mut traveled = 0.0;

        while traveled < total - 1e-12 {
            let step = remaining.min(total - traveled);
            let next_traveled = traveled + step;
            let nx = x0 + ux * next_traveled;
            let ny = y0 + uy * next_traveled;

            if drawing {
                if current.is_empty() {
                    current.push((x0 + ux * traveled, y0 + uy * traveled));
                }
                current.push((nx, ny));
            }

            traveled = next_traveled;
            remaining -= step;

            if remaining <= 1e-12 {
                if drawing && current.len() >= 2 {
                    out.push(std::mem::take(&mut current));
                }
                drawing = !drawing;
                remaining = if drawing { dash } else { gap };
            }
        }
    }

    if current.len() >= 2 {
        out.push(current);
    }
    out
}

#[cfg(feature = "rizzma")]
fn rizzma_rgba(color: Color) -> rizzma::core::color::Rgba {
    let [r, g, b] = rgb_bytes(&color);
    rizzma::core::color::Rgba {
        r: r as f64 / 255.0,
        g: g as f64 / 255.0,
        b: b as f64 / 255.0,
        a: 1.0,
    }
}

#[cfg(feature = "rizzma")]
fn rizzma_dash_pattern(style: LineStyle, lw: f64) -> Option<(f64, Vec<f64>)> {
    match style {
        LineStyle::Solid => None,
        LineStyle::Dashed => Some((0.0, vec![3.7 * lw, 1.6 * lw])),
    }
}

#[cfg(feature = "rizzma")]
macro_rules! rizzma_plot_line {
    ($ax:expr, $points:expr, $style:expr, $color:expr, $width:expr) => {{
        let points = $points;
        if points.len() >= 2 {
            let xs: Vec<f64> = points.iter().map(|p| p.0).collect();
            let ys: Vec<f64> = points.iter().map(|p| p.1).collect();
            let style = $style;
            let width = $width;
            let line = ($ax)
                .plot(&xs, &ys)
                .set_color(rizzma_rgba($color))
                .set_linewidth(width);
            line.set_dashes(rizzma_dash_pattern(style, width));
        }
    }};
}

#[cfg(feature = "rizzma")]
macro_rules! rizzma_plot_styled {
    ($ax:expr, $points:expr, $style:expr, $color:expr, $width:expr) => {{
        rizzma_plot_line!($ax, $points, $style, $color, $width);
    }};
}

fn push_styled_line(
    plots: &mut Vec<kuva::render::plots::Plot>,
    points: Vec<(f64, f64)>,
    style: LineStyle,
    color: Color,
    width: f64,
    dash_len: f64,
    gap_len: f64,
) {
    match style {
        LineStyle::Solid => push_line(plots, points, color, width),
        LineStyle::Dashed => {
            for part in dash_polyline(&points, dash_len, gap_len) {
                push_line(plots, part, color, width);
            }
        }
    }
}

fn render_joint_kuva(figure: &ConsistencyFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::render::layout::Layout;
    use kuva::render::render::render_multiple;

    let mut plots: Vec<kuva::render::plots::Plot> = Vec::new();

    let palette = &figure.style.filled_palette;
    let levels: Vec<_> = figure.joint.filled_levels.iter().map(|level| level.threshold).collect();
    if !palette.is_empty() && !levels.is_empty() {
        use kuva::plot::colormap::ColorMap;
        use kuva::plot::contour::ContourPlot;
        use std::sync::Arc;

        let grid = &figure.joint.grid;
        let z: Vec<Vec<f64>> = grid.values.chunks_exact(grid.nx).map(<[f64]>::to_vec).collect();
        let x = (0..grid.nx).map(|i| grid.x0 + i as f64 * grid.dx).collect();
        let y = (0..grid.ny).map(|i| grid.y0 + i as f64 * grid.dy).collect();
        let colors: Vec<_> = palette.iter().map(Color::as_kuva_color).collect();
        let min = grid.values.iter().copied().fold(f64::INFINITY, f64::min);
        let span = grid.max_value() - min + f64::EPSILON;
        let bands: Vec<_> = levels.iter().map(|z| (z - min) / span).collect();
        let cmap = ColorMap::Custom(Arc::new(move |t| {
            let bin = bands.partition_point(|&boundary| boundary <= t);
            if bin == 0 { "white".into() } else { colors[(bin - 1).min(colors.len() - 1)].clone() }
        }));
        plots.push(kuva::render::plots::Plot::Contour(ContourPlot::new()
            .with_grid(z, x, y).with_levels(&levels).with_colormap(cmap).with_filled()));
    }

    let span = (figure.x_range.0 - figure.x_range.1).abs().max(1e-9);
    let dash_len = (span / 40.0).max(1e-9);
    let gap_len = dash_len * 0.6;

    for guide in &figure.guides {
        push_styled_line(
            &mut plots,
            guide.points.clone(),
            guide.style,
            guide.color,
            guide.width,
            dash_len,
            gap_len,
        );
    }

    for level in &figure.joint.dashed_levels {
        for polyline in &level.polylines {
            push_styled_line(
                &mut plots,
                polyline.clone(),
                LineStyle::Dashed,
                figure.style.dashed_color,
                1.5,
                dash_len,
                gap_len,
            );
        }
    }

    let layout = Layout::auto_from_plots(&plots)
        .with_subtitle(format!("{}: μ={:.2}, σ={:.2}; {}: μ={:.2}, σ={:.2} {}",
            figure.labels.x, figure.marginal_x.mean, figure.marginal_x.sigma,
            figure.labels.y, figure.marginal_y.mean, figure.marginal_y.sigma, figure.unit))
        .with_x_label(figure.labels.x.clone())
        .with_y_label(figure.labels.y.clone())
        .with_x_axis_min(figure.x_range.0)
        .with_x_axis_max(figure.x_range.1)
        .with_y_axis_min(figure.y_range.0)
        .with_y_axis_max(figure.y_range.1);

    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_joint(figure: &ConsistencyFigure) -> String {
    crate::plot_dispatch!(render_joint_kuva(figure), render_joint_rizzma(figure))
}

fn render_marginal_x_kuva(figure: &ConsistencyFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::render::layout::Layout;
    use kuva::render::render::render_multiple;

    let mut plots: Vec<kuva::render::plots::Plot> = Vec::new();
    let kde_points: Vec<(f64, f64)> = figure
        .marginal_x
        .grid
        .iter()
        .zip(&figure.marginal_x.density)
        .map(|(&x, &density)| (x, density))
        .collect();
    push_line(
        &mut plots,
        kde_points,
        figure.style.margins_color,
        1.5,
    );

    let max_density = figure
        .marginal_x
        .density
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b))
        .max(1e-12);
    let span = (figure.x_range.0 - figure.x_range.1).abs().max(1e-9);
    let dash_len = (span / 40.0).max(1e-9);
    let gap_len = dash_len * 0.6;

    for guide in &figure.marginal_x_guides {
        push_styled_line(
            &mut plots,
            vec![(guide.x, 0.0), (guide.x, max_density)],
            guide.style,
            guide.color,
            guide.width,
            dash_len,
            gap_len,
        );
    }

    let layout = Layout::auto_from_plots(&plots)
        .with_x_label(String::new())
        .with_y_label("density".to_string())
        .with_x_axis_min(figure.x_range.0)
        .with_x_axis_max(figure.x_range.1);

    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_marginal_x(figure: &ConsistencyFigure) -> String {
    crate::plot_dispatch!(render_marginal_x_kuva(figure), render_marginal_x_rizzma(figure))
}

fn render_marginal_y_kuva(figure: &ConsistencyFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::render::layout::Layout;
    use kuva::render::render::render_multiple;

    let mut plots: Vec<kuva::render::plots::Plot> = Vec::new();
    let kde_points: Vec<(f64, f64)> = figure
        .marginal_y
        .grid
        .iter()
        .zip(&figure.marginal_y.density)
        .map(|(&y, &density)| (density, y))
        .collect();
    push_line(
        &mut plots,
        kde_points,
        figure.style.margins_color,
        1.5,
    );

    let max_density = figure
        .marginal_y
        .density
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b))
        .max(1e-12);
    let span = (figure.y_range.0 - figure.y_range.1).abs().max(1e-9);
    let dash_len = (span / 40.0).max(1e-9);
    let gap_len = dash_len * 0.6;

    for guide in &figure.marginal_y_guides {
        push_styled_line(
            &mut plots,
            vec![(0.0, guide.y), (max_density, guide.y)],
            guide.style,
            guide.color,
            guide.width,
            dash_len,
            gap_len,
        );
    }

    let layout = Layout::auto_from_plots(&plots)
        .with_x_label("density".to_string())
        .with_y_label(String::new())
        .with_y_axis_min(figure.y_range.0)
        .with_y_axis_max(figure.y_range.1);

    SvgBackend.render_scene(&render_multiple(plots, layout))
}

fn render_marginal_y(figure: &ConsistencyFigure) -> String {
    crate::plot_dispatch!(render_marginal_y_kuva(figure), render_marginal_y_rizzma(figure))
}

fn strip_xml_header(svg: &str) -> &str {
    let trimmed = svg.trim_start();
    if trimmed.starts_with("<?xml") {
        if let Some(end) = trimmed.find("?>") {
            return trimmed[end + 2..].trim_start();
        }
    }
    trimmed
}

fn parse_svg_attr(svg: &str, name: &str) -> Option<f64> {
    let pattern = format!("{}=\"", name);
    let start_idx = svg.find(&pattern)? + pattern.len();
    let rest = &svg[start_idx..];
    let end_idx = rest.find('"')?;
    let raw = rest[..end_idx].trim();
    let raw = raw.strip_suffix("px").unwrap_or(raw);
    raw.parse::<f64>().ok()
}

fn parse_svg_size(svg: &str) -> Option<(f64, f64)> {
    Some((parse_svg_attr(svg, "width")?, parse_svg_attr(svg, "height")?))
}

fn wrap_panel(svg: &str, rect: Rect) -> String {
    let clean = strip_xml_header(svg);
    let (svg_w, svg_h) = parse_svg_size(clean)
        .unwrap_or((rect.width.max(1.0), rect.height.max(1.0)));
    let sx = rect.width / if svg_w > 0.0 { svg_w } else { 1.0 };
    let sy = rect.height / if svg_h > 0.0 { svg_h } else { 1.0 };
    format!(
        "<g transform=\"translate({},{}) scale({},{})\">{}</g>",
        rect.x, rect.y, sx, sy, clean
    )
}

fn compose_svg(
    geometry: &FigureGeometry,
    joint_svg: &str,
    marginal_x_svg: &str,
    marginal_y_svg: &str,
) -> String {
    let joint = wrap_panel(joint_svg, geometry.joint);
    let mx = wrap_panel(marginal_x_svg, geometry.marginal_x);
    let my = wrap_panel(marginal_y_svg, geometry.marginal_y);
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" \
         viewBox=\"0 0 {} {}\">\
         <rect x=\"0\" y=\"0\" width=\"100%\" height=\"100%\" fill=\"white\"/>\
         {}{}{}</svg>",
        geometry.width,
        geometry.height,
        geometry.width,
        geometry.height,
        mx,
        my,
        joint
    )
}

/// Renders the numerical figure data with Kuva single-panel calls and composes the explicit
/// panel geometry into one SVG string.
pub fn render_consistency_svg_kuva(figure: &ConsistencyFigure) -> String {
    let joint = render_joint_kuva(figure);
    let marginal_x = render_marginal_x_kuva(figure);
    let marginal_y = render_marginal_y_kuva(figure);
    compose_svg(&figure.geometry, &joint, &marginal_x, &marginal_y)
}

pub fn render_consistency_svg(figure: &ConsistencyFigure) -> String {
    crate::plot_dispatch!(render_consistency_svg_kuva(figure), render_consistency_svg_rizzma(figure))
}

#[cfg(feature = "rizzma")]
fn render_joint_rizzma(figure: &ConsistencyFigure) -> String {
    let mut fig = rizzma::Figure::new(7.0, 6.0);
    let ax = fig.add_axes(0.13, 0.13, 0.84, 0.78);

    let subtitle = format!(
        "{}: μ={:.2}, σ={:.2}; {}: μ={:.2}, σ={:.2} {}",
        figure.labels.x,
        figure.marginal_x.mean,
        figure.marginal_x.sigma,
        figure.labels.y,
        figure.marginal_y.mean,
        figure.marginal_y.sigma,
        figure.unit
    );
    // NOTE(rizzma): Rizzma 1.14.1 exposes set_title but no subtitle API in the provided signatures; set_title is the closest available rendering.
    ax.set_title(subtitle)
        .set_xlabel(figure.labels.x.as_str())
        .set_ylabel(figure.labels.y.as_str());

    let grid = &figure.joint.grid;
    let palette = &figure.style.filled_palette;
    let levels: Vec<f64> = figure
        .joint
        .filled_levels
        .iter()
        .map(|level| level.threshold)
        .collect();

    if !palette.is_empty() && !levels.is_empty() && grid.nx > 0 && grid.ny > 0 {
        // NOTE(rizzma): Rizzma 1.14.1 exposes contourf but no contour-level or custom CSS
        // colormap API in the provided signatures; keep Kuva's grid normalization and level bins,
        // approximating the filled palette with imshow plus the closest named colormap.
        let min = grid.values.iter().copied().fold(f64::INFINITY, f64::min);
        let norm_span = grid.max_value() - min + f64::EPSILON;
        let bands: Vec<_> = levels
            .iter()
            .map(|threshold| (threshold - min) / norm_span)
            .collect();

        // Reverse rows for Rizzma's image row order, matching the Kuva-to-Rizzma prototype.
        let mut image = Vec::with_capacity(grid.nx * grid.ny);
        for iy in (0..grid.ny).rev() {
            for ix in 0..grid.nx {
                let value = grid.value(ix, iy);
                let t = (value - min) / norm_span;
                let bin = bands.partition_point(|&boundary| boundary <= t);
                let scaled = if bin == 0 {
                    0.0
                } else {
                    let palette_idx = (bin - 1).min(palette.len() - 1);
                    if palette.len() <= 1 {
                        1.0
                    } else {
                        1.0 - palette_idx as f64 / (palette.len() - 1) as f64
                    }
                };
                image.push(scaled);
            }
        }

        let x_end = grid.x0 + (grid.nx - 1) as f64 * grid.dx;
        let y_end = grid.y0 + (grid.ny - 1) as f64 * grid.dy;
        ax.set_xlim(grid.x0, x_end);
        ax.set_ylim(grid.y0, y_end);
        ax.imshow(&image, grid.ny, grid.nx)
            .cmap("Blues")
            .vmin(0.0)
            .vmax(1.0);
    }

    for guide in &figure.guides {
        rizzma_plot_styled!(
            ax,
            guide.points.as_slice(),
            guide.style,
            guide.color,
            guide.width
        );
    }

    for level in &figure.joint.dashed_levels {
        for polyline in &level.polylines {
            rizzma_plot_styled!(
                ax,
                polyline.as_slice(),
                LineStyle::Dashed,
                figure.style.dashed_color,
                1.5
            );
        }
    }

    ax.set_xlim(figure.x_range.0, figure.x_range.1);
    ax.set_ylim(figure.y_range.0, figure.y_range.1);
    crate::plot_backend::rizzma_svg(&fig)
}

#[cfg(feature = "rizzma")]
fn render_marginal_x_rizzma(figure: &ConsistencyFigure) -> String {
    let mut fig = rizzma::Figure::new(7.0, 2.0);
    let ax = fig.add_axes(0.13, 0.28, 0.84, 0.64);

    ax.set_xlabel("").set_ylabel("density");
    ax.plot(
        &figure.marginal_x.grid,
        &figure.marginal_x.density,
    )
    .set_color(rizzma_rgba(figure.style.margins_color))
    .set_linewidth(1.5);

    let max_density = figure
        .marginal_x
        .density
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b))
        .max(1e-12);

    for guide in &figure.marginal_x_guides {
        let points = [(guide.x, 0.0), (guide.x, max_density)];
        rizzma_plot_styled!(
            ax,
            &points,
            guide.style,
            guide.color,
            guide.width
        );
    }

    ax.set_xlim(figure.x_range.0, figure.x_range.1);
    crate::plot_backend::rizzma_svg(&fig)
}

#[cfg(feature = "rizzma")]
fn render_marginal_y_rizzma(figure: &ConsistencyFigure) -> String {
    let mut fig = rizzma::Figure::new(2.0, 7.0);
    let ax = fig.add_axes(0.36, 0.13, 0.60, 0.82);

    ax.set_xlabel("density").set_ylabel("");
    ax.plot(
        &figure.marginal_y.density,
        &figure.marginal_y.grid,
    )
    .set_color(rizzma_rgba(figure.style.margins_color))
    .set_linewidth(1.5);

    let max_density = figure
        .marginal_y
        .density
        .iter()
        .cloned()
        .fold(0.0_f64, |a, b| a.max(b))
        .max(1e-12);

    for guide in &figure.marginal_y_guides {
        let points = [(0.0, guide.y), (max_density, guide.y)];
        rizzma_plot_styled!(
            ax,
            &points,
            guide.style,
            guide.color,
            guide.width
        );
    }

    ax.set_ylim(figure.y_range.0, figure.y_range.1);
    crate::plot_backend::rizzma_svg(&fig)
}

/// Renders the numerical figure data with Rizzma single-panel calls and composes the explicit
/// panel geometry into one SVG string.
#[cfg(feature = "rizzma")]
pub fn render_consistency_svg_rizzma(figure: &ConsistencyFigure) -> String {
    let joint = render_joint_rizzma(figure);
    let marginal_x = render_marginal_x_rizzma(figure);
    let marginal_y = render_marginal_y_rizzma(figure);
    compose_svg(&figure.geometry, &joint, &marginal_x, &marginal_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_pairs_preserve_order_and_drop_missing_or_nonfinite() {
        let xs = vec![
            Some(3.0),
            None,
            Some(f64::NAN),
            Some(1.0),
            Some(f64::INFINITY),
            Some(2.0),
        ];
        let ys = vec![
            Some(30.0),
            Some(20.0),
            Some(10.0),
            Some(40.0),
            Some(50.0),
            Some(5.0),
        ];
        let pairs = extract_finite_pairs(&xs, &ys);
        assert_eq!(
            pairs,
            vec![(3.0, 30.0), (1.0, 40.0), (2.0, 5.0)]
        );
    }

    #[test]
    fn kde_contour_probabilities_match_iso_proportions_with_grid_quantization() {
        let values: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let grid = DensityGrid::new(4, 4, 0.0, 0.0, 1.0, 1.0, values);
        let total = grid.total_mass();
        let max_cell = grid
            .values
            .iter()
            .cloned()
            .fold(0.0_f64, |a, b| a.max(b))
            * grid.dx
            * grid.dy;

        for &probability in &[0.25, 0.50, 0.75, 1.00] {
            let threshold = threshold_for_mass(&grid, probability).unwrap();
            let mass = grid.mass_at_least(threshold);
            assert!(
                mass + 1e-9 >= probability * total,
                "probability={probability}, mass={mass}, total={total}"
            );
            assert!(
                mass <= probability * total + max_cell + 1e-9,
                "probability={probability}, mass={mass}, total={total}, max_cell={max_cell}"
            );
        }
    }

    #[test]
    fn marginal_distribution_is_normalized_and_retains_mean_sigma_guides() {
        let values = vec![-1.0, 0.0, 1.0];
        let marginal =
            compute_marginal_kde(&values, (-3.0, 3.0), 64, 0.0, 1.0).unwrap();
        let dx = marginal.grid[1] - marginal.grid[0];
        let integral = marginal.density.iter().sum::<f64>() * dx;
        assert!(
            (integral - 1.0).abs() < 0.06,
            "marginal integral was {integral}"
        );
        assert_eq!(marginal.mean, 0.0);
        assert_eq!(marginal.sigma, 1.0);
        assert_eq!(marginal.sample_size, 3);
        assert!(marginal
            .density
            .iter()
            .all(|d| d.is_finite() && *d >= 0.0));
    }

    #[test]
    fn axis_modes_and_ten_percent_guide_coordinates_are_preserved() {
        let range = (-2.0, 4.0);
        let color = Color::Rgb([0, 0, 0]);

        let linear = build_joint_guides(range, AxisMode::Linear, color);
        assert_eq!(linear.len(), 3);
        assert_eq!(linear[0].points, vec![(-2.0, -2.0), (4.0, 4.0)]);
        assert!((linear[1].points[0].1 - (-1.8)).abs() < 1e-12);
        assert!((linear[1].points[1].1 - 4.4).abs() < 1e-12);
        assert!((linear[2].points[0].1 - (-2.2)).abs() < 1e-12);
        assert!((linear[2].points[1].1 - 3.6).abs() < 1e-12);

        let log_mode = build_joint_guides(range, AxisMode::Log10Guides, color);
        let delta = 1.1_f64.log10();
        assert!((log_mode[1].points[0].1 - (-2.0 + delta)).abs() < 1e-12);
        assert!((log_mode[1].points[1].1 - (4.0 + delta)).abs() < 1e-12);
        assert!((log_mode[2].points[0].1 - (-2.0 - delta)).abs() < 1e-12);
        assert!((log_mode[2].points[1].1 - (4.0 - delta)).abs() < 1e-12);
    }

    #[test]
    fn rgb_routine_returns_bytes_and_defaults_are_stable() {
        assert_eq!(rgb_bytes(&Color::Rgb([1, 2, 3])), [1, 2, 3]);
        assert_eq!(rgb_bytes(&Color::Named("white")), [255, 255, 255]);

        let options = ConsistencyOptions::default();
        assert_eq!(
            options.filled_levels,
            vec![0.25, 0.50, 0.75, 1.00]
        );
        assert_eq!(options.dashed_levels, vec![0.05]);
        assert_eq!(options.guide_color, Color::Named("white"));
        assert_eq!(options.geometry.width, 700.0);
        assert_eq!(options.geometry.height, 700.0);
    }

    #[test]
    fn missing_columns_are_reported() {
        let table = ComparisonTable::new();
        let error = consistency_plot(
            &table,
            "z",
            "u",
            false,
            "x",
            "y",
            &ConsistencyOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(error, ConsistencyError::MissingColumn(_)));
    }

    #[test]
    fn full_pipeline_preserves_shapes_units_and_annotation_data() {
        let mut table = ComparisonTable::new();
        table.add_column(
            "z x",
            vec![Some(0.0), Some(1.0), Some(2.0), Some(0.0)],
        );
        table.add_column(
            "z y",
            vec![Some(0.0), Some(1.0), Some(0.0), Some(2.0)],
        );
        let options = ConsistencyOptions {
            grid_size: 8,
            marginal_grid_size: 16,
            ..ConsistencyOptions::default()
        };
        let figure =
            consistency_plot(&table, "z", "m/s", false, "x", "y", &options)
                .unwrap();
        assert_eq!(figure.joint.grid.nx, 8);
        assert_eq!(figure.joint.grid.ny, 8);
        assert_eq!(figure.marginal_x.sample_size, 4);
        assert_eq!(figure.marginal_y.sample_size, 4);
        assert_eq!(figure.unit, "m/s");
        assert!(figure.annotations[0].text.contains("m/s"));
        assert!(figure.annotations[1].text.contains("m/s"));
        assert_eq!(figure.guides.len(), 3);
        assert_eq!(figure.marginal_x_guides.len(), 3);
        assert_eq!(figure.marginal_y_guides.len(), 3);
    }
}
