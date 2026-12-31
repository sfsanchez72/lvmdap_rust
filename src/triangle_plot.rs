//! Native LVM-DAP triangular stellar probability-density figure.

use crate::clough_tocher::CloughTocher;
use crate::analysis_stats::weighted_pdf;
use crate::contours::{contours_from_pdf, Deltas};
use crate::npcompat::np_sum;

use kuva::backend::svg::SvgBackend;
use kuva::plot::{colormap::ColorMap, contour::ContourPlot, heatmap::Heatmap, line::LinePlot};
use kuva::render::{figure::Figure, layout::{Layout, TickFormat}, plots::Plot};
use std::sync::Arc;

#[cfg(feature = "rizzma")]
use rizzma::{axis::ticker::FuncFormatter, core::color::Rgba, Figure as RzFigure};

const N: usize = 4;
const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// One FITS image extension, excluding the primary HDU. Shape uses FITS
/// axis order, and the flat payload stores x fastest, then y, then template.
pub struct PdfParamsHdu {
    pub shape: [usize; 3],
    pub origin: [f64; 2],
    pub step: [f64; 2],
    pub axis_names: [String; 2],
    pub data: Vec<f64>,
}

pub struct TrianglePanel {
    pub xlim: (f64, f64),
    pub ylim: (f64, f64),
    pub xlabel: &'static str,
    pub ylabel: &'static str,
    pub data: PanelData,
}

pub enum PanelData {
    Marginal {
        x: Vec<f64>,
        density: Vec<f64>,
    },
    Joint {
        x: Vec<f64>,
        y: Vec<f64>,
        density: Vec<f64>,
        contour_x: Vec<f64>,
        contour_y: Vec<f64>,
        contour_density: Vec<f64>,
        levels: Vec<f64>,
        x_edges: (f64, f64),
        y_edges: (f64, f64),
    },
}

pub struct TriangleFigure {
    pub panels: [Option<TrianglePanel>; N * N],
}

/// `palette` supplies the Kuva colormap and the marginal curve color.
pub fn plot_triang_pdfs(
    projections: &[PdfParamsHdu],
    coeffs: &[f64],
    palette: Option<(ColorMap, &str)>,
) -> Result<String, String> {
    let figure = triangle_data(projections, coeffs)?;
    // Rizzma takes the colour map by name: the kuva named maps print their matplotlib name in lower case.
    // NOTE(rizzma): a kuva Custom map has no name, so Rizzma falls back to its gray_r default.
    Ok(crate::plot_dispatch!(figure.render_kuva(palette), figure.render_rizzma(palette.and_then(|(c, col)| {
        let name = format!("{c:?}").to_lowercase();
        if name.starts_with("custom") { None } else { Some((name, col)) }
    }))))
}

pub fn triangle_data(projections: &[PdfParamsHdu], coeffs: &[f64]) -> Result<TriangleFigure, String> {
    if projections.len() != PAIRS.len() {
        return Err("The triangle figure requires six FITS image extensions".into());
    }

    let mut panels = std::array::from_fn(|_| None);
    let mut margins: [Option<(Vec<f64>, Vec<f64>)>; N] = Default::default();
    let mut x_limits = [(0.0, 0.0); N];

    for (hdu, (col, row)) in projections.iter().zip(PAIRS) {
        let [nx, ny, ncoeff] = hdu.shape;
        let [dx, dy] = hdu.step;
        if nx < 2 || ny < 2 || ncoeff == 0 || ncoeff != coeffs.len()
            || nx.checked_mul(ny).and_then(|n| n.checked_mul(ncoeff)) != Some(hdu.data.len())
        {
            return Err("Triangle projection shape or coefficient count disagrees".into());
        }
        if !hdu.origin.iter().all(|v| v.is_finite()) || [dx, dy].iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("Triangle contour axes require finite origins and positive steps".into());
        }
        let (density, x, y) = weighted_pdf(&hdu.data, hdu.shape, hdu.origin, hdu.step, coeffs);
        if margins[col].is_none() {
            let mut marginal = vec![0.0; nx];
            for pdf_row in density.chunks_exact(nx) {
                for (sum, value) in marginal.iter_mut().zip(pdf_row) {
                    *sum += value * dy;
                }
            }
            margins[col] = Some((x.clone(), marginal));
        }
        if margins[row].is_none() {
            let mut scaled = vec![0.0; nx];
            let marginal = density.chunks_exact(nx).map(|pdf_row| {
                for (out, value) in scaled.iter_mut().zip(pdf_row) {
                    *out = value * dx;
                }
                np_sum(&scaled)
            }).collect();
            margins[row] = Some((y.clone(), marginal));
        }

        let samples: Vec<_> = y.iter()
            .flat_map(|&y| x.iter().flat_map(move |&x| [x, y])).collect();
        let interp = CloughTocher::new(&samples, &density)?;
        let xrange = (x[0], x[nx - 1]);
        let yrange = (y[0], y[ny - 1]);
        let contour = contours_from_pdf(
            &|x, y| {
                let queries: Vec<_> = x.iter().zip(y).map(|(&x, &y)| [x, y]).collect();
                Ok(interp.evaluate(&queries))
            },
            xrange, yrange, &Deltas::Scalar(0.05), &[68., 95., 99.], true,
        )?;
        let (rows, cols, xx, yy, contour_density) = contour.grid.ok_or("Missing triangle contour grid")?;
        if cols < 2 || rows < 2 {
            return Err("Triangle contour grid is too small".into());
        }
        if contour.levels.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("Contour levels must be increasing".into());
        }
        let contour_x = xx[..cols].to_vec();
        let contour_y: Vec<_> = yy.into_iter().step_by(cols).collect();
        x_limits[col] = (contour_x[0], contour_x[cols - 1]);
        let ylim = (contour_y[0], contour_y[rows - 1]);
        panels[row * N + col] = Some(TrianglePanel {
            xlim: x_limits[col],
            ylim: if (row, col) == (1, 0) { (ylim.1, ylim.0) } else { ylim },
            xlabel: if row == N - 1 { label(&hdu.axis_names[0])? } else { "" },
            ylabel: if col == 0 { label(&hdu.axis_names[1])? } else { "" },
            data: PanelData::Joint {
                x, y, density, contour_x, contour_y, contour_density,
                levels: contour.levels,
                x_edges: (xrange.0 - dx / 2.0, xrange.1 + dx / 2.0),
                y_edges: (yrange.0 - dy / 2.0, yrange.1 + dy / 2.0),
            },
        });
    }

    // Python shares limits by column. The last joint panel sets each
    // column's limits, except for the final column, which autoscales.
    for (col, marginal) in margins.into_iter().enumerate() {
        let (x, mut density) = marginal.expect("all four parameters occur in PAIRS");
        let max = density.iter().copied().reduce(f64::max).unwrap();
        for y in &mut density {
            *y /= max;
        }
        if col == N - 1 {
            x_limits[col] = autoscale(&x);
        }
        if col < 2 {
            x_limits[col] = (x_limits[col].1, x_limits[col].0);
        }
        panels[col * N + col] = Some(TrianglePanel {
            xlim: x_limits[col],
            ylim: autoscale(&density),
            xlabel: "",
            ylabel: "",
            data: PanelData::Marginal { x, density },
        });
    }
    for (index, panel) in panels.iter_mut().enumerate() {
        if let Some(panel) = panel {
            panel.xlim = x_limits[index % N];
        }
    }

    Ok(TriangleFigure { panels })
}

impl TriangleFigure {
    pub fn render_kuva(&self, palette: Option<(ColorMap, &str)>) -> String {
        // Pinned Python raises on the second pair with cmap=None. Use the
        // first reverse cubehelix throughout, keeping one coherent palette.
        let (cmap, marginal_color) = match palette {
            Some((cmap, color)) => (cmap, color.to_owned()),
            None => (ColorMap::Custom(Arc::new(cubehelix)), cubehelix(0.0)),
        };
        let mut structure = Vec::new();
        let mut plots = Vec::new();
        let mut layouts = Vec::new();

        for (index, panel) in self.panels.iter().enumerate() {
            let Some(panel) = panel else { continue };
            structure.push(vec![index]);
            let (xlim, flip_x) = render_limits(panel.xlim);
            let (ylim, flip_y) = render_limits(panel.ylim);
            let mut layout = Layout::new(xlim, ylim)
                .with_show_grid(false)
                .with_force_margins(64.0, 8.0)
                .with_force_margins_y(8.0, 54.0)
                .with_x_label(panel.xlabel)
                .with_y_label(panel.ylabel);
            layout.suppress_x_ticks = index / N != N - 1;
            if flip_x {
                layout.x_tick_format = flipped_ticks();
            }
            if flip_y {
                layout.y_tick_format = flipped_ticks();
            }

            let panel_plots = match &panel.data {
                PanelData::Marginal { x, density } => {
                    layout.suppress_y_ticks = true;
                    let points = x.iter().zip(density)
                        .map(|(&x, &y)| (if flip_x { -x } else { x }, y));
                    vec![Plot::Line(LinePlot::new().with_data(points)
                        .with_color(marginal_color.as_str()).with_stroke_width(2.0))]
                }
                PanelData::Joint { x, density, contour_x, contour_y, contour_density, levels, x_edges, y_edges, .. } => {
                    layout = layout.with_box_axes();
                    if index % N != 0 {
                        layout.y_tick_format = TickFormat::Custom(Arc::new(|_| String::new()));
                    }
                    let heat = rows_in_display_order(density, x.len(), flip_x, flip_y);
                    let (x0, x1) = transform_edges(*x_edges, flip_x);
                    let (y0, y1) = transform_edges(*y_edges, flip_y);
                    let heatmap = Heatmap::new().with_data(heat).with_color_map(cmap.clone())
                        .with_x_range(x0, x1).with_y_range(y0, y1);
                    let contour = ContourPlot::new().with_grid(
                        rows_in_display_order(contour_density, contour_x.len(), flip_x, flip_y),
                        display_axis(contour_x, flip_x),
                        display_axis(contour_y, flip_y),
                    ).with_levels(levels).with_line_color("white").with_line_width(1.0);
                    vec![Plot::Heatmap(heatmap), Plot::Contour(contour)]
                }
            };
            plots.push(panel_plots);
            layouts.push(layout);
        }
        let figure = Figure::new(N, N).with_structure(structure).with_plots(plots)
            .with_layouts(layouts).with_figure_size(1200.0, 1200.0);
        SvgBackend.render_scene(&figure.render())
    }
}

#[cfg(feature = "rizzma")]
impl TriangleFigure {
    /// `palette`: the matplotlib colour-map name and the marginal curve colour.
    pub fn render_rizzma(&self, palette: Option<(String, &str)>) -> String {
        let (cmap_name, marginal_color) = match palette {
            Some((cmap, color)) => (cmap, color.to_owned()),
            None => ("gray_r".to_owned(), cubehelix(0.0)),
        };
        let mut figure = RzFigure::new(12.0, 12.0);
        let figure_px = 1200.0;
        let cell_px = figure_px / N as f64;

        for (index, panel) in self.panels.iter().enumerate() {
            let Some(panel) = panel else { continue };
            let row = index / N;
            let col = index % N;

            // Match Kuva's 4x4 cell grid and forced margins: left 64, right 8,
            // top 8, bottom 54 pixels in a 1200x1200 figure.
            let left = (col as f64 * cell_px + 64.0) / figure_px;
            let bottom = ((N - 1 - row) as f64 * cell_px + 54.0) / figure_px;
            let width = (cell_px - 64.0 - 8.0) / figure_px;
            let height = (cell_px - 54.0 - 8.0) / figure_px;
            let ax = figure.add_axes(left, bottom, width, height);

            let (xlim, flip_x) = render_limits(panel.xlim);
            let (ylim, flip_y) = render_limits(panel.ylim);
            ax.set_xlabel(panel.xlabel).set_ylabel(panel.ylabel);
            ax.set_xlim(xlim.0, xlim.1).set_ylim(ylim.0, ylim.1);

            if flip_x {
                ax.xaxis_mut().set_formatter(Box::new(FuncFormatter::from_fn(
                    |value, _| format!("{}", -value),
                )));
            }
            if flip_y {
                ax.yaxis_mut().set_formatter(Box::new(FuncFormatter::from_fn(
                    |value, _| format!("{}", -value),
                )));
            }
            if row != N - 1 {
                ax.set_xticks(&[]);
            }

            match &panel.data {
                PanelData::Marginal { x, density } => {
                    ax.set_frame_on(false);
                    ax.set_yticks(&[]);
                    let xs: Vec<f64> = if flip_x {
                        x.iter().map(|&value| -value).collect()
                    } else {
                        x.clone()
                    };
                    let color = Rgba::from_hex(marginal_color.as_str())
                        .expect("constant hexadecimal color");
                    ax.plot(&xs, density)
                        .set_color(color)
                        .set_linewidth(2.0);
                }
                PanelData::Joint {
                    x, density, contour_x, contour_y, contour_density, levels,
                    x_edges, y_edges, ..
                } => {
                    ax.set_frame_on(true);
                    if col != 0 {
                        ax.yaxis_mut().set_formatter(Box::new(FuncFormatter::from_fn(
                            |_, _| String::new(),
                        )));
                    }

                    let heat = rows_in_display_order(density, x.len(), flip_x, flip_y);
                    // Kuva's heatmap and Rizzma's imshow use opposite row order.
                    let flat: Vec<f64> = heat.iter().rev()
                        .flat_map(|row| row.iter().copied()).collect();
                    let ncols = x.len();
                    let nrows = density.len() / ncols;

                    let mut vmin = f64::INFINITY;
                    let mut vmax = f64::NEG_INFINITY;
                    for &value in &flat {
                        if value.is_finite() {
                            vmin = vmin.min(value);
                            vmax = vmax.max(value);
                        }
                    }
                    if !vmin.is_finite() || !vmax.is_finite() {
                        vmin = 0.0;
                        vmax = 1.0;
                    }
                    if vmin == vmax {
                        vmax = vmin + 1.0;
                    }

                    let (x0, x1) = transform_edges(*x_edges, flip_x);
                    let (y0, y1) = transform_edges(*y_edges, flip_y);
                    // NOTE(rizzma): Rizzma colormaps are named only; the
                    // custom cubehelix fallback is approximated by gray_r.
                    ax.imshow(&flat, nrows, ncols)
                        .cmap(cmap_name.as_str())
                        .vmin(vmin)
                        .vmax(vmax)
                        .set_extent([x0, x1, y0, y1]);
                    ax.set_xlim(xlim.0, xlim.1).set_ylim(ylim.0, ylim.1);

                    // Rizzma exposes no contour artist here; draw the
                    // precomputed contour grid as isoline paths with line
                    // artists.
                    let grid = rows_in_display_order(
                        contour_density, contour_x.len(), flip_x, flip_y,
                    );
                    let xs = display_axis(contour_x, flip_x);
                    let ys = display_axis(contour_y, flip_y);
                    for (px, py) in contour_paths(&grid, &xs, &ys, levels) {
                        let white = Rgba::from_hex("#ffffff")
                            .expect("constant hexadecimal color");
                        ax.plot(&px, &py)
                            .set_color(white)
                            .set_linewidth(1.0);
                    }
                }
            }
        }
        crate::plot_backend::rizzma_svg(&figure)
    }
}

fn label(name: &str) -> Result<&'static str, String> {
    match name {
        "TEFF" => Ok("log Tₑff"),
        "LOGG" => Ok("log g"),
        "MET" => Ok("[Fe/H]"),
        "ALPHAM" => Ok("[α/Fe]"),
        _ => Err(format!("Unknown stellar parameter label: {name}")),
    }
}

fn autoscale(values: &[f64]) -> (f64, f64) {
    let finite = || values.iter().copied().filter(|x| x.is_finite());
    let Some(lo) = finite().reduce(f64::min) else { return (-0.055, 0.055) };
    let hi = finite().reduce(f64::max).unwrap();
    let (lo, hi) = if lo == hi {
        let pad = if lo == 0.0 { 0.05 } else { 0.05 * lo.abs() };
        (lo - pad, hi + pad)
    } else {
        (lo, hi)
    };
    let margin = 0.05 * (hi - lo);
    (lo - margin, hi + margin)
}

// Kuva expects ascending limits and cell edges. Negating coordinates and
// formatting ticks back in physical units preserves the inverted display.
fn render_limits(range: (f64, f64)) -> ((f64, f64), bool) {
    let flip = range.0 > range.1;
    (if flip { (-range.0, -range.1) } else { range }, flip)
}

fn flipped_ticks() -> TickFormat {
    TickFormat::Custom(Arc::new(|x| TickFormat::Auto.format(-x)))
}

fn transform_edges((lo, hi): (f64, f64), flip: bool) -> (f64, f64) {
    if flip { (-hi, -lo) } else { (lo, hi) }
}

fn display_axis(data: &[f64], flip: bool) -> Vec<f64> {
    if flip { data.iter().rev().map(|x| -x).collect() } else { data.to_vec() }
}

fn rows_in_display_order(data: &[f64], cols: usize, flip_x: bool, flip_y: bool) -> Vec<Vec<f64>> {
    let mut rows: Vec<_> = data.chunks_exact(cols).map(<[f64]>::to_vec).collect();
    if flip_x {
        for row in &mut rows { row.reverse(); }
    }
    if flip_y { rows.reverse(); }
    rows
}

fn cubehelix(t: f64) -> String {
    let lightness = 0.15 + 0.7 * t.clamp(0.0, 1.0);
    let angle = std::f64::consts::TAU * 0.4 * lightness;
    let (sin, cos) = angle.sin_cos();
    let amplitude = 0.4 * lightness * (1.0 - lightness);
    let channel = |a: f64, b: f64| {
        (255.0 * (lightness + amplitude * (a * cos + b * sin)).clamp(0.0, 1.0)).round() as u8
    };
    format!("#{:02x}{:02x}{:02x}",
        channel(-0.14861, 1.78277), channel(-0.29227, -0.90649), channel(1.97294, 0.0))
}

#[cfg(feature = "rizzma")]
type EdgeKey = (u8, usize, usize);

#[cfg(feature = "rizzma")]
fn canonical_edge(a: EdgeKey, b: EdgeKey) -> (EdgeKey, EdgeKey) {
    if a <= b { (a, b) } else { (b, a) }
}

#[cfg(feature = "rizzma")]
fn add_contour_edge(
    adjacency: &mut std::collections::HashMap<EdgeKey, Vec<EdgeKey>>,
    a: EdgeKey,
    b: EdgeKey,
) {
    adjacency.entry(a).or_default().push(b);
    adjacency.entry(b).or_default().push(a);
}

#[cfg(feature = "rizzma")]
fn walk_contour(
    start: EdgeKey,
    adjacency: &std::collections::HashMap<EdgeKey, Vec<EdgeKey>>,
    visited: &mut std::collections::HashSet<(EdgeKey, EdgeKey)>,
) -> Vec<EdgeKey> {
    let mut path = vec![start];
    let mut current = start;
    loop {
        let Some(neighbors) = adjacency.get(&current) else { break };
        let next = neighbors.iter().copied().find(|&candidate| {
            !visited.contains(&canonical_edge(current, candidate))
        });
        let Some(next) = next else { break };
        visited.insert(canonical_edge(current, next));
        current = next;
        path.push(current);
    }
    path
}

#[cfg(feature = "rizzma")]
fn emit_contour_path(
    path: Vec<EdgeKey>,
    coords: &std::collections::HashMap<EdgeKey, (f64, f64)>,
    out: &mut Vec<(Vec<f64>, Vec<f64>)>,
) {
    if path.len() < 2 {
        return;
    }
    let mut xs = Vec::with_capacity(path.len());
    let mut ys = Vec::with_capacity(path.len());
    for key in path {
        if let Some(&(x, y)) = coords.get(&key) {
            xs.push(x);
            ys.push(y);
        }
    }
    if xs.len() >= 2 {
        out.push((xs, ys));
    }
}

#[cfg(feature = "rizzma")]
fn contour_paths(
    values: &[Vec<f64>],
    xs: &[f64],
    ys: &[f64],
    levels: &[f64],
) -> Vec<(Vec<f64>, Vec<f64>)> {
    use std::collections::{HashMap, HashSet};

    if xs.len() < 2 || ys.len() < 2 || values.len() != ys.len() {
        return Vec::new();
    }
    let cols = xs.len();
    let rows = ys.len();
    if values.iter().any(|row| row.len() != cols) {
        return Vec::new();
    }

    let mut out = Vec::new();
    for &level in levels {
        let mut coords: HashMap<EdgeKey, (f64, f64)> = HashMap::new();
        let mut adjacency: HashMap<EdgeKey, Vec<EdgeKey>> = HashMap::new();

        for row in 0..rows - 1 {
            for col in 0..cols - 1 {
                let v00 = values[row][col];
                let v10 = values[row][col + 1];
                let v11 = values[row + 1][col + 1];
                let v01 = values[row + 1][col];
                if !v00.is_finite() || !v10.is_finite()
                    || !v11.is_finite() || !v01.is_finite()
                {
                    continue;
                }

                let mut keys = Vec::with_capacity(4);

                // Bottom horizontal edge between (row, col) and (row, col+1).
                if (v00 < level) != (v10 < level) {
                    let t = (level - v00) / (v10 - v00);
                    let key = (0u8, row, col);
                    coords.entry(key).or_insert((
                        xs[col] + t * (xs[col + 1] - xs[col]),
                        ys[row],
                    ));
                    keys.push(key);
                }
                // Right vertical edge at col+1 between row and row+1.
                if (v10 < level) != (v11 < level) {
                    let t = (level - v10) / (v11 - v10);
                    let key = (1u8, row, col + 1);
                    coords.entry(key).or_insert((
                        xs[col + 1],
                        ys[row] + t * (ys[row + 1] - ys[row]),
                    ));
                    keys.push(key);
                }
                // Top horizontal edge at row+1 between col and col+1.
                if (v01 < level) != (v11 < level) {
                    let t = (level - v01) / (v11 - v01);
                    let key = (0u8, row + 1, col);
                    coords.entry(key).or_insert((
                        xs[col] + t * (xs[col + 1] - xs[col]),
                        ys[row + 1],
                    ));
                    keys.push(key);
                }
                // Left vertical edge at col between row and row+1.
                if (v00 < level) != (v01 < level) {
                    let t = (level - v00) / (v01 - v00);
                    let key = (1u8, row, col);
                    coords.entry(key).or_insert((
                        xs[col],
                        ys[row] + t * (ys[row + 1] - ys[row]),
                    ));
                    keys.push(key);
                }

                if keys.len() == 2 {
                    add_contour_edge(&mut adjacency, keys[0], keys[1]);
                } else if keys.len() == 4 {
                    add_contour_edge(&mut adjacency, keys[0], keys[1]);
                    add_contour_edge(&mut adjacency, keys[2], keys[3]);
                }
            }
        }

        let mut visited: HashSet<(EdgeKey, EdgeKey)> = HashSet::new();

        let mut starts: Vec<EdgeKey> = adjacency.iter()
            .filter(|(_, neighbors)| neighbors.len() == 1)
            .map(|(&key, _)| key)
            .collect();
        starts.sort();
        for start in starts {
            let path = walk_contour(start, &adjacency, &mut visited);
            emit_contour_path(path, &coords, &mut out);
        }

        let mut remaining: Vec<EdgeKey> = adjacency.keys().copied().collect();
        remaining.sort();
        for start in remaining {
            let has_unvisited = adjacency.get(&start).is_some_and(|neighbors| {
                neighbors.iter().any(|&candidate| {
                    !visited.contains(&canonical_edge(start, candidate))
                })
            });
            if has_unvisited {
                let path = walk_contour(start, &adjacency, &mut visited);
                emit_contour_path(path, &coords, &mut out);
            }
        }
    }

    out
}
