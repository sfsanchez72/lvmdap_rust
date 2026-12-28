//! Native LVM-DAP triangular stellar probability-density figure.

use crate::clough_tocher::CloughTocher;
use kuva::backend::svg::SvgBackend;
use kuva::plot::{colormap::ColorMap, contour::ContourPlot, heatmap::Heatmap, line::LinePlot};
use kuva::render::{figure::Figure, layout::{Layout, TickFormat}, plots::Plot};
use crate::analysis_stats::weighted_pdf;
use crate::contours::{contours_from_pdf, Deltas};
use crate::npcompat::np_sum;
use std::sync::Arc;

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
    Ok(triangle_data(projections, coeffs)?.render(palette))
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
    pub fn render(&self, palette: Option<(ColorMap, &str)>) -> String {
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
