//! `dap_tools.PDF_plot` and `dap_tools.PDF_plot_cl`: the data the legacy PDF plots hand to matplotlib.
//!
//! Both draw the template-averaged PDF (`np.average(cube, axis=0)`, float32 for a float32 cube) with `imshow`
//! (Greys, origin 'lower', aspect 'auto') and `get_den_levels` contours. `PDF_plot` adds the contours (line and
//! filled, `alpha=0.3`) of the fibre's coefficient-weighted PDF and the optional marginal panels; `PDF_plot_cl`
//! adds the contours of each listed template plane in `cmap` colours. The figure itself is drawn by the kuva
//! layer; this module returns the matplotlib inputs, including matplotlib's own contour argument errors.
use crate::recipe_ports::{get_den_levels, get_den_levels_f32, linspace};

const CONTS: [f64; 4] = [0.99, 0.65, 0.40, 0.0];

/// A contour colour argument: a colour name / hex string, or an RGBA row of a colormap.
#[derive(Clone, Debug, PartialEq)]
pub enum Color { Name(String), Rgba([f64; 4]) }

/// One `ax.contour` / `ax.contourf` call (`origin='lower'`, `extent` of the figure).
#[derive(Clone, Debug, PartialEq)]
pub struct Contour {
    pub z: Vec<f64>,
    pub levels: Vec<f64>,
    pub filled: bool,
    pub color: Color,
    pub alpha: Option<f64>,
    pub label: Option<String>,
}

/// A marginal panel of `PDF_plot` (`plot(x, y, color)`, axis off, limits).
#[derive(Clone, Debug, PartialEq)]
pub struct Panel { pub x: Vec<f64>, pub y: Vec<f64>, pub xlim: (f64, f64), pub ylim: (f64, f64) }

#[derive(Clone, Debug, PartialEq)]
pub struct PdfFigure {
    /// `imshow` image (ny, nx) in C order.
    pub image: Vec<f64>,
    pub ny: usize,
    pub nx: usize,
    pub extent: [f64; 4],
    pub contours: Vec<Contour>,
    pub xlabel: Option<String>,
    pub ylabel: Option<String>,
    /// `pXhist` panel (on top) and `pYhist` panel (on the right).
    pub top: Option<Panel>,
    pub right: Option<Panel>,
    /// `PDF_plot` returns `den_map_few`.
    pub returned: Option<Vec<f64>>,
}

/// `np.average(cube, axis=0)` of a float32 cube: float32 sums (sequential over the planes, pairwise when the
/// plane has one pixel), divided by the `np.intp` count in float64 and stored as float32.
fn mean_axis0_f32(data: &[f32], nz: usize, m: usize) -> Vec<f32> {
    if m == 1 { return vec![(crate::recipe_ports::np_pairwise_sum_f32(data) as f64 / nz as f64) as f32]; }
    (0..m).map(|p| {
        let mut s = data[p];
        for z in 1..nz { s += data[z * m + p]; }
        (s as f64 / nz as f64) as f32
    }).collect()
}

/// matplotlib 3.11's contour-argument checks (`_contour_args`: at least (2, 2); `_process_contour_level_args`: two
/// levels for filled contours, strictly increasing levels).
fn check_contour(z: &[f64], ny: usize, nx: usize, levels: &[f64], filled: bool) -> Result<(), String> {
    if ny < 2 || nx < 2 {
        return Err(format!("TypeError: Input z must be at least a (2, 2) shaped array, but has shape ({ny}, {nx})"));
    }
    if !z.iter().any(|v| v.is_finite()) { return Err("Unsupported: contour of an all-invalid map".into()); }
    let lv = levels;
    if filled && lv.len() < 2 { return Err("ValueError: Filled contours require at least 2 levels.".into()); }
    if lv.len() > 1 {
        let d: Vec<f64> = lv.windows(2).map(|w| w[1] - w[0]).collect();
        let mut mn = d[0];
        for &x in &d[1..] { if x.is_nan() || mn.is_nan() { mn = f64::NAN; break; } if x < mn { mn = x; } }
        if mn <= 0.0 { return Err("ValueError: Contour levels must be increasing".into()); }
    }
    Ok(())
}

/// `Colormap.__call__` of a tabulated colormap for one float.
fn cmap_rgba(lut: &[[u64; 4]; 256], x: f64) -> [f64; 4] {
    let n = 256.0;
    if x.is_nan() { return [0.0; 4]; }
    let mut xa = x * n;
    if xa == n { xa = n - 1.0; }
    let i = if xa < 0.0 { 0 } else if xa >= n { 255 } else { xa as usize };
    lut[i].map(f64::from_bits)
}

/// `matplotlib.colors.to_hex(rgba, keep_alpha=True)`.
fn to_hex(c: [f64; 4]) -> String {
    format!("#{}", c.iter().map(|v| format!("{:02x}", (v * 255.0).round_ties_even() as i64)).collect::<String>())
}

/// `den_map.sum(axis=0)` (sequential over rows, pairwise when nx == 1) and `.sum(axis=1)` (pairwise per row).
fn sums(m: &[f64], ny: usize, nx: usize) -> (Vec<f64>, Vec<f64>) {
    let pw = |a: &[f64]| { let v = a.to_vec(); crate::npcompat::np_sum(&v) };
    let xs: Vec<f64> = if nx == 1 { vec![pw(m)] } else {
        (0..nx).map(|j| { let mut s = m[j]; for i in 1..ny { s += m[i * nx + j]; } s }).collect()
    };
    let ys: Vec<f64> = (0..ny).map(|i| pw(&m[i * nx..(i + 1) * nx])).collect();
    (xs, ys)
}

fn np_max(a: &[f64]) -> f64 { let mut m = a[0]; for &x in &a[1..] { if x.is_nan() || m.is_nan() { return f64::NAN; } if x > m { m = x; } } m }

/// `PDF_plot(ax, hdu_now, xlabel, ylabel, n_fib, tab_coeffs, color_PDF=..., pXhist, pYhist)` for a float32 cube
/// (nz, ny, nx) with CRVAL1/CDELT1/CRVAL2/CDELT2, and the COEFFS columns `id_fib` and `COEFF`.
#[allow(clippy::too_many_arguments)]
pub fn pdf_plot(data: &[f32], nz: usize, ny: usize, nx: usize, crval: (f64, f64), cdelt: (f64, f64), xlabel: Option<&str>, ylabel: Option<&str>,
                n_fib: i64, id_fib: &[i64], coeff: &[f64], color_pdf: &str, px: bool, py: bool) -> Result<PdfFigure, String> {
    let x0 = crval.0 - 0.5 * cdelt.0;
    let xl = (x0, x0 + nx as f64 * cdelt.0);
    let y0 = crval.1 - 0.5 * cdelt.1;
    let yl = (y0, y0 + ny as f64 * cdelt.1);
    let extent = [xl.0, xl.1, yl.0, yl.1];
    let w: Vec<f64> = id_fib.iter().zip(coeff).filter(|(i, _)| **i == n_fib).map(|(_, c)| *c).collect();
    let m = ny * nx;
    let den_map = mean_axis0_f32(data, nz, m);
    if w.len() != nz { return Err("ValueError: Shape of weights must be consistent with shape of a along specified axis.".into()); }
    let d64: Vec<f64> = data.iter().map(|&v| v as f64).collect();
    let few = crate::local_candidates::PDF_get::PDF_get(&d64, nz, ny, nx, &w).ok_or("ZeroDivisionError: Weights sum to zero, can't be normalized")?;
    let (lv, p) = get_den_levels_f32(&den_map, &CONTS);
    let p: Vec<f64> = p.iter().map(|&v| v as f64).collect();
    check_contour(&p, ny, nx, &lv, false)?;
    let mut contours = vec![Contour { z: p, levels: lv, filled: false, color: Color::Name("k".into()), alpha: None, label: None }];
    let (lv2, p2) = get_den_levels(&few, &CONTS);
    check_contour(&p2, ny, nx, &lv2, false)?;
    contours.push(Contour { z: p2.clone(), levels: lv2.clone(), filled: false, color: Color::Name(color_pdf.into()), alpha: None, label: None });
    check_contour(&p2, ny, nx, &lv2, true)?;
    contours.push(Contour { z: p2, levels: lv2, filled: true, color: Color::Name(color_pdf.into()), alpha: Some(0.3), label: None });
    let (xh, yh) = sums(&few, ny, nx);
    let top = px.then(|| Panel { x: linspace(xl.0, xl.1, xh.len()), y: xh.clone(), xlim: (xl.0, xl.1), ylim: (0.001 * np_max(&xh), 1.01 * np_max(&xh)) });
    let right = py.then(|| Panel { x: yh.clone(), y: linspace(yl.0, yl.1, yh.len()), xlim: (0.001 * np_max(&yh), 1.01 * np_max(&yh)), ylim: (yl.0, yl.1) });
    Ok(PdfFigure { image: den_map.iter().map(|&v| v as f64).collect(), ny, nx, extent, contours, xlabel: xlabel.map(str::to_string),
                   ylabel: ylabel.map(str::to_string), top, right, returned: Some(few) })
}

/// `PDF_plot_cl(ax, hdu_now, xlabel, ylabel, n_fibs, cmap=..., c_cut=...)` for a float32 cube (nz, ny, nx).
#[allow(clippy::too_many_arguments)]
pub fn pdf_plot_cl(data: &[f32], nz: usize, ny: usize, nx: usize, crval: (f64, f64), cdelt: (f64, f64), xlabel: Option<&str>, ylabel: Option<&str>,
                   n_fibs: &[i64], cmap: &str, c_cut: f64) -> Result<PdfFigure, String> {
    let xl = (crval.0, crval.0 + nx as f64 * cdelt.0);
    let yl = (crval.1, crval.1 + ny as f64 * cdelt.1);
    let extent = [xl.0, xl.1, yl.0, yl.1];
    let m = ny * nx;
    let den_map = mean_axis0_f32(data, nz, m);
    let (lv, p) = get_den_levels_f32(&den_map, &CONTS);
    let p: Vec<f64> = p.iter().map(|&v| v as f64).collect();
    check_contour(&p, ny, nx, &lv, false)?;
    let mut contours = vec![Contour { z: p, levels: lv, filled: false, color: Color::Name("k".into()), alpha: None, label: None }];
    let lut = crate::mpl_cmaps::lut(cmap).ok_or_else(|| format!("Unsupported: colormap {cmap}"))?;
    let colors: Vec<[f64; 4]> = linspace(0.0, c_cut, n_fibs.len()).iter().map(|&x| cmap_rgba(lut, x)).collect();
    for (i, &f) in n_fibs.iter().enumerate() {
        let k = if f < 0 { f + nz as i64 } else { f };
        if k < 0 || k >= nz as i64 { return Err(format!("IndexError: index {f} is out of bounds for axis 0 with size {nz}")); }
        let plane = &data[k as usize * m..(k as usize + 1) * m];
        let (lv, p) = get_den_levels_f32(plane, &CONTS);
        let p: Vec<f64> = p.iter().map(|&v| v as f64).collect();
        check_contour(&p, ny, nx, &lv, false)?;
        contours.push(Contour { z: p.clone(), levels: lv.clone(), filled: false, color: Color::Rgba(colors[i]), alpha: None, label: Some(format!("\\#{f}")) });
        check_contour(&p, ny, nx, &lv, true)?;
        contours.push(Contour { z: p, levels: lv, filled: true, color: Color::Name(to_hex(colors[i])), alpha: Some(0.3), label: None });
    }
    Ok(PdfFigure { image: den_map.iter().map(|&v| v as f64).collect(), ny, nx, extent, contours, xlabel: xlabel.map(str::to_string),
                   ylabel: ylabel.map(str::to_string), top: None, right: None, returned: None })
}

fn css(c: &Color, alpha: Option<f64>) -> String {
    let a = alpha.unwrap_or(1.0);
    match c {
        Color::Rgba(v) => format!("rgba({},{},{},{})", (v[0] * 255.0).round() as u8, (v[1] * 255.0).round() as u8, (v[2] * 255.0).round() as u8, v[3] * a),
        Color::Name(n) if n == "k" => format!("rgba(0,0,0,{a})"),
        Color::Name(n) if n.starts_with('#') && n.len() == 9 => {
            let h = |i: usize| u8::from_str_radix(&n[i..i + 2], 16).unwrap_or(0);
            format!("rgba({},{},{},{})", h(1), h(3), h(5), h(7) as f64 / 255.0 * a)
        }
        Color::Name(n) => n.clone(),
    }
}

/// kuva SVGs of a [`PdfFigure`]: the main panel (Greys image over the extent, line and filled contours at the
/// cell centres of `origin='lower'`, axis labels), then the `pXhist` and `pYhist` marginal panels when present.
#[cfg(feature = "plots")]
pub fn render(f: &PdfFigure) -> Vec<String> {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::colormap::ColorMap;
    use kuva::plot::contour::ContourPlot;
    use kuva::plot::heatmap::Heatmap;
    use kuva::plot::line::LinePlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    use std::sync::Arc;
    let [x0, x1, y0, y1] = f.extent;
    let (dx, dy) = ((x1 - x0) / f.nx as f64, (y1 - y0) / f.ny as f64);
    let xs: Vec<f64> = (0..f.nx).map(|i| x0 + (i as f64 + 0.5) * dx).collect();
    let ys: Vec<f64> = (0..f.ny).map(|j| y0 + (j as f64 + 0.5) * dy).collect();
    let grid = |z: &[f64]| -> Vec<Vec<f64>> { (0..f.ny).map(|j| z[j * f.nx..(j + 1) * f.nx].to_vec()).collect() };
    // matplotlib Greys: white for the minimum, black for the maximum
    let greys = ColorMap::Custom(Arc::new(|t: f64| { let g = (255.0 * (1.0 - t.clamp(0.0, 1.0))).round() as u8; format!("rgb({g},{g},{g})") }));
    let mut plots = vec![Plot::Heatmap(Heatmap::new().with_data(grid(&f.image)).with_color_map(greys).with_x_range(x0, x1).with_y_range(y0, y1))];
    for c in &f.contours {
        let mut p = ContourPlot::new().with_grid(grid(&c.z), xs.clone(), ys.clone()).with_levels(&c.levels);
        if c.filled {
            let col = css(&c.color, c.alpha);
            p = p.with_filled().with_colormap(ColorMap::Custom(Arc::new(move |_t: f64| col.clone())));
        } else {
            p = p.with_line_color(css(&c.color, None));
            if let Some(l) = &c.label { p = p.with_legend(l.clone()); }
        }
        plots.push(Plot::Contour(p));
    }
    let mut layout = Layout::auto_from_plots(&plots).with_x_axis_min(x0).with_x_axis_max(x1).with_y_axis_min(y0).with_y_axis_max(y1);
    if let Some(l) = &f.xlabel { layout = layout.with_x_label(l.clone()); }
    if let Some(l) = &f.ylabel { layout = layout.with_y_label(l.clone()); }
    let mut out = vec![SvgBackend.render_scene(&render_multiple(plots, layout))];
    let color = f.contours.get(1).map(|c| css(&c.color, None)).unwrap_or_else(|| "black".into());
    for p in [&f.top, &f.right].into_iter().flatten() {
        let pts: Vec<(f64, f64)> = p.x.iter().zip(&p.y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(&a, &b)| (a, b)).collect();
        let plots = vec![Plot::Line(LinePlot::new().with_data(pts).with_color(color.clone()))];
        let layout = Layout::auto_from_plots(&plots).with_x_axis_min(p.xlim.0).with_x_axis_max(p.xlim.1).with_y_axis_min(p.ylim.0).with_y_axis_max(p.ylim.1);
        out.push(SvgBackend.render_scene(&render_multiple(plots, layout)));
    }
    out
}
