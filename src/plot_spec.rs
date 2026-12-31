//! `dap_tools.plot_spec(dir, file, name, cmap, x_min, x_max, y_min, y_max, text, file_ssp, no_st, no_model, log,
//! id_lines, output, c_map, do_legend, insets, y0_d, y1_d, plot_el, tab_el, colors_in, plot_res, show_scale, n_ord,
//! figsize)` (LVM-DAP 2.1.6; called by the dap_v120 driver with `do_plots == 1`). [`spec_figure`] returns what the
//! routine hands to matplotlib; [`render`] draws the two main panels with kuva (owner decision of 24 Dec 2026).
//!
//! Replicated from the Python, in order:
//! - `read_rsp(file_ssp)` (read_rsp.rs; its table is unused but its errors propagate). `cmap`/`c_map`/`name` are
//!   unused (`vel_map_CLC()` has no effect on the figure).
//! - `file = dir + '/' + file` (so `dir=''` gives an absolute path), primary HDU float64 data `(ny, nx)`;
//!   `i0, i1 = int(nx*0.45), int(nx*0.55)`; `wave = crval + cdelt*(arange(nx) - (crpix - 1))`;
//!   `data /= median(data[0, i0:i1])`.
//! - `ny == 7`: `ssp_model = data[6]`, and the later `res = ... + smooth` raises `UnboundLocalError: cannot access local
//!   variable 'smooth' where it is not associated with a value` (Python 3.12 text; the figure is never saved). Otherwise `gas = data[0] - data[5]`, `smooth = data[3] - data[4] - gas`,
//!   `ssp_model = data[1] - smooth`; with `n_ord > 2`, inside `try`: `f_rat = ssp_model/data[0]`,
//!   `np.polyfit(wave, f_rat, n_ord)` (gaia_photometry::np_polyfit), `np.poly1d` evaluation (leading zeros trimmed,
//!   Horner from zeros), `ssp_model *= (1 + 1/p)*0.5` and `data[0] = (data[0] - smooth)*(1 + 1/p)*0.5`; any error sets
//!   `show_scale = False`. `show_scale` then resets `ssp_model = data[1]`.
//! - Figure `figsize`, gridspec 5 x 6 (left 0.075, right 0.97, hspace 0, wspace 0.05, bottom 0.15, top 0.9), ax0 rows
//!   0-3, ax1 row 4 sharing x; limits; the lines with their colours, widths, alphas, styles and labels; the two grey
//!   axvspans (alpha 0.3, zorder 10) on ax1; minor x locator 100 on ax0; the legend (loc (0.03, 1.01), frameon,
//!   handlelength 1.5, ncol 5, columnspacing 0.15, size 22) of the labelled ax0 lines.
//! - Insets: `ax0.inset_axes(rect, xlim, ylim, yticklabels=[])`, their lines, the `plot_el` ticks of the `tab_el`
//!   lines inside `(inst[4], inst[5])` (float32 comparison: `wl` is a float32 column and the bounds are weak Python
//!   scalars) and the label text; `indicate_inset_zoom(edgecolor='black')` (default alpha 0.5).
//! - ax0 ylabel (fontsize 23), the `text` at `(x_min + 0.05 dx, y_min + 0.85 dy)` (fontsize 21), ax1 xlabel (23) and
//!   ylim `(y0_d, y1_d)`; with `plot_el` a darkorange tick per `tab_el` line on ax0 (default width); log y scale.
//! - `savefig(output, transparent=False, facecolor='white', edgecolor='white')`.
//! Refused: `id_lines` (a Table; no 2.1.6 caller passes it), non-float64 data.
//!
//! `plot_spectra` ([`Variant::Spectra`]) differs, as the Python does:
//! - It does not call `read_rsp`, and its data is `data[:, n_sp, :]` of the cube (IndexError text out of range).
//! - With `n_ord > 2` the polyfit line uses `wave` before its assignment, so the bare `except` always sets
//!   `show_scale = False`.
//! - `res = data[0] - data[1]`, so 7 rows do not raise.
//! - ax1 observed width 3, model lines without a linestyle argument, inset label colour darkorange, the plot_res inset
//!   label 'Em. Lines residual', figure size fixed at (19, 6).
//!
//! `plot_spec_no_sc` ([`Variant::NoSc`]) is `plot_spec` without the `figsize` argument (fixed (19, 6)), without the
//! `data[0] = (data[0] - smooth)*(1 + 1/p)*0.5` line after the polyfit (only `ssp_model` is rescaled), and with
//! `res = data[0] - data[1]` (so 7 rows do not raise).

use crate::plot_spec_art::np_pair;
use std::path::Path;

/// One `ax.plot` call.
#[derive(Clone, Debug, PartialEq)]
pub struct PLine { pub x: Vec<f64>, pub y: Vec<f64>, pub color: String, pub lw: Option<f64>, pub alpha: Option<f64>, pub solid: bool, pub label: Option<String> }

/// One `ax.text(x, y, s, fontsize=...)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PText { pub x: f64, pub y: f64, pub text: String, pub fontsize: Option<f64>, pub color: Option<String> }

/// `plot_spec` or `plot_spectra(n_sp=...)` (the RSS variant of the same figure).
#[derive(Clone, Debug, PartialEq)]
pub enum Variant { Spec, Spectra { n_sp: i64 }, NoSc }

/// An inset tuple `(x, y, w, h, x0, x1, y0, y1, label)`.
#[derive(Clone, Debug, PartialEq)]
pub struct InsetArg { pub rect: [f64; 4], pub xlim: (f64, f64), pub ylim: (f64, f64), pub label: String }

#[derive(Clone, Debug, PartialEq)]
pub struct PInset {
    pub rect: [f64; 4], pub xlim: (f64, f64), pub ylim: (f64, f64), pub lines: Vec<PLine>, pub texts: Vec<PText>,
    /// `indicate_inset_zoom(edgecolor='black')`: the colour and matplotlib's default indicator alpha 0.5.
    pub zoom_edge: (String, f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpecFigure {
    pub output: String,
    pub figsize: (f64, f64),
    pub xlim: (f64, f64),
    pub ylim0: (f64, f64),
    pub ylim1: (f64, f64),
    pub ax0_lines: Vec<PLine>,
    pub ax1_lines: Vec<PLine>,
    /// `(x0, x1)` of the grey spans on ax1.
    pub ax1_spans: Vec<(f64, f64)>,
    /// Legend texts (None: `do_legend` False).
    pub legend: Option<Vec<String>>,
    pub insets: Vec<PInset>,
    pub ax0_text: PText,
    pub ylabel: String,
    pub xlabel: String,
    pub log: bool,
}

/// Arguments of `plot_spec` (Python defaults in [`Default`]).
#[derive(Clone, Debug)]
pub struct PlotSpecArgs {
    pub dir: String, pub file: String, pub x_min: f64, pub x_max: f64, pub y_min: f64, pub y_max: f64, pub text: String,
    pub file_ssp: String, pub no_st: bool, pub no_model: bool, pub log: bool, pub output: String, pub do_legend: bool,
    pub insets: Option<Vec<InsetArg>>, pub y0_d: f64, pub y1_d: f64, pub plot_el: bool, pub tab_el_wl: Option<Vec<f32>>,
    pub colors: Vec<String>, pub plot_res: bool, pub show_scale: bool, pub n_ord: i64, pub figsize: (f64, f64),
    pub variant: Variant,
}

impl Default for PlotSpecArgs {
    fn default() -> Self {
        Self { dir: "output/".into(), file: "output.m_lvmSCFrame-00006109.fits.gz".into(), x_min: 3600.0, x_max: 9600.0,
               y_min: -0.2, y_max: 2.0, text: String::new(), file_ssp: "output/m_lvmSCFrame-00006109".into(), no_st: false,
               no_model: false, log: false, output: "junk.pdf".into(), do_legend: true, insets: None, y0_d: 0.5, y1_d: 2.5,
               plot_el: false, tab_el_wl: None,
               colors: ["black", "red", "deepskyblue", "blue", "gold", "forestgreen"].map(String::from).to_vec(),
               plot_res: false, show_scale: true, n_ord: 11, figsize: (19.0, 6.0), variant: Variant::Spec }
    }
}

impl PlotSpecArgs {
    /// The defaults of `plot_spectra(n_sp=0)`: as `plot_spec` but `x_max=9400`.
    pub fn spectra_default() -> Self { Self { x_max: 9400.0, variant: Variant::Spectra { n_sp: 0 }, ..Self::default() } }
}

/// `np.poly1d(c)(x)`: leading zeros trimmed (all zero -> [0]), `y = zeros_like(x); for pv in c: y = y*x + pv`.
fn poly1d(c: &[f64], x: &[f64]) -> Vec<f64> {
    let first = c.iter().position(|&v| v != 0.0);
    let c: Vec<f64> = match first { Some(i) => c[i..].to_vec(), None => vec![0.0] };
    x.iter().map(|&xv| { let mut y = 0.0; for &pv in &c { y = y * xv + pv; } y }).collect()
}

/// The figure of `plot_spec`.
pub fn spec_figure(a: &PlotSpecArgs) -> Result<SpecFigure, String> {
    let spectra = matches!(a.variant, Variant::Spectra { .. });
    let no_sc = a.variant == Variant::NoSc;
    if !spectra { crate::read_rsp::read_rsp(&a.file_ssp)?; }
    let file = format!("{}/{}", a.dir, a.file);
    if !Path::new(&file).exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{file}'"));
    }
    let hdus = crate::pyfits::read_hdus(Path::new(&file)).map_err(|e| format!("Unsupported: FITS read {e:?}"))?;
    let h0 = &hdus[0];
    let img = h0.data.as_ref().ok_or("Unsupported: empty primary HDU")?;
    let crate::pyfits::Pixels::F64(px) = &img.pixels else { return Err("Unsupported: non-float64 data".into()) };
    // plot_spectra: data = data[:, n_sp, :] of the (planes, spectra, wave) cube
    let (px, ny, nx): (Vec<f64>, usize, usize) = match a.variant {
        Variant::Spec | Variant::NoSc => {
            if img.shape.len() != 2 { return Err("Unsupported: data not 2-D".into()); }
            (px.clone(), img.shape[0], img.shape[1])
        }
        Variant::Spectra { n_sp } => {
            if img.shape.len() != 3 { return Err("Unsupported: data not 3-D".into()); }
            let (np_, ns, nw) = (img.shape[0], img.shape[1], img.shape[2]);
            let j = if n_sp < 0 { n_sp + ns as i64 } else { n_sp };
            if j < 0 || j >= ns as i64 {
                return Err(format!("IndexError: index {n_sp} is out of bounds for axis 1 with size {ns}"));
            }
            let j = j as usize;
            ((0..np_).flat_map(|p| px[(p * ns + j) * nw..(p * ns + j + 1) * nw].iter().copied()).collect(), np_, nw)
        }
    };
    let num = |k: &str| -> Result<f64, String> {
        use crate::pyfits::Value;
        match h0.header.get(k) {
            Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as f64),
            Some(Value::Float(v)) => Ok(*v),
            other => Err(format!("Unsupported: {k} = {other:?}")),
        }
    };
    let i0 = (nx as f64 * 0.45) as usize;
    let i1 = (nx as f64 * 0.55) as usize;
    let (crval, cdelt, crpix) = (num("CRVAL1")?, num("CDELT1")?, num("CRPIX1")?);
    let wave: Vec<f64> = (0..nx).map(|k| crval + cdelt * (k as f64 - (crpix - 1.0))).collect();
    let med = crate::npcompat::np_median(&px[i0.min(nx)..i1.min(nx)]);
    let mut data: Vec<Vec<f64>> = (0..ny).map(|r| px[r * nx..(r + 1) * nx].iter().map(|v| v / med).collect()).collect();
    let row = |d: &Vec<Vec<f64>>, r: usize| -> Result<Vec<f64>, String> {
        d.get(r).cloned().ok_or(format!("IndexError: index {r} is out of bounds for axis 0 with size {ny}"))
    };
    let sub = |p: &[f64], q: &[f64]| -> Vec<f64> { p.iter().zip(q).map(|(x, y)| x - y).collect() };
    let mut smooth: Option<Vec<f64>> = None;
    let ssp_model: Vec<f64>;
    if ny == 7 {
        ssp_model = row(&data, 6)?;
    } else {
        let gas = sub(&row(&data, 0)?, &row(&data, 5)?);
        let sm = sub(&sub(&row(&data, 3)?, &row(&data, 4)?), &gas);
        let mut ssp = sub(&row(&data, 1)?, &sm);
        let mut show_scale = a.show_scale;
        if a.n_ord > 2 && spectra {
            // plot_spectra: `wave` is assigned after this block, so the polyfit line raises UnboundLocalError
            // inside the bare `try`, whatever the data
            show_scale = false;
        } else if a.n_ord > 2 {
            let f_rat: Vec<f64> = ssp.iter().zip(&data[0]).map(|(s, d)| s / d).collect();
            match crate::gaia_photometry::np_polyfit(&wave, &f_rat, a.n_ord as usize) {
                Ok(c) => {
                    let p = poly1d(&c, &wave);
                    let fac: Vec<f64> = p.iter().map(|pv| 1.0 + 1.0 / pv).collect();
                    ssp = np_pair(&ssp, &fac, true).iter().map(|v| v * 0.5).collect();
                    if !no_sc {
                        let dm: Vec<f64> = data[0].iter().zip(&sm).map(|(d, s)| d - s).collect();
                        data[0] = np_pair(&dm, &fac, true).iter().map(|v| v * 0.5).collect();
                    }
                }
                Err(e) if e.starts_with("Unsupported") => return Err(e),
                Err(_) => show_scale = false,
            }
        }
        if show_scale { ssp = data[1].clone(); }
        ssp_model = ssp;
        smooth = Some(sm);
    }
    let c = |i: usize| -> Result<String, String> { a.colors.get(i).cloned().ok_or("IndexError: list index out of range".into()) };
    let line = |y: Vec<f64>, color: String, lw: Option<f64>, alpha: Option<f64>, solid: bool, label: Option<&str>| PLine {
        x: wave.clone(), y, color, lw, alpha, solid, label: label.map(String::from) };
    let (mut ax0, mut ax1) = (Vec::new(), Vec::new());
    if !a.no_st {
        ax0.push(line(data[0].clone(), c(0)?, Some(3.0), Some(1.0), false, Some(r"Obs. Spectrum (O$_\lambda$)")));
        ax1.push(line(data[0].clone(), c(0)?, Some(if spectra { 3.0 } else { 2.0 }), Some(1.0), false, None));
        if !a.no_model {
            ax0.push(line(ssp_model.clone(), c(1)?, Some(1.5), Some(1.0), !spectra, Some(r"St. Model (M$_\lambda$)")));
            ax1.push(line(ssp_model.clone(), c(1)?, Some(1.5), Some(1.0), !spectra, None));
        }
    }
    let res: Vec<f64> = if spectra || no_sc { sub(&data[0], &data[1]) } else {
        let smooth = smooth.ok_or("UnboundLocalError: cannot access local variable 'smooth' where it is not associated with a value")?;
        np_pair(&sub(&data[0], &data[1]), &smooth, false)
    };
    let gas_model = sub(&row(&data, 2)?, &data[1]);
    ax0.push(line(res.clone(), c(2)?, Some(3.0), Some(1.0), false, Some(r"St. Residual (O$_\lambda$-M$_\lambda$)")));
    if !a.no_model { ax0.push(line(gas_model.clone(), c(3)?, Some(1.5), Some(1.0), !spectra, Some(r"Em. Lines model (E$_\lambda$)"))); }
    if a.plot_res { ax0.push(line(row(&data, 4)?, c(4)?, Some(1.5), Some(1.0), true, Some(r"Final residual (R$_\lambda$)"))); }
    let spans = vec![(5650.0, 5850.0), (7500.0, 7700.0)];
    let legend = if a.do_legend { Some(ax0.iter().filter_map(|l| l.label.clone()).collect()) } else { None };
    let mut insets = Vec::new();
    for inst in a.insets.iter().flatten() {
        let mut lines = Vec::new();
        if !a.no_st { lines.push(line(data[0].clone(), c(0)?, Some(3.0), Some(1.0), false, Some(r"Observed (O$_\lambda$)"))); }
        if !a.no_model { lines.push(line(ssp_model.clone(), c(1)?, Some(1.5), Some(1.0), !spectra, Some(r"Model (M$_\lambda$)"))); }
        lines.push(line(res.clone(), c(2)?, Some(3.0), Some(1.0), false, Some(r"Residual (O$_\lambda$-M$_\lambda$)")));
        if !a.no_model { lines.push(line(gas_model.clone(), c(3)?, Some(1.5), Some(1.0), !spectra, Some("E. lines model"))); }
        if a.plot_res {
            let lab = if spectra { r"Em. Lines residual (R$_\lambda$)" } else { r"Em. lines model (E$_\lambda$)" };
            lines.push(line(row(&data, 4)?, c(4)?, Some(1.5), Some(1.0), true, Some(lab)));
        }
        let mut texts = Vec::new();
        if a.plot_el {
            let wl = a.tab_el_wl.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            let (lo, hi) = (inst.xlim.0 as f32, inst.xlim.1 as f32);
            let (y6, y7) = inst.ylim;
            for &w in wl.iter().filter(|&&w| w > lo && w < hi) {
                lines.push(PLine { x: vec![w as f64; 2], y: vec![y7 - 0.05 * (y7 - y6).abs(), y7 - 0.15 * (y7 - y6).abs()],
                                   color: "darkorange".into(), lw: Some(2.0), alpha: None, solid: false, label: None });
            }
            let (x4, x5) = inst.xlim;
            texts.push(PText { x: x4 + 0.65 * (x5 - x4).abs(), y: y7 - 0.15 * (y7 - y6).abs(), text: inst.label.clone(), fontsize: None,
                                 color: if spectra { Some("darkorange".into()) } else { None } });
        }
        insets.push(PInset { rect: inst.rect, xlim: inst.xlim, ylim: inst.ylim, lines, texts, zoom_edge: ("black".into(), 0.5) });
    }
    let ax0_text = PText { x: a.x_min + 0.05 * (a.x_max - a.x_min), y: a.y_min + 0.85 * (a.y_max - a.y_min), text: a.text.clone(), fontsize: Some(21.0), color: None };
    if a.plot_el {
        let wl = a.tab_el_wl.as_ref().ok_or("TypeError: 'NoneType' object is not iterable")?;
        let dy = (a.y_max - a.y_min).abs();
        for &w in wl {
            ax0.push(PLine { x: vec![w as f64; 2], y: vec![a.y_min + 0.01 * dy, a.y_min + 0.03 * dy], color: "darkorange".into(),
                             lw: None, alpha: None, solid: false, label: None });
        }
    }
    Ok(SpecFigure {
        output: a.output.clone(), figsize: if spectra || no_sc { (19.0, 6.0) } else { a.figsize }, xlim: (a.x_min, a.x_max), ylim0: (a.y_min, a.y_max), ylim1: (a.y0_d, a.y1_d),
        ax0_lines: ax0, ax1_lines: ax1, ax1_spans: spans, legend, insets, ax0_text,
        ylabel: r"$<$O$_\lambda$/O$_{5500}$$>$".into(), xlabel: r"rest-frame wavelength [\AA]".into(), log: a.log,
    })
}

/// kuva SVG of the main panel of a [`SpecFigure`] (insets and the lower panel are part of the spec, not drawn).
#[cfg(feature = "plots")]
pub fn render_kuva(f: &SpecFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::line::LinePlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let plots: Vec<Plot> = f.ax0_lines.iter().map(|l| {
        let pts: Vec<(f64, f64)> = l.x.iter().zip(&l.y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(&a, &b)| (a, b)).collect();
        let mut p = LinePlot::new().with_data(pts).with_color(l.color.clone()).with_stroke_width(l.lw.unwrap_or(1.5));
        if let Some(lab) = &l.label { p = p.with_legend(lab.clone()); }
        Plot::Line(p)
    }).collect();
    let layout = Layout::auto_from_plots(&plots).with_title(f.ax0_text.text.clone()).with_x_label(f.xlabel.clone())
        .with_y_label(f.ylabel.clone()).with_x_axis_min(f.xlim.0).with_x_axis_max(f.xlim.1)
        .with_y_axis_min(f.ylim0.0).with_y_axis_max(f.ylim0.1);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render(f: &SpecFigure) -> String {
    crate::plot_dispatch!(render_kuva(f), render_rizzma(f))
}

#[cfg(feature = "rizzma")]
fn rizzma_color(name: &str, alpha: Option<f64>) -> rizzma::core::color::Rgba {
    use rizzma::core::color::Rgba;
    let mut color = if name.starts_with('#') {
        Rgba::from_hex(name).expect("valid hexadecimal color")
    } else {
        let hex = match name.to_ascii_lowercase().as_str() {
            "black" => "#000000",
            "white" => "#ffffff",
            "red" => "#ff0000",
            "blue" => "#0000ff",
            "deepskyblue" => "#00bfff",
            "gold" => "#ffd700",
            "forestgreen" => "#228b22",
            "darkorange" => "#ff8c00",
            "grey" | "gray" => "#808080",
            "green" => "#008000",
            "orange" => "#ffa500",
            "purple" => "#800080",
            "brown" => "#a52a2a",
            "pink" => "#ffc0cb",
            "cyan" => "#00ffff",
            "magenta" => "#ff00ff",
            "yellow" => "#ffff00",
            "steelblue" => "#4682b4",
            "crimson" => "#dc143c",
            _ => {
                // NOTE(rizzma): CSS colour-name parsing is not exposed by the listed Rgba API;
                // unknown names fall back to black.
                "#000000"
            }
        };
        Rgba::from_hex(hex).expect("constant hexadecimal color")
    };
    color.a = alpha.unwrap_or(1.0);
    color
}

#[cfg(feature = "rizzma")]
fn rizzma_dashes(solid: bool, lw: f64) -> Option<(f64, Vec<f64>)> {
    if solid {
        None
    } else {
        // matplotlib dashed "--", scaled by line width.
        Some((0.0, vec![3.7 * lw, 1.6 * lw]))
    }
}

/// Rizzma SVG of a [`SpecFigure`], preserving the stacked panels, insets, spans and masked gaps.
#[cfg(feature = "rizzma")]
pub fn render_rizzma(f: &SpecFigure) -> String {
    use rizzma::{Figure, LegendLocation};

    // GridSpec: 5 rows, ax0 rows 0-3 and ax1 row 4; left/right 0.075/0.97, bottom/top 0.15/0.9, hspace 0.
    const AX0_L: f64 = 0.075;
    const AX0_B: f64 = 0.30;
    const AX0_W: f64 = 0.895;
    const AX0_H: f64 = 0.60;
    const AX1_L: f64 = 0.075;
    const AX1_B: f64 = 0.15;
    const AX1_W: f64 = 0.895;
    const AX1_H: f64 = 0.15;

    let mut figure = Figure::new(f.figsize.0, f.figsize.1);

    {
        let ax = figure.add_axes(AX0_L, AX0_B, AX0_W, AX0_H);
        ax.set_xlim(f.xlim.0, f.xlim.1);
        ax.set_ylim(f.ylim0.0, f.ylim0.1);
        ax.set_ylabel(f.ylabel.clone());
        ax.set_title(f.ax0_text.text.clone());
        if f.log {
            ax.set_yscale_log(10.0);
        }
        // NOTE(rizzma): set_minor_locator requires a Box<dyn Locator>, but no Locator constructor
        // is among the listed signatures; minor ticks at 100 are omitted.

        for l in &f.ax0_lines {
            let lw = l.lw.unwrap_or(1.5);
            let plotted = ax.plot(&l.x, &l.y);
            plotted
                .set_color(rizzma_color(&l.color, l.alpha))
                .set_linewidth(lw);
            plotted.set_dashes(rizzma_dashes(l.solid, lw));
            if let Some(label) = &l.label {
                plotted.set_label(label.as_str());
            }
            // NaN entries are left in place so the renderer breaks the line at masked gaps.
        }

        for inset in &f.insets {
            let (x0, x1) = inset.xlim;
            let (y0, y1) = inset.ylim;
            let xs = [x0, x1, x1, x0, x0];
            let ys = [y0, y0, y1, y1, y0];
            let edge = ax.plot(&xs, &ys);
            edge.set_color(rizzma_color(&inset.zoom_edge.0, Some(inset.zoom_edge.1)));
            edge.set_linewidth(1.0);
        }

        if let Some(labels) = &f.legend {
            let mut entries = Vec::new();
            let mut labelled = f.ax0_lines.iter().filter(|l| l.label.is_some());
            for text in labels {
                if let Some(l) = labelled.next() {
                    entries.push((rizzma_color(&l.color, l.alpha), text.clone()));
                }
            }
            if !entries.is_empty() {
                // NOTE(rizzma): legend_at supports only a corner LegendLocation and does not
                // expose the custom loc/frameon/handlelength/ncol/columnspacing/size options;
                // UpperLeft is the closest available location.
                ax.legend_at(entries, LegendLocation::UpperLeft);
            }
        }
    }

    {
        let ax = figure.add_axes(AX1_L, AX1_B, AX1_W, AX1_H);
        ax.set_xlim(f.xlim.0, f.xlim.1);
        ax.set_ylim(f.ylim1.0, f.ylim1.1);
        ax.set_xlabel(f.xlabel.clone());

        for &(x0, x1) in &f.ax1_spans {
            // NOTE(rizzma): fill_between_with_color supplies the grey alpha-0.3 span, but the
            // unit-returning fill call exposes no zorder setter; zorder 10 is omitted.
            ax.fill_between_with_color(
                &[x0, x1],
                &[f.ylim1.0, f.ylim1.0],
                &[f.ylim1.1, f.ylim1.1],
                rizzma_color("grey", Some(0.3)),
            );
        }

        for l in &f.ax1_lines {
            let lw = l.lw.unwrap_or(1.5);
            let plotted = ax.plot(&l.x, &l.y);
            plotted
                .set_color(rizzma_color(&l.color, l.alpha))
                .set_linewidth(lw);
            plotted.set_dashes(rizzma_dashes(l.solid, lw));
            if let Some(label) = &l.label {
                plotted.set_label(label.as_str());
            }
        }
    }

    for inset in &f.insets {
        let left = AX0_L + inset.rect[0] * AX0_W;
        let bottom = AX0_B + inset.rect[1] * AX0_H;
        let width = inset.rect[2] * AX0_W;
        let height = inset.rect[3] * AX0_H;
        let ax = figure.add_axes(left, bottom, width, height);
        ax.set_xlim(inset.xlim.0, inset.xlim.1);
        ax.set_ylim(inset.ylim.0, inset.ylim.1);
        // Closest shown call to yticklabels=[].
        ax.set_yticks(&[]);

        for l in &inset.lines {
            let lw = l.lw.unwrap_or(1.5);
            let plotted = ax.plot(&l.x, &l.y);
            plotted
                .set_color(rizzma_color(&l.color, l.alpha))
                .set_linewidth(lw);
            plotted.set_dashes(rizzma_dashes(l.solid, lw));
            if let Some(label) = &l.label {
                plotted.set_label(label.as_str());
            }
        }

        for t in &inset.texts {
            if let Some(color) = &t.color {
                ax.text_with_color(t.x, t.y, t.text.clone(), rizzma_color(color, None));
                // NOTE(rizzma): text_with_color returns &mut Axes, so the listed API offers no
                // set_size call for the text; fontsize is omitted in the coloured branch.
                let _ = t.fontsize;
            } else {
                ax.set_text_size(t.fontsize.unwrap_or(10.0));
                ax.text(t.x, t.y, t.text.clone());
            }
        }
    }

    crate::plot_backend::rizzma_svg(&figure)
}
