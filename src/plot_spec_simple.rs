//! `dap_tools.plot_spec_simple(dir, file, ..., file_ssp, no_st, no_model, log, id_lines, output, figsize)` and
//! `plot_spectra_simple(dir, file, n_sp, ...)` (LVM-DAP 2.1.6 archival helpers). [`simple_figure`] returns what the
//! routine hands to matplotlib; [`render`] draws the main panel with kuva (owner decision of 24 Dec 2026).
//!
//! Replicated from the Python, in order:
//! - `tab_SSP = read_rsp(file_ssp)` (`plot_spectra_simple`: `read_rsp(file_ssp)[n_sp]`, a Row; out of range raises
//!   `IndexError: index {n} out of range for table with length {len}`), then `file = dir + '/' + file`, primary HDU
//!   (`plot_spectra_simple`: `data[n_sp, :, :]` of the cube).
//! - `i0, i1 = int(nx*0.45), int(nx*0.55)`, `data /= np.median(data[0, i0:i1])`,
//!   `wave = crval + cdelt*(arange(nx) - (crpix - 1))`.
//! - Figure `figsize` ((22, 12); `plot_spectra_simple` fixed (22, 12)), gridspec 5 x 7 (left 0.075, right 0.97,
//!   hspace 0, wspace 0.05, bottom 0.12, top 0.99): ax0 rows 0-3 and columns 0-5, ax1 row 4 (sharex), ax2 column 6
//!   with `axis('off')`; xlim (x_min, x_max) on ax0 and ax1, ylim0 (y_min, y_max).
//! - `colors = vel_map_CLC()(np.linspace(0, 1, 10))`. ax0 lines: observed `data[0]` (colors[7]) and model `data[1]`
//!   (colors[0]) under `no_st == False` / `no_model == False`, the residual `data[0] - data[1]` (colors[4], lw 3),
//!   the EL model `data[2] - data[1]` (colors[9]) under `no_model == False`, all alpha 1.0; two spans on ax0
//!   (5600-5850, 7400-7800, grey, alpha 1.0, zorder 10); minor locator 100, x axis hidden; legend (loc (0.5, 0.7),
//!   frameon False, handlelength 1.5, ncol 2, columnspacing 0.15, size 22).
//! - ax1: `fill_between(x, -5 + 0*x, 5 + 0*x, color=colors[4], alpha=1.0)` with
//!   `x = np.arange(x_min, 1.1*x_max, 100)`, then `100*res` in white (alpha 1.0, label); ylim (-6.5, 6.5) and labels.
//! - ax0 y label, ax0 text (fontsize 21) at `(x_min + 0.05 dx, y_min + 0.85 dy)`.
//! - `no_model == False`: 15 ax2 texts `'{skey} : {val}'` at `(0.05, 0.95 - d*i)`, `d = 0.95/15`, with
//!   `val = np.round(tab_SSP[key].value[0], 3)` (Row: `np.round(tab_SSP[key], 3)` after the AttributeError) and
//!   `skey = key.replace('_', '\_')`. float64 values print with the float repr of `rint(x*1000)/1000`.
//! - log scale; `savefig(output, transparent=False, facecolor='white', edgecolor='white')` (no tight_layout).
//! Refused: `id_lines`; non-float64 data; a missing RSP column; a cube that is not 3-D for `plot_spectra_simple`.

use crate::plot_spec::PText;
use std::path::Path;

/// A colour handed to matplotlib: a name or an RGBA tuple from the colormap.
#[derive(Clone, Debug, PartialEq)]
pub enum SColor { Name(String), Rgba([f64; 4]) }

/// One `ax.plot` call.
#[derive(Clone, Debug, PartialEq)]
pub struct SLine { pub x: Vec<f64>, pub y: Vec<f64>, pub color: SColor, pub lw: Option<f64>, pub alpha: Option<f64>, pub label: Option<String> }

#[derive(Clone, Debug)]
pub struct SimpleArgs {
    pub dir: String, pub file: String, pub x_min: f64, pub x_max: f64, pub y_min: f64, pub y_max: f64, pub text: String,
    pub file_ssp: String, pub no_st: bool, pub no_model: bool, pub log: bool, pub output: String, pub figsize: (f64, f64),
    /// `Some(n_sp)`: `plot_spectra_simple`.
    pub n_sp: Option<i64>,
}

impl Default for SimpleArgs {
    fn default() -> Self {
        Self { dir: "output/".into(), file: "output.m_lvmSCFrame-00006109.fits.gz".into(), x_min: 3600.0, x_max: 9400.0, y_min: -0.2,
               y_max: 2.0, text: String::new(), file_ssp: "output/m_lvmSCFrame-00006109".into(), no_st: false, no_model: false,
               log: false, output: "junk.pdf".into(), figsize: (22.0, 12.0), n_sp: None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SimpleFigure {
    pub output: String,
    pub figsize: (f64, f64),
    pub xlim: (f64, f64),
    pub ylim0: (f64, f64),
    pub ylim1: (f64, f64),
    pub ax0_lines: Vec<SLine>,
    pub spans: Vec<(f64, f64)>,
    pub legend: Vec<String>,
    /// `fill_between(x, y0, y1, color, alpha)` on ax1.
    pub fill: (Vec<f64>, Vec<f64>, Vec<f64>, [f64; 4], f64),
    pub ax1_lines: Vec<SLine>,
    pub ax0_text: PText,
    pub ax2_texts: Vec<PText>,
    pub ylabel0: String,
    pub ylabel1: String,
    pub xlabel: String,
    pub log: bool,
}

const COLS: [&str; 15] = ["MIN_CHISQ", "Teff", "e_Teff", "Log_g", "e_Log_g", "Fe", "e_Fe", "alpha", "e_alpha", "z", "e_z", "disp",
                          "e_disp", "Av", "e_Av"];

/// `f'{np.round(v, 3)}'` of one table value.
fn round3_str(c: &crate::pt_tables::GCol, row: usize) -> Result<String, String> {
    use crate::pt_tables::GCol;
    match c {
        GCol::F64(v, _) => {
            // np.round(x, 3) for float64: rint(x*1000)/1000; f'{np.float64}' formats float(x)
            let y = (v[row] * 1000.0).round_ties_even() / 1000.0;
            Ok(crate::npcompat::py_repr_f64(y))
        }
        GCol::Int(v, _) => Ok(v[row].to_string()),
        _ => Err("Unsupported: non-numeric RSP column".into()),
    }
}

/// The figure of `plot_spec_simple` / `plot_spectra_simple`.
pub fn simple_figure(a: &SimpleArgs) -> Result<SimpleFigure, String> {
    let tab = crate::read_rsp::read_rsp(&a.file_ssp)?;
    let nrow = tab.cols.first().map(|(_, c)| match c {
        crate::pt_tables::GCol::F64(v, _) => v.len(), crate::pt_tables::GCol::Int(v, _) => v.len(), crate::pt_tables::GCol::F32(v, _) => v.len(),
        crate::pt_tables::GCol::Bool(v) => v.len(), crate::pt_tables::GCol::Str(v, _) => v.len() }).unwrap_or(0);
    let trow = match a.n_sp {
        None => 0,
        Some(n) => {
            let j = if n < 0 { n + nrow as i64 } else { n };
            if j < 0 || j >= nrow as i64 { return Err(format!("IndexError: index {n} out of range for table with length {nrow}")); }
            j as usize
        }
    };
    let file = format!("{}/{}", a.dir, a.file);
    if !Path::new(&file).exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{file}'"));
    }
    let hdus = crate::pyfits::read_hdus(Path::new(&file)).map_err(|e| format!("Unsupported: FITS read {e:?}"))?;
    let h0 = &hdus[0];
    let img = h0.data.as_ref().ok_or("Unsupported: empty primary HDU")?;
    let crate::pyfits::Pixels::F64(px) = &img.pixels else { return Err("Unsupported: non-float64 data".into()) };
    let (px, ny, nx): (Vec<f64>, usize, usize) = match a.n_sp {
        None => {
            if img.shape.len() != 2 { return Err("Unsupported: data not 2-D".into()); }
            (px.clone(), img.shape[0], img.shape[1])
        }
        Some(n) => {
            if img.shape.len() != 3 { return Err("Unsupported: data not 3-D".into()); }
            let (ns, np_, nw) = (img.shape[0], img.shape[1], img.shape[2]);
            let j = if n < 0 { n + ns as i64 } else { n };
            if j < 0 || j >= ns as i64 { return Err(format!("IndexError: index {n} is out of bounds for axis 0 with size {ns}")); }
            let j = j as usize;
            (px[j * np_ * nw..(j + 1) * np_ * nw].to_vec(), np_, nw)
        }
    };
    let i0 = (nx as f64 * 0.45) as usize;
    let i1 = (nx as f64 * 0.55) as usize;
    let med = crate::npcompat::np_median(&px[i0.min(nx)..i1.min(nx)]);
    let data: Vec<Vec<f64>> = (0..ny).map(|r| px[r * nx..(r + 1) * nx].iter().map(|v| v / med).collect()).collect();
    let num = |k: &str| -> Result<f64, String> {
        use crate::pyfits::Value;
        match h0.header.get(k) {
            Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as f64),
            Some(Value::Float(v)) => Ok(*v),
            other => Err(format!("Unsupported: {k} = {other:?}")),
        }
    };
    let (crval, cdelt, crpix) = (num("CRVAL1")?, num("CDELT1")?, num("CRPIX1")?);
    let wave: Vec<f64> = (0..nx).map(|k| crval + cdelt * (k as f64 - (crpix - 1.0))).collect();
    let row = |r: usize| -> Result<&Vec<f64>, String> {
        data.get(r).ok_or(format!("IndexError: index {r} is out of bounds for axis 0 with size {ny}"))
    };
    let cmap = crate::cmaps::vel_map_clc()?;
    let crate::cmaps::Rgba::F64(colors) = cmap.call(&crate::cmaps::CmapInput::F64(crate::stellar_grid::np_linspace(0.0, 1.0, 10)), false)?
        else { unreachable!() };
    let line = |y: Vec<f64>, color: SColor, lw: Option<f64>, label: &str| SLine {
        x: wave.clone(), y, color, lw, alpha: Some(1.0), label: Some(label.into()) };
    let mut ax0 = Vec::new();
    if !a.no_st {
        ax0.push(line(row(0)?.clone(), SColor::Rgba(colors[7]), None, r"Observed (O$_\lambda$)"));
        if !a.no_model { ax0.push(line(row(1)?.clone(), SColor::Rgba(colors[0]), None, r"Model (M$_\lambda$)")); }
    }
    let res: Vec<f64> = row(0)?.iter().zip(row(1)?).map(|(x, y)| x - y).collect();
    let gas: Vec<f64> = row(2)?.iter().zip(row(1)?).map(|(x, y)| x - y).collect();
    ax0.push(line(res.clone(), SColor::Rgba(colors[4]), Some(3.0), r"Residual (O$_\lambda$-M$_\lambda$)"));
    if !a.no_model { ax0.push(line(gas, SColor::Rgba(colors[9]), None, "EL model")); }
    let legend = ax0.iter().filter_map(|l| l.label.clone()).collect();
    let x = crate::decompose::np_arange(a.x_min, 1.1 * a.x_max, 100.0);
    let y1: Vec<f64> = x.iter().map(|v| 5.0 + 0.0 * v).collect();
    let y0: Vec<f64> = x.iter().map(|v| -5.0 + 0.0 * v).collect();
    let ax1 = vec![line(res.iter().map(|v| 100.0 * v).collect(), SColor::Name("white".into()), None, r"Residual (O$_\lambda$-M$_\lambda$)")];
    let mut ax2_texts = Vec::new();
    if !a.no_model {
        let d = 0.95 / COLS.len() as f64;
        for (i, key) in COLS.iter().enumerate() {
            let c = &tab.cols.iter().find(|(n, _)| n == key).ok_or(format!("Unsupported: RSP column {key} missing"))?.1;
            let val = round3_str(c, trow)?;
            ax2_texts.push(PText { x: 0.05, y: 0.95 - d * i as f64, text: format!("{} : {val}", key.replace('_', r"\_")), fontsize: None,
                                   color: None });
        }
    }
    Ok(SimpleFigure {
        output: a.output.clone(), figsize: if a.n_sp.is_some() { (22.0, 12.0) } else { a.figsize }, xlim: (a.x_min, a.x_max),
        ylim0: (a.y_min, a.y_max), ylim1: (-6.5, 6.5), ax0_lines: ax0, spans: vec![(5600.0, 5850.0), (7400.0, 7800.0)], legend,
        fill: (x, y0, y1, colors[4], 1.0), ax1_lines: ax1,
        ax0_text: PText { x: a.x_min + 0.05 * (a.x_max - a.x_min), y: a.y_min + 0.85 * (a.y_max - a.y_min), text: a.text.clone(),
                          fontsize: Some(21.0), color: None },
        ax2_texts, ylabel0: r"$<$O$_\lambda$/O$_{5500}$$>$".into(), ylabel1: r"$<$R$_\lambda$/O$_{5500}$$>$[\%]".into(),
        xlabel: r"rest-frame wavelength [\AA]".into(), log: a.log,
    })
}

/// kuva SVG of the main panel of a [`SimpleFigure`].
#[cfg(feature = "plots")]
pub fn render_kuva(f: &SimpleFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::line::LinePlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let plots: Vec<Plot> = f.ax0_lines.iter().map(|l| {
        let pts: Vec<(f64, f64)> = l.x.iter().zip(&l.y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(&a, &b)| (a, b)).collect();
        let col = match &l.color {
            SColor::Name(n) => n.clone(),
            SColor::Rgba(c) => format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8),
        };
        let mut p = LinePlot::new().with_data(pts).with_color(col).with_stroke_width(l.lw.unwrap_or(1.5));
        if let Some(lab) = &l.label { p = p.with_legend(lab.clone()); }
        Plot::Line(p)
    }).collect();
    let layout = Layout::auto_from_plots(&plots).with_title(f.ax0_text.text.clone()).with_x_label(f.xlabel.clone())
        .with_y_label(f.ylabel0.clone()).with_x_axis_min(f.xlim.0).with_x_axis_max(f.xlim.1)
        .with_y_axis_min(f.ylim0.0).with_y_axis_max(f.ylim0.1);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render(f: &SimpleFigure) -> String {
    crate::plot_dispatch!(render_kuva(f), render_rizzma(f))
}

#[cfg(feature = "rizzma")]
fn rizzma_color(c: &SColor) -> rizzma::core::color::Rgba {
    use rizzma::core::color::Rgba;
    let alpha = match c {
        SColor::Rgba(v) => v[3],
        SColor::Name(_) => 1.0,
    };
    let hex = match c {
        SColor::Rgba(c) => format!(
            "#{:02x}{:02x}{:02x}",
            (c[0] * 255.0).round() as u8,
            (c[1] * 255.0).round() as u8,
            (c[2] * 255.0).round() as u8
        ),
        SColor::Name(n) => match n.to_ascii_lowercase().as_str() {
            "white" => "#ffffff".to_owned(),
            "black" => "#000000".to_owned(),
            "grey" | "gray" => "#808080".to_owned(),
            _ => {
                // NOTE(rizzma): named-colour lookup is not shown; Rgba::from_hex is the closest shown call.
                "#000000".to_owned()
            }
        },
    };
    let mut rgba = Rgba::from_hex(&hex).expect("constant hexadecimal color");
    rgba.a = alpha;
    rgba
}

/// Rizzma SVG of a [`SimpleFigure`].
#[cfg(feature = "rizzma")]
pub fn render_rizzma(f: &SimpleFigure) -> String {
    use rizzma::core::color::Rgba;
    use rizzma::Figure;

    let mut figure = Figure::new(f.figsize.0, f.figsize.1);

    // Reconstruct the 5 x 7 gridspec (left 0.075, right 0.97, bottom 0.12, top 0.99,
    // hspace 0, wspace 0.05): ax0 = rows 0-3 x cols 0-5, ax1 = row 4 x cols 0-5,
    // ax2 = col 6 x all rows (drawn as figure text because axis('off') is not shown).
    let left = 0.075;
    let right = 0.97;
    let bottom = 0.12;
    let top = 0.99;
    let rows = 5.0;
    let cols = 7.0;
    let wspace = 0.05;
    let row_h = (top - bottom) / rows;
    let col_w = (right - left) / (cols + (cols - 1.0) * wspace);
    let col_gap = col_w * wspace;
    let main_w = 6.0 * col_w + 5.0 * col_gap;
    let main_h = 4.0 * row_h;
    let main_bottom = bottom + row_h;
    let text_x = left + 6.0 * (col_w + col_gap);

    {
        let ax = figure.add_axes(left, main_bottom, main_w, main_h);
        ax.set_ylabel(f.ylabel0.as_str());
        ax.set_xlim(f.xlim.0, f.xlim.1);
        ax.set_ylim(f.ylim0.0, f.ylim0.1);

        ax.set_text_size(f.ax0_text.fontsize.unwrap_or(21.0));
        ax.text(f.ax0_text.x, f.ax0_text.y, f.ax0_text.text.as_str());

        if f.log {
            ax.set_xscale_log(10.0);
        }

        for &(lo, hi) in &f.spans {
            ax.axvspan(lo, hi);
        }
        // NOTE(rizzma): axvspan returns (), so the grey colour, alpha 1.0, and zorder 10 cannot be set with the shown signatures.

        for l in &f.ax0_lines {
            let mut line_color = rizzma_color(&l.color);
            if let Some(alpha) = l.alpha {
                line_color.a = alpha;
            }
            let mut artist = ax.plot(&l.x, &l.y).set_color(line_color);
            if let Some(lw) = l.lw {
                artist.set_linewidth(lw);
            }
            if let Some(label) = &l.label {
                artist.set_label(label.as_str());
            }
        }

        if !f.legend.is_empty() {
            let entries: Vec<(Rgba, String)> = f.ax0_lines.iter()
                .filter_map(|l| l.label.as_ref().map(|label| (rizzma_color(&l.color), label.clone())))
                .collect();
            ax.legend_at(entries, Default::default());
            // NOTE(rizzma): legend_at supports only corner locations, so loc (0.5, 0.7) is approximated by the default UpperRight; frameon, handlelength, ncol, columnspacing, and size have no shown setters.
        }
        // NOTE(rizzma): no Locator implementation is shown for set_minor_locator; set_axis_off would hide the whole axes rather than only the x-axis, so the x-axis remains visible.
    }

    {
        let ax = figure.add_axes(left, bottom, main_w, row_h);
        ax.set_xlabel(f.xlabel.as_str());
        ax.set_ylabel(f.ylabel1.as_str());
        ax.set_xlim(f.xlim.0, f.xlim.1);
        ax.set_ylim(f.ylim1.0, f.ylim1.1);

        if f.log {
            ax.set_xscale_log(10.0);
        }

        let (x, y0, y1, color, alpha) = &f.fill;
        let mut fill_color = rizzma_color(&SColor::Rgba(*color));
        fill_color.a = *alpha;
        ax.fill_between_with_color(x, y0, y1, fill_color);

        for l in &f.ax1_lines {
            let mut line_color = rizzma_color(&l.color);
            if let Some(alpha) = l.alpha {
                line_color.a = alpha;
            }
            let mut artist = ax.plot(&l.x, &l.y).set_color(line_color);
            if let Some(lw) = l.lw {
                artist.set_linewidth(lw);
            }
            if let Some(label) = &l.label {
                artist.set_label(label.as_str());
            }
        }

        if f.ax1_lines.iter().any(|l| l.label.is_some()) {
            let entries: Vec<(Rgba, String)> = f.ax1_lines.iter()
                .filter_map(|l| l.label.as_ref().map(|label| (rizzma_color(&l.color), label.clone())))
                .collect();
            ax.legend_at(entries, Default::default());
        }
    }

    {
        let ax2 = figure.add_axes(text_x, bottom, col_w, top - bottom);
        ax2.set_xlim(0.0, 1.0);
        ax2.set_ylim(0.0, 1.0);
        ax2.set_axis_off();
        for pt in &f.ax2_texts {
            ax2.set_text_size(pt.fontsize.unwrap_or(10.0));
            ax2.text(pt.x, pt.y, pt.text.as_str());
            // NOTE(rizzma): PText.color is None for all generated ax2 texts, so the default text colour is used.
        }
    }

    crate::plot_backend::rizzma_svg(&figure)
}
