//! kuva (SVG) rendering of pyFIT3D `io.plot_spectra_ax(ax, wave_list, spectra_list, title, labels_list, color, cmap,
//! ylim, xlim, alpha, lw)` (owner decision, 24 Dec 2026: figures of the core scripts use kuva).
//!
//! Replicated from the Python:
//! - With more than one spectrum and `len(wave_list) != len(spectra_list)`, every spectrum uses `wave_list[0]`.
//! - `alpha` and `lw`: None gives 1 for every spectrum, a scalar is repeated, a list is used as given.
//! - Colours: `color` None gives seaborn's palette (`cmap`, default "colorblind") with `N_spec` colours. A string is
//!   repeated. A list shorter than `N_spec` repeats its first entry.
//! - Spectra are drawn in order, `zip`-truncated to the shortest of the six lists.
//! - The legend is shown only when `labels_list` is given: `loc=2` (upper left), `frameon=False`.
//! - `xlim` and `ylim` set the axis limits; `title` sets the axes title.
//!
//! No kuva equivalent: per-line `alpha` (kuva lines are opaque; the values are validated and kept, not drawn).
//! Only the "colorblind" seaborn palette is tabulated; other `cmap` names are refused.

use kuva::backend::svg::SvgBackend;
use kuva::plot::legend::LegendPosition;
use kuva::plot::line::LinePlot;
use kuva::render::layout::Layout;
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;

#[cfg(feature = "rizzma")]
use rizzma::{core::color::Rgba, figure::LegendLocation, Figure};

/// seaborn 0.13 `color_palette("colorblind")` (10 colours, cycled for more spectra as seaborn does).
pub const COLORBLIND: [&str; 10] = ["#0173b2", "#de8f05", "#029e73", "#d55e00", "#cc78bc",
                                    "#ca9161", "#fbafe4", "#949494", "#ece133", "#56b4e9"];

/// A Python argument that may be None, a scalar or a list.
#[derive(Clone, Debug)]
pub enum PerSpec<T> { None, One(T), List(Vec<T>) }

#[derive(Clone, Debug)]
pub struct SpectraAxOpts {
    pub title: String,
    pub labels_list: Option<Vec<String>>,
    pub color: PerSpec<String>,
    pub cmap: Option<String>,
    pub ylim: Option<(f64, f64)>,
    pub xlim: Option<(f64, f64)>,
    pub alpha: PerSpec<f64>,
    pub lw: PerSpec<f64>,
}

impl Default for SpectraAxOpts {
    fn default() -> Self {
        Self { title: String::new(), labels_list: None, color: PerSpec::None, cmap: None, ylim: None, xlim: None,
               alpha: PerSpec::None, lw: PerSpec::None }
    }
}

fn expand(v: &PerSpec<f64>, n: usize) -> Vec<f64> {
    match v { PerSpec::None => vec![1.0; n], PerSpec::One(x) => vec![*x; n], PerSpec::List(l) => l.clone() }
}

/// One `ax.plot(w, f, color=c, label=l, alpha=a, lw=lw)` call of `plot_spectra_ax`.
#[derive(Clone, Debug, PartialEq)]
pub struct LineSpec { pub x: Vec<f64>, pub y: Vec<f64>, pub color: String, pub label: String, pub alpha: f64, pub lw: f64 }

/// What `plot_spectra_ax` hands to the axes: the title, the lines in call order, the legend (`loc=2, frameon=False`)
/// and the limits.
#[derive(Clone, Debug, PartialEq)]
pub struct AxSpec { pub title: String, pub lines: Vec<LineSpec>, pub legend: bool, pub xlim: Option<(f64, f64)>, pub ylim: Option<(f64, f64)> }

/// The axes description of `plot_spectra_ax` (no rendering).
pub fn spectra_ax_spec(wave_list: &[Vec<f64>], spectra_list: &[Vec<f64>], o: &SpectraAxOpts) -> Result<AxSpec, String> {
    let n_spec = spectra_list.len();
    let waves: Vec<&Vec<f64>> = if n_spec > 1 && wave_list.len() != n_spec {
        let w0 = wave_list.first().ok_or("IndexError: list index out of range")?;
        vec![w0; n_spec]
    } else {
        wave_list.iter().collect()
    };
    let alpha = expand(&o.alpha, n_spec);
    let lw = expand(&o.lw, n_spec);
    let colors: Vec<String> = match &o.color {
        PerSpec::None => {
            let name = o.cmap.as_deref().unwrap_or("colorblind");
            if name != "colorblind" {
                return Err(format!("Unsupported: seaborn palette {name:?}"));
            }
            (0..n_spec).map(|i| COLORBLIND[i % COLORBLIND.len()].to_string()).collect()
        }
        PerSpec::One(c) => vec![c.clone(); n_spec],
        PerSpec::List(l) if l.len() < n_spec => vec![l.first().cloned().ok_or("IndexError: list index out of range")?; n_spec],
        PerSpec::List(l) => l.clone(),
    };
    let legend = o.labels_list.is_some();
    let labels = o.labels_list.clone().unwrap_or_else(|| vec![String::new(); n_spec]);
    let k = [waves.len(), n_spec, colors.len(), labels.len(), alpha.len(), lw.len()].into_iter().min().unwrap_or(0);
    let lines = (0..k).map(|i| LineSpec { x: waves[i].clone(), y: spectra_list[i].clone(), color: colors[i].clone(),
                                         label: labels[i].clone(), alpha: alpha[i], lw: lw[i] }).collect();
    Ok(AxSpec { title: o.title.clone(), lines, legend, xlim: o.xlim, ylim: o.ylim })
}

/// The SVG of one `plot_spectra_ax` axes. `x_label`/`y_label` are the caller's `ax.set_xlabel/ylabel` (not part
/// of the routine; empty for none).
pub fn plot_spectra_ax(wave_list: &[Vec<f64>], spectra_list: &[Vec<f64>], o: &SpectraAxOpts, x_label: &str,
                       y_label: &str) -> Result<String, String> {
    let spec = spectra_ax_spec(wave_list, spectra_list, o)?;
    Ok(render_ax(&spec, x_label, y_label))
}

/// kuva rendering of an [`AxSpec`].
pub fn render_ax_kuva(spec: &AxSpec, x_label: &str, y_label: &str) -> String {
    let mut plots = Vec::with_capacity(spec.lines.len());
    for l in &spec.lines {
        let pts: Vec<(f64, f64)> = l.x.iter().zip(&l.y).map(|(&w, &f)| (w, f)).collect();
        let mut line = LinePlot::new().with_data(pts).with_color(l.color.clone()).with_stroke_width(l.lw);
        if spec.legend && !l.label.is_empty() {
            line = line.with_legend(l.label.clone());
        }
        plots.push(Plot::Line(line));
    }
    // fixed margins so the last x tick label and the y label are not cut at the SVG edge (owner request, 24 Dec 2026)
    let mut layout = Layout::auto_from_plots(&plots).with_title(spec.title.clone()).with_title_wrap(70).with_force_margins(75.0, 35.0);
    if !x_label.is_empty() { layout = layout.with_x_label(x_label); }
    if !y_label.is_empty() { layout = layout.with_y_label(y_label); }
    if spec.legend {
        layout = layout.with_legend_position(LegendPosition::InsideTopLeft).with_legend_box(false);
    }
    if let Some((a, b)) = spec.xlim { layout = layout.with_x_axis_min(a).with_x_axis_max(b); }
    if let Some((a, b)) = spec.ylim { layout = layout.with_y_axis_min(a).with_y_axis_max(b); }
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

pub fn render_ax(spec: &AxSpec, x_label: &str, y_label: &str) -> String {
    crate::plot_dispatch!(render_ax_kuva(spec, x_label, y_label), render_ax_rizzma(spec, x_label, y_label))
}

/// Rizzma rendering of an [`AxSpec`].
#[cfg(feature = "rizzma")]
pub fn render_ax_rizzma(spec: &AxSpec, x_label: &str, y_label: &str) -> String {

    let mut figure = Figure::new(10.0, 6.5);
    let ax = figure.add_axes(0.11, 0.17, 0.85, 0.75);

    if !spec.title.is_empty() {
        ax.set_title(spec.title.as_str());
    }
    if !x_label.is_empty() {
        ax.set_xlabel(x_label);
    }
    if !y_label.is_empty() {
        ax.set_ylabel(y_label);
    }
    if let Some((a, b)) = spec.xlim {
        ax.set_xlim(a, b);
    }
    if let Some((a, b)) = spec.ylim {
        ax.set_ylim(a, b);
    }

    let mut entries: Vec<(Rgba, String)> = Vec::new();
    for l in &spec.lines {
        // Match kuva's zip truncation without altering any plotted value.
        let n = l.x.len().min(l.y.len());
        let x: Vec<f64> = l.x[..n].to_vec();
        let y: Vec<f64> = l.y[..n].to_vec();
        let mut color = Rgba::from_hex(&l.color).expect("constant hexadecimal color");
        color.a = l.alpha;
        let line = ax.plot(&x, &y);
        line.set_color(color).set_linewidth(l.lw);
        if spec.legend && !l.label.is_empty() {
            line.set_label(l.label.as_str());
            entries.push((color, l.label.clone()));
        }
    }

    if !entries.is_empty() {
        ax.legend_at(entries, LegendLocation::UpperLeft);
    }

    crate::plot_backend::rizzma_svg(&figure)
}
