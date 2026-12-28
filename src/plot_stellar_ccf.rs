//! `dap_core._plot_stellar_ccf(ccf, fit3d_z, args, i_fib, *, kind, show)` (LVM-DAP 2.1.6): the stellar CCF figure.
//! The figure description ([`ccf_figure`]) is what the routine hands to matplotlib; [`render`] draws it with kuva
//! (owner decision of 24 Dec 2026, feature `plots`).
//!
//! Replicated from the Python:
//! - No figure unless `ccf['_curve']` is a dict holding `'ccf'` (`CurveEntry::Curve` with `ccf: Some`).
//! - Figure 11 x 4.5 in, two axes with width ratios 1.6 : 1.
//! - Left axes, in call order: `axvspan(*search_kms, color='0.92', label='search range')`; the CCF line
//!   (`color='tab:cyan', lw=1.5, label='CCF'`); `axhline(0.2, color='0.6', lw=0.8, ls=':')`;
//!   `axvline(c*z_centre, color='0.5', ls=':')`; then, when finite, `axvline(centre, 'k', ':')`,
//!   `axvline(ccf_vel, 'tab:red', '--')` and `axvline(c*fit3d_z, 'tab:green', '-.')`. Labels 'velocity [km/s]' and
//!   'normalized CCF', the title (fontsize 9) with `ccf_peak:.2f` and either the four `.1f` values or
//!   'not valid: previous method', and a legend (fontsize 7).
//! - Right axes: the calibration line (`'o-'`, `tab:blue`, 'mock calibration') when the calibration lists exist and
//!   are non-empty; `axhline(width, 'k', ':')` when finite; labels and a legend (fontsize 7).
//! - Output: shown on screen (`show`, no file) or saved as `{output_path}/ccf_{kind}.{label}.png` (dpi 100); the
//!   Rust renderer writes the SVG next to that name.
//! - `None` line widths are matplotlib's default (`rcParams['lines.linewidth']`).
use crate::stellar_ccf::{CcfResult, CurveEntry, C_KMS};

#[derive(Clone, Debug, PartialEq)]
pub enum LineKind { Data(Vec<f64>, Vec<f64>), HLine(f64), VLine(f64) }

#[derive(Clone, Debug, PartialEq)]
pub struct CcfLine { pub kind: LineKind, pub color: String, pub lw: Option<f64>, pub ls: String, pub marker: Option<String>, pub label: String }

#[derive(Clone, Debug, PartialEq)]
pub struct CcfAxes {
    /// `axvspan(x0, x1, color=, label=)`.
    pub span: Option<(f64, f64, String, String)>,
    pub lines: Vec<CcfLine>,
    pub xlabel: String,
    pub ylabel: String,
    /// `(title, fontsize)`.
    pub title: Option<(String, f64)>,
    pub legend_fontsize: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CcfFigure {
    pub figsize: (f64, f64),
    pub width_ratios: (f64, f64),
    pub axes: [CcfAxes; 2],
    /// The PNG path of the reference (None when shown on screen).
    pub output: Option<String>,
}

/// Python `format(x, '.{p}f')`.
fn pf(x: f64, p: usize) -> String {
    if x.is_nan() { "nan".into() } else if x.is_infinite() { if x > 0.0 { "inf".into() } else { "-inf".into() } } else { format!("{x:.p$}") }
}

fn line(kind: LineKind, color: &str, lw: Option<f64>, ls: &str, label: &str) -> CcfLine {
    CcfLine { kind, color: color.into(), lw, ls: ls.into(), marker: None, label: label.into() }
}

/// The figure `_plot_stellar_ccf` draws, or None when it returns early. `output_path` joins as `os.path.join`.
pub fn ccf_figure(ccf: &CcfResult, fit3d_z: f64, label: &str, output_path: &str, kind: &str, show: bool) -> Option<CcfFigure> {
    let curve = match &ccf.curve { CurveEntry::Curve(c) => c, _ => return None };
    let values = curve.ccf.as_ref()?;
    let mut left = CcfAxes { span: Some((curve.search_kms.0, curve.search_kms.1, "0.92".into(), "search range".into())),
                             lines: vec![], xlabel: "velocity [km/s]".into(), ylabel: "normalized CCF".into(), title: None,
                             legend_fontsize: 7.0 };
    left.lines.push(line(LineKind::Data(curve.velocity.clone(), values.clone()), "tab:cyan", Some(1.5), "-", "CCF"));
    left.lines.push(line(LineKind::HLine(0.2), "0.6", Some(0.8), ":", "peak threshold 0.2"));
    left.lines.push(line(LineKind::VLine(C_KMS * curve.z_centre), "0.5", None, ":", "CCF centre (Ca H+K)"));
    if curve.centre.is_finite() { left.lines.push(line(LineKind::VLine(curve.centre), "k", None, ":", "moment v")); }
    if ccf.ccf_vel.is_finite() { left.lines.push(line(LineKind::VLine(ccf.ccf_vel), "tab:red", None, "--", "CCF v")); }
    if fit3d_z.is_finite() { left.lines.push(line(LineKind::VLine(C_KMS * fit3d_z), "tab:green", None, "-.", "FIT3D v")); }
    let valid = ccf.ccf_vel.is_finite();
    let status = if valid {
        format!("v={}+-{}, sigma={}+-{} km/s", pf(ccf.ccf_vel, 1), pf(ccf.e_ccf_vel, 1), pf(ccf.ccf_disp, 1), pf(ccf.e_ccf_disp, 1))
    } else { "not valid: previous method".into() };
    left.title = Some((format!("{label} {kind} stellar CCF (peak {}): {status}", pf(ccf.ccf_peak, 2)), 9.0));
    let mut right = CcfAxes { span: None, lines: vec![], xlabel: "intrinsic sigma* [km/s]".into(),
                              ylabel: "moment width [km/s]".into(), title: None, legend_fontsize: 7.0 };
    if let Some((sig, wid)) = &curve.calibration {
        if !sig.is_empty() {
            let mut l = line(LineKind::Data(sig.clone(), wid.clone()), "tab:blue", None, "-", "mock calibration");
            l.marker = Some("o".into());
            right.lines.push(l);
        }
    }
    if curve.width.is_finite() { right.lines.push(line(LineKind::HLine(curve.width), "k", None, ":", "measured moment width")); }
    let output = if show { None } else {
        let name = format!("ccf_{kind}.{label}.png");
        Some(if output_path.is_empty() || name.starts_with('/') { name.clone() }
             else if output_path.ends_with('/') { format!("{output_path}{name}") } else { format!("{output_path}/{name}") })
    };
    Some(CcfFigure { figsize: (11.0, 4.5), width_ratios: (1.6, 1.0), axes: [left, right], output })
}

/// matplotlib colour names used by the figure, as kuva colours.
#[cfg(feature = "plots")]
fn colour(c: &str) -> String {
    match c {
        "tab:cyan" => "#17becf".into(), "tab:red" => "#d62728".into(), "tab:green" => "#2ca02c".into(),
        "tab:blue" => "#1f77b4".into(), "k" => "#000000".into(),
        g if g.parse::<f64>().is_ok() => { let v = (g.parse::<f64>().unwrap() * 255.0).round() as u8; format!("#{v:02x}{v:02x}{v:02x}") }
        other => other.into(),
    }
}

/// kuva SVG of a [`CcfFigure`] (two panels).
#[cfg(feature = "plots")]
pub fn render(f: &CcfFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::annotations::{ReferenceLine, ShadedRegion};
    use kuva::plot::line::{LinePlot, LineStyle};
    use kuva::render::figure::Figure;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    let style = |ls: &str| match ls { ":" => LineStyle::Dotted, "--" => LineStyle::Dashed, "-." => LineStyle::DashDot, _ => LineStyle::Solid };
    let mut plots = Vec::new();
    let mut layouts = Vec::new();
    for ax in &f.axes {
        let mut panel = Vec::new();
        let mut refs = Vec::new();
        for l in &ax.lines {
            let lw = l.lw.unwrap_or(1.5);
            match &l.kind {
                LineKind::Data(x, y) => {
                    let pts: Vec<(f64, f64)> = x.iter().zip(y).map(|(&a, &b)| (a, b)).collect();
                    panel.push(Plot::Line(LinePlot::new().with_data(pts).with_color(colour(&l.color)).with_stroke_width(lw)
                        .with_line_style(style(&l.ls)).with_legend(l.label.clone())));
                }
                LineKind::HLine(y) => refs.push(ReferenceLine::horizontal(*y)),
                LineKind::VLine(x) => refs.push(ReferenceLine::vertical(*x)),
            }
            if !matches!(l.kind, LineKind::Data(..)) {
                let r = refs.pop().unwrap().with_color(colour(&l.color)).with_stroke_width(lw).with_label(l.label.clone());
                refs.push(match style(&l.ls).dasharray() { Some(d) => r.with_dasharray(d), None => r });
            }
        }
        let mut layout = if panel.is_empty() { Layout::new((0.0, 1.0), (0.0, 1.0)) } else { Layout::auto_from_plots(&panel) };
        layout = layout.with_x_label(ax.xlabel.clone()).with_y_label(ax.ylabel.clone());
        if let Some((t, _)) = &ax.title { layout = layout.with_title(t.clone()).with_title_wrap(80); }
        if let Some((a, b, c, _)) = &ax.span { layout = layout.with_shaded_region(ShadedRegion::vertical(*a, *b).with_color(colour(c))); }
        for r in refs { layout = layout.with_reference_line(r); }
        plots.push(panel);
        layouts.push(layout);
    }
    let w = 1100.0;
    let fig = Figure::new(1, 2).with_plots(plots).with_layouts(layouts)
        .with_col_width(0, w * 1.6 / 2.6).with_col_width(1, w / 2.6).with_figure_size(w, 450.0);
    SvgBackend.render_scene(&fig.render())
}
