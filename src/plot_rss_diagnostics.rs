//! `dap_core.plot_first_last_rss_diagnostics(wl, rss_flux, rss_eflux, bad_pixel_mask, output_model, pek_model,
//! output_path, label, fig_type='png', best_model=None)` (LVM-DAP 2.1.6). [`figures`] returns what the routine hands
//! to matplotlib for each saved figure; [`render`] draws one with kuva (owner decision of 24 Dec 2026, feature `plots`).
//!
//! Replicated from the Python:
//! - The shape checks and their ValueError messages, in order.
//! - First and last fibre; `usable = ~bad & isfinite(wl)`; `np.where(usable, ..., nan)` keeps the dtype of each input
//!   (NumPy 2 weak Python float): observed/errors float64 (`asarray(dtype=float)`), stellar/NP/PM in the MODEL dtype,
//!   PEK float64, BEST in its own dtype. The sums `stellar + model` are computed in the promoted dtype (float32 + float32
//!   stays float32).
//! - Views full, 5000 (4800-5030), 6500 (6500-6600), 6700 (6700-6750), skipped when no wavelength falls inside.
//! - Lines in order with their colours, widths and labels (BEST lw 1.2, errors lw 0.8 alpha 0.6), axis labels, the
//!   title `'{label}: {name} fiber #{idx} ({part})'`, legend fontsize 8 / ncol 3, figure 12 x 4.5 in, and the file name
//!   `os.path.join(output_path, f'output_{name}{_part}.{label}.{fig_type}')`.

/// A float32 or float64 array (the dtype of `np.asarray(output_model)` / `np.asarray(best_model)`).
#[derive(Clone, Debug, PartialEq)]
pub enum Arr { F32(Vec<f32>), F64(Vec<f64>) }

impl Arr {
    fn len(&self) -> usize { match self { Arr::F32(v) => v.len(), Arr::F64(v) => v.len() } }
    fn slice(&self, a: usize, b: usize) -> Arr { match self { Arr::F32(v) => Arr::F32(v[a..b].to_vec()), Arr::F64(v) => Arr::F64(v[a..b].to_vec()) } }
    /// `np.where(usable, self, np.nan)`.
    fn masked(&self, usable: &[bool]) -> Arr {
        match self {
            Arr::F32(v) => Arr::F32(v.iter().zip(usable).map(|(&x, &u)| if u { x } else { f32::NAN }).collect()),
            Arr::F64(v) => Arr::F64(v.iter().zip(usable).map(|(&x, &u)| if u { x } else { f64::NAN }).collect()),
        }
    }
    /// `self + other` with NumPy promotion.
    fn add(&self, o: &Arr) -> Arr {
        match (self, o) {
            (Arr::F32(a), Arr::F32(b)) => Arr::F32(a.iter().zip(b).map(|(x, y)| x + y).collect()),
            (a, b) => { let (a, b) = (a.f64(), b.f64()); Arr::F64(a.iter().zip(&b).map(|(x, y)| x + y).collect()) }
        }
    }
    /// The float64 values matplotlib plots.
    pub fn f64(&self) -> Vec<f64> { match self { Arr::F32(v) => v.iter().map(|&x| x as f64).collect(), Arr::F64(v) => v.clone() } }
    fn pick(&self, keep: &[bool]) -> Vec<f64> { self.f64().into_iter().zip(keep).filter(|x| *x.1).map(|x| x.0).collect() }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiagLine { pub x: Vec<f64>, pub y: Vec<f64>, pub color: String, pub lw: f64, pub alpha: Option<f64>, pub label: String }

#[derive(Clone, Debug, PartialEq)]
pub struct DiagFigure {
    pub filename: String,
    pub figsize: (f64, f64),
    pub lines: Vec<DiagLine>,
    pub xlabel: String,
    pub ylabel: String,
    pub title: String,
    pub legend_fontsize: f64,
    pub legend_ncol: usize,
}

/// `os.path.join(a, b)` for a relative `b`.
fn join(a: &str, b: &str) -> String {
    if a.is_empty() { b.to_string() } else if a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

/// The figures of `plot_first_last_rss_diagnostics`, in save order. `flux`, `err`, `bad` and `best` are `nfib x nwave`
/// row-major; `planes` is `nplanes x nfib x nwave`.
#[allow(clippy::too_many_arguments)]
pub fn figures(wl: &[f64], flux: &[f64], err: &[f64], bad: &[bool], shape: (usize, usize), planes: &Arr, nplanes: usize,
               pek: Option<&[f64]>, output_path: &str, label: &str, fig_type: &str, best: Option<&Arr>)
               -> Result<Vec<DiagFigure>, String> {
    let (nf, nw) = shape;
    let sz = nf * nw;
    if flux.len() != sz || err.len() != sz || bad.len() != sz || planes.len() != nplanes * sz || nplanes < 8 || wl.len() != nw {
        return Err("ValueError: Unexpected RSS/model shape for diagnostic figures".into());
    }
    if pek.is_some_and(|p| p.len() != sz) { return Err("ValueError: Unexpected PEK model shape for diagnostic figures".into()); }
    if best.is_some_and(|b| b.len() != sz) { return Err("ValueError: Unexpected BEST model shape for diagnostic figures".into()); }
    let views: [(&str, Option<(f64, f64)>); 4] = [("full", None), ("5000", Some((4800.0, 5030.0))),
                                                  ("6500", Some((6500.0, 6600.0))), ("6700", Some((6700.0, 6750.0)))];
    let mut saved = Vec::new();
    if nf == 0 { return Err("IndexError: index -1 is out of bounds for axis 0 with size 0".into()); }
    for (name, idx) in [("first", 0usize), ("last", nf - 1)] {
        let row = |a: usize| (a * sz + idx * nw, a * sz + idx * nw + nw);
        let usable: Vec<bool> = (0..nw).map(|j| !bad[idx * nw + j] && wl[j].is_finite()).collect();
        let observed = Arr::F64(flux[idx * nw..(idx + 1) * nw].to_vec()).masked(&usable);
        let errors = Arr::F64(err[idx * nw..(idx + 1) * nw].to_vec()).masked(&usable);
        let (s1, e1) = row(1); let stellar = planes.slice(s1, e1).masked(&usable);
        let (s7, e7) = row(7); let pm = planes.slice(s7, e7).masked(&usable);
        let (s6, e6) = row(6); let np_model = planes.slice(s6, e6).masked(&usable);
        let pek_now = pek.map(|p| Arr::F64(p[idx * nw..(idx + 1) * nw].to_vec()).masked(&usable));
        let best_now = best.map(|b| b.slice(idx * nw, (idx + 1) * nw).masked(&usable));
        for (part, limits) in views {
            let keep: Vec<bool> = match limits { None => vec![true; nw], Some((a, b)) => wl.iter().map(|&w| w >= a && w <= b).collect() };
            if !keep.iter().any(|&k| k) { continue; }
            let x: Vec<f64> = wl.iter().zip(&keep).filter(|t| *t.1).map(|t| *t.0).collect();
            let mut lines = Vec::new();
            let mut push = |y: Vec<f64>, color: &str, lw: f64, alpha: Option<f64>, lab: &str| {
                lines.push(DiagLine { x: x.clone(), y, color: color.into(), lw, alpha, label: lab.into() });
            };
            push(observed.pick(&keep), "black", 1.0, None, "Observed");
            push(stellar.pick(&keep), "tab:orange", 1.0, None, "Stellar model");
            push(stellar.add(&np_model).pick(&keep), "tab:blue", 1.0, None, "Stellar + NP");
            push(stellar.add(&pm).pick(&keep), "tab:green", 1.0, None, "Stellar + PM");
            if let Some(p) = &pek_now { push(stellar.add(p).pick(&keep), "tab:red", 1.0, None, "Stellar + PEK"); }
            if let Some(b) = &best_now { push(stellar.add(b).pick(&keep), "tab:purple", 1.2, None, "Stellar + BEST"); }
            push(errors.pick(&keep), "gray", 0.8, Some(0.6), "Pixel error");
            let suffix = if part == "full" { String::new() } else { format!("_{part}") };
            saved.push(DiagFigure {
                filename: join(output_path, &format!("output_{name}{suffix}.{label}.{fig_type}")), figsize: (12.0, 4.5), lines,
                xlabel: "Wavelength [Angstrom]".into(), ylabel: "Flux density".into(),
                title: format!("{label}: {name} fiber #{idx} ({part})"), legend_fontsize: 8.0, legend_ncol: 3,
            });
        }
    }
    Ok(saved)
}

/// kuva SVG of one [`DiagFigure`].
#[cfg(feature = "plots")]
pub fn render_kuva(f: &DiagFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::legend::LegendPosition;
    use kuva::plot::line::LinePlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let colour = |c: &str| -> String {
        match c { "black" => "#000000", "tab:orange" => "#ff7f0e", "tab:blue" => "#1f77b4", "tab:green" => "#2ca02c",
                  "tab:red" => "#d62728", "tab:purple" => "#9467bd", "gray" => "#808080", o => o }.to_string()
    };
    let plots: Vec<Plot> = f.lines.iter().map(|l| {
        // kuva gets the finite samples only (matplotlib leaves a gap at each NaN; visual difference only)
        let pts: Vec<(f64, f64)> = l.x.iter().zip(&l.y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(&a, &b)| (a, b)).collect();
        Plot::Line(LinePlot::new().with_data(pts).with_color(colour(&l.color)).with_stroke_width(l.lw).with_legend(l.label.clone()))
    }).collect();
    let layout = Layout::auto_from_plots(&plots).with_title(f.title.clone()).with_x_label(f.xlabel.clone())
        .with_y_label(f.ylabel.clone()).with_legend_position(LegendPosition::InsideTopLeft);
    SvgBackend.render_scene(&render_multiple(plots, layout))
}

#[cfg(feature = "plots")]
pub fn render(f: &DiagFigure) -> String {
    crate::plot_dispatch!(render_kuva(f), render_rizzma(f))
}

/// Rizzma SVG of one [`DiagFigure`].
#[cfg(feature = "rizzma")]
pub fn render_rizzma(f: &DiagFigure) -> String {
    use rizzma::{core::color::Rgba, Figure, LegendLocation};
    let colour = |c: &str| -> String {
        match c { "black" => "#000000", "tab:orange" => "#ff7f0e", "tab:blue" => "#1f77b4", "tab:green" => "#2ca02c",
                  "tab:red" => "#d62728", "tab:purple" => "#9467bd", "gray" => "#808080", o => o }.to_string()
    };
    let rgba = |c: &str, alpha: Option<f64>| -> Rgba {
        let mut color = Rgba::from_hex(&colour(c)).expect("constant hexadecimal color");
        if let Some(a) = alpha { color.a = a; }
        color
    };
    let mut figure = Figure::new(f.figsize.0, f.figsize.1);
    // NOTE(rizzma): the listed Rizzma signatures expose no auto-layout call equivalent to kuva's
    // Layout::auto_from_plots; fixed add_axes margins are the closest behaviour.
    let ax = figure.add_axes(0.08, 0.17, 0.88, 0.68);
    ax.set_title(f.title.as_str()).set_xlabel(f.xlabel.as_str()).set_ylabel(f.ylabel.as_str());
    for l in &f.lines {
        let color = rgba(&l.color, l.alpha);
        // Pass the full x/y vectors, including NaNs, so masked samples break the line as in matplotlib.
        ax.plot(&l.x, &l.y).set_color(color).set_label(l.label.as_str()).set_linewidth(l.lw);
    }
    if f.lines.len() > 1 {
        let entries: Vec<(Rgba, String)> = f.lines.iter()
            .map(|l| (rgba(&l.color, l.alpha), l.label.clone()))
            .collect();
        // NOTE(rizzma): legend_at with LegendLocation::UpperLeft matches the requested placement,
        // but the listed signatures expose no legend fontsize or ncol controls.
        ax.legend_at(entries, LegendLocation::UpperLeft);
    }
    crate::plot_backend::rizzma_svg(&figure)
}
