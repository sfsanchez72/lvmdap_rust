//! The stellar velocity-map interpolation figure of `lvm-dap-conf` (dap.py 1546-1558, `do_plots == 1`), drawn inline
//! by the driver after `interpolate_rsp_coeffs`:
//!
//! ```text
//! vmin = args.redshift[2] * __c__
//! vmax = args.redshift[3] * __c__
//! fig, ax = plt.subplots(1, 2, figsize=(12.5, 6))
//! ax[0].scatter(tab_PT_st['ra'], tab_PT_st['dec'], c=tab_rsp_st['z']*__c__, s=150, cmap='Spectral', vmin=vmin,
//!               vmax=vmax, alpha=0.5, edgecolor='none')
//! ax[1].scatter(tab_PT['ra'], tab_PT['dec'], c=tab_rsp_interp['z']*__c__, s=150, cmap='Spectral', ...)
//! ax[0].scatter(tab_PT['ra'], tab_PT['dec'], color='None', alpha=0.5, s=150, edgecolor='Black')
//! ax[1].scatter(tab_PT['ra'], tab_PT['dec'], color='None', alpha=0.5, s=150, edgecolor='Black')
//! fig.savefig(os.path.join(args.output_path, f'vel_map_interp_{args.label}.png'), dpi=300)
//! ```
//!
//! [`vel_map_figure`] returns what the code hands to matplotlib (masked entries are NaN; matplotlib's
//! `_combine_masks` drops points with a masked or non-finite x, y or c, which [`render`] does too). No labels, titles,
//! limits or colour bars are set; the limits are matplotlib's autoscale (layout, not data). kuva writes an SVG next
//! to the PNG name (`.png` replaced by `.svg`).

/// One `ax.scatter` call.
#[derive(Clone, Debug, PartialEq)]
pub struct Scatter {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// `c=` values (colour-mapped), or None for a fixed `color=`.
    pub c: Option<Vec<f64>>,
    pub color: Option<String>,
    pub s: f64,
    pub cmap: Option<String>,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub alpha: f64,
    pub edgecolor: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VelMapFigure {
    /// The savefig path of the reference (`.png`).
    pub path: String,
    pub figsize: (f64, f64),
    pub dpi: f64,
    /// The scatters of `ax[0]` and `ax[1]`, in call order.
    pub panels: [Vec<Scatter>; 2],
}

/// Python `os.path.join(a, b)` for a relative `b`.
fn os_path_join(a: &str, b: &str) -> String {
    if a.is_empty() || a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

/// The figure: `z_st` is `tab_rsp_st['z']` (rows of `tab_PT_st`), `z_interp` is `tab_rsp_interp['z']` (rows of
/// `tab_PT`), `z_min`/`z_max` are `args.redshift[2]`/`[3]` and `c` is `__c__`.
#[allow(clippy::too_many_arguments)]
pub fn vel_map_figure(ra_st: &[f64], dec_st: &[f64], z_st: &[f64], ra: &[f64], dec: &[f64], z_interp: &[f64], z_min: f64,
                      z_max: f64, c: f64, output_path: &str, label: &str) -> VelMapFigure {
    let (vmin, vmax) = (z_min * c, z_max * c);
    let coloured = |x: &[f64], y: &[f64], z: &[f64]| Scatter {
        x: x.to_vec(), y: y.to_vec(), c: Some(z.iter().map(|&v| v * c).collect()), color: None, s: 150.0,
        cmap: Some("Spectral".into()), vmin: Some(vmin), vmax: Some(vmax), alpha: 0.5, edgecolor: "none".into(),
    };
    let outline = || Scatter {
        x: ra.to_vec(), y: dec.to_vec(), c: None, color: Some("None".into()), s: 150.0, cmap: None, vmin: None,
        vmax: None, alpha: 0.5, edgecolor: "Black".into(),
    };
    let p0 = coloured(ra_st, dec_st, z_st);
    let p1 = coloured(ra, dec, z_interp);
    VelMapFigure {
        path: os_path_join(output_path, &format!("vel_map_interp_{label}.png")), figsize: (12.5, 6.0), dpi: 300.0,
        panels: [vec![p0, outline()], vec![p1, outline()]],
    }
}

/// The SVG path kuva writes for a reference figure path: the extension replaced by `.svg`.
pub fn svg_path(path: &str) -> String {
    let p = std::path::Path::new(path);
    p.with_extension("svg").to_string_lossy().into_owned()
}

/// kuva SVG: the two panels side by side; colour-mapped points take the `Spectral` table colour of
/// `Normalize(vmin, vmax)` (under/over: the end colours, as matplotlib's default extremes), outlines are black.
#[cfg(feature = "plots")]
pub fn render_kuva(f: &VelMapFigure) -> String {
    use kuva::backend::svg::SvgBackend;
    use kuva::plot::scatter::ScatterPlot;
    use kuva::render::layout::Layout;
    use kuva::render::plots::Plot;
    use kuva::render::render::render_multiple;
    let lut = crate::mpl_cmaps::lut("Spectral");
    let hex = |c: [f64; 4]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let colour = |v: f64, lo: f64, hi: f64| -> String {
        let Some(lut) = lut else { return "#808080".into() };
        let t = (v - lo) / (hi - lo);
        let n = crate::mpl_cmaps::N as f64;
        let i = if t < 0.0 { 0 } else if t * n >= n { crate::mpl_cmaps::N - 1 } else { (t * n) as usize };
        hex(lut[i].map(f64::from_bits))
    };
    let panel = |sc: &[Scatter], title: &str| -> String {
        let mut plots = Vec::new();
        for s in sc {
            let keep: Vec<usize> = (0..s.x.len()).filter(|&i| s.x[i].is_finite() && s.y[i].is_finite()
                && s.c.as_ref().map(|c| c[i].is_finite()).unwrap_or(true)).collect();
            let pts: Vec<(f64, f64)> = keep.iter().map(|&i| (s.x[i], s.y[i])).collect();
            let p = match &s.c {
                Some(c) => ScatterPlot::new().with_data(pts)
                    .with_colors(keep.iter().map(|&i| colour(c[i], s.vmin.unwrap_or(0.0), s.vmax.unwrap_or(1.0)))).with_size(6.0),
                None => ScatterPlot::new().with_data(pts).with_color("black").with_size(1.0),
            };
            plots.push(Plot::Scatter(p));
        }
        let layout = Layout::auto_from_plots(&plots).with_title(title.to_string());
        SvgBackend.render_scene(&render_multiple(plots, layout))
    };
    let (a, b) = (panel(&f.panels[0], "bright stellar fibres"), panel(&f.panels[1], "interpolated"));
    // two SVG documents side by side in one SVG
    let strip = |s: &str| s.splitn(2, '>').nth(1).unwrap_or("").trim_end().trim_end_matches("</svg>").to_string();
    format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1250\" height=\"600\"><g>{}</g><g transform=\"translate(625,0)\">{}</g></svg>",
            strip(&a), strip(&b))
}

#[cfg(feature = "plots")]
pub fn render(f: &VelMapFigure) -> String {
    crate::plot_dispatch!(render_kuva(f), render_rizzma(f))
}

/// Rizzma SVG: the same two panels, Spectral colours and NaN filtering as the kuva renderer.
#[cfg(feature = "rizzma")]
pub fn render_rizzma(f: &VelMapFigure) -> String {
    use rizzma::{core::color::Rgba, Figure};

    let lut = crate::mpl_cmaps::lut("Spectral");
    let hex = |c: [f64; 4]| format!("#{:02x}{:02x}{:02x}", (c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8);
    let colour = |v: f64, lo: f64, hi: f64| -> String {
        let Some(lut) = lut else { return "#808080".into() };
        let t = (v - lo) / (hi - lo);
        let n = crate::mpl_cmaps::N as f64;
        let i = if t < 0.0 { 0 } else if t * n >= n { crate::mpl_cmaps::N - 1 } else { (t * n) as usize };
        hex(lut[i].map(f64::from_bits))
    };

    let mut figure = Figure::new(f.figsize.0, f.figsize.1);
    let titles = ["bright stellar fibres", "interpolated"];
    for (index, scatters) in f.panels.iter().enumerate() {
        let (left, bottom, width, height) = (0.08 + 0.47 * index as f64, 0.17, 0.40, 0.68);
        let ax = figure.add_axes(left, bottom, width, height);
        ax.set_title(titles[index]);
        for s in scatters {
            let keep: Vec<usize> = (0..s.x.len()).filter(|&i| s.x[i].is_finite() && s.y[i].is_finite()
                && s.c.as_ref().map(|c| c[i].is_finite()).unwrap_or(true)).collect();
            let x: Vec<f64> = keep.iter().map(|&i| s.x[i]).collect();
            let y: Vec<f64> = keep.iter().map(|&i| s.y[i]).collect();
            if x.is_empty() {
                continue;
            }
            match &s.c {
                Some(c) => {
                    let colors: Vec<Rgba> = keep.iter().map(|&i| {
                        let h = colour(c[i], s.vmin.unwrap_or(0.0), s.vmax.unwrap_or(1.0));
                        Rgba::from_hex(&h).expect("constant hexadecimal color")
                    }).collect();
                    ax.scatter(&x, &y).set_sizes(vec![6.0]).set_facecolors(colors);
                }
                None => {
                    ax.scatter(&x, &y).set_sizes(vec![1.0])
                        .set_facecolors(vec![Rgba::from_hex("#000000").expect("constant hexadecimal color")]);
                }
            }
        }
    }

    crate::plot_backend::rizzma_svg(&figure)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn figure_and_paths() {
        let f = vel_map_figure(&[1.0], &[2.0], &[0.001], &[1.0, 3.0], &[2.0, 4.0], &[0.001, f64::NAN], -0.001, 0.003,
                               299792.458, "out", "lab");
        assert_eq!(f.path, "out/vel_map_interp_lab.png");
        assert_eq!(svg_path(&f.path), "out/vel_map_interp_lab.svg");
        assert_eq!(f.panels[0][0].c.as_ref().unwrap()[0], 0.001 * 299792.458);
        assert_eq!(f.panels[1][1].x, vec![1.0, 3.0]);
        assert_eq!(f.panels[0][0].vmin, Some(-0.001 * 299792.458));
        assert_eq!(vel_map_figure(&[], &[], &[], &[], &[], &[], 0.0, 0.0, 1.0, "", "x").path, "vel_map_interp_x.png");
    }
}
