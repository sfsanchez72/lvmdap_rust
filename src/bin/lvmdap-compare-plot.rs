//! Python vs Rust comparison figure (kuva, SVG). Not a port of any LVM-DAP routine: a validation tool.
//!
//! usage: lvmdap-compare-plot VALUES.tsv OUT_PREFIX "routine" "data" "date"
//! VALUES.tsv has one "python<TAB>rust" pair per line (lines starting with '#' are skipped; nan allowed).
//! Writes OUT_PREFIX_scatter.svg (Rust against Python) and OUT_PREFIX_residual.svg (Rust - Python by index), and
//! prints the statistics: n, identical count, max |diff|, max relative diff, NaN agreement.
use kuva::backend::svg::SvgBackend;
use kuva::plot::scatter::ScatterPlot;
use kuva::render::layout::{Layout, TickFormat};
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;

fn main() {
    lvmdap_rs::version::exit_if_requested();
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: lvmdap-compare-plot VALUES.tsv OUT_PREFIX ROUTINE DATA DATE");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&a[1]).expect("read values");
    let mut pairs = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let f: Vec<f64> = l.split('\t').map(|x| x.trim().parse::<f64>().expect("number")).collect();
        pairs.push((f[0], f[1]));
    }
    let n = pairs.len();
    let same = pairs.iter().filter(|(p, r)| p.to_bits() == r.to_bits() || (p.is_nan() && r.is_nan())).count();
    let nan_mismatch = pairs.iter().filter(|(p, r)| p.is_nan() != r.is_nan()).count();
    let fin: Vec<(f64, f64)> = pairs.iter().copied().filter(|(p, r)| p.is_finite() && r.is_finite()).collect();
    let maxabs = fin.iter().map(|(p, r)| (r - p).abs()).fold(0.0, f64::max);
    let maxrel = fin.iter().filter(|(p, _)| *p != 0.0).map(|(p, r)| ((r - p) / p).abs()).fold(0.0, f64::max);
    let stats = format!("n={n} identical={same} max|d|={maxabs:.3e} max rel={maxrel:.3e} NaN mismatch={nan_mismatch}");
    println!("{stats}");
    let caption = format!("{} | {} | {}", a[3], a[4], a[5]);
    // scientific tick labels when an axis spans large (>= 1e4) or small (< 1e-3) magnitudes
    let fmt = |v: &mut dyn Iterator<Item = f64>| {
        let m = v.filter(|x| x.is_finite()).fold(0.0f64, |m, x| m.max(x.abs()));
        if m >= 1e4 || (m > 0.0 && m < 1e-3) { TickFormat::Sci } else { TickFormat::Auto }
    };
    // long captions are wrapped (they were cut off at the figure edge)
    let wrap = 70;
    let scatter = vec![Plot::Scatter(ScatterPlot::new().with_data(fin.clone()).with_color("steelblue").with_size(3.0))];
    let (fx, fy) = (fmt(&mut fin.iter().map(|p| p.0)), fmt(&mut fin.iter().map(|p| p.1)));
    let layout = Layout::auto_from_plots(&scatter).with_title(caption.clone()).with_title_wrap(wrap)
        .with_subtitle(stats.clone()).with_subtitle_wrap(wrap + 20)
        .with_x_label("Python").with_y_label("Rust").with_x_tick_format(fx).with_y_tick_format(fy);
    std::fs::write(format!("{}_scatter.svg", a[2]), SvgBackend.render_scene(&render_multiple(scatter, layout))).expect("write");
    let resid: Vec<(f64, f64)> = pairs.iter().enumerate().filter(|(_, (p, r))| p.is_finite() && r.is_finite())
        .map(|(i, (p, r))| (i as f64, r - p)).collect();
    let (rx, ry) = (fmt(&mut resid.iter().map(|p| p.0)), fmt(&mut resid.iter().map(|p| p.1)));
    let rp = vec![Plot::Scatter(ScatterPlot::new().with_data(resid).with_color("crimson").with_size(3.0))];
    let layout = Layout::auto_from_plots(&rp).with_title(caption).with_title_wrap(wrap)
        .with_subtitle(format!("Rust − Python by index; {stats}")).with_subtitle_wrap(wrap + 20)
        .with_x_label("index").with_y_label("Rust − Python").with_x_tick_format(rx).with_y_tick_format(ry);
    std::fs::write(format!("{}_residual.svg", a[2]), SvgBackend.render_scene(&render_multiple(rp, layout))).expect("write");
}
