//! Python vs Rust comparison figure (SVG). Not a port of any LVM-DAP routine: a validation tool.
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

fn scientific_ticks(values: impl Iterator<Item = f64>) -> bool {
    let max = values
        .filter(|x| x.is_finite())
        .fold(0.0f64, |max, x| max.max(x.abs()));
    max >= 1e4 || (max > 0.0 && max < 1e-3)
}

fn write_plot_kuva(
    path: &str,
    points: Vec<(f64, f64)>,
    caption: &str,
    stats: &str,
    labels: (&str, &str),
    color: &str,
) -> std::io::Result<()> {
    let tick = |scientific| if scientific { TickFormat::Sci } else { TickFormat::Auto };
    let fx = tick(scientific_ticks(points.iter().map(|p| p.0)));
    let fy = tick(scientific_ticks(points.iter().map(|p| p.1)));
    let plots = vec![Plot::Scatter(
        ScatterPlot::new().with_data(points).with_color(color).with_size(3.0),
    )];
    let layout = Layout::auto_from_plots(&plots)
        .with_title(caption).with_title_wrap(70)
        .with_subtitle(stats).with_subtitle_wrap(90)
        .with_x_label(labels.0).with_y_label(labels.1)
        .with_x_tick_format(fx).with_y_tick_format(fy);
    std::fs::write(path, SvgBackend.render_scene(&render_multiple(plots, layout)))
}

fn write_plot(
    path: &str,
    points: Vec<(f64, f64)>,
    caption: &str,
    stats: &str,
    labels: (&str, &str),
    color: &str,
) -> std::io::Result<()> {
    lvmdap_rs::plot_dispatch!(write_plot_kuva(path, points, caption, stats, labels, color), write_plot_rizzma(path, points, caption, stats, labels, color))
}

#[cfg(feature = "rizzma")]
fn write_plot_rizzma(
    path: &str,
    points: Vec<(f64, f64)>,
    caption: &str,
    stats: &str,
    labels: (&str, &str),
    color: &str,
) -> std::io::Result<()> {
    use rizzma::{axis::ticker::FuncFormatter, core::color::Rgba, Figure, HorizontalAlignment};

    fn wrap(text: &str, width: usize) -> Vec<String> {
        let mut lines = vec![String::new()];
        for word in text.split_whitespace() {
            let line = lines.last_mut().expect("at least one line");
            if line.is_empty() {
                line.push_str(word);
            } else if line.chars().count() + 1 + word.chars().count() <= width {
                line.push(' ');
                line.push_str(word);
            } else {
                lines.push(word.to_owned());
            }
        }
        lines
    }

    let (x, y): (Vec<_>, Vec<_>) = points.into_iter().unzip();
    let caption = wrap(caption, 70);
    let stats = wrap(stats, 90);
    let total_height = 5.35 + 0.23 * (caption.len() + stats.len()) as f64;
    let mut figure = Figure::new(9.0, total_height);
    let ax = figure.add_axes(0.16, 0.65 / total_height, 0.80, 4.5 / total_height);
    ax.set_xlabel(labels.0).set_ylabel(labels.1);
    ax.scatter(&x, &y)
        .set_sizes(vec![9.0])
        .set_facecolors(vec![Rgba::from_hex(color).expect("constant hexadecimal color")]);
    let scientific = || Box::new(FuncFormatter::from_fn(|value, _| format!("{value:.2e}")));
    if scientific_ticks(x.iter().copied()) {
        ax.xaxis_mut().set_formatter(scientific());
    }
    if scientific_ticks(y.iter().copied()) {
        ax.yaxis_mut().set_formatter(scientific());
    }
    let lines = caption.iter().map(|line| (line, 12.0)).chain(stats.iter().map(|line| (line, 10.0)));
    for (i, (line, size)) in lines.enumerate() {
        let y = 1.0 - (0.18 + 0.23 * i as f64) / total_height;
        figure.text(0.5, y, line.as_str()).set_ha(HorizontalAlignment::Center).set_size(size);
    }
    figure.save_svg(path)
}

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
    write_plot(
        &format!("{}_scatter.svg", a[2]),
        fin,
        &caption,
        &stats,
        ("Python", "Rust"),
        "#4682b4",
    ).expect("write");
    let resid: Vec<(f64, f64)> = pairs.iter().enumerate().filter(|(_, (p, r))| p.is_finite() && r.is_finite())
        .map(|(i, (p, r))| (i as f64, r - p)).collect();
    write_plot(
        &format!("{}_residual.svg", a[2]),
        resid,
        &caption,
        &format!("Rust − Python by index; {stats}"),
        ("index", "Rust − Python"),
        "#dc143c",
    ).expect("write");
}
