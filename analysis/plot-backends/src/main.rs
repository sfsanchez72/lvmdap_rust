use kuva::{
    backend::svg::SvgBackend,
    plot::{colormap::ColorMap, heatmap::Heatmap, line::LinePlot},
    render::{figure::Figure as KuvaFigure, layout::Layout, plots::Plot},
};
use rizzma::{core::color::Rgba, Figure, Mappable};
use serde::Deserialize;
use std::{collections::BTreeMap, env, fs, path::Path};

const COLORS: [&str; 2] = ["#222222", "#b33b37"];
const LABELS: [&str; 2] = ["Observed", "Stellar model"];

#[derive(Deserialize)]
struct Panel {
    title: String,
    unit: String,
    xlabel: String,
    ylabel: String,
    xlim: [f64; 2],
    ylim: [f64; 2],
    clim: Option<[f64; 2]>,
    image: Option<Vec<Vec<Option<f64>>>>,
    x: Option<Vec<f64>>,
    curves: Option<Vec<Vec<Option<f64>>>>,
}

fn kuva(panels: &[Panel], vertical: bool) -> String {
    let mut plots = Vec::new();
    let mut layouts = Vec::new();
    for p in panels {
        let mut layout = Layout::new(p.xlim.into(), p.ylim.into())
            .with_x_label(p.xlabel.as_str()).with_y_label(p.ylabel.as_str());
        let artists = if let Some(image) = &p.image {
            let [lo, hi] = p.clim.unwrap();
            let rows = image.iter().map(|row| row.iter().map(|value|
                value.map_or(f64::NAN, |v| v.clamp(lo, hi))).collect::<Vec<_>>());
            layout = layout.with_title(format!("{} [{}]", p.title, p.unit)).with_equal_aspect();
            layout.show_colorbar = true;
            vec![Plot::Heatmap(Heatmap::new().with_color_map(ColorMap::Viridis).with_data(rows))]
        } else {
            layout = layout.with_title(p.title.as_str());
            p.curves.as_ref().unwrap().iter().enumerate().map(|(i, y)| {
                let points: Vec<_> = p.x.as_ref().unwrap().iter().zip(y)
                    .filter_map(|(&x, y)| y.map(|y| (x, y))).collect();
                let mut line = LinePlot::new().with_data(points).with_color(COLORS[i]);
                if p.curves.as_ref().unwrap().len() > 1 { line = line.with_legend(LABELS[i]); }
                Plot::Line(line)
            }).collect()
        };
        plots.push(artists);
        layouts.push(layout);
    }
    let (rows, cols) = if vertical { (2, 1) } else { (1, 2) };
    let scene = KuvaFigure::new(rows, cols).with_plots(plots).with_layouts(layouts)
        .with_figure_size(1000.0, 650.0).render();
    SvgBackend.render_scene(&scene)
}

fn display_exponent(values: impl Iterator<Item = f64>) -> i32 {
    let peak = values.filter(|v| v.is_finite()).map(f64::abs).fold(0.0, f64::max);
    if peak > 0.0 && !(1.0e-2..1.0e3).contains(&peak) {
        peak.log10().floor().clamp(-300.0, 300.0) as i32
    } else {
        0
    }
}

fn scaled_label(label: &str, exponent: i32) -> String {
    if exponent == 0 {
        label.to_owned()
    } else {
        format!("{label} ($\\times 10^{{{exponent}}}$)")
    }
}

fn rizzma(panels: &[Panel], vertical: bool, path: &Path) -> std::io::Result<()> {
    let mut figure = Figure::new(10.0, 6.5);
    let spectral_exponent = display_exponent(panels.iter().flat_map(|p| p.ylim));
    let y_scale = 10.0_f64.powi(spectral_exponent);
    for (index, p) in panels.iter().enumerate() {
        // Leave room for long labels and individual colour bars, with equal panel sizes.
        let (left, bottom, width, height) = if vertical {
            (0.11, 0.59 - 0.46 * index as f64, 0.85, 0.34)
        } else {
            (0.08 + 0.47 * index as f64, 0.17, 0.40, 0.68)
        };
        let ax = figure.add_axes(left, bottom, width, height);
        ax.set_title(p.title.as_str()).set_xlabel(p.xlabel.replace("$\\AA$", "Å"));
        ax.set_xlim(p.xlim[0], p.xlim[1]);
        if let Some(image) = &p.image {
            let [lo, hi] = p.clim.unwrap();
            let exponent = display_exponent([lo, hi].into_iter());
            let scale = 10.0_f64.powi(exponent);
            let values: Vec<_> = image.iter().rev().flatten()
                .map(|x| x.unwrap_or(f64::NAN) / scale).collect();
            ax.set_ylabel(p.ylabel.as_str()).set_ylim(p.ylim[0], p.ylim[1]);
            ax.imshow(&values, image.len(), image[0].len()).cmap("viridis")
                .vmin(lo / scale).vmax(hi / scale);
            ax.set_aspect_equal();
            ax.colorbar(Mappable::Image(0)).set_label(scaled_label(&p.unit, exponent));
        } else {
            ax.set_ylabel(scaled_label(&p.ylabel, spectral_exponent))
                .set_ylim(p.ylim[0] / y_scale, p.ylim[1] / y_scale);
            let curves = p.curves.as_ref().unwrap();
            for (i, curve) in curves.iter().enumerate() {
                let values: Vec<_> = curve.iter().map(|x| x.unwrap_or(f64::NAN) / y_scale).collect();
                let color = Rgba::from_hex(COLORS[i]).expect("constant hexadecimal color");
                ax.plot(p.x.as_ref().unwrap(), &values).set_color(color).set_label(LABELS[i]);
            }
            if curves.len() > 1 {
                ax.legend_auto();
            }
        }
    }
    figure.save_svg(path)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let data: BTreeMap<String, Vec<Panel>> = serde_json::from_slice(&fs::read(&args[2])?)?;
    let directory = Path::new(&args[3]);
    fs::create_dir_all(directory)?;
    for (name, panels) in &data {
        let path = directory.join(format!("{name}.svg"));
        match args[1].as_str() {
            "kuva" => fs::write(path, kuva(panels, name == "spectrum"))?,
            "rizzma" => rizzma(panels, name == "spectrum", &path)?,
            _ => return Err("expected kuva or rizzma".into()),
        }
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::{display_exponent, scaled_label};

    #[test]
    fn shared_scale_for_tiny_flux_and_large_colour_limits() {
        assert_eq!(display_exponent([1.1e-13, 3.0e-14, f64::NAN].into_iter()), -13);
        assert_eq!(display_exponent([6000.0, 11_400.0].into_iter()), 4);
        assert_eq!(display_exponent([0.0, 17.0].into_iter()), 0);
        assert_eq!(scaled_label("K", 4), "K ($\\times 10^{4}$)");
    }
}
