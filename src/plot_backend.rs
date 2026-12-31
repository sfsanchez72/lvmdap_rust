//! Figure renderer selection (3.1.0).
//!
//! The release build carries both renderers: Kuva (`plots`) and Rizzma (`rizzma`, which implies `plots`).
//! The config YAML key `plot_backend` chooses one at run time: `rizzma` (the default when the key is absent)
//! or `kuva`. A build without the `rizzma` feature always draws with Kuva.

use crate::pyyaml_dump::PyVal;
use std::sync::atomic::{AtomicBool, Ordering};

static KUVA: AtomicBool = AtomicBool::new(false);

/// The renderers a `plot_backend` value can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend { Rizzma, Kuva }

/// Parse a `plot_backend` value (case-insensitive `rizzma` or `kuva`).
pub fn parse(s: &str) -> Result<Backend, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rizzma" => Ok(Backend::Rizzma),
        "kuva" => Ok(Backend::Kuva),
        o => Err(format!("ValueError: plot_backend must be 'rizzma' or 'kuva', not '{o}'")),
    }
}

/// Select the renderer for the rest of the process.
pub fn set(b: Backend) { KUVA.store(b == Backend::Kuva, Ordering::SeqCst); }

/// The renderer in use: Kuva when selected or when Rizzma is not compiled in.
pub fn current() -> Backend {
    if !cfg!(feature = "rizzma") || KUVA.load(Ordering::SeqCst) { Backend::Kuva } else { Backend::Rizzma }
}

/// True when figures are drawn with Kuva.
pub fn kuva_selected() -> bool { current() == Backend::Kuva }

/// Apply the YAML or command-line `plot_backend` value; `None` keeps the default (Rizzma).
pub fn select_from(v: Option<&PyVal>) -> Result<(), String> {
    match v {
        None | Some(PyVal::None) => Ok(()),
        Some(PyVal::Str(s)) => { set(parse(s)?); Ok(()) }
        Some(_) => Err("TypeError: plot_backend must be a string ('rizzma' or 'kuva')".into()),
    }
}

/// `plot_dispatch!(kuva_expr, rizzma_expr)`: evaluate the expression of the selected renderer.
/// Without the `rizzma` feature the Rizzma expression is not compiled.
#[macro_export]
macro_rules! plot_dispatch {
    ($kuva:expr, $rizzma:expr) => {{
        #[cfg(feature = "rizzma")]
        let r = if $crate::plot_backend::kuva_selected() { $kuva } else { $rizzma };
        #[cfg(not(feature = "rizzma"))]
        let r = $kuva;
        r
    }};
}


// 3.2.5: PNG output of the Rizzma renderer. The renderers return the SVG document; when PNG output is selected
// (`out_plot_format: png`), `rizzma_svg` also rasterizes the same figure and keeps the PNG under the hash of its
// SVG. `write_figure` writes that PNG at the reference path when the SVG it receives is one of them; any other
// SVG (Kuva, or a document assembled from several figures) is written as before, with the `.svg` extension.
static PNG: AtomicBool = AtomicBool::new(false);

thread_local! {
    static RASTERS: std::cell::RefCell<Vec<(u64, Vec<u8>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Select PNG output for the Rizzma figures of the rest of the process.
pub fn set_png(on: bool) { PNG.store(on, Ordering::SeqCst); }

/// Apply an `out_plot_format` value (case-insensitive `png` selects PNG output).
pub fn select_format(fmt: &str) { set_png(fmt.trim().eq_ignore_ascii_case("png")); }

fn svg_key(svg: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    svg.hash(&mut h);
    h.finish()
}

/// The SVG of a Rizzma figure; with PNG output selected the PNG of the same figure is kept for `write_figure`.
#[cfg(feature = "rizzma")]
pub fn rizzma_svg(figure: &rizzma::Figure) -> String {
    let svg = figure.to_svg();
    if PNG.load(Ordering::SeqCst) && !kuva_selected() {
        if let Ok(png) = figure.encode_png() {
            let key = svg_key(&svg);
            RASTERS.with(|r| {
                let mut r = r.borrow_mut();
                if r.len() >= 64 { r.remove(0); }
                r.push((key, png));
            });
        }
    }
    svg
}

/// Write a rendered figure for the reference path `path` (whose extension is the requested format): the kept PNG of
/// this SVG at `path` with the `.png` extension when PNG output is selected, otherwise the SVG with `.svg`.
pub fn write_figure(path: &str, svg: &str) -> std::io::Result<()> {
    let p = std::path::Path::new(path);
    if PNG.load(Ordering::SeqCst) {
        let key = svg_key(svg);
        let png = RASTERS.with(|r| {
            let mut r = r.borrow_mut();
            r.iter().position(|(k, _)| *k == key).map(|i| r.remove(i).1)
        });
        if let Some(png) = png {
            return std::fs::write(p.with_extension("png"), png);
        }
    }
    std::fs::write(p.with_extension("svg"), svg)
}

// Colour scale of the maps (owner decision of 2026-12-31): the lower and upper percentiles of the displayed values.
// Python 2.1.6 uses 2 and 98 (`_map_display_limits`, `plot_cube_maps`, RGB maps); the Rust default is 1 and 99.
// The config YAML key `map_percentiles: [lo, hi]` selects others (`[2, 98]` restores the Python figures).
static MAP_PCT_LO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FF0_0000_0000_0000); // 1.0
static MAP_PCT_HI: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x4058_C000_0000_0000); // 99.0

/// The (lower, upper) percentiles of the map colour scale.
pub fn map_percentiles() -> (f64, f64) {
    (f64::from_bits(MAP_PCT_LO.load(Ordering::SeqCst)), f64::from_bits(MAP_PCT_HI.load(Ordering::SeqCst)))
}

/// Set the percentiles of the map colour scale for the rest of the process.
pub fn set_map_percentiles(lo: f64, hi: f64) -> Result<(), String> {
    if !(lo.is_finite() && hi.is_finite() && (0.0..=100.0).contains(&lo) && (0.0..=100.0).contains(&hi) && lo < hi) {
        return Err(format!("ValueError: map_percentiles must be two values 0 <= lo < hi <= 100, not [{lo}, {hi}]"));
    }
    MAP_PCT_LO.store(lo.to_bits(), Ordering::SeqCst);
    MAP_PCT_HI.store(hi.to_bits(), Ordering::SeqCst);
    Ok(())
}

/// Apply a `map_percentiles` YAML value; an absent or null key keeps the current (default 1, 99) percentiles.
pub fn select_map_percentiles(v: Option<&PyVal>) -> Result<(), String> {
    let num = |v: &PyVal| match v { PyVal::Int(i) => Some(*i as f64), PyVal::Float(f) => Some(*f), _ => None };
    match v {
        None | Some(PyVal::None) => Ok(()),
        Some(PyVal::List(l)) | Some(PyVal::Tuple(l)) if l.len() == 2 => match (num(&l[0]), num(&l[1])) {
            (Some(lo), Some(hi)) => set_map_percentiles(lo, hi),
            _ => Err("ValueError: map_percentiles must be two numbers".into()),
        },
        Some(_) => Err("ValueError: map_percentiles must be a list of two numbers [lo, hi]".into()),
    }
}

// Font size of the map figures in points (owner decision of 2026-12-31): default 20; YAML key `map_fontsize`.
static MAP_FONTSIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x4034_0000_0000_0000); // 20.0

/// Font size (points) of the title, axis labels and tick labels of the map figures.
pub fn map_fontsize() -> f64 { f64::from_bits(MAP_FONTSIZE.load(Ordering::SeqCst)) }

/// Apply a `map_fontsize` YAML value; an absent or null key keeps the current (default 20) size.
pub fn select_map_fontsize(v: Option<&PyVal>) -> Result<(), String> {
    let fs = match v {
        None | Some(PyVal::None) => return Ok(()),
        Some(PyVal::Int(i)) => *i as f64,
        Some(PyVal::Float(f)) => *f,
        Some(_) => return Err("ValueError: map_fontsize must be a number".into()),
    };
    if !(fs.is_finite() && fs > 0.0 && fs <= 100.0) { return Err(format!("ValueError: map_fontsize must be in (0, 100], not {fs}")); }
    MAP_FONTSIZE.store(fs.to_bits(), Ordering::SeqCst);
    Ok(())
}

#[cfg(test)]
mod map_percentile_tests {
    #[test]
    fn default_bits_are_1_and_99() {
        assert_eq!(f64::from_bits(0x3FF0_0000_0000_0000), 1.0);
        assert_eq!(f64::from_bits(0x4058_C000_0000_0000), 99.0);
        assert_eq!(f64::from_bits(0x4034_0000_0000_0000), 20.0);
    }
}
