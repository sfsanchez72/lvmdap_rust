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
