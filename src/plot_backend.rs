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

