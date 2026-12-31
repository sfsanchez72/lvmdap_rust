//! Pure Rust 2021 port of `StPopSynt.plot_final_resume`.
//!
//! Adapter boundary
//! ---------------
//! * The caller converts the Python `self`/HDU state into `FinalResumeInput`.
//!   In particular, `SystemConfig.has_fitted_eline` is the adapter's Boolean
//!   equivalent of `sum(check_par_fit('eline', ...)) != 0`, and
//!   `guess_central_wavelengths` is aligned with `model_types`.
//! * `plot_final_resume` preserves the byte-returning boundary:
//!   `Result<Vec<u8>, FinalResumeError>`.  The bytes are UTF-8 SVG, not a path
//!   or a `String`.
//! * Plot-mode side effects are described by `PlotModeEffect`; no interactive
//!   call, PNG write, filesystem operation, or command is performed here.
//!   An outer adapter may honor that effect after consuming the bytes.
//!
//! Kuva renders each panel in an SVG viewport. Mask bounds use dotted rules instead of shaded spans. The native heatmap uses the default Blues palette.

use std::error::Error;
use std::fmt;

use std::sync::Arc;

use kuva::backend::svg::SvgBackend;
use kuva::plot::colormap::ColorMap;
use kuva::plot::heatmap::Heatmap;
use kuva::plot::line::LinePlot;
use kuva::render::layout::Layout;
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;

#[cfg(feature = "rizzma")]
use rizzma::axis::ticker::FuncFormatter;
#[cfg(feature = "rizzma")]
use rizzma::core::color::Rgba;
#[cfg(feature = "rizzma")]
use rizzma::Figure;

/// Wavelength fitting window from the Python routine: [3800, 6850].
pub const WAVELENGTH_LIMITS: (f64, f64) = (3800.0, 6850.0);

/// Speed of light in km/s used to convert line-of-sight velocity fractions.
pub const SPEED_OF_LIGHT_KM_S: f64 = 299_792.458;

/// Series order in the Python plotting calls; no verified Kuva legend API
/// exists, so this order is retained in the numerical figure data.
pub const LEGEND_ORDER: [&str; 3] = ["obs", "model", "res"];

/// Defaults of the Python function arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct FinalResumeOptions {
    pub cmap: String,
    pub vmin: f64,
    pub vmax: f64,
    pub sigma_unit: String,
    pub percent: bool,
    pub z_sun: f64,
    pub block_plot: bool,
}

impl Default for FinalResumeOptions {
    fn default() -> Self {
        Self {
            cmap: "Blues".to_string(),
            vmin: 0.1,
            vmax: 50.0,
            sigma_unit: "km/s".to_string(),
            percent: true,
            z_sun: 0.019,
            block_plot: false,
        }
    }
}

/// Model type needed by the `mt == 'eline'` filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemModelType {
    Eline,
    Other,
}

/// Pure-data replacement for one `systems_config` entry.
///
/// `has_fitted_eline` is `true` exactly when the Python expression
/// `np.sum([check_par_fit('eline', a) for a ...])` is nonzero.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemConfig {
    pub has_fitted_eline: bool,
    pub model_types: Vec<SystemModelType>,
    pub guess_central_wavelengths: Vec<f64>,
}

/// Pure typed replacement for the Python `self`/HDU inputs used by
/// `plot_final_resume`.
#[derive(Debug, Clone, PartialEq)]
pub struct FinalResumeInput {
    /// Python `self.plot`: only 1 (interactive intent) and 2 (save intent)
    /// are accepted, matching the branches of the pinned routine.
    pub plot: i32,
    pub n_models: usize,
    pub raw_wave: Vec<f64>,
    /// Python `output_spectra_list`; entries 0, 1 and 2 are required, with 2
    /// retained for the same shape check as the pinned code even though it is
    /// not plotted.
    pub output_spectra_list: Vec<Vec<f64>>,
    /// Python `output_results`; indices through 18 are referenced.
    pub output_results: Vec<f64>,
    pub age_models: Vec<f64>,
    pub metallicity_models: Vec<f64>,
    pub coeffs_norm: Vec<f64>,
    pub masks: Option<Vec<[f64; 2]>>,
    pub e_masks: Option<Vec<[f64; 2]>>,
    pub systems_config: Vec<SystemConfig>,
    pub best_redshift: f64,
}

/// Side effects that the original Matplotlib routine requests.  They are
/// returned as data and never executed by this module.
#[derive(Debug, Clone, PartialEq)]
pub enum PlotModeEffect {
    Interactive {
        clear_current_axes: bool,
        pause_seconds: f64,
        show: bool,
        block: bool,
    },
    SaveFigure {
        filename: &'static str,
        dpi_symbol: &'static str,
        create_new_figure: bool,
        close_after_save: bool,
    },
}

/// Numerical figure data, separated from SVG rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct FinalResumeFigure {
    pub options: FinalResumeOptions,
    pub plot_mode_effect: PlotModeEffect,
    pub figure_size_inches: (f64, f64),
    pub wavelength_limits: (f64, f64),

    // Wavelength-trimmed spectral series, in original input order.
    pub wavelength: Vec<f64>,
    pub observed_flux: Vec<f64>,
    pub fitted_flux: Vec<f64>,
    pub residual_flux: Vec<f64>,
    pub legend_order: [&'static str; 3],

    // Filtered/clipped mask intervals in original mask order.
    pub spectral_masks: Vec<[f64; 2]>,
    pub emission_masks: Vec<[f64; 2]>,
    pub eline_wavelengths: Vec<f64>,

    // Final heatmap orientation: rows = log metallicity descending,
    // columns = age ascending.
    pub heatmap_rows: Vec<Vec<f64>>,
    pub heatmap_age_axis: Vec<f64>,
    pub heatmap_log_metallicity_axis_desc: Vec<f64>,
    pub heatmap_age_tick_log10_yr: Vec<f64>,
    pub heatmap_row_tick_log_z: Vec<f64>,
    pub age_limits: (f64, f64),
    pub log_metallicity_limits: (f64, f64),
    pub color_limits: (f64, f64),
    pub heatmap_annotation_format: &'static str,

    pub annotation_lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FinalResumeError {
    InvalidPlotMode(i32),
    EmptyModels,
    ShapeMismatch {
        name: &'static str,
        expected: usize,
        found: usize,
    },
    TooFewSpectra {
        required: usize,
        found: usize,
    },
    OutputResultsTooShort {
        required: usize,
        found: usize,
    },
    ElineGuessOutOfRange {
        system: usize,
        index: usize,
        found: usize,
    },
    EmptyPivot,
    SvgBackendMissingSvg,
    SvgBackendInvalidUtf8,
    SvgBackendMissingViewport,
}

impl fmt::Display for FinalResumeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlotMode(mode) => write!(
                f,
                "unsupported plot mode {mode}; pinned routine has interactive (1) and save (2) branches"
            ),
            Self::EmptyModels => write!(f, "n_models must be nonzero"),
            Self::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(f, "{name} has length {found}, expected {expected}"),
            Self::TooFewSpectra { required, found } => write!(
                f,
                "output_spectra_list has {found} entries; at least {required} are required"
            ),
            Self::OutputResultsTooShort { required, found } => write!(
                f,
                "output_results has length {found}; index {} (length {required}) is required",
                required - 1
            ),
            Self::ElineGuessOutOfRange {
                system,
                index,
                found,
            } => write!(
                f,
                "elinesystem {system} guess index {index} is out of range for length {found}"
            ),
            Self::EmptyPivot => write!(f, "pivot table has no usable metallicity columns"),
            Self::SvgBackendMissingSvg => write!(f, "Kuva SVG backend output contains no <svg> element"),
            Self::SvgBackendInvalidUtf8 => write!(f, "Kuva SVG backend output is not valid UTF-8"),
            Self::SvgBackendMissingViewport => {
                write!(f, "Kuva SVG backend output has no parseable viewBox/width/height")
            }
        }
    }
}

impl Error for FinalResumeError {}

/// Explicit geometry used by the outer SVG composition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanelRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

const LATEX_PPI: f64 = 72.0;
const LATEX_COLUMN_WIDTH_PT: f64 = 240.0;
const LATEX_TEXT_WIDTH_PT: f64 = 504.0;
const GOLDEN_MEAN: f64 = 1.618_033_988_749_895;
const ASPECT: f64 = 1.0 / GOLDEN_MEAN;
const FIGURE_WIDTH_IN: f64 = 2.0 * (LATEX_TEXT_WIDTH_PT / LATEX_PPI);
const FIGURE_HEIGHT_IN: f64 = 0.7 * FIGURE_WIDTH_IN * ASPECT;
const CANVAS_WIDTH: f64 = FIGURE_WIDTH_IN * LATEX_PPI;
const CANVAS_HEIGHT: f64 = FIGURE_HEIGHT_IN * LATEX_PPI;
const CANVAS_MARGIN: f64 = 8.0;
const PANEL_GAP: f64 = 8.0;
const _LATEX_COLUMN_WIDTH_IN: f64 = LATEX_COLUMN_WIDTH_PT / LATEX_PPI;

/// Panel order is: spectra, annotation text, heatmap.
pub fn final_resume_panel_geometry() -> [PanelRect; 3] {
    let inner_w = CANVAS_WIDTH - 2.0 * CANVAS_MARGIN;
    let inner_h = CANVAS_HEIGHT - 2.0 * CANVAS_MARGIN;
    let top_h = (inner_h - PANEL_GAP) * 2.0 / 3.0;
    let bottom_h = inner_h - PANEL_GAP - top_h;
    let left_w = (inner_w - PANEL_GAP) * 0.75;
    let right_w = inner_w - PANEL_GAP - left_w;

    [
        PanelRect {
            x: CANVAS_MARGIN,
            y: CANVAS_MARGIN,
            width: left_w,
            height: top_h,
        },
        PanelRect {
            x: CANVAS_MARGIN + left_w + PANEL_GAP,
            y: CANVAS_MARGIN,
            width: right_w,
            height: top_h,
        },
        PanelRect {
            x: CANVAS_MARGIN,
            y: CANVAS_MARGIN + top_h + PANEL_GAP,
            width: inner_w,
            height: bottom_h,
        },
    ]
}

/// Build the numerical figure only.  This function performs no rendering and
/// no side effects.
pub fn build_final_resume_figure(
    input: &FinalResumeInput,
    options: &FinalResumeOptions,
) -> Result<FinalResumeFigure, FinalResumeError> {
    if input.n_models == 0 {
        return Err(FinalResumeError::EmptyModels);
    }

    check_len("age_models", input.n_models, input.age_models.len())?;
    check_len(
        "metallicity_models",
        input.n_models,
        input.metallicity_models.len(),
    )?;
    check_len("coeffs_norm", input.n_models, input.coeffs_norm.len())?;

    if input.output_spectra_list.len() < 3 {
        return Err(FinalResumeError::TooFewSpectra {
            required: 3,
            found: input.output_spectra_list.len(),
        });
    }
    for (name, spectrum) in [
        ("output_spectra_list[0]", &input.output_spectra_list[0]),
        ("output_spectra_list[1]", &input.output_spectra_list[1]),
        ("output_spectra_list[2]", &input.output_spectra_list[2]),
    ] {
        check_len(name, input.raw_wave.len(), spectrum.len())?;
    }

    if input.output_results.len() < 19 {
        return Err(FinalResumeError::OutputResultsTooShort {
            required: 19,
            found: input.output_results.len(),
        });
    }

    // df.MET = log10(MET / Zsun), then pivot_table(AGE x MET, COEFF).
    let met_log: Vec<f64> = input
        .metallicity_models
        .iter()
        .map(|met| (*met / options.z_sun).log10())
        .collect();

    let (ages, mets, mut age_by_met) =
        pivot_coefficients(&input.age_models, &met_log, &input.coeffs_norm)?;

    // (pwei / pwei.values.sum() * 100) when percent is true.
    if options.percent {
        let mut total = 0.0_f64;
        let mut has_nan = false;
        for row in &age_by_met {
            for value in row {
                if value.is_nan() {
                    has_nan = true;
                }
                total += *value;
            }
        }
        let denominator = if has_nan { f64::NAN } else { total };
        for row in &mut age_by_met {
            for value in row {
                *value = *value / denominator * 100.0;
            }
        }
    }

    // pwei = pwei.T; pwei.sort_index(axis="index", ascending=False).
    // Resulting rows are log metallicity descending, columns age ascending.
    let mut heatmap_rows = Vec::with_capacity(mets.len());
    let mut row_met_desc = Vec::with_capacity(mets.len());
    for met_index in (0..mets.len()).rev() {
        row_met_desc.push(mets[met_index]);
        let row = ages
            .iter()
            .enumerate()
            .map(|(age_index, _)| age_by_met[age_index][met_index])
            .collect();
        heatmap_rows.push(row);
    }

    let heatmap_age_tick_log10_yr: Vec<f64> =
        ages.iter().map(|age| (*age * 1.0e9).log10()).collect();

    // Emission-line fitted wavelengths in systems_config/model order.
    let mut eline_wavelengths = Vec::new();
    for (system_index, system) in input.systems_config.iter().enumerate() {
        if !system.has_fitted_eline {
            continue;
        }
        for (model_index, model_type) in system.model_types.iter().enumerate() {
            if *model_type == SystemModelType::Eline {
                let rest = *system
                    .guess_central_wavelengths
                    .get(model_index)
                    .ok_or(FinalResumeError::ElineGuessOutOfRange {
                        system: system_index,
                        index: model_index,
                        found: system.guess_central_wavelengths.len(),
                    })?;
                eline_wavelengths.push(rest * (1.0 + input.best_redshift));
            }
        }
    }

    // trim_waves(wl, [3800, 6850]); order is retained.
    let trimmed_indices: Vec<usize> = input
        .raw_wave
        .iter()
        .enumerate()
        .filter_map(|(index, w)| {
            if *w >= WAVELENGTH_LIMITS.0 && *w <= WAVELENGTH_LIMITS.1 {
                Some(index)
            } else {
                None
            }
        })
        .collect();

    let wavelength: Vec<f64> = trimmed_indices
        .iter()
        .map(|index| input.raw_wave[*index])
        .collect();
    let observed_flux: Vec<f64> = trimmed_indices
        .iter()
        .map(|index| input.output_spectra_list[0][*index])
        .collect();
    let fitted_flux: Vec<f64> = trimmed_indices
        .iter()
        .map(|index| input.output_spectra_list[1][*index])
        .collect();
    let residual_flux: Vec<f64> = observed_flux
        .iter()
        .zip(fitted_flux.iter())
        .map(|(observed, fitted)| *observed - *fitted)
        .collect();

    // axvspan for masks: include when left edge < wavelength upper bound.
    let mut spectral_masks = Vec::new();
    if let Some(masks) = &input.masks {
        for mask in masks {
            if mask[0] < WAVELENGTH_LIMITS.1 {
                spectral_masks.push(*mask);
            }
        }
    }

    // Emission masks: clip right edge to upper bound; include exactly when
    // clipped/current left edge is strictly above the lower bound.
    let mut emission_masks = Vec::new();
    if let Some(masks) = &input.e_masks {
        for mask in masks {
            let left = mask[0];
            let mut right = mask[1];
            if right > WAVELENGTH_LIMITS.1 {
                right = WAVELENGTH_LIMITS.1;
            }
            if left > WAVELENGTH_LIMITS.0 {
                emission_masks.push([left, right]);
            }
        }
    }

    // Preserve the pinned routine's mode branches as data-only effects.
    let plot_mode_effect = match input.plot {
        1 => PlotModeEffect::Interactive {
            clear_current_axes: true,
            pause_seconds: 0.001,
            show: true,
            block: options.block_plot,
        },
        2 => PlotModeEffect::SaveFigure {
            filename: "final_resume.png",
            dpi_symbol: "_plot_dpi",
            create_new_figure: true,
            close_after_save: true,
        },
        other => return Err(FinalResumeError::InvalidPlotMode(other)),
    };

    let annotation_lines = build_annotation_lines(&input.output_results, &options.sigma_unit);

    let age_limits = (*ages.first().unwrap(), *ages.last().unwrap());
    let log_metallicity_limits = (*mets.first().unwrap(), *mets.last().unwrap());
    let heatmap_annotation_format = if options.percent { ".1f" } else { ".3f" };

    Ok(FinalResumeFigure {
        options: options.clone(),
        plot_mode_effect,
        figure_size_inches: (FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        wavelength_limits: WAVELENGTH_LIMITS,
        wavelength,
        observed_flux,
        fitted_flux,
        residual_flux,
        legend_order: LEGEND_ORDER,
        spectral_masks,
        emission_masks,
        eline_wavelengths,
        heatmap_rows,
        heatmap_age_axis: ages,
        heatmap_log_metallicity_axis_desc: row_met_desc,
        heatmap_age_tick_log10_yr,
        heatmap_row_tick_log_z: mets.iter().rev().copied().collect(),
        age_limits,
        log_metallicity_limits,
        color_limits: (options.vmin, options.vmax),
        heatmap_annotation_format,
        annotation_lines,
    })
}

/// Render numerical data with Kuva and return UTF-8 SVG bytes.  This function
/// writes no files and performs no plot-mode side effects.
pub fn render_final_resume_svg_kuva(
    figure: &FinalResumeFigure,
) -> Result<Vec<u8>, FinalResumeError> {
    // Spectral panel: observed, model, residual, in the original plotting
    // order.  No unsupported width/alpha/dash methods are used.
    let mut spectral_plots = vec![
        make_line_plot(&figure.wavelength, &figure.observed_flux, "black"),
        make_line_plot(&figure.wavelength, &figure.fitted_flux, "yellow"),
        make_line_plot(&figure.wavelength, &figure.residual_flux, "red"),
    ];
    let bounds = Layout::auto_from_plots(&spectral_plots);
    let (y_min, y_max) = bounds.y_range;
    for (masks, color) in [(&figure.spectral_masks, "#777777"), (&figure.emission_masks, "#2454a4")] {
        for [left, right] in masks {
            spectral_plots.push(Plot::Line(LinePlot::new()
                .with_data([(*left, y_min), (*left, y_max)])
                .with_color(color).with_dotted()));
            spectral_plots.push(Plot::Line(LinePlot::new()
                .with_data([(*right, y_min), (*right, y_max)])
                .with_color(color).with_dotted()));
        }
    }
    for &wave in &figure.eline_wavelengths {
        spectral_plots.push(Plot::Line(LinePlot::new()
            .with_data([(wave, y_min), (wave, y_max)])
            .with_color("black").with_dashed()));
    }
    let spectral_layout = bounds
        .with_x_axis_min(figure.wavelength_limits.0)
        .with_x_axis_max(figure.wavelength_limits.1)
        .with_x_label("Wavelength [Å]")
        .with_y_label("Flux [10⁻¹⁶ erg s⁻¹ cm⁻²]");
    let spectral_svg = render_scene_string(spectral_plots, spectral_layout)?;

    let rows: Vec<Vec<f64>> = figure.heatmap_rows.iter().rev().cloned().collect();
    let (lo, hi) = rows.iter().flatten().copied().filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| (lo.min(value), hi.max(value)));
    let (vmin, vmax) = figure.color_limits;
    let palette = ColorMap::Custom(Arc::new(move |fraction| {
        let value = lo + fraction * (hi - lo);
        let normalized = if vmax > vmin { ((value - vmin) / (vmax - vmin)).clamp(0.0, 1.0) } else { 0.0 };
        ColorMap::Blues.map(normalized)
    }));
    let heatmap = Heatmap::new().with_data(rows)
        .with_color_map(palette).with_values().with_cell_size(0.99);
    let heatmap_plots = vec![Plot::Heatmap(heatmap)];
    let mut heatmap_layout = Layout::auto_from_plots(&heatmap_plots)
        .with_x_categories(figure.heatmap_age_tick_log10_yr.iter().map(|v| format!("{v:.2}")).collect())
        .with_y_categories(figure.heatmap_row_tick_log_z.iter().rev().map(|v| format!("{v:.2}")).collect())
        .with_x_label("log t★ [yr]")
        .with_y_label("log Z★ [Z/Z☉]");
    heatmap_layout.show_colorbar = false;
    let heatmap_svg = render_scene_string(heatmap_plots, heatmap_layout)?;

    let geometry = final_resume_panel_geometry();

    let mut outer = String::new();
    outer.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">",
        CANVAS_WIDTH, CANVAS_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT
    ));
    outer.push_str(&format!(
        "<rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"white\"/>",
        CANVAS_WIDTH, CANVAS_HEIGHT
    ));
    outer.push_str(&embed_kuva_panel(&spectral_svg, geometry[0])?);
    outer.push_str(&render_annotation_panel(
        &figure.annotation_lines,
        geometry[1],
    ));
    outer.push_str(&embed_kuva_panel(&heatmap_svg, geometry[2])?);
    outer.push_str("</svg>");

    Ok(outer.into_bytes())
}

pub fn render_final_resume_svg(
    figure: &FinalResumeFigure,
) -> Result<Vec<u8>, FinalResumeError> {
    crate::plot_dispatch!(render_final_resume_svg_kuva(figure), render_final_resume_svg_rizzma(figure))
}

/// Render numerical data with Rizzma and return UTF-8 SVG bytes.  This function
/// writes no files and performs no plot-mode side effects.
#[cfg(feature = "rizzma")]
pub fn render_final_resume_svg_rizzma(
    figure: &FinalResumeFigure,
) -> Result<Vec<u8>, FinalResumeError> {
    let geometry = final_resume_panel_geometry();

    // Spectral panel.
    let spectral_rect = geometry[0];
    let mut spectral_figure = Figure::new(
        spectral_rect.width / LATEX_PPI,
        spectral_rect.height / LATEX_PPI,
    );
    {
        let ax = spectral_figure.add_axes(0.08, 0.20, 0.90, 0.75);
        ax.set_xlabel("Wavelength [Å]");
        ax.set_ylabel("Flux [10⁻¹⁶ erg s⁻¹ cm⁻²]");
        ax.set_xlim(figure.wavelength_limits.0, figure.wavelength_limits.1);

        ax.plot(&figure.wavelength, &figure.observed_flux)
            .set_color(Rgba::from_hex("#000000").expect("constant hexadecimal color"));
        ax.plot(&figure.wavelength, &figure.fitted_flux)
            .set_color(Rgba::from_hex("#ffff00").expect("constant hexadecimal color"));
        ax.plot(&figure.wavelength, &figure.residual_flux)
            .set_color(Rgba::from_hex("#ff0000").expect("constant hexadecimal color"));

        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for values in [
            &figure.observed_flux,
            &figure.fitted_flux,
            &figure.residual_flux,
        ] {
            for &value in values {
                if value.is_finite() {
                    y_min = y_min.min(value);
                    y_max = y_max.max(value);
                }
            }
        }
        if !y_min.is_finite() || !y_max.is_finite() {
            y_min = -1.0;
            y_max = 1.0;
        }

        let rule_lw = 1.0_f64;
        let dotted_pattern = vec![1.0 * rule_lw, 1.65 * rule_lw];
        let dashed_pattern = vec![3.7 * rule_lw, 1.6 * rule_lw];

        for (masks, color_hex) in [
            (&figure.spectral_masks, "#777777"),
            (&figure.emission_masks, "#2454a4"),
        ] {
            for [left, right] in masks.iter().copied() {
                for x in [left, right] {
                    let line = ax.plot(&[x, x], &[y_min, y_max]);
                    line.set_linewidth(rule_lw);
                    line.set_color(
                        Rgba::from_hex(color_hex).expect("constant hexadecimal color"),
                    );
                    line.set_dashes(Some((0.0, dotted_pattern.clone())));
                }
            }
        }

        for &wave in &figure.eline_wavelengths {
            let line = ax.plot(&[wave, wave], &[y_min, y_max]);
            line.set_linewidth(rule_lw);
            line.set_color(Rgba::from_hex("#000000").expect("constant hexadecimal color"));
            line.set_dashes(Some((0.0, dashed_pattern.clone())));
        }
    }
    let spectral_svg = crate::plot_backend::rizzma_svg(&spectral_figure);

    // Heatmap panel.  Kuva receives the rows in reverse order; Rizzma's imshow
    // needs the opposite row order, which is the stored descending-metallicity
    // order itself.
    let heatmap_rect = geometry[2];
    let mut heatmap_figure = Figure::new(
        heatmap_rect.width / LATEX_PPI,
        heatmap_rect.height / LATEX_PPI,
    );
    let nrows = figure.heatmap_rows.len();
    let ncols = figure.heatmap_rows.first().map_or(0, Vec::len);
    let values: Vec<f64> = figure
        .heatmap_rows
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect();
    {
        let ax = heatmap_figure.add_axes(0.06, 0.28, 0.92, 0.66);
        ax.set_xlabel("log t★ [yr]");
        ax.set_ylabel("log Z★ [Z/Z☉]");
        ax.imshow(&values, nrows, ncols)
            .cmap("Blues")
            .vmin(figure.color_limits.0)
            .vmax(figure.color_limits.1);

        let xticks: Vec<f64> = (0..ncols).map(|index| index as f64).collect();
        ax.set_xticks(&xticks);
        let age_ticks = figure.heatmap_age_tick_log10_yr.clone();
        ax.xaxis_mut().set_formatter(Box::new(FuncFormatter::from_fn(
            move |value, _| {
                let rounded = value.round();
                if rounded >= 0.0 {
                    let index = rounded as usize;
                    if let Some(age) = age_ticks.get(index) {
                        return format!("{age:.2}");
                    }
                }
                String::new()
            },
        )));

        // NOTE(rizzma): the shown Rizzma 1.14.1 API has no y-axis formatter or
        // tick-label setter, so set_yticks sets numeric positions only.
        let yticks: Vec<f64> = (0..nrows).map(|index| index as f64).collect();
        ax.set_yticks(&yticks);

        let precision = match figure.heatmap_annotation_format {
            ".1f" => 1,
            ".3f" => 3,
            _ => 2,
        };
        for (row_index, row) in figure.heatmap_rows.iter().enumerate() {
            for (col_index, &value) in row.iter().enumerate() {
                if value.is_finite() {
                    ax.text(
                        col_index as f64,
                        row_index as f64,
                        format!("{:.*}", precision, value),
                    );
                    // NOTE(rizzma): Axes::text returns the Axes, so the cell label cannot be centred
                    // (Rizzma 1.14.1 exposes set_ha only on figure-level Text).
                }
            }
        }
    }
    let heatmap_svg = crate::plot_backend::rizzma_svg(&heatmap_figure);

    let mut outer = String::new();
    outer.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">",
        CANVAS_WIDTH, CANVAS_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT
    ));
    outer.push_str(&format!(
        "<rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"white\"/>",
        CANVAS_WIDTH, CANVAS_HEIGHT
    ));
    outer.push_str(&embed_kuva_panel(&spectral_svg, geometry[0])?);
    outer.push_str(&render_annotation_panel(
        &figure.annotation_lines,
        geometry[1],
    ));
    outer.push_str(&embed_kuva_panel(&heatmap_svg, geometry[2])?);
    outer.push_str("</svg>");

    Ok(outer.into_bytes())
}

/// Byte-returning entry point corresponding to `plot_final_resume`.
///
/// It builds the numerical figure, renders one SVG, and returns its UTF-8
/// bytes.  The effect in `FinalResumeFigure::plot_mode_effect` can be
/// inspected through `build_final_resume_figure` by an external adapter.
pub fn plot_final_resume(
    input: &FinalResumeInput,
    options: &FinalResumeOptions,
) -> Result<Vec<u8>, FinalResumeError> {
    let figure = build_final_resume_figure(input, options)?;
    render_final_resume_svg(&figure)
}

fn check_len(
    name: &'static str,
    expected: usize,
    found: usize,
) -> Result<(), FinalResumeError> {
    if expected == found {
        Ok(())
    } else {
        Err(FinalResumeError::ShapeMismatch {
            name,
            expected,
            found,
        })
    }
}

fn sorted_unique(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted.dedup_by(|a, b| a.total_cmp(b).is_eq());
    sorted
}

fn exact_position(values: &[f64], needle: f64) -> Option<usize> {
    values
        .iter()
        .position(|value| value.total_cmp(&needle).is_eq())
}

/// Pandas-equivalent pivot_table(index=AGE, columns=MET, values=COEFF) with
/// default mean aggregation and NaN skipping.  Columns whose entries are all
/// NaN are dropped, matching dropna=True for pivot columns.
fn pivot_coefficients(
    ages_input: &[f64],
    mets_input: &[f64],
    coeffs_input: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>), FinalResumeError> {
    let ages = sorted_unique(ages_input);
    let mets_all = sorted_unique(mets_input);

    let mut sums = vec![vec![0.0_f64; mets_all.len()]; ages.len()];
    let mut counts = vec![vec![0_usize; mets_all.len()]; ages.len()];

    for index in 0..coeffs_input.len() {
        let age_index = exact_position(&ages, ages_input[index]).unwrap();
        let met_index = exact_position(&mets_all, mets_input[index]).unwrap();
        let value = coeffs_input[index];
        if !value.is_nan() {
            sums[age_index][met_index] += value;
            counts[age_index][met_index] += 1;
        }
    }

    let mut keep_met = Vec::new();
    for met_index in 0..mets_all.len() {
        let has_value = (0..ages.len()).any(|age_index| counts[age_index][met_index] > 0);
        if has_value {
            keep_met.push(met_index);
        }
    }
    if keep_met.is_empty() {
        return Err(FinalResumeError::EmptyPivot);
    }

    let mets: Vec<f64> = keep_met.iter().map(|index| mets_all[*index]).collect();
    let mut age_by_met = vec![vec![f64::NAN; mets.len()]; ages.len()];

    for (new_met_index, old_met_index) in keep_met.iter().enumerate() {
        for age_index in 0..ages.len() {
            let count = counts[age_index][*old_met_index];
            if count > 0 {
                age_by_met[age_index][new_met_index] =
                    sums[age_index][*old_met_index] / count as f64;
            }
        }
    }

    Ok((ages, mets, age_by_met))
}

fn build_annotation_lines(output_results: &[f64], sigma_unit: &str) -> Vec<String> {
    let c = SPEED_OF_LIGHT_KM_S;
    let mut lines = Vec::with_capacity(10);

    lines.push(format!("$\\chi^2$ = {:6.2}", output_results[0]));
    lines.push(format!("RMS Flux = {:6.2}", output_results[13]));
    lines.push(String::new());
    lines.push(format!(
        "sys vel = {:6.2} +/- {:.2} km/s",
        output_results[7] * c,
        output_results[8] * c
    ));
    lines.push(format!(
        "$\\sigma^\\star$ = {:6.2} +/- {:.2}{}",
        output_results[9], output_results[10], sigma_unit
    ));
    lines.push(format!(
        "${{\\rm A}}_{{\\rm V}}^\\star$ = {:6.2} +/- {:.2}",
        output_results[5], output_results[6]
    ));
    lines.push(String::new());
    lines.push(format!(
        "$\\left< \\log {{\\rm t^\\star}} \\right>_{{\\rm L}}$ = {:6.2} +/- {:.2} Gyr",
        output_results[1], output_results[2]
    ));
    lines.push(format!(
        "$\\left< \\log {{\\rm Z}}^\\star \\right>_{{\\rm L}}$ = {:6.2} +/- {:.2} [Z/H]",
        output_results[3], output_results[4]
    ));
    lines.push(format!(
        "$\\left< \\log {{\\rm t^\\star}} \\right>_{{\\rm M}}$ = {:6.2} +/- {:.2} Gyr",
        output_results[15], output_results[16]
    ));
    lines.push(format!(
        "$\\left< \\log {{\\rm Z}}^\\star \\right>_{{\\rm M}}$ = {:6.2} +/- {:.2} [Z/H]",
        output_results[17], output_results[18]
    ));

    lines
}

fn make_line_plot(xs: &[f64], ys: &[f64], color: &str) -> Plot {
    let data = xs.iter().copied().zip(ys.iter().copied());
    Plot::Line(
        LinePlot::new()
            .with_data(data)
            .with_color(color),
    )
}

trait SceneBytes {
    fn into_scene_bytes(self) -> Vec<u8>;
}

impl SceneBytes for Vec<u8> {
    fn into_scene_bytes(self) -> Vec<u8> {
        self
    }
}

impl SceneBytes for String {
    fn into_scene_bytes(self) -> Vec<u8> {
        self.into_bytes()
    }
}

impl SceneBytes for &str {
    fn into_scene_bytes(self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }
}

fn render_scene_string(
    plots: Vec<Plot>,
    layout: Layout,
) -> Result<String, FinalResumeError> {
    let rendered = SvgBackend.render_scene(&render_multiple(plots, layout));
    let bytes = rendered.into_scene_bytes();
    String::from_utf8(bytes).map_err(|_| FinalResumeError::SvgBackendInvalidUtf8)
}

fn extract_svg_markup(svg: &str) -> Result<&str, FinalResumeError> {
    let start = svg
        .find("<svg")
        .ok_or(FinalResumeError::SvgBackendMissingSvg)?;
    let closing = svg
        .rfind("</svg>")
        .ok_or(FinalResumeError::SvgBackendMissingSvg)?;
    let end = closing + "</svg>".len();
    if end <= start {
        return Err(FinalResumeError::SvgBackendMissingSvg);
    }
    Ok(&svg[start..end])
}

fn attr_value<'a>(opening_tag: &'a str, name: &str) -> Option<&'a str> {
    let position = opening_tag.find(name)?;
    let after_name = &opening_tag[position + name.len()..];
    let equal_position = after_name.find('=')?;
    let after_equal = after_name[equal_position + 1..].trim_start();
    let quote = after_equal.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &after_equal[1..];
        let end = inner.find(quote)?;
        Some(&inner[..end])
    } else {
        let end = after_equal
            .find(|c: char| c.is_whitespace() || c == '>')
            .unwrap_or(after_equal.len());
        Some(&after_equal[..end])
    }
}

fn parse_svg_number(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    let end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
        .unwrap_or(trimmed.len());
    trimmed[..end].parse::<f64>().ok()
}

fn intrinsic_svg_size(markup: &str) -> Result<(f64, f64), FinalResumeError> {
    let opening_end = markup
        .find('>')
        .ok_or(FinalResumeError::SvgBackendMissingViewport)?;
    let opening = &markup[..opening_end];

    if let Some(view_box) = attr_value(opening, "viewBox") {
        let parts: Vec<&str> = view_box
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|part| !part.is_empty())
            .collect();
        if parts.len() == 4 {
            if let (Some(width), Some(height)) =
                (parse_svg_number(parts[2]), parse_svg_number(parts[3]))
            {
                if width > 0.0 && height > 0.0 {
                    return Ok((width, height));
                }
            }
        }
    }

    let width = attr_value(opening, "width").and_then(parse_svg_number);
    let height = attr_value(opening, "height").and_then(parse_svg_number);
    match (width, height) {
        (Some(w), Some(h)) if w > 0.0 && h > 0.0 => Ok((w, h)),
        _ => Err(FinalResumeError::SvgBackendMissingViewport),
    }
}

fn embed_kuva_panel(svg: &str, rect: PanelRect) -> Result<String, FinalResumeError> {
    let markup = extract_svg_markup(svg)?;
    let (intrinsic_w, intrinsic_h) = intrinsic_svg_size(markup)?;
    let scale_x = rect.width / intrinsic_w;
    let scale_y = rect.height / intrinsic_h;

    Ok(format!(
        "<g transform=\"translate({} {}) scale({} {})\">{}</g>",
        rect.x, rect.y, scale_x, scale_y, markup
    ))
}

fn xml_escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            _ => escaped.push(character),
        }
    }
    escaped
}

fn display_annotation(line: &str) -> String {
    // 3.1.0 fix: the A_V, <log t> and <log Z> patterns had line breaks where "\rm" and "\right" belong, so
    // these labels kept their raw TeX. They now match the labels written by `build_annotation_lines`.
    line.replace(r"$\chi^2$", "χ²")
        .replace(r"$\sigma^\star$", "σ★")
        .replace(r"${\rm A}_{\rm V}^\star$", "Aᵥ★")
        .replace(r"$\left< \log {\rm t^\star} \right>_{\rm L}$", "⟨log t★⟩ L")
        .replace(r"$\left< \log {\rm t^\star} \right>_{\rm M}$", "⟨log t★⟩ M")
        .replace(r"$\left< \log {\rm Z}^\star \right>_{\rm L}$", "⟨log Z★⟩ L")
        .replace(r"$\left< \log {\rm Z}^\star \right>_{\rm M}$", "⟨log Z★⟩ M")
        .replace("+/-", "±")
}

fn render_annotation_panel(lines: &[String], rect: PanelRect) -> String {
    let mut output = String::new();
    output.push_str(
        "<g font-family=\"serif\" font-size=\"13\" fill=\"#000000\" xml:space=\"preserve\">",
    );
    for (line_index, line) in lines.iter().enumerate() {
        let y = rect.y + 18.0 + line_index as f64 * 15.5;
        output.push_str(&format!(
            "<text x=\"{}\" y=\"{}\">{}</text>",
            rect.x + 6.0,
            y,
            xml_escape(&display_annotation(line))
        ));
    }
    output.push_str("</g>");
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64) {
        assert!(
            (a - b).abs() <= 1.0e-12,
            "expected {b:?}, found {a:?}"
        );
    }

    fn fixture(plot: i32) -> FinalResumeInput {
        let mut results = vec![0.0_f64; 19];
        results[0] = 1.25; // chi-square
        results[1] = 9.10; // log age L
        results[2] = 0.20;
        results[3] = 0.10; // log Z L
        results[4] = 0.03;
        results[5] = 0.50; // A_V
        results[6] = 0.10;
        results[7] = 1.0e-5; // velocity fraction of c
        results[8] = 2.0e-6;
        results[9] = 120.0; // sigma
        results[10] = 5.0;
        results[13] = 2.50; // RMS flux
        results[15] = 9.20;
        results[16] = 0.30;
        results[17] = 0.15;
        results[18] = 0.04;

        FinalResumeInput {
            plot,
            n_models: 4,
            // Deliberately non-monotone; selected order must be retained.
            raw_wave: vec![5000.0, 3500.0, 4000.0, 7000.0, 3800.0, 6850.0],
            output_spectra_list: vec![
                vec![50.0, 9.0, 40.0, 9.0, 30.0, 20.0],
                vec![40.0, 9.0, 10.0, 9.0, 20.0, 10.0],
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            output_results: results,
            age_models: vec![10.0, 1.0, 10.0, 1.0],
            metallicity_models: vec![0.019, 0.038, 0.038, 0.019],
            coeffs_norm: vec![60.0, 20.0, 40.0, 80.0],
            masks: Some(vec![
                [4000.0, 4500.0],
                [6900.0, 7000.0],
                [1000.0, 6851.0],
            ]),
            e_masks: Some(vec![
                [3700.0, 3900.0],
                [3850.0, 6900.0],
                [3800.0, 4000.0],
                [3900.0, 4000.0],
            ]),
            systems_config: vec![
                SystemConfig {
                    has_fitted_eline: true,
                    model_types: vec![
                        SystemModelType::Eline,
                        SystemModelType::Other,
                        SystemModelType::Eline,
                    ],
                    guess_central_wavelengths: vec![5000.0, 0.0, 5100.0],
                },
                SystemConfig {
                    has_fitted_eline: false,
                    model_types: vec![SystemModelType::Eline],
                    guess_central_wavelengths: vec![],
                },
            ],
            best_redshift: 0.1,
        }
    }

    #[test]
    fn series_masks_and_input_order_are_preserved() {
        let input = fixture(2);
        let figure =
            build_final_resume_figure(&input, &FinalResumeOptions::default()).unwrap();

        assert_eq!(
            figure.wavelength,
            vec![5000.0, 4000.0, 3800.0, 6850.0]
        );
        assert_eq!(figure.observed_flux, vec![50.0, 40.0, 30.0, 20.0]);
        assert_eq!(figure.fitted_flux, vec![40.0, 10.0, 20.0, 10.0]);
        assert_eq!(figure.residual_flux, vec![10.0, 30.0, 10.0, 10.0]);

        assert_eq!(
            figure.spectral_masks,
            vec![[4000.0, 4500.0], [1000.0, 6851.0]]
        );
        assert_eq!(
            figure.emission_masks,
            vec![[3850.0, 6850.0], [3900.0, 4000.0]]
        );

        assert_eq!(figure.eline_wavelengths.len(), 2);
        approx_eq(figure.eline_wavelengths[0], 5500.0);
        approx_eq(figure.eline_wavelengths[1], 5610.0);
    }

    #[test]
    fn heatmap_orientation_limits_and_format_are_preserved() {
        let input = fixture(2);
        let options = FinalResumeOptions::default();
        let figure = build_final_resume_figure(&input, &options).unwrap();

        assert_eq!(figure.heatmap_age_axis, vec![1.0, 10.0]);
        assert_eq!(figure.heatmap_log_metallicity_axis_desc.len(), 2);
        approx_eq(
            figure.heatmap_log_metallicity_axis_desc[0],
            2.0_f64.log10(),
        );
        approx_eq(figure.heatmap_log_metallicity_axis_desc[1], 0.0);

        assert_eq!(figure.heatmap_rows.len(), 2); // metallicity rows
        assert_eq!(figure.heatmap_rows[0].len(), 2); // age columns
        approx_eq(figure.heatmap_rows[0][0], 10.0);
        approx_eq(figure.heatmap_rows[0][1], 20.0);
        approx_eq(figure.heatmap_rows[1][0], 40.0);
        approx_eq(figure.heatmap_rows[1][1], 30.0);

        assert_eq!(figure.age_limits, (1.0, 10.0));
        approx_eq(figure.log_metallicity_limits.0, 0.0);
        approx_eq(figure.log_metallicity_limits.1, 2.0_f64.log10());
        assert_eq!(figure.color_limits, (0.1, 50.0));
        assert_eq!(figure.heatmap_annotation_format, ".1f");

        let mut raw_options = options.clone();
        raw_options.percent = false;
        let raw_figure = build_final_resume_figure(&input, &raw_options).unwrap();
        approx_eq(raw_figure.heatmap_rows[0][0], 20.0);
        approx_eq(raw_figure.heatmap_rows[0][1], 40.0);
        approx_eq(raw_figure.heatmap_rows[1][0], 80.0);
        approx_eq(raw_figure.heatmap_rows[1][1], 60.0);
        assert_eq!(raw_figure.heatmap_annotation_format, ".3f");
    }

    #[test]
    fn units_defaults_and_legend_order_are_preserved() {
        let defaults = FinalResumeOptions::default();
        assert_eq!(defaults.cmap, "Blues");
        assert_eq!(defaults.vmin, 0.1);
        assert_eq!(defaults.vmax, 50.0);
        assert_eq!(defaults.sigma_unit, "km/s");
        assert!(defaults.percent);
        assert_eq!(defaults.z_sun, 0.019);
        assert!(!defaults.block_plot);

        let input = fixture(2);
        let figure = build_final_resume_figure(&input, &defaults).unwrap();
        assert_eq!(figure.legend_order, ["obs", "model", "res"]);

        let joined = figure.annotation_lines.join("\n");
        assert!(joined.contains("RMS Flux"));
        assert!(joined.contains("sys vel"));
        assert!(joined.contains("km/s"));
        assert!(joined.contains("120.00 +/- 5.00km/s"));
        assert!(joined.contains("Gyr"));
        assert!(joined.contains("[Z/H]"));
    }

    #[test]
    fn plot_mode_side_effects_and_errors_are_typed() {
        let defaults = FinalResumeOptions::default();

        let mode1 = fixture(1);
        let figure1 = build_final_resume_figure(&mode1, &defaults).unwrap();
        assert_eq!(
            figure1.plot_mode_effect,
            PlotModeEffect::Interactive {
                clear_current_axes: true,
                pause_seconds: 0.001,
                show: true,
                block: false,
            }
        );

        let mode2 = fixture(2);
        let figure2 = build_final_resume_figure(&mode2, &defaults).unwrap();
        assert_eq!(
            figure2.plot_mode_effect,
            PlotModeEffect::SaveFigure {
                filename: "final_resume.png",
                dpi_symbol: "_plot_dpi",
                create_new_figure: true,
                close_after_save: true,
            }
        );

        let mut invalid_mode = fixture(0);
        assert_eq!(
            build_final_resume_figure(&invalid_mode, &defaults),
            Err(FinalResumeError::InvalidPlotMode(0))
        );

        invalid_mode.plot = 2;
        invalid_mode.output_spectra_list[2].push(1.0);
        assert!(matches!(
            build_final_resume_figure(&invalid_mode, &defaults),
            Err(FinalResumeError::ShapeMismatch { .. })
        ));

        let mut short_results = fixture(2);
        short_results.output_results.truncate(18);
        assert_eq!(
            build_final_resume_figure(&short_results, &defaults),
            Err(FinalResumeError::OutputResultsTooShort {
                required: 19,
                found: 18,
            })
        );
    }

    #[test]
    fn byte_boundary_returns_svg_bytes() {
        let input = fixture(2);
        let bytes = plot_final_resume(&input, &FinalResumeOptions::default()).unwrap();
        assert!(bytes.starts_with(b"<svg"));
        assert!(bytes.ends_with(b"</svg>"));
    }
}
