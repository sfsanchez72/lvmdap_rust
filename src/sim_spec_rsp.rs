//! Candidate primitives for the LVM-DAP 2.1.6 synthetic spectrum command.

/// Sample one Gaussian emission line at the supplied wavelengths in Å.
///
/// `flux` is the integrated line flux. `width` and `fwhm_factor` define
/// its Gaussian sigma. `velocity` is the Doppler shift in km/s. The
/// reference simulator constants and operation order are retained.
#[allow(clippy::approx_constant)]
pub fn emission_line(
    wavelengths: &[f64],
    rest_wavelength: f64,
    flux: f64,
    width: f64,
    velocity: f64,
    fwhm_factor: f64,
) -> Vec<f64> {
    let center = rest_wavelength * (1.0 + velocity / 299792.0);
    let sigma = width / fwhm_factor;
    let normalization = sigma * (2.0_f64 * 3.1416).sqrt();
    wavelengths
        .iter()
        .map(|&wavelength| {
            let offset = (wavelength - center) / sigma;
            flux * (-0.5 * (offset * offset)).exp() / normalization
        })
        .collect()
}

/// Draw redshift, dispersion and extinction in reference order. Each range
/// is the lower and upper bound from slots 2 and 3 of the simulator YAML.
/// The caller supplies the same legacy random state used by the noise model.
pub fn sample_parameters(
    ranges: [[f64; 2]; 3],
    count: usize,
    rng: &mut crate::rng::LegacyRandomState,
) -> Result<[Vec<f64>; 3], &'static str> {
    let mut output = [Vec::new(), Vec::new(), Vec::new()];
    for (dest, [low, high]) in output.iter_mut().zip(ranges) {
        let center = 0.5 * (high + low);
        let scale = 0.33 * (high - low);
        if scale < 0.0 {
            return Err("ValueError: scale < 0");
        }
        dest.extend((0..count).map(|_| center + scale * rng.gauss()));
    }
    Ok(output)
}

/// Draw a noise spectrum and the corresponding sampled residuals. The input
/// is the row-major residual plane of the DAP MODEL. The return pair has the
/// MODEL storage dtype and the same sample order as the reference simulator.
pub fn sample_model_noise<T: crate::npcompat::Real>(
    residual: &[T],
    wavelengths: usize,
    rng: &mut crate::rng::LegacyRandomState,
) -> Result<(Vec<T>, Vec<T>), &'static str> {
    if wavelengths == 0 || residual.is_empty() || residual.len() % wavelengths != 0 {
        return Err("invalid MODEL residual plane shape");
    }
    let spectra = residual.len() / wavelengths;
    // NumPy draws the complete normal plane before drawing any row indices.
    let normal = rng.randn(residual.len());
    let mut draws = Vec::with_capacity(wavelengths);
    let mut original = Vec::with_capacity(wavelengths);
    for wave in 0..wavelengths {
        let row = (spectra as f64 * rng.random_sample()) as usize;
        let at = row * wavelengths + wave;
        draws.push(T::from_f64(normal[at] * residual[at].to_f64()));
        original.push(residual[at]);
    }
    let finite_median = crate::npcompat::np_median(&original.iter().copied().filter(|v| !v.is_nan()).collect::<Vec<_>>());
    let max_value = if std::mem::size_of::<T>() == 4 { f64::from(f32::MAX) } else { f64::MAX };
    for value in &mut original {
        let x = value.to_f64();
        if x.is_nan() {
            *value = finite_median;
        } else if x.is_infinite() {
            *value = T::from_f64(max_value.copysign(x));
        }
    }
    Ok((draws, original))
}

/// Draw the simulator's normalized stellar template coefficients. The
/// template indices are sampled with replacement. A repeated index keeps
/// its original random coefficient instead of adding to it.
pub fn sample_template_coefficients(
    templates: usize,
    draws: usize,
    rng: &mut crate::rng::LegacyRandomState,
) -> Result<Vec<f64>, &'static str> {
    if templates == 0 {
        return if draws == 0 { Ok(Vec::new()) } else { Err("no stellar templates") };
    }
    let max = u32::try_from(templates - 1).map_err(|_| "too many stellar templates")?;
    let random = rng.rand(templates);
    let mut selected = vec![0.0; templates];
    for _ in 0..draws {
        let index = if max == 0 {
            0
        } else {
            // NumPy RandomState's integer interval uses a mask plus rejection.
            let mask = u32::MAX >> max.leading_zeros();
            loop {
                let candidate = rng.next_u32() & mask;
                if candidate <= max { break candidate as usize; }
            }
        };
        selected[index] = random[index];
    }
    let sum = crate::npcompat::np_sum(&selected);
    for value in &mut selected { *value /= sum; }
    Ok(selected)
}

/// Assemble the simulator's final flux and error images for matching MODEL
/// storage types and the reference scalar defaults. The stellar and emission
/// arrays must already be sampled on the same CFrame wavelength axis.
pub fn assemble_flux_and_error<T: crate::npcompat::Real>(
    stellar: &[T],
    emission: &[T],
    error: &[T],
    stellar_scale: T,
    emission_scale: T,
) -> Result<(Vec<T>, Vec<T>), &'static str> {
    if stellar.len() != emission.len() || stellar.len() != error.len() {
        return Err("simulator flux, emission and error arrays must have the same shape");
    }
    let mean = |values: &[T]| {
        let count = values.iter().filter(|value| !value.is_nan()).count();
        let values: Vec<T> = values.iter().map(|&x| if x.is_nan() { T::ZERO } else { x }).collect();
        crate::npcompat::np_sum(&values) / T::from_f64(count as f64)
    };
    let sanitize = |value: T, replacement: T| {
        let x = value.to_f64();
        if x.is_nan() { return replacement; }
        if x.is_finite() { return value; }
        let max = if std::mem::size_of::<T>() == 4 { f64::from(f32::MAX) } else { f64::MAX };
        T::from_f64(max.copysign(x))
    };
    let flux: Vec<T> = stellar.iter().zip(emission)
        .map(|(&star, &line)| (stellar_scale * star + emission_scale * line) / T::from_f64(1e16)).collect();
    let mean_flux = mean(&flux);
    let input_mean_error = mean(error);
    let mut output_error: Vec<T> = error.iter().zip(&flux).map(|(&e, &f)| {
        let signal = T::from_f64(sanitize(f, mean_flux).to_f64().abs());
        sanitize(e, input_mean_error) + (T::from_f64(0.7) * signal + T::from_f64(0.3) * mean_flux)
    }).collect();
    let ratio = mean_flux / mean(&output_error) / stellar_scale;
    for e in &mut output_error { *e = *e * ratio; }
    Ok((flux, output_error))
}
/// Assemble the simulator's legacy emission spectrum in DAP column order.
///
/// The caller supplies the DAP rows in fibre-ID order and the initial
/// spectrum rows selected from the source FITS. A component-suffixed DAP
/// schema is a distinct compatibility decision from this legacy path.
pub fn assemble_legacy_emission<T: crate::npcompat::Real>(
    wave: &[f64],
    source_flux: &[T],
    table: &crate::read_dap::ATable,
    fwhm_factor: f64,
) -> Result<Vec<T>, String> {
    use crate::pt_tables::GCol;
    use crate::read_dap::ACol;

    if wave.is_empty() || source_flux.len() % wave.len() != 0 {
        return Err("simulator source FLUX does not match the wavelength axis".into());
    }
    let rows = source_flux.len() / wave.len();
    let numeric = |col: &ACol, row: usize| -> Result<f64, String> {
        if col.mask.as_ref().is_some_and(|mask| mask[row]) {
            return Ok(f64::NAN);
        }
        match &col.data {
            GCol::F32(values, _) => Ok(f64::from(values[row])),
            GCol::F64(values, _) => Ok(values[row]),
            GCol::Int(values, _) => Ok(values[row] as f64),
            _ => Err("simulator line flux, dispersion and velocity must be numeric".into()),
        }
    };
    let mut lines = Vec::new();
    for (name, _) in table {
        if !name.contains("e_flux_") || name.contains("_pe_") {
            continue;
        }
        let label = name.replace("e_flux_", "");
        let rest = crate::astropy_ecsv::py_float(label.rsplit('_').next().unwrap_or(""))
            .map_err(|err| format!("simulator legacy line column {name}: {err}"))?;
        let flux = crate::read_dap::col(table, &format!("flux_{label}"))?;
        let width = crate::read_dap::col(table, &format!("disp_{label}"))?;
        let velocity = crate::read_dap::col(table, &format!("vel_{label}"))?;
        if [flux, width, velocity].iter().any(|col| col.len() < rows) {
            return Err(format!("simulator line columns for {label} have too few rows"));
        }
        lines.push((rest, flux, width, velocity));
    }
    // The pinned simulator initializes with 0.0 * FLUX, including NaNs.
    let mut emission: Vec<T> = source_flux.iter().map(|&value| T::ZERO * value).collect();
    for (row, spectrum) in emission.chunks_exact_mut(wave.len()).enumerate() {
        for &(rest, flux, width, velocity) in &lines {
            let profile = emission_line(wave, rest, numeric(flux, row)?.abs(),
                                        numeric(width, row)?, numeric(velocity, row)?, fwhm_factor);
            for (pixel, add) in spectrum.iter_mut().zip(profile) {
                *pixel = T::from_f64(pixel.to_f64() + add);
            }
        }
    }
    Ok(emission)
}

use crate::pt_tables::GCol;
use crate::pyfits::{Header, Pixels, Value};
use crate::read_dap::{self, ATable};
use std::path::Path;

const IMAGE_EXTENSIONS: [&str; 6] = ["FLUX", "ERROR", "MASK", "FWHM", "SKY", "SKY_ERROR"];

pub struct SimulatorInputs {
    pub source: Vec<(Header, Vec<u8>)>,
    pub source_rows: Vec<usize>,
    pub source_ids: Vec<String>,
    pub dap: ATable,
    pub dap_warnings: Vec<String>,
    pub wave: Vec<f64>,
    pub model_rows: usize,
    pub model: Pixels,
}

fn header_size(header: &Header, key: &str) -> Result<usize, String> {
    match header.get(key) {
        Some(Value::Int(n)) => usize::try_from(*n).map_err(|_| format!("invalid FITS {key}: {n}")),
        _ => Err(format!("missing or non-integer FITS {key}")),
    }
}

fn hdu_index(hdus: &[(Header, Vec<u8>)], name: &str) -> Result<usize, String> {
    hdus.iter()
        .position(|(header, _)| {
            matches!(header.get("EXTNAME"), Some(Value::Str(v)) if v.trim_end().eq_ignore_ascii_case(name))
        })
        .ok_or_else(|| format!("simulator source is missing the {name} extension"))
}

fn source_pixels(header: &Header, raw: &[u8], name: &str) -> Result<Pixels, String> {
    if ["BZERO", "BSCALE", "BLANK"].iter().any(|key| header.contains(key)) {
        return Err(format!("scaled simulator {name} images are unsupported"));
    }
    match header.get("BITPIX") {
        Some(Value::Int(bitpix @ (-32 | -64))) => {
            Pixels::from_be_bytes(*bitpix, raw).map_err(|err| format!("{name}: {err:?}"))
        }
        _ => Err(format!("simulator {name} must be a float32 or float64 FITS image")),
    }
}

fn sort_dap_selection(dap: &ATable, count: usize) -> Result<ATable, String> {
    let fiberid = read_dap::col(dap, "fiberid")?;
    let GCol::Int(ids, _) = &fiberid.data else {
        return Err("simulator DAP fiberid must be an integer column".into());
    };
    if fiberid.mask.as_ref().is_some_and(|mask| mask.iter().any(|&v| v)) {
        return Err("simulator DAP fiberid contains masked values".into());
    }
    if ids.len() < count {
        return Err(format!("simulator needs {count} DAP rows, found {}", ids.len()));
    }
    // The reference sorts the whole table numerically on fiberid, then
    // pairs by position with the independently selected source rows.
    let mut order: Vec<isize> = (0..ids.len() as isize).collect();
    order.sort_by_key(|&i| ids[i as usize]);
    if order.windows(2).any(|pair| ids[pair[0] as usize] == ids[pair[1] as usize]) {
        return Err("simulator DAP fiberid contains duplicates".into());
    }
    order.truncate(count);
    Ok(dap.iter().map(|(name, col)| (name.clone(), col.take(&order))).collect())
}

/// Load the inputs used by the pinned command. The source is kept in FITS
/// extension order. The seven row-aligned extensions are sliced identically.
pub fn load_simulator_inputs(
    source_path: &Path,
    model_path: &Path,
    dap_path: &Path,
    count: usize,
) -> Result<SimulatorInputs, String> {
    if count == 0 {
        return Err("simulator requires at least one spectrum".into());
    }
    let read_raw = |path: &Path| {
        crate::pyfits::read_hdus_raw(path).map_err(|err| format!("{}: {err:?}", path.display()))
    };
    let mut source = read_raw(source_path)?;
    let model_hdus = read_raw(model_path)?;
    let dap_read = read_dap::read_dap_file(dap_path, false)?;
    let dap = sort_dap_selection(&dap_read.table, count)?;
    let pt = crate::readers::read_pt(source_path, "none", false, None)
        .map_err(|err| format!("simulator read_PT: {err}"))?;
    let source_rows: Vec<usize> = pt.mask.iter().enumerate()
        .filter(|&(_, good)| *good)
        .map(|(row, _)| row)
        .take(count)
        .collect();
    if source_rows.len() < count {
        return Err(format!("simulator needs {count} good source fibres, found {}", source_rows.len()));
    }
    let source_ids = source_rows.iter().map(|&row| pt.id[row].clone()).collect();

    let (header, bytes) = model_hdus.first().ok_or("simulator MODEL primary HDU is missing")?;
    let (width, model_rows, planes) = (
        header_size(header, "NAXIS1")?,
        header_size(header, "NAXIS2")?,
        header_size(header, "NAXIS3")?,
    );
    if header_size(header, "NAXIS")? != 3 || width == 0 || model_rows == 0 || planes < 5 {
        return Err("simulator MODEL must be a three-dimensional image with at least five planes".into());
    }
    let keyword = |key| {
        let value = header.get(key).ok_or_else(|| format!("simulator MODEL is missing {key}"))?;
        match value {
            Value::Int(v) => Ok(*v as f64),
            Value::Float(v) => Ok(*v),
            _ => Err(format!("simulator MODEL has a non-numeric {key}")),
        }
    };
    // This is intentionally the simulator formula. It does not read CRPIX1.
    let start = keyword("CRVAL1")?;
    let step = keyword("CDELT1")?;
    let wave = (0..width).map(|i| start + step * i as f64).collect();
    let model = source_pixels(header, bytes, "MODEL")?;
    if width.checked_mul(model_rows).and_then(|n| n.checked_mul(planes)) != Some(model.len()) {
        return Err("simulator MODEL has inconsistent image dimensions".into());
    }

    for name in IMAGE_EXTENSIONS.into_iter().chain(["SLITMAP"]) {
        let index = hdu_index(&source, name)?;
        let (header, raw) = &mut source[index];
        let row_count = header_size(header, "NAXIS2")?;
        let hdu_width = header_size(header, "NAXIS1")?;
        let bitpix = match header.get("BITPIX") {
            Some(Value::Int(v @ (8 | 16 | 32 | 64 | -32 | -64))) => v.unsigned_abs() as usize,
            _ => return Err(format!("invalid simulator {name} BITPIX")),
        };
        let bytes_per_row = hdu_width.checked_mul(bitpix / 8)
            .ok_or_else(|| format!("simulator {name} row size overflows"))?;
        if header_size(header, "NAXIS")? != 2 || row_count != pt.mask.len()
            || (name != "SLITMAP" && hdu_width != width)
            || (name == "SLITMAP" && header_size(header, "PCOUNT")? != 0)
            || bytes_per_row.checked_mul(row_count) != Some(raw.len())
        {
            return Err(format!("simulator {name} has inconsistent row dimensions or a table heap"));
        }
        let previous = raw.as_slice();
        *raw = source_rows.iter().flat_map(|&row| {
            let begin = row * bytes_per_row;
            previous[begin..begin + bytes_per_row].iter().copied()
        }).collect();
        header.set("NAXIS2", Some(Value::Int(count as i64)), None, None, None)
            .map_err(|err| format!("simulator {name}: {err:?}"))?;
        if name == "SLITMAP" {
            // Astropy's rebuilt BINTABLE emits inherited checksum cards
            // before the column descriptors. Preserve the fixture card values.
            let mut after = "EXTNAME";
            for key in ["CHECKSUM", "DATASUM"] {
                if header.get(key).is_some() {
                    header.set(key, None, None, None, Some(crate::pyfits::Pos::Key(after.into())))
                        .map_err(|err| format!("simulator SLITMAP header: {err:?}"))?;
                    after = key;
                }
            }
        }
    }

    Ok(SimulatorInputs {
        source, source_rows, source_ids, dap, dap_warnings: dap_read.warnings, wave, model_rows, model,
    })
}

#[cfg(feature = "openblas64")]
mod simulate {
    use super::*;
    use crate::gas_output::PyNum;
    use crate::npcompat::Real;
    use crate::rng::LegacyRandomState;
    use crate::synthesis::{
        model_rsp_elines_single_main, model_rsp_elines_single_main_master, RspSingleArgs, StellarSynthesis,
    };
    use fitsio::FitsFile;

    pub struct SimulatorSampling {
        pub stars: usize,
        pub stellar_scale: f64,
        pub emission_scale: f64,
        pub fwhm_factor: f64,
    }

    /// Synthesize the selected spectra and populate FLUX and ERROR in the
    /// sliced source frame. The observer can emit diagnostics on each newly
    /// updated synthesis state before it is reused.
    pub fn synthesize_simulator_frame(
        inputs: &mut SimulatorInputs,
        fit: &RspSingleArgs,
        sampling: &SimulatorSampling,
        rng: &mut LegacyRandomState,
        observe: impl FnMut(usize, &RspSingleArgs, &mut StellarSynthesis) -> Result<(), String>,
    ) -> Result<(), String> {
        let flux_index = hdu_index(&inputs.source, "FLUX")?;
        let error_index = hdu_index(&inputs.source, "ERROR")?;
        let get_pixels = |index: usize, name| {
            let (header, raw) = &inputs.source[index];
            source_pixels(header, raw, name)
        };
        let flux = get_pixels(flux_index, "FLUX")?;
        let error = get_pixels(error_index, "ERROR")?;
        let (flux, error) = match (flux, error) {
            (Pixels::F32(flux), Pixels::F32(error)) => {
                let (flux, error) = synthesize(inputs, &flux, &error, fit, sampling, rng, observe)?;
                (
                    flux.iter().flat_map(|v| v.to_be_bytes()).collect(),
                    error.iter().flat_map(|v| v.to_be_bytes()).collect(),
                )
            }
            (Pixels::F64(flux), Pixels::F64(error)) => {
                let (flux, error) = synthesize(inputs, &flux, &error, fit, sampling, rng, observe)?;
                (
                    flux.iter().flat_map(|v| v.to_be_bytes()).collect(),
                    error.iter().flat_map(|v| v.to_be_bytes()).collect(),
                )
            }
            _ => return Err("simulator FLUX and ERROR storage types must match".into()),
        };
        inputs.source[flux_index].1 = flux;
        inputs.source[error_index].1 = error;
        Ok(())
    }

    fn synthesize<T: Real>(
        inputs: &SimulatorInputs,
        flux: &[T],
        error: &[T],
        fit: &RspSingleArgs,
        sampling: &SimulatorSampling,
        rng: &mut LegacyRandomState,
        mut observe: impl FnMut(usize, &RspSingleArgs, &mut StellarSynthesis) -> Result<(), String>,
    ) -> Result<(Vec<T>, Vec<T>), String> {
        let count = inputs.source_rows.len();
        let wave = &inputs.wave;
        let width = wave.len();
        let plane_len = inputs.model_rows * width;
        let emission = assemble_legacy_emission(wave, flux, &inputs.dap, sampling.fwhm_factor)?;
        let mut ranges = [[0.0; 2]; 3];
        for (out, set) in ranges.iter_mut().zip([fit.redshift_set, fit.sigma_set, fit.av_set]) {
            let lo = set[2].ok_or("simulator is missing a sampling lower bound")?;
            let hi = set[3].ok_or("simulator is missing a sampling upper bound")?;
            *out = [lo.f(), hi.f()];
        }
        let [redshift, sigma, av] = sample_parameters(ranges, count, rng)?;
        let mut rsp = FitsFile::open(&fit.ssp_file).map_err(|err| err.to_string())?;
        let primary = rsp.primary_hdu().map_err(|err| err.to_string())?;
        let n_templates: i64 = primary.read_key(&mut rsp, "NAXIS2").map_err(|err| err.to_string())?;
        let n_templates = usize::try_from(n_templates).map_err(|err| err.to_string())?;

        fn model_spectra<M: Real>(model: &[M], width: usize, plane_len: usize) -> (Vec<f64>, Vec<f64>) {
            let observed = model[..width].iter().map(|v| v.to_f64()).collect();
            let residual = model[4 * plane_len..4 * plane_len + width].iter().map(|v| v.to_f64()).collect();
            (observed, residual)
        }
        let (observed, residual) = match &inputs.model {
            Pixels::F32(model) => model_spectra(model, width, plane_len),
            Pixels::F64(model) => model_spectra(model, width, plane_len),
            _ => return Err("simulator MODEL must contain floating-point spectra".into()),
        };

        let mut args = fit.clone();
        let mut master = None;
        let mut stellar = Vec::with_capacity(flux.len());
        for row in 0..count {
            // Both noise draws advance the legacy stream. The published flux
            // uses the sampled original residual, as in the pinned command.
            let sampled = match &inputs.model {
                Pixels::F32(model) => {
                    let (_, residual) = sample_model_noise(&model[4 * plane_len..5 * plane_len], width, rng)?;
                    residual.into_iter().map(|value| f64::from(value / sampling.stellar_scale as f32)).collect::<Vec<_>>()
                }
                Pixels::F64(model) => {
                    let (_, residual) = sample_model_noise(&model[4 * plane_len..5 * plane_len], width, rng)?;
                    residual.into_iter().map(|value| value / sampling.stellar_scale).collect()
                }
                _ => unreachable!("MODEL type was checked above"),
            };
            args.redshift_set[0] = Some(PyNum::Float(redshift[row]));
            args.sigma_set[0] = Some(PyNum::Float(sigma[row]));
            args.av_set[0] = Some(PyNum::Float(av[row]));
            args.coeffs_input = Some(sample_template_coefficients(n_templates, sampling.stars, rng)?);
            let synth = match &mut master {
                Some(synth) => {
                    model_rsp_elines_single_main_master(synth, wave, &observed, &residual, &args)
                        .map_err(|err| format!("simulator synthesis row {row}: {err:?}"))?;
                    synth
                }
                slot @ None => slot.insert(
                    model_rsp_elines_single_main(wave, &observed, &residual, &args)
                        .map_err(|err| format!("simulator initial synthesis: {err:?}"))?,
                ),
            };
            observe(row, &args, synth)?;
            let model = &synth.spectra.as_ref().ok_or("simulator returned no spectra")?.model_min;
            if model.len() != width {
                return Err(format!("simulator synthesis row {row} has the wrong wavelength size"));
            }
            stellar.extend(model.iter().zip(sampled).map(|(&model, noise)| T::from_f64(model + noise)));
        }
        assemble_flux_and_error(&stellar, &emission, error,
                                T::from_f64(sampling.stellar_scale), T::from_f64(sampling.emission_scale))
            .map_err(str::to_string)
    }
}

#[cfg(feature = "openblas64")]
pub use simulate::{synthesize_simulator_frame, SimulatorSampling};
