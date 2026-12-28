//! `pyFIT3D/common/gas_tools.py` map and cube outputs: `load_spec`,
//! `create_emission_lines_parameters`, `append_emission_lines_parameters`,
//! `output_emission_lines_parameters` and `output_emission_lines_spectra`.
use std::path::Path;

use crate::emission_model::EmissionModels;
use crate::emission_rnd_fit::sigma_to_fwhm;
use crate::fit_elines::ElinesFit;
use crate::npcompat::np_sum;
use crate::redshift::np_scalar_pow;
use crate::pyfits::{self, FitsError, Header, HeaderArg, Image, Pixels, Value, Wave};

pub const VERSION: &str = "pyPipe3D v1.1.5";

/// `_EL_MODELS` keys in order, with their parameter names.
const EL_MODELS: [(&str, &[(&str, usize)]); 2] = [
    ("eline", &[("central_wavelength", 0), ("flux", 1), ("sigma", 2), ("v0", 3)]),
    ("poly1d", &[("cont", 0)]),
];

/// The dict of `create_emission_lines_parameters`: `name -> zeros((n_models_of_type, *shape))`
/// in insertion order (each key followed by its `e`-prefixed error map).
#[derive(Clone, Debug, PartialEq)]
pub struct ElParams {
    pub shape: Vec<usize>,
    pub maps: Vec<(String, usize, Vec<f64>)>,
}

impl ElParams {
    fn get_mut(&mut self, k: &str) -> &mut (String, usize, Vec<f64>) {
        self.maps.iter_mut().find(|m| m.0 == k).expect("key")
    }
    pub fn get(&self, k: &str) -> Option<&(String, usize, Vec<f64>)> { self.maps.iter().find(|m| m.0 == k) }
    fn plane(&self) -> usize { self.shape.iter().product() }
}

pub fn create_emission_lines_parameters(config: &EmissionModels, shape: &[usize]) -> ElParams {
    let size: usize = shape.iter().product();
    let mut maps = Vec::new();
    for (model, pars) in EL_MODELS {
        let n = config.types.iter().filter(|t| *t == model).count();
        for (k, _) in pars {
            maps.push((k.to_string(), n, vec![0.0; n * size]));
            maps.push((format!("e{k}"), n, vec![0.0; n * size]));
        }
    }
    ElParams { shape: shape.to_vec(), maps }
}

/// `current_spaxel`: an int (RSS) or an `(ix, iy)` tuple (cube, stored at `[iy, ix]`).
#[derive(Clone, Copy, Debug)]
pub enum Spaxel { One(i64), Two(i64, i64) }

#[derive(Debug, PartialEq)]
pub enum MapsError { Index, Unsupported, Fits(String) }

impl From<FitsError> for MapsError { fn from(e: FitsError) -> Self { MapsError::Fits(format!("{e:?}")) } }

fn offset(shape: &[usize], sp: Spaxel) -> Result<usize, MapsError> {
    let idx: Vec<i64> = match sp { Spaxel::One(i) => vec![i], Spaxel::Two(ix, iy) => vec![iy, ix] };
    if idx.len() != shape.len() { return Err(MapsError::Unsupported); }
    let mut off = 0usize;
    for (&i, &d) in idx.iter().zip(shape) {
        let j = if i < 0 { i + d as i64 } else { i };
        if j < 0 || j >= d as i64 { return Err(MapsError::Index); }
        off = off * d + j as usize;
    }
    Ok(off)
}

/// `append_emission_lines_parameters(EL, output_models, current_spaxel)` on the fit's
/// configuration, wavelength and final mean/std parameters.
pub fn append_emission_lines_parameters(
    config: &EmissionModels, wavelength: &[f64], pars: &[Vec<f64>], std_pars: &[Vec<f64>],
    out: &mut ElParams, sp: Spaxel,
) -> Result<(), MapsError> {
    let plane = out.plane();
    let off = offset(&out.shape, sp)?;
    for (model, mpars) in EL_MODELS {
        let mut i_out = 0usize;
        for i_m in (0..config.types.len()).filter(|&i| config.types[i] == model) {
            let p = pars.get(i_m).ok_or(MapsError::Index)?;
            let e = std_pars.get(i_m).ok_or(MapsError::Index)?;
            if model == "poly1d" {
                let (mut sum, mut esum) = (0.0f64, 0.0f64);
                for (i_p, (&par, &sigma_par)) in p.iter().zip(e).enumerate() {
                    let terms: Vec<f64> = wavelength.iter().map(|&l| np_scalar_pow(l, i_p as f64)).collect();
                    let int_mod = np_sum(&terms);
                    sum += par * int_mod;
                    esum += sigma_par * int_mod;
                }
                let m = out.get_mut("cont");
                if i_out >= m.1 { return Err(MapsError::Index); }
                m.2[i_out * plane + off] = sum;
                let m = out.get_mut("econt");
                m.2[i_out * plane + off] = esum;
            } else {
                for (k, i_p) in mpars.iter() {
                    let med = *p.get(*i_p).ok_or(MapsError::Index)?;
                    let sd = *e.get(*i_p).ok_or(MapsError::Index)?;
                    let m = out.get_mut(k);
                    if i_out >= m.1 { return Err(MapsError::Index); }
                    m.2[i_out * plane + off] = med;
                    out.get_mut(&format!("e{k}")).2[i_out * plane + off] = sd;
                }
            }
            i_out += 1;
        }
    }
    Ok(())
}

/// Same, taking the fitted object as `fit_elines_main` returns it.
pub fn append_from_fit(fit: &ElinesFit, out: &mut ElParams, sp: Spaxel) -> Result<(), MapsError> {
    match fit {
        ElinesFit::Rnd(e) => append_emission_lines_parameters(&e.config, &e.wavelength, &e.final_fit_params_mean,
                                                              &e.final_fit_params_std, out, sp),
        ElinesFit::Lm(e) => append_emission_lines_parameters(&e.config, &e.wavelength, &e.final_fit_params_mean,
                                                             &e.final_fit_params_std, out, sp),
    }
}

/// `output_emission_lines_parameters(prefix, config, output_models)`; `clock` supplies
/// `time.time()` for each `array_to_fits` call.
pub fn output_emission_lines_parameters(prefix: &str, config: &EmissionModels, out: &ElParams,
                                        clock: &mut dyn FnMut() -> f64) -> Result<(), MapsError> {
    let plane = out.plane();
    let slice = |k: &str, i: usize| -> Result<Image, MapsError> {
        let m = out.get(k).ok_or(MapsError::Index)?;
        if i >= m.1 { return Err(MapsError::Index); }
        Ok(Image { shape: out.shape.clone(), pixels: Pixels::F64(m.2[i * plane..(i + 1) * plane].to_vec()) })
    };
    let write = |name: String, img: &Image, clock: &mut dyn FnMut() -> f64| -> Result<(), MapsError> {
        pyfits::array_to_fits(Path::new(&name), img, false, HeaderArg::None, true, true, VERSION, clock())?;
        Ok(())
    };
    for (i_m, model) in config.types.iter().enumerate() {
        let pars = EL_MODELS.iter().find(|(m, _)| m == model).ok_or(MapsError::Index)?.1;
        for (k, i_p) in pars.iter() {
            let k_name = match *k { "central_wavelength" => "wave", "v0" => "vel", o => o };
            let (i, f, ef) = if model == "poly1d" {
                (0, format!("{prefix}_{k_name}.fits"), format!("{prefix}_e{k_name}.fits"))
            } else {
                (i_m, format!("{prefix}_{k_name}_{i_m:02}.fits"), format!("{prefix}_e{k_name}_{i_m:02}.fits"))
            };
            write(f, &slice(k, i)?, clock)?;
            write(ef, &slice(&format!("e{k}"), i)?, clock)?;
            if *i_p == 2 {
                let s2f = sigma_to_fwhm();
                let scale = |img: Image| match img.pixels {
                    Pixels::F64(v) => Image { shape: img.shape, pixels: Pixels::F64(v.iter().map(|x| s2f * x).collect()) },
                    _ => unreachable!(),
                };
                write(format!("{prefix}_disp_{i:02}.fits"), &scale(slice(k, i)?), clock)?;
                write(format!("{prefix}_edisp_{i:02}.fits"), &scale(slice(&format!("e{k}"), i)?), clock)?;
            }
        }
    }
    Ok(())
}

/// `output_emission_lines_spectra(wave, (flux, model, res), header, prefix, wave_axis)`.
/// The same header object is reused (and mutated) by the three writes, as in the reference.
pub fn output_emission_lines_spectra(wave: &[f64], spectra: [&Image; 3], mut header: Option<&mut Header>,
                                     prefix: &str, wave_axis: usize, clock: &mut dyn FnMut() -> f64)
                                     -> Result<(), MapsError> {
    let names = [format!("{prefix}_org.fits"), format!("{prefix}_mod.fits"), format!("{prefix}_res.fits")];
    for (name, img) in names.iter().zip(spectra) {
        let h = match header.as_deref_mut() { Some(h) => HeaderArg::Header(h), None => HeaderArg::None };
        pyfits::array_to_fits(Path::new(name), img, false, h, true, true, VERSION, clock())?;
    }
    if wave.len() < 2 { return Err(MapsError::Index); }
    for name in &names {
        let keys = [format!("CRPIX{wave_axis}"), format!("CRVAL{wave_axis}"), format!("CDELT{wave_axis}"), format!("NAXIS{wave_axis}")];
        let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
        let values = [Some(Value::Int(1)), Some(Value::NpFloat(wave[0])), Some(Value::NpFloat(wave[1] - wave[0])),
                      Some(Value::Int(wave.len() as i64))];
        pyfits::write_img_header(Path::new(name), &keys, &values, &[None, None, None, None], None, VERSION, clock())?;
    }
    Ok(())
}

/// `load_spec(filename, wave_axis, error_filename, error_extension)`.
pub fn load_spec(filename: &Path, wave_axis: usize, error_filename: Option<&Path>, error_extension: usize)
                 -> Result<(Wave, Option<Image>, Header, Option<Image>), MapsError> {
    let (flux, h, _) = pyfits::get_data_from_fits(filename, 0)?;
    let wave = pyfits::get_wave_from_header(&h, Some(wave_axis))?;
    let eflux = match error_filename {
        Some(e) => pyfits::get_data_from_fits(e, error_extension)?.0,
        None => None,
    };
    Ok((wave, flux, h, eflux))
}
