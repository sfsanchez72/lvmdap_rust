//! pyFIT3D `modelling/stellar.py` `SSPModels` (LVM-DAP 2.1.6): the legacy pyFIT3D SSP template library (one primary
//! image, ages and metallicities encoded in `NAME{i}` cards, `NORM{i}` normalisations) and its module-level
//! `convolve` helper status. The numerical kernels are the verified ones shared with `ssp::StellarModels`
//! (`shift_convolve_in`, `spec_apply_dust`, OpenBLAS-exact `np.dot`).
use crate::npcompat::np_sum;
use crate::pyfit3d_stats::{shift_convolve_in, spec_apply_dust, FluxIn};
use crate::pyfits::{get_wave_from_header, read_hdus_raw, Header, Pixels, Value, Wave};
use crate::ssp::{np_dot_vec, np_dot_vec_mat};

#[derive(Debug, Clone, PartialEq)]
pub enum SspError {
    Fits(String),
    /// Python KeyError (missing card, unknown age unit).
    Key(String),
    /// Python IndexError (too few name fields, empty model selection).
    Index(String),
    /// Python ValueError (unparsable number) or other value errors from the kernels.
    Value(String),
    /// Python AttributeError: the WAVENORM fallback reads the never-set `self.verbose`.
    Attribute(String),
}

/// `SSPModels(filename)`.
#[derive(Clone, Debug)]
pub struct Fit3dSspModels {
    /// Primary header, with the `AGE{i}` / `MET{i}` cards written by `write_tZ_header`.
    pub header: Header,
    pub flux_models: Pixels,
    pub n_wave: usize,
    pub n_models: usize,
    pub wavelength: Vec<f64>,
    /// `WAVENORM` as stored (int or float card).
    pub normalization_wavelength: Value,
    pub age_models: Vec<f64>,
    pub metallicity_models: Vec<f64>,
    pub mass_to_light: Vec<f64>,
    pub flux_models_obsframe: Vec<Vec<f64>>,
    pub msk_wavelength_obsframe: Vec<f64>,
    pub flux_models_obsframe_dust: Vec<f64>,
    pub flux_models_dust: Vec<f64>,
}

fn card_num(h: &Header, k: &str) -> Result<f64, SspError> {
    match h.get(k) {
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as f64),
        Some(Value::Float(v) | Value::NpFloat(v)) => Ok(*v),
        Some(Value::Bool(b)) => Ok(*b as i64 as f64),
        Some(Value::Str(s)) => crate::recipe_ports::py_float_str(s).ok_or_else(|| SspError::Value(format!("could not convert string to float: '{s}'"))),
        Some(Value::Undefined) => Err(SspError::Value("float() argument must be a string or a real number".into())),
        None => Err(SspError::Key(format!("Keyword '{k}' not found."))),
    }
}

fn pyfloat(s: &str) -> Result<f64, SspError> {
    crate::recipe_ports::py_float_str(s).ok_or_else(|| SspError::Value(format!("could not convert string to float: '{s}'")))
}

/// Age (Gyr) and metallicity from a `NAME{i}` value such as `spec_ssp_0.001Gyr_z0037047.dat` or
/// `spec_ssp_00.0891_z019.spec`, following `get_tZ_models` literally.
pub fn parse_tz_name(name: &str) -> Result<(f64, f64), SspError> {
    let parts: Vec<&str> = name.split('_').collect();
    let rest = if parts.len() > 2 { &parts[2..] } else { &[][..] };
    let age_s = *rest.first().ok_or_else(|| SspError::Index("list index out of range".into()))?;
    let age = if age_s.contains("yr") {
        let n = age_s.chars().count();
        let unit: String = age_s.chars().skip(n.saturating_sub(3)).collect();
        let mult = match unit.as_str() {
            "Gyr" => 1.0,
            "Myr" => 1.0 / 1000.0,
            _ => return Err(SspError::Key(format!("'{unit}'"))),
        };
        let num: String = age_s.chars().take(n.saturating_sub(3)).collect();
        mult * pyfloat(&num)?
    } else {
        // mult = 1 (int): 1 * np.float64(_age)
        pyfloat(age_s)?
    };
    let z_s = *rest.get(1).ok_or_else(|| SspError::Index("list index out of range".into()))?;
    let z_head = z_s.split('.').next().unwrap_or("");
    let z = pyfloat(&z_head.replace('z', "0."))?;
    Ok((age, z))
}

impl Fit3dSspModels {
    pub fn new(filename: &std::path::Path) -> Result<Self, SspError> {
        let hdus = read_hdus_raw(filename).map_err(|e| SspError::Fits(format!("{e:?}")))?;
        let (mut header, raw) = hdus.into_iter().next().ok_or_else(|| SspError::Index("list index out of range".into()))?;
        let n_wave = card_num(&header, "NAXIS1")? as usize;
        let n_models = card_num(&header, "NAXIS2")? as usize;
        let bitpix = card_num(&header, "BITPIX")? as i64;
        if header.contains("BZERO") || header.contains("BSCALE") {
            return Err(SspError::Fits("scaled template data not supported".into()));
        }
        let nb = n_wave * n_models * (bitpix.unsigned_abs() as usize / 8);
        let flux_models = Pixels::from_be_bytes(bitpix, raw.get(..nb).ok_or_else(|| SspError::Fits("truncated".into()))?)
            .map_err(|e| SspError::Fits(format!("{e:?}")))?;
        if !matches!(flux_models, Pixels::F32(_) | Pixels::F64(_)) {
            return Err(SspError::Fits("integer template data not supported".into()));
        }
        let wavelength = match get_wave_from_header(&header, Some(1)).map_err(|e| SspError::Fits(format!("{e:?}")))? {
            Wave::Int(v) => v.into_iter().map(|x| x as f64).collect(),
            Wave::Float(v) => v,
        };
        // get_normalization_wavelength: the except branch computes a median, then evaluates print_verbose(...,
        // verbose=self.verbose) on an attribute __init__ never sets
        let normalization_wavelength = match header.get("WAVENORM") {
            Some(v) => v.clone(),
            None => return Err(SspError::Attribute("'SSPModels' object has no attribute 'verbose'".into())),
        };
        let (mut ages, mut zs, mut mtol) = (Vec::with_capacity(n_models), Vec::with_capacity(n_models), Vec::with_capacity(n_models));
        for i in 0..n_models {
            let key = format!("NAME{i}");
            let name = match header.get(&key) {
                Some(Value::Str(s)) => s.clone(),
                Some(_) => return Err(SspError::Value(format!("{key} is not a string ('split' is a str method)"))),
                None => return Err(SspError::Key(format!("Keyword '{key}' not found."))),
            };
            let (age, z) = parse_tz_name(&name)?;
            let norm = card_num(&header, &format!("NORM{i}"))?;
            ages.push(age);
            zs.push(z);
            mtol.push(1.0 / norm);
            // write_tZ_header(i, age, Z)
            header.setitem(&format!("AGE{i}"), Value::NpFloat(age)).map_err(|e| SspError::Fits(format!("{e:?}")))?;
            header.setitem(&format!("MET{i}"), Value::NpFloat(z)).map_err(|e| SspError::Fits(format!("{e:?}")))?;
        }
        Ok(Self { header, flux_models, n_wave, n_models, wavelength, normalization_wavelength, age_models: ages,
                  metallicity_models: zs, mass_to_light: mtol, flux_models_obsframe: vec![], msk_wavelength_obsframe: vec![],
                  flux_models_obsframe_dust: vec![], flux_models_dust: vec![] })
    }

    fn row(&self, i: usize) -> FluxIn<'_> {
        let (a, b) = (i * self.n_wave, (i + 1) * self.n_wave);
        match &self.flux_models {
            Pixels::F32(v) => FluxIn::F32(&v[a..b]),
            Pixels::F64(v) => FluxIn::F64(&v[a..b]),
            _ => unreachable!("checked in new"),
        }
    }

    /// `get_wavelength(mask)`.
    pub fn get_wavelength(&self, mask: Option<&[bool]>) -> Vec<f64> {
        match mask {
            None => self.wavelength.clone(),
            Some(m) => self.wavelength.iter().zip(m).filter(|p| *p.1).map(|p| *p.0).collect(),
        }
    }

    /// `get_tZ_from_coeffs(coeffs, mean_log)` -> (age, met, age_mass, met_mass); `None` for the all-zero case, where
    /// the reference returns four int zeros.
    pub fn get_tz_from_coeffs(&self, coeffs: &[f64], mean_log: bool) -> Option<[f64; 4]> {
        let c: Vec<f64> = coeffs.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect();
        if c.iter().all(|&x| x == 0.0) {
            return None;
        }
        let norm = np_sum(&c);
        let cn: Vec<f64> = c.iter().map(|x| x / norm).collect();
        if mean_log {
            let la: Vec<f64> = self.age_models.iter().map(|x| x.log10()).collect();
            let lz: Vec<f64> = self.metallicity_models.iter().map(|x| x.log10()).collect();
            let w: Vec<f64> = self.mass_to_light.iter().zip(&cn).map(|(a, b)| a * b).collect();
            Some([np_dot_vec(&c, &la), np_dot_vec(&c, &lz), np_dot_vec(&w, &la), np_dot_vec(&w, &lz)])
        } else {
            let ma: Vec<f64> = self.mass_to_light.iter().zip(&self.age_models).map(|(a, b)| a * b).collect();
            let mz: Vec<f64> = self.mass_to_light.iter().zip(&self.metallicity_models).map(|(a, b)| a * b).collect();
            Some([np_dot_vec(&c, &self.age_models), np_dot_vec(&c, &self.metallicity_models), np_dot_vec(&cn, &ma), np_dot_vec(&cn, &mz)])
        }
    }

    /// `to_observed(wavelength, sigma_inst, sigma, redshift, coeffs)`.
    pub fn to_observed(&mut self, wavelength: &[f64], sigma_inst: Option<f64>, sigma: f64, redshift: f64, coeffs: Option<&[f64]>)
                       -> Result<(), SspError> {
        let idx: Vec<usize> = match coeffs {
            None => (0..self.n_models).collect(),
            Some(c) => (0..c.len()).filter(|&i| c[i] > 0.0).collect(),
        };
        let mut obs = Vec::with_capacity(idx.len());
        for &i in &idx {
            if i >= self.n_models {
                return Err(SspError::Index(format!("index {i} is out of bounds for axis 0 with size {}", self.n_models)));
            }
            obs.push(shift_convolve_in(wavelength, &self.wavelength, self.row(i), redshift, sigma, sigma_inst).map_err(SspError::Value)?);
        }
        let first = obs.first().ok_or_else(|| SspError::Index("index 0 is out of bounds for axis 0 with size 0".into()))?;
        self.msk_wavelength_obsframe = wavelength.iter().zip(first).filter(|p| *p.1 > 0.0).map(|p| *p.0).collect();
        self.flux_models_obsframe = obs;
        Ok(())
    }

    /// `apply_dust_to_flux_models_obsframe(wavelength_rest_frame, AV, R_V, extlaw)`.
    pub fn apply_dust_to_flux_models_obsframe(&mut self, wl_rest: &[f64], av: f64, r_v: Option<f64>, extlaw: Option<&str>) -> Result<(), SspError> {
        let flat: Vec<f64> = self.flux_models_obsframe.concat();
        self.flux_models_obsframe_dust = spec_apply_dust(wl_rest, &flat, av, r_v, extlaw).map_err(SspError::Value)?;
        Ok(())
    }

    /// `apply_dust_to_flux_models(wavelength_rest_frame, AV, R_V, extlaw)` (float32 templates promoted exactly).
    pub fn apply_dust_to_flux_models(&mut self, wl_rest: &[f64], av: f64, r_v: Option<f64>, extlaw: Option<&str>) -> Result<(), SspError> {
        let flat: Vec<f64> = match &self.flux_models {
            Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Pixels::F64(v) => v.clone(),
            _ => unreachable!("checked in new"),
        };
        self.flux_models_dust = spec_apply_dust(wl_rest, &flat, av, r_v, extlaw).map_err(SspError::Value)?;
        Ok(())
    }

    /// `get_model_from_coeffs(coeffs, wavelength, sigma, redshift, AV, sigma_inst, R_V, extlaw, return_tZ)`. The tZ
    /// moments are returned when `return_tz` and the coefficients are not all zero (as in the reference).
    #[allow(clippy::too_many_arguments)]
    pub fn get_model_from_coeffs(&mut self, coeffs: &[f64], wavelength: &[f64], sigma: f64, redshift: f64, av: f64,
                                 sigma_inst: Option<f64>, r_v: Option<f64>, extlaw: Option<&str>, return_tz: bool)
                                 -> Result<(Vec<f64>, Option<[f64; 4]>), SspError> {
        let c: Vec<f64> = coeffs.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect();
        if c.iter().all(|&x| x == 0.0) {
            return Ok((vec![0.0; wavelength.len()], None));
        }
        self.to_observed(wavelength, sigma_inst, sigma, redshift, Some(&c))?;
        let zf = 1.0 + redshift;
        let rest: Vec<f64> = wavelength.iter().map(|w| w / zf).collect();
        self.apply_dust_to_flux_models_obsframe(&rest, av, r_v, extlaw)?;
        let pos: Vec<f64> = c.iter().copied().filter(|&x| x > 0.0).collect();
        let model = np_dot_vec_mat(&pos, &self.flux_models_obsframe_dust, pos.len(), wavelength.len());
        let tz = if return_tz { self.get_tz_from_coeffs(&c, false) } else { None };
        Ok((model, tz))
    }
}
