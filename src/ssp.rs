//! pyFIT3D `modelling/stellar.py` (LVM-DAP 2.1.6): stellar population synthesis (`SSPModels`, `StPopSynt`)
//! and its module-level helpers.
use crate::fit3d_gas::calc_chi_sq;
use crate::wls::{wls_invmat, Error as WlsError};

/// `WLS_invmat(y, A[rows], dy)` where the row selection may be empty: NumPy then inverts a (0, 0) matrix
/// and `A.T.dot(p)` gives an all-zero model (no coefficients).
fn wls_rows(flux: &[f64], models: &[Vec<f64>], rows: &[usize], weights: &[f64]) -> Result<(Vec<f64>, Vec<f64>), WlsError> {
    if rows.is_empty() {
        return Ok((vec![0.0; flux.len()], vec![]));
    }
    let a: Vec<f64> = rows.iter().flat_map(|&i| models[i].iter().copied()).collect();
    let f = wls_invmat(flux, &a, Some(weights))?;
    Ok((f.model, f.coeffs))
}

/// `1 / eflux**2`.
fn inv_var(eflux: &[f64]) -> Vec<f64> {
    eflux.iter().map(|e| 1.0 / (e * e)).collect()
}

/// `_fit_WLS_invmat_default(flux, eflux, flux_models, verbose, full_verbose=False)` -> (coeffs, chi_sq, model).
/// `_fit_WLS_invmat` forwards to it. The `full_verbose` prints (NumPy array formatting) are not ported.
pub fn fit_wls_invmat_default(flux: &[f64], eflux: &[f64], flux_models: &[Vec<f64>]) -> Result<(Vec<f64>, f64, Vec<f64>), WlsError> { let _prof = crate::prof::scope("ssp::fit_wls_invmat_default");
    let n_models = flux_models.len();
    let mut select: Vec<bool> = vec![true; n_models];
    let weights = inv_var(eflux);
    loop {
        let mut coeffs_now = vec![0.0; n_models];
        let rows: Vec<usize> = (0..n_models).filter(|&i| select[i]).collect();
        let (model_now, c) = wls_rows(flux, flux_models, &rows, &weights)?;
        for (k, &i) in rows.iter().enumerate() { coeffs_now[i] = c[k]; }
        let n_neg = coeffs_now.iter().filter(|&&c| c < 0.0).count();
        select = coeffs_now.iter().map(|&c| c > 0.0).collect();
        if n_neg == 0 {
            let (chi_sq, _) = calc_chi_sq(flux, &model_now, eflux, n_models as i64 + 1);
            return Ok((coeffs_now, chi_sq, model_now));
        }
    }
}

/// `_fit_WLS_invmat_alternative(flux, eflux, flux_models, verbose, full_verbose=False)` -> (coeffs, chi_sq, model).
pub fn fit_wls_invmat_alternative(flux: &[f64], eflux: &[f64], flux_models: &[Vec<f64>]) -> Result<(Vec<f64>, f64, Vec<f64>), WlsError> { let _prof = crate::prof::scope("ssp::fit_wls_invmat_alternative");
    let n_models = flux_models.len();
    let weights = inv_var(eflux);
    let all: Vec<usize> = (0..n_models).collect();
    let (mut model_now, mut coeffs) = wls_rows(flux, flux_models, &all, &weights)?;
    let mut n_new = coeffs.iter().filter(|&&c| c > 0.0).count();
    let mut n_neg = coeffs.len() - n_new;
    if n_new > 0 {
        while n_neg > 0 {
            let mut rows = Vec::with_capacity(n_new);
            for i in 0..coeffs.len() {
                if coeffs[i] > 0.0 { rows.push(i); } else { coeffs[i] = 0.0; }
            }
            let (m, cnow) = wls_rows(flux, flux_models, &rows, &weights)?;
            model_now = m;
            // the reference never increments `ic` here: every surviving coefficient takes coeffs_now[0]
            let ic = 0;
            n_neg = 0;
            n_new = 0;
            for i in 0..coeffs.len() {
                if coeffs[i] > 0.0 {
                    let v = cnow[ic];
                    if v > 0.0 { coeffs[i] = v; n_new += 1; } else { coeffs[i] = 0.0; n_neg += 1; }
                }
            }
            if n_new == 0 { n_neg = 0; }
        }
    }
    let (chi_sq, _) = calc_chi_sq(flux, &model_now, eflux, n_models as i64 + 1);
    Ok((coeffs, chi_sq, model_now))
}

use crate::npcompat::{ddot_haswell, dgemv_n_haswell, np_sum};
use crate::pyfit3d_stats::{shift_convolve_in, spec_apply_dust, FluxIn};
use crate::pyfits::{bintable_columns, read_hdus_raw, Column, Header, Pixels, Value};

/// NumPy `np.dot(v, A)` for a float64 vector `v` (length k) and a C-contiguous float64 matrix `A` (k, n),
/// following `cblas_matrixproduct`: k == 1 is the scalar path (`cblas_daxpy` into zeros, so -0.0 -> +0.0,
/// or a direct product when n == 1); n == 1 is a vector dot (`0.0 + ddot`); otherwise `dgemv` RowMajor/Trans,
/// i.e. OpenBLAS `dgemv_n` on the row-major memory.
pub fn np_dot_vec_mat(v: &[f64], a: &[f64], k: usize, n: usize) -> Vec<f64> { let _prof = crate::prof::scope("ssp::np_dot_vec_mat");
    assert_eq!(v.len(), k);
    assert_eq!(a.len(), k * n);
    if k == 1 {
        if n == 1 { return vec![v[0] * a[0]]; }
        return a.iter().map(|x| 0.0 + v[0] * x).collect();
    }
    if n == 1 { return vec![0.0 + ddot_haswell(v, a)]; }
    dgemv_n_haswell(a, n, k, v)
}

/// NumPy `np.dot(x, y)` for two float64 vectors: `0.0 + ddot`, or the scalar product for length 1.
pub fn np_dot_vec(x: &[f64], y: &[f64]) -> f64 { let _prof = crate::prof::scope("ssp::np_dot_vec");
    assert_eq!(x.len(), y.len());
    if x.len() == 1 { return x[0] * y[0]; }
    0.0 + ddot_haswell(x, y)
}

#[derive(Debug)]
pub enum ModelsError { Fits(String), Key(String), Index, Value(String) }

/// `lvmdap.modelling.ingredients.StellarModels`: an RSP template library (primary image + parameter table).
#[derive(Clone, Debug)]
pub struct StellarModels {
    pub header: Header,
    /// float32 or float64 rows, as `np.array(rsp[0].data)` keeps them.
    pub flux_models: Pixels,
    pub n_wave: usize,
    pub n_models: usize,
    pub wavenorm: Value,
    pub wavelength: Vec<f64>,
    /// Parameter columns widened to float64 (every later use promotes them exactly).
    pub teff_models: Vec<f64>,
    pub logg_models: Vec<f64>,
    pub meta_models: Vec<f64>,
    pub alph_models: Vec<f64>,
    /// `1 / FNORM` (or `1 / NORM`) evaluated in the column dtype, then widened.
    pub mass_to_light: Vec<f64>,
    /// The normalisation column (hence `mass_to_light`) is float32.
    pub mass_to_light_f32: bool,
    pub flux_models_obsframe: Vec<Vec<f64>>,
    pub msk_wavelength_obsframe: Vec<f64>,
    pub flux_models_obsframe_dust: Vec<f64>,
}

fn num(h: &Header, k: &str) -> Result<f64, ModelsError> {
    match h.get(k) {
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as f64),
        Some(Value::Float(v) | Value::NpFloat(v)) => Ok(*v),
        Some(_) => Err(ModelsError::Value(format!("{k} is not numeric"))),
        None => Err(ModelsError::Key(format!("KeyError: \"Keyword '{k}' not found.\""))),
    }
}

fn col_f64(c: &Column) -> Vec<f64> {
    match c {
        Column::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Column::F64(v) => v.clone(),
        Column::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I32(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Column::U8(v) => v.iter().map(|&x| x as f64).collect(),
        Column::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
    }
}

impl StellarModels {
    /// Placeholder before the library is loaded (never used for computation).
    pub fn empty() -> Self {
        Self { header: Header::default(), flux_models: Pixels::F64(vec![]), n_wave: 0, n_models: 0, wavenorm: Value::Int(0),
               wavelength: vec![], teff_models: vec![], logg_models: vec![], meta_models: vec![], alph_models: vec![],
               mass_to_light: vec![], mass_to_light_f32: false, flux_models_obsframe: vec![], msk_wavelength_obsframe: vec![], flux_models_obsframe_dust: vec![] }
    }

    pub fn new(filename: &std::path::Path) -> Result<Self, ModelsError> {
        let hdus = read_hdus_raw(filename).map_err(|e| ModelsError::Fits(format!("{e:?}")))?;
        let (header, raw0) = hdus.first().cloned().ok_or(ModelsError::Index)?;
        let n_wave = num(&header, "NAXIS1")? as usize;
        let n_models = num(&header, "NAXIS2")? as usize;
        let bitpix = num(&header, "BITPIX")? as i64;
        if header.contains("BZERO") || header.contains("BSCALE") {
            return Err(ModelsError::Fits("scaled template data not supported".into()));
        }
        let nb = n_wave * n_models * (bitpix.unsigned_abs() as usize / 8);
        let flux_models = Pixels::from_be_bytes(bitpix, raw0.get(..nb).ok_or(ModelsError::Fits("truncated".into()))?)
            .map_err(|e| ModelsError::Fits(format!("{e:?}")))?;
        let (h1, raw1) = hdus.get(1).cloned().ok_or(ModelsError::Index)?;
        let cols = bintable_columns(&h1, &raw1).map_err(|e| ModelsError::Fits(format!("{e:?}")))?;
        let find = |name: &str| cols.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, c)| c);
        let need = |name: &str| find(name).map(col_f64).ok_or(ModelsError::Key(format!("KeyError: \"Key '{name}' does not exist.\"")));
        let wavenorm = header.get("WAVENORM").cloned().ok_or(ModelsError::Key("KeyError: \"Keyword 'WAVENORM' not found.\"".into()))?;
        let (crval, cdelt, crpix) = (num(&header, "CRVAL1")?, num(&header, "CDELT1")?, num(&header, "CRPIX1")?);
        let wavelength = (0..n_wave).map(|i| crval + cdelt * ((i as f64 + 1.0) - crpix)).collect();
        let (teff_models, logg_models, meta_models, alph_models) = (need("TEFF")?, need("LOGG")?, need("MET")?, need("ALPHAM")?);
        let norm = find("FNORM").or_else(|| find("NORM")).ok_or(ModelsError::Key("KeyError: \"Key 'NORM' does not exist.\"".into()))?;
        let mass_to_light_f32 = matches!(norm, Column::F32(_));
        let mass_to_light = match norm {
            Column::F32(v) => v.iter().map(|&x| (1.0f32 / x) as f64).collect(),
            Column::F64(v) => v.iter().map(|&x| 1.0 / x).collect(),
            other => col_f64(other).iter().map(|&x| 1.0 / x).collect(), // true division of integers
        };
        Ok(Self { header, flux_models, n_wave, n_models, wavenorm, wavelength, teff_models, logg_models, meta_models,
                  alph_models, mass_to_light, mass_to_light_f32, flux_models_obsframe: vec![], msk_wavelength_obsframe: vec![],
                  flux_models_obsframe_dust: vec![] })
    }

    fn row(&self, i: usize) -> FluxIn<'_> {
        let (a, b) = (i * self.n_wave, (i + 1) * self.n_wave);
        match &self.flux_models {
            Pixels::F32(v) => FluxIn::F32(&v[a..b]),
            Pixels::F64(v) => FluxIn::F64(&v[a..b]),
            _ => panic!("integer template data"),
        }
    }

    /// `ssp = deepcopy(models); ssp.wavelength = wavelength[mask]; ssp.flux_models = (flux_models.T[mask]).T;
    /// ssp.n_wave = len(ssp.wavelength)` (the template dtype is kept).
    pub fn restrict_wave(&self, mask: &[bool]) -> Self {
        let mut out = self.clone();
        let keep: Vec<usize> = (0..self.n_wave).filter(|&i| mask[i]).collect();
        out.wavelength = keep.iter().map(|&i| self.wavelength[i]).collect();
        out.flux_models = match &self.flux_models {
            Pixels::F32(v) => Pixels::F32((0..self.n_models).flat_map(|r| keep.iter().map(move |&i| v[r * self.n_wave + i])).collect()),
            Pixels::F64(v) => Pixels::F64((0..self.n_models).flat_map(|r| keep.iter().map(move |&i| v[r * self.n_wave + i])).collect()),
            _ => panic!("integer template data"),
        };
        out.n_wave = keep.len();
        out
    }

    /// `get_wavelength(mask)`.
    pub fn get_wavelength(&self, mask: Option<&[bool]>) -> Vec<f64> {
        match mask { None => self.wavelength.clone(), Some(m) => self.wavelength.iter().zip(m).filter(|p| *p.1).map(|p| *p.0).collect() }
    }

    /// `moments_from_coeffs(coeffs)`: `None` for the all-zero case (the reference returns eight int zeros).
    pub fn moments_from_coeffs(&self, coeffs: &[f64]) -> Option<[f64; 8]> {
        let c: Vec<f64> = coeffs.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect();
        if c.iter().all(|&x| x == 0.0) { return None; }
        let s = np_sum(&c);
        let cn: Vec<f64> = c.iter().map(|x| x / s).collect();
        let d = np_dot_vec(&c, &self.mass_to_light);
        let cm: Vec<f64> = c.iter().map(|x| x / d).collect();
        let cmm: Vec<f64> = cm.iter().zip(&self.mass_to_light).map(|(a, b)| a * b).collect();
        Some([np_dot_vec(&cn, &self.teff_models), np_dot_vec(&cn, &self.logg_models), np_dot_vec(&cn, &self.meta_models),
              np_dot_vec(&cn, &self.alph_models), np_dot_vec(&cmm, &self.teff_models), np_dot_vec(&cmm, &self.logg_models),
              np_dot_vec(&cmm, &self.meta_models), np_dot_vec(&cmm, &self.alph_models)])
    }

    /// `to_observed(wavelength, sigma_inst, sigma, redshift, coeffs)`.
    pub fn to_observed(&mut self, wavelength: &[f64], sigma_inst: Option<f64>, sigma: f64, redshift: f64,
                       coeffs: Option<&[f64]>) -> Result<(), ModelsError> { let _prof = crate::prof::scope("ssp::to_observed");
        if crate::prof::on() {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            use std::hash::{Hash, Hasher};
            (redshift.to_bits(), sigma.to_bits(), sigma_inst.map(f64::to_bits), self.n_models, self.n_wave).hash(&mut h);
            for w in wavelength { w.to_bits().hash(&mut h); }
            for w in &self.wavelength { w.to_bits().hash(&mut h); }
            if let Some(c) = coeffs { for x in c { (*x > 0.0).hash(&mut h); } }
            crate::prof::key_seen("to_observed", h.finish());
        }
        let idx: Vec<usize> = match coeffs { None => (0..self.n_models).collect(),
                                             Some(c) => (0..c.len()).filter(|&i| c[i] > 0.0).collect() };
        let mut obs = Vec::with_capacity(idx.len());
        let slot = obs_cache_slot(wavelength, &self.wavelength, &self.flux_models, redshift, sigma, sigma_inst);
        for &i in &idx {
            if i >= self.n_models { return Err(ModelsError::Index); }
            if let Some(v) = OBS_CACHE.with(|c| c.borrow()[slot].rows.get(&i).cloned()) { obs.push(v); continue; }
            let v = shift_convolve_in(wavelength, &self.wavelength, self.row(i), redshift, sigma, sigma_inst).map_err(ModelsError::Value)?;
            OBS_CACHE.with(|c| c.borrow_mut()[slot].rows.insert(i, v.clone()));
            obs.push(v);
        }
        let first = obs.first().ok_or(ModelsError::Index)?; // flux_models_obsframe[0] on an empty array
        self.msk_wavelength_obsframe = wavelength.iter().zip(first).filter(|p| *p.1 > 0.0).map(|p| *p.0).collect();
        self.flux_models_obsframe = obs;
        Ok(())
    }

    /// `apply_dust_to_flux_models_obsframe(wavelength_rest_frame, AV, R_V, extlaw)`.
    pub fn apply_dust_to_flux_models_obsframe(&mut self, wl_rest: &[f64], av: f64, r_v: Option<f64>, extlaw: Option<&str>)
                                              -> Result<(), ModelsError> { let _prof = crate::prof::scope("ssp::apply_dust_to_flux_models_obsframe");
        let flat: Vec<f64> = self.flux_models_obsframe.concat();
        self.flux_models_obsframe_dust = spec_apply_dust(wl_rest, &flat, av, r_v, extlaw).map_err(ModelsError::Value)?;
        Ok(())
    }

    /// `apply_dust_to_flux_models(wavelength_rest_frame, AV, R_V, extlaw)`: float32 templates are promoted exactly.
    pub fn apply_dust_to_flux_models(&self, wl_rest: &[f64], av: f64, r_v: Option<f64>, extlaw: Option<&str>)
                                     -> Result<Vec<f64>, ModelsError> { let _prof = crate::prof::scope("ssp::apply_dust_to_flux_models");
        let flat: Vec<f64> = match &self.flux_models {
            Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Pixels::F64(v) => v.clone(),
            _ => return Err(ModelsError::Value("integer template data".into())),
        };
        spec_apply_dust(wl_rest, &flat, av, r_v, extlaw).map_err(ModelsError::Value)
    }

    /// `get_model_from_coeffs(coeffs, wavelength, sigma, redshift, AV, sigma_inst, R_V, extlaw, return_tZ)`.
    #[allow(clippy::too_many_arguments)]
    pub fn get_model_from_coeffs(&mut self, coeffs: &[f64], wavelength: &[f64], sigma: f64, redshift: f64, av: f64,
                                 sigma_inst: Option<f64>, r_v: Option<f64>, extlaw: Option<&str>)
                                 -> Result<(Vec<f64>, Option<[f64; 8]>), ModelsError> { let _prof = crate::prof::scope("ssp::get_model_from_coeffs");
        let c: Vec<f64> = coeffs.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect();
        let model = if c.iter().all(|&x| x == 0.0) {
            vec![0.0; wavelength.len()]
        } else {
            self.to_observed(wavelength, sigma_inst, sigma, redshift, Some(&c))?;
            let zf = 1.0 + redshift;
            let rest: Vec<f64> = wavelength.iter().map(|w| w / zf).collect();
            self.apply_dust_to_flux_models_obsframe(&rest, av, r_v, extlaw)?;
            let pos: Vec<f64> = c.iter().copied().filter(|&x| x > 0.0).collect();
            np_dot_vec_mat(&pos, &self.flux_models_obsframe_dust, pos.len(), wavelength.len())
        };
        // Every caller discards the moments (`return_tZ=False`). A pyFIT3D SSPModels library viewed as StellarModels
        // (`stpopsynt::stellar_models_from_ssp`) has no RSP parameter columns, so none are computed for it.
        let tz = if self.teff_models.len() == c.len() { self.moments_from_coeffs(&c) } else { None };
        Ok((model, tz))
    }
}

/// Broadened templates already computed on this thread: `shift_convolve` is a pure function of the observed
/// wavelengths, the template wavelengths and fluxes, the redshift, sigma and sigma_inst, so a template row broadened
/// again with bitwise-identical inputs is reused (the reference recomputes it; the values are the same). Each entry
/// keeps a bitwise copy of its inputs; anything that differs in a single bit is a new entry.
struct ObsEntry { wl: Vec<u64>, model_wl: Vec<u64>, flux: Vec<u64>, z: u64, s: u64, si: Option<u64>, rows: std::collections::HashMap<usize, Vec<f64>> }

const OBS_CACHE_ENTRIES: usize = 3;

thread_local! {
    static OBS_CACHE: std::cell::RefCell<Vec<ObsEntry>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn flux_bits(p: &Pixels) -> Vec<u64> {
    match p {
        Pixels::F32(v) => v.iter().map(|x| x.to_bits() as u64 | 1 << 40).collect(),
        Pixels::F64(v) => v.iter().map(|x| x.to_bits()).collect(),
        _ => Vec::new(),
    }
}

/// Index of the cache entry for these inputs (created, evicting the oldest, when none matches).
fn obs_cache_slot(wl: &[f64], model_wl: &[f64], flux: &Pixels, z: f64, s: f64, si: Option<f64>) -> usize {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let same_flux = |e: &ObsEntry| match flux {
        Pixels::F32(v) => e.flux.len() == v.len() && e.flux.iter().zip(v).all(|(a, b)| *a == (b.to_bits() as u64 | 1 << 40)),
        Pixels::F64(v) => e.flux.len() == v.len() && e.flux.iter().zip(v).all(|(a, b)| *a == b.to_bits()),
        _ => false,
    };
    OBS_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        let hit = c.iter().position(|e| e.z == z.to_bits() && e.s == s.to_bits() && e.si == si.map(f64::to_bits)
            && e.wl.len() == wl.len() && e.wl.iter().zip(wl).all(|(a, b)| *a == b.to_bits())
            && e.model_wl.len() == model_wl.len() && e.model_wl.iter().zip(model_wl).all(|(a, b)| *a == b.to_bits())
            && same_flux(e));
        if let Some(k) = hit {
            let e = c.remove(k);
            c.push(e);
        } else {
            if c.len() >= OBS_CACHE_ENTRIES { c.remove(0); }
            c.push(ObsEntry { wl: bits(wl), model_wl: bits(model_wl), flux: flux_bits(flux), z: z.to_bits(), s: s.to_bits(),
                              si: si.map(f64::to_bits), rows: std::collections::HashMap::new() });
        }
        c.len() - 1
    })
}
