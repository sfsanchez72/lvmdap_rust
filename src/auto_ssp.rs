//! pyFIT3D `common/auto_ssp_tools.py`: `ConfigAutoSSP` and the auto-SSP drivers.
use crate::emission_model::EmissionModels;
use crate::gas_output::{py_eval_num, PyNum};
use std::path::{Path, PathBuf};

/// One emission-line system line of an auto-SSP config file.
#[derive(Clone, Debug, PartialEq)]
pub struct SspSystem {
    pub start_w: PyNum,
    pub end_w: PyNum,
    /// `None` when the named file does not exist (the reference replaces it).
    pub mask_file: Option<String>,
    pub config_file: String,
    pub npoly: PyNum,
    pub mask_poly: String,
    pub nmin: PyNum,
    pub nmax: PyNum,
}

#[derive(Debug)]
pub enum AutoSspError { Io(String), Eval(String), Index, Config(String), Attribute(String) }

/// `ConfigAutoSSP(config_file, redshift_set, sigma_set, AV_set, ..., verbose, lvmdap_dir=...)`.
/// Header values are `eval`ed numbers and stay int or float as written; a value missing from a short
/// header line is `None` (the reference simply never sets the attribute).
#[derive(Clone, Debug)]
pub struct ConfigAutoSsp {
    pub filename: PathBuf,
    /// redshift, delta_redshift, min_redshift, max_redshift, DV, RV, DS, RS, MIN_W, MAX_W,
    /// sigma, delta_sigma, min_sigma, max_sigma, AV, delta_AV, min_AV, max_AV (in this order).
    pub keys: [Option<PyNum>; 18],
    pub n_systems: PyNum,
    pub systems: Vec<SspSystem>,
    pub systems_config: Vec<EmissionModels>,
    pub start_w: PyNum,
    pub end_w: PyNum,
    pub min_delta_chi_sq: PyNum,
    pub max_n_iter: PyNum,
    pub cut_median_flux: PyNum,
    pub abs_min: f64,
    pub start_w_peak: PyNum,
    pub end_w_peak: PyNum,
    pub wave_norm: Option<PyNum>,
    pub w_wave_norm: Option<PyNum>,
    pub new_ssp_file: Option<String>,
}

pub const CONFIG_KEYS: [&str; 18] = ["redshift", "delta_redshift", "min_redshift", "max_redshift", "DV", "RV", "DS", "RS",
                                      "MIN_W", "MAX_W", "sigma", "delta_sigma", "min_sigma", "max_sigma", "AV", "delta_AV",
                                      "min_AV", "max_AV"];

/// The `redshift_set` / `sigma_set` / `AV_set` overrides: `self.x = self.x if set[j] is None else set[j]`.
fn apply_sets(keys: &mut [Option<PyNum>; 18], sets: &[Option<[Option<PyNum>; 4]>; 3], cls: &str) -> Result<(), AutoSspError> {
    for (g, set) in sets.iter().enumerate() {
        if let Some(set) = set {
            let base = [0, 10, 14][g];
            for j in 0..4 {
                match set[j] {
                    Some(v) => keys[base + j] = Some(v),
                    // `self.x if set[j] is None`: the attribute must exist
                    None if keys[base + j].is_none() => return Err(AutoSspError::Attribute(format!(
                        "AttributeError: '{cls}' object has no attribute '{}'", CONFIG_KEYS[base + j]))),
                    None => {}
                }
            }
        }
    }
    Ok(())
}

fn ev(t: &str) -> Result<PyNum, AutoSspError> { py_eval_num(t).map_err(|e| AutoSspError::Eval(format!("{e:?}"))) }

fn lt(a: PyNum, b: PyNum) -> bool {
    match (a, b) { (PyNum::Int(x), PyNum::Int(y)) => x < y, _ => a.f() < b.f() }
}

impl ConfigAutoSsp {
    /// `sets[i]` overrides the redshift (0), sigma (1) and AV (2) groups element-wise when given.
    pub fn new(config_file: &Path, sets: [Option<[Option<PyNum>; 4]>; 3], verbose: bool, lvmdap_dir: Option<&str>)
               -> Result<Self, AutoSspError> {
        Self::read_file(config_file, Some((&sets, "ConfigAutoSSP")), verbose, lvmdap_dir)
    }

    /// The `with open(self.filename)` block. `early_sets` applies the `*_set` overrides after the `n_systems`
    /// line, where pyFIT3D does it; `ConfigRSP` passes `None` and applies them after the file.
    fn read_file(config_file: &Path, early_sets: Option<(&[Option<[Option<PyNum>; 4]>; 3], &str)>, verbose: bool,
                 lvmdap_dir: Option<&str>) -> Result<Self, AutoSspError> {
        let raw = std::fs::read(config_file).map_err(|e| AutoSspError::Io(e.to_string()))?;
        let text = String::from_utf8(raw).map_err(|_| AutoSspError::Io("UnicodeDecodeError".into()))?;
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        let mut lines = text.split_inclusive('\n');
        let mut rd = || lines.next().unwrap_or("");
        let mut keys: [Option<PyNum>; 18] = [None; 18];
        for (range, line) in [(0..10, rd()), (10..14, rd()), (14..18, rd())] {
            for (k, tok) in range.zip(line.split_whitespace()) { keys[k] = Some(ev(tok)?); }
        }
        let n_line = rd();
        let n_systems = ev(n_line.trim())?;
        if let Some((sets, cls)) = early_sets { apply_sets(&mut keys, sets, cls)?; }
        let (mut start_w, mut end_w) = (PyNum::Float(1e12), PyNum::Float(-1e12));
        let mut systems = Vec::new();
        let mut systems_config = Vec::new();
        let ns = match n_systems { PyNum::Int(i) => i, PyNum::Float(_) => return Err(AutoSspError::Eval("TypeError: 'float' object cannot be interpreted as an integer".into())) };
        for _ in 0..ns.max(0) {
            let l: Vec<&str> = rd().split_whitespace().collect();
            let get = |i: usize| l.get(i).copied().ok_or(AutoSspError::Index);
            let fix = |s: &str| -> String {
                match lvmdap_dir { Some(d) if !d.is_empty() && s.starts_with("../") => format!("{d}{}", &s[2..]), _ => s.to_string() }
            };
            let sw = ev(get(0)?)?;
            let ew = ev(get(1)?)?;
            let mask_file = get(2)?.to_string();
            let config = get(3)?.to_string();
            let npoly = ev(get(4)?)?;
            let mask_poly = get(5)?.to_string();
            let nmin = ev(get(6)?)?;
            let nmax = ev(get(7)?)?;
            let (mask_file, config, mask_poly) = (fix(&mask_file), fix(&config), fix(&mask_poly));
            if lt(sw, start_w) { start_w = sw; }
            if lt(end_w, ew) { end_w = ew; }
            let mask_file = if Path::new(&mask_file).is_file() { Some(mask_file) } else { None };
            systems_config.push(EmissionModels::new(Some(Path::new(&config)), 0.5, 0.1, verbose)
                .map_err(|e| AutoSspError::Config(format!("{e:?}")))?);
            systems.push(SspSystem { start_w: sw, end_w: ew, mask_file, config_file: config, npoly, mask_poly, nmin, nmax });
        }
        let l: Vec<&str> = rd().split_whitespace().collect();
        let g = |i: usize| l.get(i).copied().ok_or(AutoSspError::Index);
        let (min_delta_chi_sq, max_n_iter, cut_median_flux) = (ev(g(0)?)?, ev(g(1)?)?, ev(g(2)?)?);
        let abs_min = 0.5 * cut_median_flux.f();
        let l: Vec<&str> = rd().split_whitespace().collect();
        let g = |i: usize| l.get(i).copied().ok_or(AutoSspError::Index);
        let (start_w_peak, end_w_peak) = (ev(g(0)?)?, ev(g(1)?)?);
        let (mut wave_norm, mut w_wave_norm, mut new_ssp_file) = (None, None, None);
        if let Some(line) = lines.next() {
            let l: Vec<&str> = line.split_whitespace().collect();
            if !l.is_empty() {
                wave_norm = Some(ev(l[0])?);
                w_wave_norm = Some(ev(l.get(1).ok_or(AutoSspError::Index)?)?);
                new_ssp_file = Some(l.get(2).ok_or(AutoSspError::Index)?.to_string());
            }
        }
        if verbose { println!("{} Number of systems", match n_systems { PyNum::Int(i) => i.to_string(), PyNum::Float(x) => crate::npcompat::py_repr_f64(x) }); }
        Ok(Self { filename: config_file.to_path_buf(), keys, n_systems, systems, systems_config, start_w, end_w,
                  min_delta_chi_sq, max_n_iter, cut_median_flux, abs_min, start_w_peak, end_w_peak, wave_norm,
                  w_wave_norm, new_ssp_file })
    }

    pub fn get(&self, key: &str) -> Option<PyNum> {
        CONFIG_KEYS.iter().position(|k| *k == key).and_then(|i| self.keys[i])
    }
}

/// `lvmdap/config.py` `ConfigRSP(config_file, redshift_set, sigma_set, AV_set, ..., verbose, gas_fit, lvmdap_dir=)`.
/// - With `gas_fit`, the file is read as in `ConfigAutoSSP`, but without the early overrides; the
///   "Number of systems" line prints at the end of that block.
/// - Without `gas_fit`, nothing is read: no header attributes, `n_systems` 0, no systems, start/end 1e12/-1e12.
/// - The `*_set` overrides then follow. A `None` element needs the attribute, else
///   `AttributeError: 'ConfigRSP' object has no attribute ...`.
/// - Finally MIN_DELTA_CHI_SQ = 0.0001, MAX_N_ITER = 1, CUT_MEDIAN_FLUX = 0.0 and ABS_MIN = 0.0. The file
///   values are kept in `file_values` for the attributes that are not overwritten.
#[derive(Clone, Debug)]
pub struct ConfigRsp {
    pub keys: [Option<PyNum>; 18],
    pub n_systems: PyNum,
    pub systems: Vec<SspSystem>,
    pub systems_config: Vec<EmissionModels>,
    pub start_w: PyNum,
    pub end_w: PyNum,
    pub min_delta_chi_sq: PyNum,
    pub max_n_iter: PyNum,
    pub cut_median_flux: PyNum,
    pub abs_min: f64,
    pub start_w_peak: Option<PyNum>,
    pub end_w_peak: Option<PyNum>,
    pub wave_norm: Option<PyNum>,
    pub w_wave_norm: Option<PyNum>,
    pub new_ssp_file: Option<String>,
}

impl ConfigRsp {
    pub fn new(config_file: &Path, sets: [Option<[Option<PyNum>; 4]>; 3], verbose: bool, gas_fit: bool, lvmdap_dir: Option<&str>)
               -> Result<Self, AutoSspError> {
        let mut c = if gas_fit {
            let a = ConfigAutoSsp::read_file(config_file, None, verbose, lvmdap_dir)?;
            ConfigRsp { keys: a.keys, n_systems: a.n_systems, systems: a.systems, systems_config: a.systems_config, start_w: a.start_w,
                        end_w: a.end_w, min_delta_chi_sq: a.min_delta_chi_sq, max_n_iter: a.max_n_iter, cut_median_flux: a.cut_median_flux,
                        abs_min: a.abs_min, start_w_peak: Some(a.start_w_peak), end_w_peak: Some(a.end_w_peak), wave_norm: a.wave_norm,
                        w_wave_norm: a.w_wave_norm, new_ssp_file: a.new_ssp_file }
        } else {
            ConfigRsp { keys: [None; 18], n_systems: PyNum::Int(0), systems: vec![], systems_config: vec![], start_w: PyNum::Float(1e12),
                        end_w: PyNum::Float(-1e12), min_delta_chi_sq: PyNum::Float(0.0), max_n_iter: PyNum::Int(0),
                        cut_median_flux: PyNum::Float(0.0), abs_min: 0.0, start_w_peak: None, end_w_peak: None, wave_norm: None,
                        w_wave_norm: None, new_ssp_file: None }
        };
        apply_sets(&mut c.keys, &sets, "ConfigRSP")?;
        c.min_delta_chi_sq = PyNum::Float(0.0001);
        c.max_n_iter = PyNum::Int(1);
        c.cut_median_flux = PyNum::Float(0.0);
        c.abs_min = 0.5 * 0.0;
        Ok(c)
    }

    pub fn get(&self, key: &str) -> Option<PyNum> {
        CONFIG_KEYS.iter().position(|k| *k == key).and_then(|i| self.keys[i])
    }
}

/// A float image as `load_rss` returns it (dtype kept), with its NumPy shape.
#[derive(Clone, Debug, PartialEq)]
pub enum RssArray { F32(Vec<f32>, Vec<usize>), F64(Vec<f64>, Vec<usize>) }

/// `wl__w` of `load_rss`: int64 when CRVAL1 and CDELT1 are both ints.
#[derive(Clone, Debug, PartialEq)]
pub enum RssWave { Int(Vec<i64>), Float(Vec<f64>) }

fn rss_primary(path: &Path) -> Result<(crate::pyfits::Header, RssArray), String> {
    use crate::pyfits::Pixels;
    let hdus = crate::pyfits::read_hdus(path).map_err(|e| format!("{e:?}"))?;
    let h = hdus.into_iter().next().ok_or("IndexError: list index out of range")?;
    let img = h.data.ok_or("Unsupported: load_rss primary without data (None arithmetic)")?;
    let a = match img.pixels {
        Pixels::F32(v) => RssArray::F32(v, img.shape),
        Pixels::F64(v) => RssArray::F64(v, img.shape),
        _ => return Err("Unsupported: load_rss integer image data".into()),
    };
    Ok((h.header, a))
}

/// `modelling/auto_rsp_tools.load_rss(spec_file, error_file, output_seds)` -> (wl__w, spectra, errors).
/// - With `output_seds`, the spectrum is `data[0, :] - (data[2, :] - data[1, :])` in the image dtype.
/// - Non-finite error pixels are set to 1.
/// - Without an error file, the errors are `0.1*sqrt(abs(f))`; for float32 the Python 0.1 is a weak scalar,
///   so the product stays float32.
/// - `wl__w = [CRVAL1 + i*CDELT1 for i in range(NAXIS1)]`.
pub fn load_rss(spec_file: &Path, error_file: Option<&Path>, output_seds: bool) -> Result<(RssWave, RssArray, RssArray), String> {
    use crate::pyfits::Value;
    let (hdr, data) = rss_primary(spec_file)?;
    let seds = |shape: &[usize]| -> Result<(usize, usize), String> {
        match shape.len() {
            1 => Err("IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed".into()),
            2 => if shape[0] < 3 { Err(format!("IndexError: index 2 is out of bounds for axis 0 with size {}", shape[0])) } else { Ok((shape[0], shape[1])) },
            _ => Err("Unsupported: load_rss output_seds on a cube".into()),
        }
    };
    let spectra = if output_seds {
        match data {
            RssArray::F32(v, s) => { let (_, n) = seds(&s)?; RssArray::F32((0..n).map(|j| v[j] - (v[2 * n + j] - v[n + j])).collect(), vec![n]) }
            RssArray::F64(v, s) => { let (_, n) = seds(&s)?; RssArray::F64((0..n).map(|j| v[j] - (v[2 * n + j] - v[n + j])).collect(), vec![n]) }
        }
    } else { data };
    let errors = match error_file {
        Some(p) => match rss_primary(p)?.1 {
            RssArray::F32(v, s) => RssArray::F32(v.into_iter().map(|x| if x.is_finite() { x } else { 1.0 }).collect(), s),
            RssArray::F64(v, s) => RssArray::F64(v.into_iter().map(|x| if x.is_finite() { x } else { 1.0 }).collect(), s),
        },
        None => match &spectra {
            RssArray::F32(v, s) => RssArray::F32(v.iter().map(|x| 0.1f32 * x.abs().sqrt()).collect(), s.clone()),
            RssArray::F64(v, s) => RssArray::F64(v.iter().map(|x| 0.1 * x.abs().sqrt()).collect(), s.clone()),
        },
    };
    let key = |k: &str| hdr.get(k).cloned().ok_or_else(|| format!("KeyError: \"Keyword '{k}' not found.\""));
    let n = match key("NAXIS1")? { Value::Int(v) | Value::NpInt(v) => v.max(0) as usize, _ => return Err("Unsupported: NAXIS1 type".into()) };
    if n == 0 { return Ok((RssWave::Float(vec![]), spectra, errors)); }
    let (crval, cdelt) = (key("CRVAL1")?, key("CDELT1")?);
    let int = |v: &Value| match v { Value::Int(x) | Value::NpInt(x) => Some(*x), _ => None };
    let num = |v: &Value| v.as_f64().ok_or_else(|| "Unsupported: non-numeric CRVAL1/CDELT1".to_string());
    let wl = match (int(&crval), int(&cdelt)) {
        (Some(a), Some(b)) => RssWave::Int((0..n as i64).map(|i| a + i * b).collect()),
        (_, Some(b)) => { let a = num(&crval)?; RssWave::Float((0..n as i64).map(|i| a + (i * b) as f64).collect()) }
        _ => { let (a, b) = (num(&crval)?, num(&cdelt)?); RssWave::Float((0..n).map(|i| a + i as f64 * b).collect()) }
    };
    Ok((wl, spectra, errors))
}

/// `auto_ssp_tools.dump_rss_output(out_file_fit, wavelength, model_spectra)` (pyFIT3D and the identical
/// `modelling/auto_rsp_tools` copy).
/// - Writes `model_spectra` to `out_file_fit` (".gz" appended unless present) with `array_to_fits(overwrite=True)`.
/// - Then `write_img_header` adds CRPIX1=1, CRVAL1, CDELT1 (`np.float64` scalars when `wavelength` is an
///   ndarray, else Python floats), NAME0..NAME5, FILENAME and COMMENT "OUTPUT <basename(argv[0])> FITS".
/// - `now1` and `now2` are the `time.time()` values of the two `array_to_fits` calls.
#[allow(clippy::too_many_arguments)]
pub fn dump_rss_output(out_file_fit: &str, wavelength: &[f64], wavelength_is_ndarray: bool, model: &crate::pyfits::Image,
                       argv0: &str, version: &str, now1: f64, now2: f64) -> Result<String, String> {
    use crate::pyfits::{array_to_fits, write_img_header, HeaderArg, Value};
    let fits_name = if out_file_fit.ends_with(".gz") { out_file_fit.to_string() } else { format!("{out_file_fit}.gz") };
    if wavelength.is_empty() { return Err("IndexError: index 0 is out of bounds for axis 0 with size 0".into()); }
    let w0 = wavelength[0];
    if wavelength.len() < 2 { return Err("IndexError: index 1 is out of bounds for axis 0 with size 1".into()); }
    let dw = wavelength[1] - wavelength[0];
    let fl = |x: f64| if wavelength_is_ndarray { Value::NpFloat(x) } else { Value::Float(x) };
    let base = argv0.rsplit('/').next().unwrap_or(argv0);
    let keys = ["CRPIX1", "CRVAL1", "CDELT1", "NAME0", "NAME1", "NAME2", "NAME3", "NAME4", "NAME5", "FILENAME", "COMMENT"];
    let vals: Vec<Option<Value>> = vec![Some(Value::Int(1)), Some(fl(w0)), Some(fl(dw)), Some(Value::Str("org_spec".into())),
        Some(Value::Str("model_spec".into())), Some(Value::Str("mod_joint_spec".into())), Some(Value::Str("gas_spec".into())),
        Some(Value::Str("res_joint_spec".into())), Some(Value::Str("no_gas_spec".into())), Some(Value::Str(fits_name.clone())),
        Some(Value::Str(format!("OUTPUT {base} FITS")))];
    let p = Path::new(&fits_name);
    array_to_fits(p, model, false, HeaderArg::None, true, true, version, now1).map_err(|e| format!("{e:?}"))?;
    write_img_header(p, &keys, &vals, &[], None, version, now2).map_err(|e| format!("{e:?}"))?;
    Ok(fits_name)
}
