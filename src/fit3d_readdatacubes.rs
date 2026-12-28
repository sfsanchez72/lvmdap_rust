//! pyFIT3D `tools.ReadDatacubes` (non-plotting members): construction, file checks, the packed-cube readers, the
//! central spaxel, ellipse parameters, pixel distances and the half-light radius. The `_plot_*` / `plot_maps`
//! members are matplotlib output and follow the open GUI/plot policy.
//!
//! Representation notes:
//! - `get_central_spaxel` returns length-1 int arrays from `np.where` when the maximum is unique, and plain ints when it
//!   is tied (first in C order). Here x0/y0 are stored as f64, which is exact for pixel indices. `x0_is_array` records
//!   the Python type.
//! - Distances, ellipse moments and the HLR use the same operation order as the pinned Python.
use crate::fit3d_cube_readers::{read_elines, read_flux_elines, read_indices, read_sfh, read_ssp, FluxElines, Packed, Sfh};
use crate::npcompat::{np_sum, pairwise_sum, Real};

/// `np.sum` of a non-native (big-endian, FITS-read) contiguous array: the ufunc reduction runs through NumPy's
/// 8192-element cast buffers, so the result is `0 + pw(chunk1) + pw(chunk2) + ...` (verified empirically).
pub fn np_sum_swapped<T: Real>(a: &[T]) -> T {
    let mut acc = T::ZERO;
    for c in a.chunks(8192) { acc = acc + pairwise_sum(c); }
    acc
}
use crate::pyfits::{Header, Pixels, Value};
use std::path::Path;

/// A float map (the SSP 'V' plane or another FITS-read plane). Values come from FITS, i.e. big-endian arrays in
/// Python, which affects reductions over them (`np_sum_swapped`).
#[derive(Clone, Debug)]
pub enum Map { F32(Vec<f32>), F64(Vec<f64>) }

impl Map {
    fn from_pixels(p: &Pixels) -> Result<Map, String> {
        match p { Pixels::F32(v) => Ok(Map::F32(v.clone())), Pixels::F64(v) => Ok(Map::F64(v.clone())),
                  _ => Err("Unsupported: integer image (only float32/float64 maps are replicated)".into()) }
    }
    fn len(&self) -> usize { match self { Map::F32(v) => v.len(), Map::F64(v) => v.len() } }
    fn at(&self, i: usize) -> f64 { match self { Map::F32(v) => v[i] as f64, Map::F64(v) => v[i] } }
}

pub struct ReadDatacubes {
    pub input_dir: String,
    pub name: String,
    pub filenames: Vec<(String, String)>,
    pub filenames_check: Vec<(String, bool)>,
    pub ssp: Packed,
    pub elines: Option<Packed>,
    pub sfh: Option<Sfh>,
    pub flux_elines: Option<FluxElines>,
    pub flux_elines_long: Option<FluxElines>,
    pub indices: Option<(Vec<(String, Pixels)>, Header, Vec<(String, i64)>, Option<String>)>,
    pub ny: usize,
    pub nx: usize,
    pub signal: Vec<bool>,
    pub x0: f64,
    pub y0: f64,
    pub x0_is_array: bool,
    pub pa: f64,
    pub ba: f64,
    pub pixel_distance: Vec<f64>,
    pub hlr_pix: f64,
    pub pixel_distance_hlr: Vec<f64>,
    /// Text printed by `_check_files`.
    pub stdout: String,
}

fn hint(h: &Header, k: &str) -> Result<i64, String> {
    match h.get(k) {
        Some(Value::Int(v)) | Some(Value::NpInt(v)) => Ok(*v),
        Some(_) => Err(format!("Unsupported: non-integer {k}")),
        None => Err(format!("KeyError: \"Keyword '{k}' not found.\"")),
    }
}

/// `get_signal(image)`: `image != 0`.
pub fn get_signal(image: &Map) -> Vec<bool> { (0..image.len()).map(|i| image.at(i) != 0.0).collect() }

/// `get_central_spaxel(image)` -> (x0, y0, is_array): `np.where(image == image.max())`, first match when tied.
pub fn get_central_spaxel(image: &Map, nx: usize) -> Result<(f64, f64, bool), String> {
    let n = image.len();
    if n == 0 { return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into()); }
    let mut mx = image.at(0);
    for i in 1..n { let v = image.at(i); if v.is_nan() || mx.is_nan() { mx = f64::NAN; } else if v > mx { mx = v; } }
    if mx.is_nan() { return Err("Unsupported: NaN image maximum (np.where finds no spaxel; later steps fail on empty arrays)".into()); }
    let hits: Vec<usize> = (0..n).filter(|&i| image.at(i) == mx).collect();
    let k = hits[0];
    Ok(((k % nx) as f64, (k / nx) as f64, hits.len() == 1))
}

/// Module-level `get_ellipse_pars(image, x0, y0, mask)`. `mask` is updated in place (`mask &= r2 > 0`), as in
/// Python when a mask array is passed. `norm = image[mask].sum()` is accumulated in the image dtype over the
/// big-endian (buffered) array; the moment sums are over native float64 products.
pub fn get_ellipse_pars(image: &Map, nx: usize, x0: f64, y0: f64, mask: Option<&mut [bool]>) -> (f64, f64) {
    let n = image.len();
    let ny = n / nx;
    let mut own;
    let mask: &mut [bool] = match mask { Some(m) => m, None => { own = vec![true; n]; &mut own } };
    let (mut fx, mut fy, mut fxy) = (vec![], vec![], vec![]);
    let mut sel = vec![];
    for iy in 0..ny {
        for ix in 0..nx {
            let p = iy * nx + ix;
            let (y, x) = (iy as f64 - y0, ix as f64 - x0);
            let (x2, y2, xy) = (x * x, y * y, x * y);
            let r2 = x2 + y2;
            mask[p] &= r2 > 0.0;
            if mask[p] {
                let v = image.at(p);
                sel.push(p);
                fx.push(x2 / r2 * v);
                fy.push(y2 / r2 * v);
                fxy.push(xy / r2 * v);
            }
        }
    }
    let norm = match image {
        Map::F32(v) => np_sum_swapped(&sel.iter().map(|&p| v[p]).collect::<Vec<f32>>()) as f64,
        Map::F64(v) => np_sum_swapped(&sel.iter().map(|&p| v[p]).collect::<Vec<f64>>()),
    };
    let (mxx, myy, mxy) = (np_sum(&fx) / norm, np_sum(&fy) / norm, np_sum(&fxy) / norm);
    let (q, u) = (mxx - myy, mxy);
    let pa = u.atan2(q) / 2.0;
    let s = (2.0 * pa).sin();
    (pa, (s - u) / (s + u))
}

/// `get_image_distance(shape, x0, y0, pa, ba)` via the verified `seg_tools::get_distance` on the `np.indices` grid.
pub fn get_image_distance(ny: usize, nx: usize, x0: f64, y0: f64, pa: f64, ba: f64) -> Vec<f64> {
    let x: Vec<f64> = (0..ny * nx).map(|p| (p % nx) as f64).collect();
    let y: Vec<f64> = (0..ny * nx).map(|p| (p / nx) as f64).collect();
    crate::seg_tools::get_distance(&x, &y, x0, y0, pa, ba)
}

impl ReadDatacubes {
    /// `ReadDatacubes(name, input_dir, filename_SSP, ...)`. A missing SSP file prints the two messages and raises
    /// `SystemExit` (returned as `Err("SystemExit: None")`, with the printed text prepended).
    #[allow(clippy::too_many_arguments)]
    pub fn new(name: &str, input_dir: Option<&str>, filename_ssp: Option<&str>, filename_elines: Option<&str>, filename_sfh: Option<&str>,
               filename_flux_elines: Option<&str>, filename_flux_elines_long: Option<&str>, filename_indices: Option<&str>)
               -> Result<ReadDatacubes, String> {
        let input_dir = input_dir.unwrap_or(".").to_string();
        let names: [(&str, Option<&str>, String); 6] = [
            ("SSP", filename_ssp, format!("{name}.SSP.cube.fits.gz")),
            ("ELINES", filename_elines, format!("{name}.ELINES.cube.fits.gz")),
            ("SFH", filename_sfh, format!("{name}.SFH.cube.fits.gz")),
            ("flux_elines", filename_flux_elines, format!("flux_elines.{name}.cube.fits.gz")),
            ("flux_elines_long", filename_flux_elines_long, format!("flux_elines_long.{name}.cube.fits.gz")),
            ("indices", filename_indices, format!("indices.CS.{name}.cube.fits.gz")),
        ];
        let filenames: Vec<(String, String)> = names.iter()
            .map(|(k, f, d)| (k.to_string(), format!("{input_dir}/{}", f.map(|s| s.to_string()).unwrap_or_else(|| d.clone())))).collect();
        // _check_files
        let mut stdout = String::new();
        let mut check = vec![];
        for (k, v) in &filenames {
            if !Path::new(v).is_file() {
                stdout += &format!("[ReadDatacubes]: {k}: {v}: file not found\n");
                if k == "SSP" {
                    stdout += "[ReadDatacubes]: missing needed file\n";
                    return Err(format!("{stdout}SystemExit: None"));
                }
                check.push((k.clone(), false));
            } else {
                check.push((k.clone(), true));
            }
        }
        let ok = |k: &str| check.iter().any(|(a, b)| a == k && *b);
        let path = |k: &str| filenames.iter().find(|(a, _)| a == k).map(|(_, b)| b.clone()).unwrap();
        let ssp = read_ssp(Path::new(&path("SSP")))?;
        let elines = if ok("ELINES") { Some(read_elines(Path::new(&path("ELINES")))?) } else { None };
        let sfh = if ok("SFH") { Some(read_sfh(Path::new(&path("SFH")))?) } else { None };
        // read_flux_elines prints 'missing wavelength information.' before its only None return (no WAVE0 card)
        let mut fe = |k: &str, out: &mut String| -> Result<Option<FluxElines>, String> {
            if !ok(k) { return Ok(None); }
            let r = read_flux_elines(Path::new(&path(k)), None, true)?;
            if r.is_none() { *out += "missing wavelength information.\n"; }
            Ok(r)
        };
        let flux_elines = fe("flux_elines", &mut stdout)?;
        let flux_elines_long = fe("flux_elines_long", &mut stdout)?;
        let indices = if ok("indices") { Some(read_indices(Path::new(&path("indices")))?) } else { None };
        let nx = hint(&ssp.header, "NAXIS1")? as usize;
        let ny = hint(&ssp.header, "NAXIS2")? as usize;
        let mut rd = ReadDatacubes { input_dir, name: name.to_string(), filenames, filenames_check: check, ssp, elines, sfh, flux_elines,
                                     flux_elines_long, indices, ny, nx, signal: vec![], x0: 0.0, y0: 0.0, x0_is_array: false, pa: 0.0, ba: 0.0,
                                     pixel_distance: vec![], hlr_pix: 0.0, pixel_distance_hlr: vec![], stdout };
        // _init_params
        let v = rd.v_map()?;
        rd.signal = get_signal(&v);
        let (x0, y0, arr) = get_central_spaxel(&v, nx)?;
        rd.x0 = x0; rd.y0 = y0; rd.x0_is_array = arr;
        let (pa, ba) = rd.get_ellipse_pars(None, None, None)?;
        rd.pa = pa; rd.ba = ba;
        rd.init_distances(None)?;
        Ok(rd)
    }

    /// `self.SSP['V']`.
    pub fn v_map(&self) -> Result<Map, String> {
        let p = self.ssp.planes.iter().find(|(k, _)| k == "V").map(|(_, p)| p).ok_or("KeyError: 'V'")?;
        Map::from_pixels(p)
    }

    /// `get_ellipse_pars(image, x0, y0, mask)` (method): the central spaxel of `image` when x0 or y0 is None.
    pub fn get_ellipse_pars(&self, image: Option<&Map>, xy0: Option<(f64, f64)>, mask: Option<&mut [bool]>) -> Result<(f64, f64), String> {
        let own;
        let image = match image { Some(m) => m, None => { own = self.v_map()?; &own } };
        let (x0, y0) = match xy0 { Some(v) => v, None => { let (a, b, _) = get_central_spaxel(image, self.nx)?; (a, b) } };
        Ok(get_ellipse_pars(image, self.nx, x0, y0, mask))
    }

    /// `get_pixel_distance(use_HLR_units, pixel_scale, x, y, pa, ba)`.
    pub fn get_pixel_distance(&self, use_hlr_units: bool, pixel_scale: Option<f64>, xy: Option<(&[f64], &[f64])>, pa_ba: Option<(f64, f64)>) -> Vec<f64> {
        let (pa, ba) = pa_ba.unwrap_or((self.pa, self.ba));
        let d = match xy {
            Some((x, y)) => crate::seg_tools::get_distance(x, y, self.x0, self.y0, pa, ba),
            None => get_image_distance(self.ny, self.nx, self.x0, self.y0, pa, ba),
        };
        if use_hlr_units { return d.iter().map(|v| v / self.hlr_pix).collect(); }
        if let Some(s) = pixel_scale { return d.iter().map(|v| v / s).collect(); }
        d
    }

    /// `get_half_radius(prop, mask)`: `gen_frac_radius(prop[mask], self.pixel_distance__yx[mask], frac=0.5)`.
    pub fn get_half_radius(&self, prop: &Map, mask: Option<&[bool]>) -> Result<f64, String> {
        let mask = mask.unwrap_or(&self.signal);
        let sel: Vec<usize> = (0..mask.len()).filter(|&p| mask[p]).collect();
        let r: Vec<f64> = sel.iter().map(|&p| self.pixel_distance[p]).collect();
        match prop {
            Map::F32(v) => crate::fit3d_rebin::gen_frac_radius_x32(&sel.iter().map(|&p| v[p]).collect::<Vec<f32>>(), &r, None, 0.5),
            Map::F64(v) => crate::fit3d_rebin::gen_frac_radius(&sel.iter().map(|&p| v[p]).collect::<Vec<f64>>(), &r, None, 0.5),
        }
    }

    /// `_init_distances(image)`.
    pub fn init_distances(&mut self, image: Option<&Map>) -> Result<(), String> {
        let own;
        let image = match image { Some(m) => m, None => { own = self.v_map()?; &own } };
        self.pixel_distance = self.get_pixel_distance(false, None, None, None);
        self.hlr_pix = self.get_half_radius(image, None)?;
        self.pixel_distance_hlr = self.get_pixel_distance(true, None, None, None);
        Ok(())
    }

    /// `set_ellipse_pars(pa, ba, image)`.
    pub fn set_ellipse_pars(&mut self, pa: f64, ba: f64, image: Option<&Map>) -> Result<(), String> {
        self.pa = pa; self.ba = ba;
        self.init_distances(image)
    }

    /// `set_central_spaxel(x0, y0, image)`.
    pub fn set_central_spaxel(&mut self, x0: f64, y0: f64, image: Option<&Map>) -> Result<(), String> {
        self.x0 = x0; self.y0 = y0;
        let (pa, ba) = self.get_ellipse_pars(image, None, None)?;
        self.pa = pa; self.ba = ba;
        self.init_distances(image)
    }

    /// `radial_profile(prop, bin_r, rad_scale, mask, mode)` (float64 prop): the verified module function at this
    /// object's centre and ellipse.
    pub fn radial_profile(&self, prop: &[f64], nlead: usize, bin_r: &[f64], rad_scale: f64, mask: Option<&[bool]>, mode: &str)
                          -> Result<(Vec<f64>, Vec<f64>), String> {
        crate::fit3d_radial::radial_profile(prop, nlead, self.ny, self.nx, bin_r, self.x0, self.y0, self.pa, self.ba, rad_scale, mask, mode)
    }
}
