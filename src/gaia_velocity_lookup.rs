//! `lvmdap/gaia_velocity_lookup.py::load_velocity_map` and its `velocity_at` closure, ported by Claude.
//!
//! Replicated details: `Table.read` of the FITS map (columns lowered, header `NSIDE` from `tab.meta` or the
//! `2**ceil(log2(sqrt((max+1)/12)))` fallback), scatter assignment (`arr[hpx] = col`, last duplicate wins),
//! validity `counts >= min_stars & isfinite(value)`, cell centres from `ra`/`dec` or `_pix2radec_nest`, the
//! nearest-cell fallback `q @ g_vec.T` with NumPy's BLAS summation (a block of one query row goes through gemv:
//! `fma(q2, g2, fma(q0, g0, q1*g1))`; larger blocks through dgemm: `fma(q2, g2, fma(q1, g1, q0*g0))`, both
//! determined on this machine), first-maximum `argmax`, `degrees(arccos(clip(dot, -1, 1)))`, and the
//! `full=True` result that ignores `max_sep_deg` (existing behaviour). ECSV maps are refused (no ECSV reader).
use crate::pyfits::{bintable_columns, read_hdus_raw, Column, Value};

/// The loaded map (the closure's captured state).
pub struct VelocityMap {
    pub nside: i64,
    pub order: i64,
    pub npix: usize,
    pub n_valid: usize,
    pub counts: Vec<i64>,
    /// `data` dict in table column order (every column except `hpx` and `n_stars`).
    pub data: Vec<(String, Vec<f64>)>,
    valid: Vec<bool>,
    good: Vec<usize>,
    g_vec: Vec<[f64; 3]>,
    value_col: String,
    sigma_col: String,
}

/// Result of `velocity_at(..., full=True)` for one position: `hpx`, `sep_deg`, `n_stars`, then the data columns.
#[derive(Debug, Clone)]
pub struct Cell { pub hpx: i64, pub sep_deg: f64, pub n_stars: i64, pub columns: Vec<(String, f64)> }

fn radians(x: f64) -> f64 { x * (std::f64::consts::PI / 180.0) }
fn degrees(x: f64) -> f64 { x * (180.0 / std::f64::consts::PI) }
fn unit_vec(ra: f64, dec: f64) -> [f64; 3] {
    let (r, d) = (radians(ra), radians(dec));
    let cd = d.cos();
    [cd * r.cos(), cd * r.sin(), d.sin()]
}

fn col_f64(c: &Column) -> Vec<f64> {
    match c {
        Column::F64(v) => v.clone(), Column::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I64(v) => v.iter().map(|&x| x as f64).collect(), Column::I32(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I16(v) => v.iter().map(|&x| x as f64).collect(), Column::U8(v) => v.iter().map(|&x| x as f64).collect(),
        Column::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
    }
}
fn col_i64(c: &Column) -> Result<Vec<i64>, String> {
    Ok(match c {
        Column::I64(v) => v.clone(), Column::I32(v) => v.iter().map(|&x| x as i64).collect(), Column::I16(v) => v.iter().map(|&x| x as i64).collect(),
        Column::U8(v) => v.iter().map(|&x| x as i64).collect(), Column::Bool(v) => v.iter().map(|&x| x as i64).collect(),
        _ => return Err("Unsupported: float column cast to int64".into()),
    })
}

/// `load_velocity_map(path, min_stars=1, value_col="avg_vel", sigma_col="std_vel")`.
pub fn load_velocity_map(path: &str, min_stars: i64, value_col: &str, sigma_col: &str) -> Result<VelocityMap, String> {
    let lower = path.to_lowercase();
    if lower.ends_with(".ecsv") || lower.ends_with(".csv") { return Err("Unsupported: ECSV velocity maps".into()); }
    let p = std::path::Path::new(path);
    if !p.exists() { return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: {}", crate::dap_models::py_repr_str(path))); }
    let hdus = read_hdus_raw(p).map_err(|e| format!("Unsupported: FITS read: {e:?}"))?;
    // Table.read(format='fits') reads the first table HDU
    let (h, raw) = hdus.iter().skip(1).find(|(h, _)| matches!(h.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "BINTABLE"))
        .ok_or("Unsupported: no table HDU")?;
    let mut cols = bintable_columns(h, raw).map_err(|e| format!("Unsupported: table columns: {e:?}"))?;
    for c in cols.iter_mut() { c.0 = c.0.to_lowercase(); }
    let get = |n: &str| cols.iter().find(|c| c.0 == n).map(|c| &c.1);
    let hpx = col_i64(get("hpx").ok_or("KeyError: 'hpx'")?)?;
    let meta = match h.get("NSIDE") {
        None => 0, Some(Value::Int(v) | Value::NpInt(v)) => *v, Some(Value::Float(f) | Value::NpFloat(f)) => f.trunc() as i64,
        Some(Value::Bool(b)) => *b as i64, _ => return Err("Unsupported: NSIDE value".into()),
    };
    let nside = if meta != 0 { meta } else {
        let mx = *hpx.iter().max().ok_or("ValueError: zero-size array to reduction operation maximum which has no identity")?;
        2f64.powf((((mx + 1) as f64) / 12.0).sqrt().log2().ceil()) as i64
    };
    // int(round(np.log2(nside))): Python rounds half to even
    let order = { let l = (nside as f64).log2(); if !l.is_finite() { return Err("Unsupported: NSIDE <= 0".into()); } l.round_ties_even() as i64 };
    if 2i64.checked_pow(order as u32) != Some(nside) { return Err(format!("ValueError: NSIDE={nside} is not a power of two.")); }
    let npix = (12 * nside * nside) as usize;
    let mut counts = vec![0i64; npix];
    let n_stars = match get("n_stars") { Some(c) => Some(col_i64(c)?), None => None };
    for (k, &px) in hpx.iter().enumerate() {
        let i = if px < 0 { px + npix as i64 } else { px };
        if i < 0 || i as usize >= npix { return Err(format!("IndexError: index {px} is out of bounds for axis 0 with size {npix}")); }
        counts[i as usize] = n_stars.as_ref().map_or(1, |v| v[k]);
    }
    let mut data = vec![];
    for (name, c) in &cols {
        if name == "hpx" || name == "n_stars" { continue; }
        let v = col_f64(c);
        let mut arr = vec![f64::NAN; npix];
        for (k, &px) in hpx.iter().enumerate() { let i = if px < 0 { px + npix as i64 } else { px }; arr[i as usize] = v[k]; }
        data.push((name.clone(), arr));
    }
    for need in [value_col, sigma_col] {
        if !data.iter().any(|d| d.0 == need) {
            let mut names: Vec<&str> = data.iter().map(|d| d.0.as_str()).collect(); names.sort();
            let list = names.iter().map(|s| crate::dap_models::py_repr_str(s)).collect::<Vec<_>>().join(", ");
            let msg = format!("The map has no column {}; available: [{list}]", crate::dap_models::py_repr_str(need));
            return Err(format!("KeyError: {}", crate::dap_models::py_repr_str(&msg)));
        }
    }
    let value = &data.iter().find(|d| d.0 == value_col).unwrap().1;
    let valid: Vec<bool> = (0..npix).map(|i| counts[i] >= min_stars && value[i].is_finite()).collect();
    let good: Vec<usize> = (0..npix).filter(|&i| valid[i]).collect();
    if good.is_empty() { return Err("ValueError: The map contains no valid cell.".into()); }
    let (g_ra, g_dec): (Vec<f64>, Vec<f64>) = match (data.iter().find(|d| d.0 == "ra"), data.iter().find(|d| d.0 == "dec")) {
        (Some(r), Some(d)) => (good.iter().map(|&i| r.1[i]).collect(), good.iter().map(|&i| d.1[i]).collect()),
        _ => crate::healpix_nest::pix2radec_nest(nside, &good.iter().map(|&i| i as i64).collect::<Vec<_>>())?,
    };
    let g_vec = g_ra.iter().zip(&g_dec).map(|(&a, &b)| unit_vec(a, b)).collect();
    Ok(VelocityMap { nside, order, npix, n_valid: good.len(), counts, data, valid, good, g_vec, value_col: value_col.into(), sigma_col: sigma_col.into() })
}

impl VelocityMap {
    /// Pixel and separation of each position (`_ang2pix_nest`, then the nearest valid cell for invalid pixels).
    fn locate(&self, ra: &[f64], dec: &[f64]) -> (Vec<usize>, Vec<f64>) {
        let pix = crate::healpix_nest::ang2pix_nest(self.nside, self.order, ra, dec);
        let npix = self.npix as i64;
        let mut pix: Vec<usize> = pix.iter().map(|&p| (if p < 0 { p + npix } else { p }) as usize).collect();
        let mut sep = vec![0.0; ra.len()];
        let miss: Vec<usize> = (0..ra.len()).filter(|&k| !self.valid[pix[k]]).collect();
        if !miss.is_empty() {
            let q: Vec<[f64; 3]> = miss.iter().map(|&k| unit_vec(ra[k], dec[k])).collect();
            let step = std::cmp::max(1, (4e7 / std::cmp::max(self.g_vec.len(), 1) as f64).floor() as usize);
            let mut i = 0;
            while i < q.len() {
                let blk = &q[i..std::cmp::min(i + step, q.len())];
                let gemv = blk.len() == 1;
                for (r, qv) in blk.iter().enumerate() {
                    let dot = |g: &[f64; 3]| if gemv { qv[2].mul_add(g[2], qv[0].mul_add(g[0], qv[1] * g[1])) }
                                             else { qv[2].mul_add(g[2], qv[1].mul_add(g[1], qv[0] * g[0])) };
                    // np.argmax: first maximum (the dots are finite)
                    let (mut best, mut bdot) = (0usize, dot(&self.g_vec[0]));
                    for (j, g) in self.g_vec.iter().enumerate().skip(1) { let d = dot(g); if d > bdot { best = j; bdot = d; } }
                    let k = miss[i + r];
                    pix[k] = self.good[best];
                    sep[k] = degrees(bdot.clamp(-1.0, 1.0).acos());
                }
                i += step;
            }
        }
        (pix, sep)
    }

    /// `velocity_at(ra, dec, max_sep_deg, full=False)` → (value_col, sigma_col) per position.
    pub fn velocity_at(&self, ra: &[f64], dec: &[f64], max_sep_deg: Option<f64>) -> Result<(Vec<f64>, Vec<f64>), String> {
        if ra.len() != dec.len() { return Err("ValueError: ra and dec must have the same shape.".into()); }
        let (pix, sep) = self.locate(ra, dec);
        let col = |n: &str| &self.data.iter().find(|d| d.0 == n).unwrap().1;
        let (v, s) = (col(&self.value_col), col(&self.sigma_col));
        let mut avg: Vec<f64> = pix.iter().map(|&p| v[p]).collect();
        let mut std: Vec<f64> = pix.iter().map(|&p| s[p]).collect();
        if let Some(m) = max_sep_deg { for k in 0..pix.len() { if sep[k] > m { avg[k] = f64::NAN; std[k] = f64::NAN; } } }
        Ok((avg, std))
    }

    /// `velocity_at(ra, dec, max_sep_deg, full=True)`: one `Cell` per position (`max_sep_deg` has no effect here).
    pub fn velocity_at_full(&self, ra: &[f64], dec: &[f64], _max_sep_deg: Option<f64>) -> Result<Vec<Cell>, String> {
        if ra.len() != dec.len() { return Err("ValueError: ra and dec must have the same shape.".into()); }
        let (pix, sep) = self.locate(ra, dec);
        Ok((0..pix.len()).map(|k| Cell { hpx: pix[k] as i64, sep_deg: sep[k], n_stars: self.counts[pix[k]],
            columns: self.data.iter().map(|(n, a)| (n.clone(), a[pix[k]])).collect() }).collect())
    }
}
