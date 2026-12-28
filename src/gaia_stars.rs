//! `lvmdap/gaia_stars.py` helpers ported by Claude (`values`, `cloud_members`, `fiber_radii`, `aperture_lookup`, `light_fraction`); `unit_vectors`, `chord`, `limits` are accepted local
//! candidates (`src/local_candidates`).
use crate::pyfits::Column;

/// `values(table, col)`: `np.ma.asarray(table[col], dtype=float).filled(np.nan)` for a present numeric column
/// (`mask[k]` true → NaN; bool → 0/1, integers rounded to nearest like NumPy's cast, float32 widened exactly),
/// `np.full(len(table), np.nan)` when the column is absent (`None`). String columns (Python `float()` parsing) are
/// not modelled.
pub fn values(col: Option<(&Column, Option<&[bool]>)>, nrows: usize) -> Vec<f64> {
    let Some((c, mask)) = col else { return vec![f64::NAN; nrows] };
    let mut v: Vec<f64> = match c {
        Column::Bool(x) => x.iter().map(|&b| b as i64 as f64).collect(),
        Column::U8(x) => x.iter().map(|&b| b as f64).collect(),
        Column::I16(x) => x.iter().map(|&b| b as f64).collect(),
        Column::I32(x) => x.iter().map(|&b| b as f64).collect(),
        Column::I64(x) => x.iter().map(|&b| b as f64).collect(),
        Column::F32(x) => x.iter().map(|&b| b as f64).collect(),
        Column::F64(x) => x.clone(),
    };
    if let Some(m) = mask { for (x, &mk) in v.iter_mut().zip(m) { if mk { *x = f64::NAN; } } }
    v
}

/// `unit_vectors(ra, dec)` of one position: `np.deg2rad` is `x * (π/180)`.
pub fn unit_vector(ra: f64, dec: f64) -> [f64; 3] {
    let (a, d) = (ra * (std::f64::consts::PI / 180.0), dec * (std::f64::consts::PI / 180.0));
    [d.cos() * a.cos(), d.cos() * a.sin(), d.sin()]
}

/// `chord(degrees) = 2 * sin(deg2rad(degrees) / 2)`.
pub fn chord1(degrees: f64) -> f64 { 2.0 * (degrees * (std::f64::consts::PI / 180.0) / 2.0).sin() }

/// `cloud_members(table)` on the columns `ra`, `dec` and the `values()` of `parallax`, `parallax_error`, `pmra`,
/// `pmdec`: `'unknown'`, `'MW'`, `'LMC'` or `'SMC'`. For LMC then SMC: `inside = norm(star - centre, axis=1) <
/// chord(radius)` (`sqrt((d0² + d1²) + d2²)`), `pm = hypot(pmra - mx, pmdec - my)`; `MW` where `inside & (nearby |
/// pm >= r)`, then the cloud name where `inside & weak & pm < r` (later assignments overwrite earlier ones).
pub fn cloud_members(ra: &[f64], dec: &[f64], par: &[f64], er: &[f64], pmra: &[f64], pmdec: &[f64]) -> Vec<&'static str> {
    let n = ra.len();
    let star: Vec<[f64; 3]> = (0..n).map(|k| unit_vector(ra[k], dec[k])).collect();
    let mut out = vec!["unknown"; n];
    for (name, ra0, dec0, radius, mx, my, r) in [("LMC", 81.28, -69.78, 12.0, 1.85, 0.3, 1.5), ("SMC", 13.19, -72.83, 6.0, 0.69, -1.24, 1.0)] {
        let c = unit_vector(ra0, dec0);
        let lim = chord1(radius);
        for k in 0..n {
            let d = [star[k][0] - c[0], star[k][1] - c[1], star[k][2] - c[2]];
            let inside = ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt() < lim;
            let pm = (pmra[k] - mx).hypot(pmdec[k] - my);
            let nearby = er[k] > 0.0 && par[k] >= 5.0 * er[k];
            if inside && (nearby || pm >= r) { out[k] = "MW"; }
        }
        for k in 0..n {
            let d = [star[k][0] - c[0], star[k][1] - c[1], star[k][2] - c[2]];
            let inside = ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt() < lim;
            let pm = (pmra[k] - mx).hypot(pmdec[k] - my);
            let weak = er[k] > 0.0 && par[k] < 5.0 * er[k];
            if inside && weak && pm < r { out[k] = name; }
        }
    }
    out
}

/// `gaia_stars.SOURCE_COLUMNS`.
pub const SOURCE_COLUMNS: [&str; 17] = ["source_id", "ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp",
    "parallax", "parallax_error", "pmra", "pmdec", "ruwe", "radial_velocity", "radial_velocity_error", "has_xp_continuous",
    "phot_variable_flag", "non_single_star"];
/// `gaia_stars.PHYSICAL`.
pub const PHYSICAL: [&str; 12] = ["teff_gspphot", "logg_gspphot", "mh_gspphot", "distance_gspphot", "ag_gspphot", "azero_gspphot",
    "ebpminrp_gspphot", "teff_gspspec", "logg_gspspec", "mh_gspspec", "feh_gspspec", "alphafe_gspspec"];
/// `gaia_stars.AP_COLUMNS = [k+s for k in PHYSICAL for s in ('', '_lower', '_upper')] + ['flags_gspspec']`.
pub fn ap_columns() -> Vec<String> {
    let mut v: Vec<String> = PHYSICAL.iter().flat_map(|k| ["", "_lower", "_upper"].map(|s| format!("{k}{s}"))).collect();
    v.push("flags_gspspec".into());
    v
}

/// `fiber_radii(lvm_file, fiberids, radius=FIBER_RADIUS)`: the native aperture radius, scaled by `sqrt(nmember)` for
/// fibres whose SLITMAP row has a finite `nmember >= 1`. Any failure while opening or reading the SLITMAP (missing
/// file, extension or column, non-numeric column), and a SLITMAP without an `nmember` column (exact name), give the
/// unscaled radius for every fibre, as the `try/except Exception` does. Duplicate `fiberid` rows: the last one wins
/// (dict construction). Vector (TDIM) columns are refused (Unsupported) since Python would fail outside the `try`.
pub fn fiber_radii(lvm_file: &str, fiberids: &[i64], radius: f64) -> Result<Vec<f64>, String> {
    use crate::pyfits::{bintable_columns, read_hdus_raw, Column, Value};
    let out = vec![radius; fiberids.len()];
    let Ok(hdus) = read_hdus_raw(std::path::Path::new(lvm_file)) else { return Ok(out) };
    let Some((h, raw)) = hdus.iter().skip(1).find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case("SLITMAP"))) else { return Ok(out) };
    let Ok(cols) = bintable_columns(h, raw) else { return Ok(out) };
    if !cols.iter().any(|c| c.0 == "nmember") { return Ok(out); }
    let find = |n: &str| cols.iter().find(|c| c.0 == n).or_else(|| { let m: Vec<_> = cols.iter().filter(|c| c.0.eq_ignore_ascii_case(n)).collect(); if m.len() == 1 { Some(m[0]) } else { None } });
    let (Some(fid), Some(nm)) = (find("fiberid"), find("nmember")) else { return Ok(out) };
    let ints: Vec<i64> = match &fid.1 {
        Column::I64(v) => v.clone(), Column::I32(v) => v.iter().map(|&x| x as i64).collect(), Column::I16(v) => v.iter().map(|&x| x as i64).collect(),
        Column::U8(v) => v.iter().map(|&x| x as i64).collect(),
        _ => return Err("Unsupported: non-integer fiberid column".into()),
    };
    let nmem: Vec<f64> = match &nm.1 {
        Column::F64(v) => v.clone(), Column::F32(v) => v.iter().map(|&x| x as f64).collect(), Column::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Column::I32(v) => v.iter().map(|&x| x as f64).collect(), Column::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Column::U8(v) => v.iter().map(|&x| x as f64).collect(), Column::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
    };
    let nrows = match h.get("NAXIS2") { Some(Value::Int(n)) => *n as usize, _ => ints.len() };
    if ints.len() != nrows || nmem.len() != nrows { return Err("Unsupported: vector SLITMAP column".into()); }
    let mut members: std::collections::HashMap<i64, f64> = std::collections::HashMap::new();
    for (k, &f) in ints.iter().enumerate() { members.insert(f, nmem[k]); }
    Ok(fiberids.iter().map(|f| {
        let n = members.get(f).copied().unwrap_or(f64::NAN);
        if n.is_finite() && n >= 1.0 { radius * n.sqrt() } else { radius }
    }).collect())
}

/// The `aperture_lookup()` table: `relative_offset = np.linspace(-10, 10, 2001)`, `radius = np.linspace(0, 100, 2001)`
/// and the float32 `values[i, j] = ncx2.cdf(radius[j]**2, 2, max(relative_offset[i] + radius[j], 0)**2)`.
/// `rv_continuous.cdf` leaves 0 where `x` is outside the open support (`x == 0`), and `ncx2._cdf` routes
/// `nc != 0` to `chndtr` (Boost) and `nc == 0` to `chi2._cdf` = `chdtr` (cephes).
pub struct ApertureLookup {
    pub relative_offset: Vec<f64>,
    pub radius: Vec<f64>,
    pub values: Vec<f32>,
}

/// `aperture_lookup()` (`functools.lru_cache(maxsize=1)`: built once per process).
pub fn aperture_lookup() -> &'static ApertureLookup {
    static CELL: std::sync::OnceLock<ApertureLookup> = std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        let relative_offset = crate::stellar_grid::np_linspace(-10.0, 10.0, 2001);
        let radius = crate::stellar_grid::np_linspace(0.0, 100.0, 2001);
        let mut values = vec![0f32; relative_offset.len() * radius.len()];
        for (i, &ro) in relative_offset.iter().enumerate() {
            for (j, &r) in radius.iter().enumerate() {
                let s = ro + r;
                let offset = if s > 0.0 || s.is_nan() { s } else { 0.0 }; // np.maximum(s, 0.)
                let x = r * r;
                let nc = offset * offset;
                let cdf = if !(x > 0.0) {
                    0.0
                } else if nc != 0.0 {
                    crate::boost_gamma::chndtr(x, 2.0, nc).expect("df = 2 stays inside the ported Boost scope")
                } else {
                    crate::cephes_igam::chdtr(2.0, x).expect("df = 2 stays inside the ported cephes scope")
                };
                values[i * radius.len() + j] = cdf as f32;
            }
        }
        ApertureLookup { relative_offset, radius, values }
    })
}

/// `find_interval_ascending(x, xval)` for an in-range `xval` (scipy `_poly_common.pxi`): `x[i] <= xval < x[i + 1]`,
/// `n - 2` at the last node.
fn find_interval(x: &[f64], v: f64) -> usize {
    let n = x.len();
    if v == x[n - 1] { return n - 2; }
    let (mut lo, mut hi) = (0usize, n - 2);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if v < x[mid] { hi = mid - 1; } else { lo = mid; }
    }
    lo
}

/// `light_fraction(sep, radius, seeing)`: `sigma = seeing / np.sqrt(8 * np.log(2))`, the broadcast points
/// `(np.clip(sep / sigma - radius / sigma, -10, 10), np.minimum(radius / sigma, 100.))` and the float32 table through
/// `RegularGridInterpolator.__call__` (linear, `bounds_error=True`; float32 values take `_evaluate_linear`:
/// `(((0 + v00 * w00) + v01 * w01) + v10 * w10) + v11 * w11` with `w = (1 * wa) * wb`). `radius` holds one value or
/// one per separation. Err carries the ValueError message.
pub fn light_fraction(sep: &[f64], radius: &[f64], seeing: f64) -> Result<Vec<f64>, String> {
    let n = if radius.len() == 1 { sep.len() } else if sep.len() == 1 { radius.len() } else { sep.len() };
    if !(radius.len() == 1 || sep.len() == 1 || radius.len() == sep.len()) {
        return Err(format!("shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape ({},) and arg 1 with shape ({},).", sep.len(), radius.len()));
    }
    let sigma = seeing / (8.0 * 2f64.ln()).sqrt();
    let at = |a: &[f64], k: usize| if a.len() == 1 { a[0] } else { a[k] };
    let mut p0 = Vec::with_capacity(n);
    let mut p1 = Vec::with_capacity(n);
    for k in 0..n {
        let rs = at(radius, k) / sigma;
        let off = at(sep, k) / sigma - rs;
        // np.clip(offset, -10, 10) = minimum(maximum(offset, -10), 10) with NaN propagation; np.minimum(r, 100.)
        let c = if off.is_nan() { off } else if off < -10.0 { -10.0 } else if off > 10.0 { 10.0 } else { off };
        let m = if rs.is_nan() { rs } else if rs < 100.0 { rs } else { 100.0 };
        p0.push(c);
        p1.push(m);
    }
    let t = aperture_lookup();
    for (dim, (p, g)) in [(&p0, &t.relative_offset), (&p1, &t.radius)].into_iter().enumerate() {
        let lo = g[0];
        let hi = g[g.len() - 1];
        if !p.iter().all(|&v| lo <= v) || !p.iter().all(|&v| v <= hi) {
            return Err(format!("One of the requested xi is out of bounds in dimension {dim}"));
        }
    }
    let nr = t.radius.len();
    Ok((0..n).map(|k| {
        let (x0, x1) = (p0[k], p1[k]);
        let i0 = find_interval(&t.relative_offset, x0);
        let i1 = find_interval(&t.radius, x1);
        let d0 = (x0 - t.relative_offset[i0]) / (t.relative_offset[i0 + 1] - t.relative_offset[i0]);
        let d1 = (x1 - t.radius[i1]) / (t.radius[i1 + 1] - t.radius[i1]);
        let v = |a: usize, b: usize| t.values[a * nr + b] as f64;
        let mut value = 0.0f64;
        value = value + v(i0, i1) * ((1.0 * (1.0 - d0)) * (1.0 - d1));
        value = value + v(i0, i1 + 1) * ((1.0 * (1.0 - d0)) * d1);
        value = value + v(i0 + 1, i1) * ((1.0 * d0) * (1.0 - d1));
        value = value + v(i0 + 1, i1 + 1) * ((1.0 * d0) * d1);
        value
    }).collect())
}

/// `pairs(fibers, stars, radius, seeing)` -> (fiber rows, star rows, separations in arcsec, light fractions).
///
/// `cKDTree(s[si]).query_ball_point(f[fi], chord(limit[fi]))` is evaluated as its leaf test, star by star:
/// `((0 + d0²) + d1²) + d2² <= r * r` with `d = star - fibre` (`sqeuclidean_distance_double`, `upper_bound = r*r`),
/// neighbours sorted ascending (multi-point query). The tree's node-level shortcuts (rectangle pruning and whole-node
/// acceptance) can only disagree with the leaf test when a squared distance lies within rounding of `r²`; that
/// boundary case is not modelled (see port/discrepancies.md). `radius` holds one value or one per fibre.
pub fn pairs(fib_ra: &[f64], fib_dec: &[f64], star_ra: &[f64], star_dec: &[f64], radius: &[f64], seeing: f64)
             -> Result<(Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>), String> {
    let nf = fib_ra.len();
    let radius: Vec<f64> = if radius.len() == nf { radius.to_vec() } else if radius.len() == 1 { vec![radius[0]; nf] } else {
        return Err(format!("operands could not be broadcast together with remapped shapes [original->remapped]: ({},)  and requested shape ({},)", radius.len(), nf));
    };
    if !seeing.is_finite() || seeing <= 0.0 || !radius.iter().all(|r| r.is_finite()) || radius.iter().any(|&r| r <= 0.0) {
        return Err("Fiber radius and seeing must be positive and finite".into());
    }
    let f: Vec<[f64; 3]> = fib_ra.iter().zip(fib_dec).map(|(&a, &d)| unit_vector(a, d)).collect();
    let s: Vec<[f64; 3]> = star_ra.iter().zip(star_dec).map(|(&a, &d)| unit_vector(a, d)).collect();
    let fi: Vec<usize> = (0..f.len()).filter(|&k| f[k].iter().all(|v| v.is_finite())).collect();
    let si: Vec<usize> = (0..s.len()).filter(|&k| s[k].iter().all(|v| v.is_finite())).collect();
    let limit: Vec<f64> = radius.iter().map(|&r| (r + 3.0 * seeing) / 3600.0).collect();
    let mut fiber = Vec::new();
    let mut star = Vec::new();
    for &k in &fi {
        let r = chord1(limit[k]);
        let ub = r * r;
        let q = f[k];
        for &j in &si {
            let p = s[j];
            let mut d = 0.0f64;
            for m in 0..3 { let t = p[m] - q[m]; d += t * t; }
            if d <= ub { fiber.push(k); star.push(j); }
        }
    }
    if fiber.is_empty() { return Ok((vec![], vec![], vec![], vec![])); }
    let rad2deg = 180.0 / std::f64::consts::PI;
    let sep: Vec<f64> = fiber.iter().zip(&star).map(|(&a, &b)| {
        let (x, y) = (f[a], s[b]);
        let (d0, d1, d2) = (x[0] - y[0], x[1] - y[1], x[2] - y[2]);
        let dist = ((d0 * d0 + d1 * d1) + d2 * d2).sqrt();
        (2.0 * (dist / 2.0).asin()) * rad2deg * 3600.0
    }).collect();
    let rf: Vec<f64> = fiber.iter().map(|&a| radius[a]).collect();
    let frac = light_fraction(&sep, &rf, seeing)?;
    let mut out = (vec![], vec![], vec![], vec![]);
    for k in 0..fiber.len() {
        if frac[k] >= 0.01 && sep[k] < limit[fiber[k]] * 3600.0 {
            out.0.push(fiber[k] as i64); out.1.push(star[k] as i64); out.2.push(sep[k]); out.3.push(frac[k]);
        }
    }
    Ok(out)
}

/// A column of the tables `match` reads and writes: int64, float64, bool, NumPy bytes `S<n>` and unicode `U<n>`.
#[derive(Clone, Debug, PartialEq)]
pub enum MCol { I64(Vec<i64>), F64(Vec<f64>), Bool(Vec<bool>), S(Vec<Vec<u8>>, usize), U(Vec<String>, usize) }

impl MCol {
    pub fn len(&self) -> usize {
        match self { MCol::I64(v) => v.len(), MCol::F64(v) => v.len(), MCol::Bool(v) => v.len(), MCol::S(v, _) => v.len(), MCol::U(v, _) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// `np.asarray(col)[idx]`.
    pub fn take(&self, idx: &[usize]) -> MCol {
        match self {
            MCol::I64(v) => MCol::I64(idx.iter().map(|&i| v[i]).collect()),
            MCol::F64(v) => MCol::F64(idx.iter().map(|&i| v[i]).collect()),
            MCol::Bool(v) => MCol::Bool(idx.iter().map(|&i| v[i]).collect()),
            MCol::S(v, w) => MCol::S(idx.iter().map(|&i| v[i].clone()).collect(), *w),
            MCol::U(v, w) => MCol::U(idx.iter().map(|&i| v[i].clone()).collect(), *w),
        }
    }
}

/// Gaia band flux names `FLUX = ('F3700_4500', 'F4500_5500', 'F6000_6800', 'F8000_9000')`; `REF = FLUX[2]`.
/// `gaia_stars.FIBER_RADIUS`: native LVM fibre aperture radius, arcsec.
pub const FIBER_RADIUS: f64 = 17.65;

pub const FLUX: [&str; 4] = ["F3700_4500", "F4500_5500", "F6000_6800", "F8000_9000"];

fn mcol<'a>(t: &'a [(String, MCol)], k: &str) -> Option<&'a MCol> { t.iter().find(|(n, _)| n == k).map(|(_, c)| c) }

/// `values(table, col)` on an `MCol` table (absent -> NaN; int64 and bool cast to float64).
fn mvalues(t: &[(String, MCol)], k: &str, n: usize) -> Result<Vec<f64>, String> {
    Ok(match mcol(t, k) {
        None => vec![f64::NAN; n],
        Some(MCol::F64(v)) => v.clone(),
        Some(MCol::I64(v)) => v.iter().map(|&x| x as f64).collect(),
        Some(MCol::Bool(v)) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        Some(_) => return Err(format!("Unsupported: float() of text column {k}")),
    })
}

/// `np.bincount(fi, weights=w, minlength=n)` (sequential float64 accumulation in input order).
fn bincount_w(fi: &[usize], w: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for (&i, &x) in fi.iter().zip(w) { out[i] += x; }
    out
}

/// `np.divide(num, denom, out=np.full(n, nan), where=denom > 0)`.
fn divide_where(num: &[f64], den: &[f64]) -> Vec<f64> {
    num.iter().zip(den).map(|(&a, &b)| if b > 0.0 { a / b } else { f64::NAN }).collect()
}

/// The `predict_pairs(fi, si)` callable of `match`: (band rows, methods as `U24`).
pub type PredictPairs<'a> = dyn FnMut(&[i64], &[i64]) -> Result<(Vec<[f64; 4]>, Vec<String>), String> + 'a;

/// `match(fibers, stars, continuum, stat, scat, radius, seeing, dominated, predict_pairs=)` -> (pair table, fibre
/// table) as ordered columns. `fibers` must hold `id`, `fiberid`, `ra`, `dec`; `stars` `ra`, `dec`, `source_id` (and
/// optionally `member_class` as text). Without `predict_pairs` the empty `(0, 4)` band array is broadcast against the
/// pair light fractions as in the reference (one pair: an empty selection, as for no pairs; more: ValueError).
#[allow(clippy::too_many_arguments)]
pub fn match_stars(fibers: &[(String, MCol)], stars: &[(String, MCol)], continuum: &[f64], stat: f64, scat: f64,
                   radius: &[f64], seeing: f64, dominated: f64, predict: Option<&mut PredictPairs>)
                   -> Result<(Vec<(String, MCol)>, Vec<(String, MCol)>), String> {
    let nf = mcol(fibers, "id").ok_or("KeyError: 'id'")?.len();
    let ns = mcol(stars, "ra").map(|c| c.len()).unwrap_or(0);
    let fra = mvalues(fibers, "ra", nf)?;
    let fdec = mvalues(fibers, "dec", nf)?;
    let sra = mvalues(stars, "ra", ns)?;
    let sdec = mvalues(stars, "dec", ns)?;
    let (mut fi, mut si, mut sep, mut light) = pairs(&fra, &fdec, &sra, &sdec, radius, seeing).map_err(|e| format!("ValueError: {e}"))?;
    let (bands, methods): (Vec<[f64; 4]>, Vec<String>) = match predict {
        None => {
            let npair = fi.len();
            if npair == 1 {
                // (0, 4) * (1, 1) broadcasts to (0, 4); NumPy accepts the size-0 boolean masks on the length-1 pair
                // arrays and selects nothing, so the single pair drops out everywhere.
                fi.clear(); si.clear(); sep.clear(); light.clear();
            } else if npair > 1 {
                return Err(format!("ValueError: operands could not be broadcast together with shapes (0,4) ({npair},1) "));
            }
            (vec![], vec![])
        }
        Some(p) => p(&fi, &si)?,
    };
    let npair = fi.len();
    let predicted: Vec<[f64; 4]> = bands.iter().zip(&light).map(|(b, &l)| [b[0] * l, b[1] * l, b[2] * l, b[3] * l]).collect();
    let pred: Vec<f64> = predicted.iter().map(|r| r[2]).collect();
    let include: Vec<bool> = pred.iter().map(|&p| p.is_finite() && p > 0.0 && p >= stat).collect();
    let recorded: Vec<usize> = (0..npair).filter(|&k| include[k] || !pred[k].is_finite()).collect();
    let pf: Vec<usize> = recorded.iter().map(|&k| fi[k] as usize).collect();
    let ps: Vec<usize> = recorded.iter().map(|&k| si[k] as usize).collect();
    let member: Vec<String> = match mcol(stars, "member_class") {
        Some(MCol::U(v, _)) => v.iter().map(|s| s.chars().take(7).collect()).collect(),
        Some(MCol::S(v, _)) => v.iter().map(|b| String::from_utf8_lossy(b).chars().take(7).collect()).collect(),
        Some(_) => return Err("Unsupported: non-text member_class".into()),
        None => cloud_members(&sra, &sdec, &mvalues(stars, "parallax", ns)?, &mvalues(stars, "parallax_error", ns)?,
                              &mvalues(stars, "pmra", ns)?, &mvalues(stars, "pmdec", ns)?).into_iter().map(String::from).collect(),
    };
    // pair table
    let mut pair: Vec<(String, MCol)> = Vec::new();
    let mut set = |t: &mut Vec<(String, MCol)>, k: &str, c: MCol| {
        if let Some(e) = t.iter_mut().find(|(n, _)| n == k) { e.1 = c; } else { t.push((k.to_string(), c)); }
    };
    for k in ["id", "fiberid"] { set(&mut pair, k, mcol(fibers, k).ok_or(format!("KeyError: '{k}'"))?.take(&pf)); }
    for (k, c) in stars { if !FLUX.contains(&k.as_str()) { set(&mut pair, k, c.take(&ps)); } }
    for (j, key) in FLUX.iter().enumerate() {
        set(&mut pair, &format!("{key}_pred"), MCol::F64(recorded.iter().map(|&k| predicted[k][j]).collect()));
    }
    set(&mut pair, "sep_arcsec", MCol::F64(recorded.iter().map(|&k| sep[k]).collect()));
    set(&mut pair, "light_frac", MCol::F64(recorded.iter().map(|&k| light[k]).collect()));
    set(&mut pair, "above_scat", MCol::Bool(recorded.iter().map(|&k| pred[k] >= scat).collect()));
    set(&mut pair, "flux_source", MCol::U(recorded.iter().map(|&k| methods[k].clone()).collect(), 24));
    // included pairs
    let inc: Vec<usize> = (0..npair).filter(|&k| include[k]).collect();
    let fi2: Vec<usize> = inc.iter().map(|&k| fi[k] as usize).collect();
    let si2: Vec<usize> = inc.iter().map(|&k| si[k] as usize).collect();
    let light2: Vec<f64> = inc.iter().map(|&k| light[k]).collect();
    let weight: Vec<f64> = inc.iter().map(|&k| pred[k]).collect();
    let above: Vec<f64> = weight.iter().map(|&w| if w >= scat { 1.0 } else { 0.0 }).collect();
    let ones = vec![1.0f64; fi2.len()];
    let count = |w: &[f64]| bincount_w(&fi2, w, nf);
    let total = count(&weight);
    let identified: Vec<bool> = total.iter().map(|&t| t > 0.0).collect();
    let fraction = divide_where(&total, continuum);
    let mw_num: Vec<f64> = weight.iter().zip(&si2).map(|(&w, &s)| w * if member[s] == "MW" { 1.0 } else { 0.0 }).collect();
    let mut mw = divide_where(&count(&mw_num), &total);
    let known: Vec<f64> = weight.iter().zip(&si2).map(|(&w, &s)| w * if member[s] != "unknown" { 1.0 } else { 0.0 }).collect();
    for (m, k) in mw.iter_mut().zip(count(&known)) { if k == 0.0 { *m = f64::NAN; } }
    let mut fiber: Vec<(String, MCol)> = Vec::new();
    for k in ["id", "fiberid"] { fiber.push((k.to_string(), mcol(fibers, k).unwrap().clone())); }
    let n_gaia: Vec<i64> = count(&ones).iter().map(|&x| x as i64).collect();
    let n_scat_f = count(&above);
    fiber.push(("n_gaia".into(), MCol::I64(n_gaia)));
    fiber.push(("n_gaia_scat".into(), MCol::I64(n_scat_f.iter().map(|&x| x as i64).collect())));
    fiber.push(("gaia_flux_pred".into(), MCol::F64(total.iter().zip(&identified).map(|(&t, &i)| if i { t } else { f64::NAN }).collect())));
    fiber.push(("gaia_frac".into(), MCol::F64(fraction.clone())));
    fiber.push(("mw_weight_frac".into(), MCol::F64(mw.clone())));
    fiber.push(("gaia_star".into(), MCol::Bool(identified.clone())));
    fiber.push(("gaia_star_scat".into(), MCol::Bool(n_scat_f.iter().map(|&x| x > 0.0).collect())));
    fiber.push(("gaia_fg_dominated".into(), MCol::Bool(fraction.iter().zip(&mw).map(|(&f, &m)| (f >= dominated) && (m >= 0.5)).collect())));
    let mut props: Vec<(String, &str)> = vec![("teff".into(), "teff_gspphot"), ("logg".into(), "logg_gspphot"), ("mh".into(), "mh_gspphot"),
        ("ag".into(), "ag_gspphot"), ("log_distance".into(), "distance_gspphot"), ("rv".into(), "radial_velocity")];
    for name in PHYSICAL.iter().filter(|&&n| n != "distance_gspphot") { props.push((format!("{name}_w"), name)); }
    for (k, name) in [("log_distance_gspphot_w", "distance_gspphot"), ("rv_w", "radial_velocity")] {
        if let Some(e) = props.iter_mut().find(|(n, _)| n == k) { e.1 = name; } else { props.push((k.to_string(), name)); }
    }
    for (k, name) in &props {
        let all = mvalues(stars, name, ns)?;
        let mut x: Vec<f64> = si2.iter().map(|&s| all[s]).collect();
        if *name == "distance_gspphot" { for v in x.iter_mut() { *v = (if *v > 0.0 { *v } else { f64::NAN }).log10(); } }
        let good: Vec<bool> = x.iter().map(|v| v.is_finite()).collect();
        let denom = count(&weight.iter().zip(&good).map(|(&w, &g)| w * if g { 1.0 } else { 0.0 }).collect::<Vec<_>>());
        let num = count(&weight.iter().zip(&good).zip(&x).map(|((&w, &g), &v)| w * if g { v } else { 0.0 }).collect::<Vec<_>>());
        set(&mut fiber, k, MCol::F64(divide_where(&num, &denom)));
        set(&mut fiber, &format!("{k}_wcov"), MCol::F64(divide_where(&denom, &total)));
    }
    let err_all = mvalues(stars, "radial_velocity_error", ns)?;
    let rv_all = mvalues(stars, "radial_velocity", ns)?;
    let err: Vec<f64> = si2.iter().map(|&s| err_all[s]).collect();
    let good: Vec<bool> = si2.iter().zip(&err).map(|(&s, &e)| e.is_finite() && e >= 0.0 && rv_all[s].is_finite()).collect();
    let sq = count(&weight.iter().zip(&err).zip(&good).map(|((&w, &e), &g)| if g { (w * e) * (w * e) } else { 0.0 }).collect::<Vec<_>>());
    let wg = count(&weight.iter().zip(&good).map(|(&w, &g)| w * if g { 1.0 } else { 0.0 }).collect::<Vec<_>>());
    set(&mut fiber, "rv_error", MCol::F64(divide_where(&sq.iter().map(|v| v.sqrt()).collect::<Vec<_>>(), &wg)));
    set(&mut fiber, "rv_error_wcov", MCol::F64(divide_where(&wg, &total)));
    // brightest included star per fibre: np.lexsort((-weight, fi)), first occurrence per fibre
    let mut order: Vec<usize> = (0..fi2.len()).collect();
    order.sort_by(|&a, &b| fi2[a].cmp(&fi2[b]).then((-weight[a]).partial_cmp(&-weight[b]).unwrap_or(std::cmp::Ordering::Equal)));
    let mut chosen = Vec::new();
    for (p, &o) in order.iter().enumerate() { if p == 0 || fi2[order[p - 1]] != fi2[o] { chosen.push(o); } }
    let sid = match mcol(stars, "source_id") { Some(MCol::I64(v)) => v.clone(), Some(c) if c.is_empty() => vec![], _ => return Err("Unsupported: source_id column type".into()) };
    let mut bsid = vec![-1i64; nf];
    let mut bmem = vec!["unknown".to_string(); nf];
    let g_all = mvalues(stars, "phot_g_mean_mag", ns)?;
    let (mut bg, mut brv, mut blf) = (vec![f64::NAN; nf], vec![f64::NAN; nf], vec![f64::NAN; nf]);
    for &c in &chosen {
        let (d, s) = (fi2[c], si2[c]);
        bsid[d] = sid[s]; bmem[d] = member[s].clone(); bg[d] = g_all[s]; brv[d] = rv_all[s]; blf[d] = light2[c];
    }
    set(&mut fiber, "bright_source_id", MCol::I64(bsid));
    set(&mut fiber, "bright_member_class", MCol::U(bmem, 7));
    set(&mut fiber, "bright_g", MCol::F64(bg));
    set(&mut fiber, "bright_rv", MCol::F64(brv));
    set(&mut fiber, "bright_light_frac", MCol::F64(blf));
    set(&mut pair, "member_class", MCol::U(ps.iter().map(|&s| member[s].clone()).collect(), 7));
    Ok((pair, fiber))
}
