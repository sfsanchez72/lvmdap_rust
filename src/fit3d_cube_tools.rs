//! `pyFIT3D/common/tools.py` cube utilities: `correct_vel_map_cube_rot`, `read_coeffs_CS`.
use crate::pyfits::{array_to_fits, get_data_from_fits, get_wave_from_header, HeaderArg, Image, Pixels, Wave};

const C_KMS: f64 = 299792.458; // pyFIT3D.common.constants.__c__

/// NumPy `LT` (NaN sorts last).
fn lt(a: f64, b: f64) -> bool { a < b || (b.is_nan() && !a.is_nan()) }

/// `scipy.interpolate.interp1d(x, y, bounds_error=False, fill_value='extrapolate')(x_new)` for 1-D float
/// data (`_call_linear`): x sorted with a stable mergesort, searchsorted(left) indices clipped to [1, n-1].
/// `y32` marks float32 y data (its differences are taken in float32). Returns float64 values.
pub fn interp1d_linear_extrapolate(x: &[f64], y: &[f64], y32: bool, x_new: &[f64]) -> Result<Vec<f64>, String> {
    let n = x.len();
    if n < 2 || y.len() != n { return Err("Unsupported: interp1d needs at least two matching x/y points".into()); }
    let mut ind: Vec<usize> = (0..n).collect();
    ind.sort_by(|&a, &b| if lt(x[a], x[b]) { std::cmp::Ordering::Less } else if lt(x[b], x[a]) { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal });
    let xs: Vec<f64> = ind.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = ind.iter().map(|&i| y[i]).collect();
    Ok(x_new.iter().map(|&v| {
        let k = xs.partition_point(|&a| lt(a, v)).clamp(1, n - 1);
        let (lo, hi) = (k - 1, k);
        let dy = if y32 { (ys[hi] as f32 - ys[lo] as f32) as f64 } else { ys[hi] - ys[lo] };
        let slope = dy / (xs[hi] - xs[lo]);
        slope * (v - xs[lo]) + ys[lo]
    }).collect())
}

/// `correct_vel_map_cube_rot(input_fits, velocity_map_fits, output_fits, final_velocity)` with `now`/`version`
/// as in `array_to_fits`. Float32/float64 cubes and velocity maps. For a float32 map, `1 + (v - v_final) / c` is
/// evaluated in float32 (NEP 50). Non-finite spectrum pixels are zeroed before interpolation. A velocity map
/// smaller than the cube gives `SystemExit` (the reference prints and calls sys.exit()).
pub fn correct_vel_map_cube_rot(input: &std::path::Path, vel_map: &std::path::Path, output: &std::path::Path, final_velocity: Option<f64>,
                                version: &str, now: f64) -> Result<(), String> {
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let fv = final_velocity.unwrap_or(0.0);
    let (d, mut h, _) = get_data_from_fits(input, 0).map_err(fe)?;
    let d = d.ok_or("Unsupported: cube without data")?;
    let wave: Vec<f64> = match get_wave_from_header(&h, Some(3)).map_err(fe)? { Wave::Int(v) => v.iter().map(|&x| x as f64).collect(), Wave::Float(v) => v };
    for k in ["CRVAL3", "CDELT3", "CRPIX3"] { if !h.contains(k) { return Err(format!("KeyError: \"Keyword '{k}' not found.\"")); } }
    if d.shape.len() != 3 { return Err(format!("ValueError: not enough values to unpack (expected 3, got {})", d.shape.len())); }
    let (nw, ny, nx) = (d.shape[0], d.shape[1], d.shape[2]);
    let (v, _, _) = get_data_from_fits(vel_map, 0).map_err(fe)?;
    let v = v.ok_or("Unsupported: velocity map without data")?;
    if v.shape.len() != 2 { return Err("Unsupported: velocity map is not 2-D".into()); }
    let (nyv, nxv) = (v.shape[0], v.shape[1]);
    if nx > nxv || ny > nyv { return Err("SystemExit".into()); }
    let plane = ny * nx;
    let cube32 = matches!(d.pixels, Pixels::F32(_));
    let data: Vec<f64> = match &d.pixels { Pixels::F32(a) => a.iter().map(|&x| x as f64).collect(), Pixels::F64(a) => a.clone(), _ => return Err("Unsupported: integer cube".into()) };
    let mut out = vec![0.0f64; data.len()];
    for ix in 0..nx {
        for iy in 0..ny {
            let factor: f64 = match &v.pixels {
                Pixels::F32(m) => { let vv = m[iy * nxv + ix] - fv as f32; (1.0f32 + vv / C_KMS as f32) as f64 }
                Pixels::F64(m) => { let vv = m[iy * nxv + ix] - fv; 1.0 + vv / C_KMS }
                _ => return Err("Unsupported: integer velocity map".into()),
            };
            let new_wave: Vec<f64> = wave.iter().map(|&w| w * factor).collect();
            let spec: Vec<f64> = (0..nw).map(|w| { let s = data[w * plane + iy * nx + ix]; if s.is_finite() { s } else { 0.0 } }).collect();
            let r = interp1d_linear_extrapolate(&wave, &spec, cube32, &new_wave)?;
            for w in 0..nw { out[w * plane + iy * nx + ix] = r[w]; }
        }
    }
    let pixels = if cube32 { Pixels::F32(out.iter().map(|&x| x as f32).collect()) } else { Pixels::F64(out) };
    let img = Image { shape: d.shape.clone(), pixels };
    array_to_fits(output, &img, false, HeaderArg::Header(&mut h), true, true, version, now).map_err(fe)
}

/// `np.loadtxt(fname, usecols=..., unpack=True)` (whitespace-delimited, '#' comments): one vector per used
/// column, with NumPy's error texts for bad floats and short rows.
pub fn loadtxt_columns(path: &std::path::Path, usecols: &[usize]) -> Result<Vec<Vec<f64>>, String> { loadtxt_columns_delim(path, usecols, None) }

/// `np.loadtxt(fname, usecols=..., unpack=True, delimiter=delim)`; `None` splits on whitespace. Delimited fields
/// are parsed with surrounding whitespace removed.
pub fn loadtxt_columns_delim(path: &std::path::Path, usecols: &[usize], delim: Option<char>) -> Result<Vec<Vec<f64>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut cols = vec![Vec::new(); usecols.len()];
    let mut row = 0;
    for line in text.split('\n') {
        let l = line.split('#').next().unwrap_or("");
        let toks: Vec<&str> = match delim { None => l.split_whitespace().collect(), Some(c) => if l.trim().is_empty() { Vec::new() } else { l.split(c).collect() } };
        if toks.is_empty() { continue; }
        for (k, &c) in usecols.iter().enumerate() {
            let t = toks.get(c).ok_or_else(|| format!("ValueError: invalid column index {c} at row {} with {} columns", row + 1, toks.len()))?;
            let v: f64 = t.trim().parse().map_err(|_| format!("ValueError: could not convert string '{t}' to float64 at row {row}, column {}.", c + 1))?;
            cols[k].push(v);
        }
        row += 1;
    }
    if row == 0 { return Err("Unsupported: empty coefficient file".into()); }
    Ok(cols)
}

/// `read_coeffs_CS(filename)`: (nc_max, ns) arrays (row-major) age, met, coeff, norm, e_norm, ml, Av and
/// coeff_mass = coeff * 10**ml.
pub struct CoeffsCs { pub shape: (usize, usize), pub age: Vec<f64>, pub met: Vec<f64>, pub coeff: Vec<f64>, pub norm: Vec<f64>,
                      pub e_norm: Vec<f64>, pub ml: Vec<f64>, pub av: Vec<f64>, pub coeff_mass: Vec<f64> }

/// NumPy float64 -> int64 cast on x86-64 (INT64_MIN for NaN/inf/out of range).
fn np_i64(v: f64) -> i64 { if v.is_finite() && v >= -9.223372036854775808e18 && v < 9.223372036854775808e18 { v as i64 } else { i64::MIN } }

pub fn read_coeffs_cs(path: &std::path::Path) -> Result<CoeffsCs, String> {
    let m = loadtxt_columns(path, &[0, 1, 2, 3, 4, 5, 6, 8])?;
    let ns = m[0].iter().filter(|&&v| v == 0.0).count();
    let nc_max = m[0].iter().map(|&v| np_i64(v)).max().unwrap() + 1;
    let size = m[0].len();
    if nc_max < 0 || ns as i64 * nc_max != size as i64 {
        return Err(format!("ValueError: cannot reshape array of size {size} into shape ({ns},{nc_max})"));
    }
    let nc = nc_max as usize;
    let t = |v: &Vec<f64>| -> Vec<f64> { (0..nc).flat_map(|c| (0..ns).map(move |s| v[s * nc + c])).collect() };
    let (age, met, coeff, norm, e_norm, ml, av) = (t(&m[1]), t(&m[2]), t(&m[3]), t(&m[4]), t(&m[7]), t(&m[5]), t(&m[6]));
    let coeff_mass = coeff.iter().zip(&ml).map(|(&c, &l)| c * crate::redshift::np_scalar_pow(10.0, l)).collect();
    Ok(CoeffsCs { shape: (nc, ns), age, met, coeff, norm, e_norm, ml, av, coeff_mass })
}

fn pixels_f64(p: &Pixels) -> Vec<f64> {
    match p {
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::F64(v) => v.clone(),
    }
}

/// `np.zeros_like(seg)` with chosen pixels set to small integer labels.
fn labels_like(seg: &Pixels, n: usize, set: &[(usize, u8)]) -> Pixels {
    macro_rules! mk { ($t:ty, $c:ident) => {{ let mut v = vec![0 as $t; n]; for &(k, l) in set { v[k] = l as $t; } Pixels::$c(v) }}; }
    match seg { Pixels::U8(_) => mk!(u8, U8), Pixels::I16(_) => mk!(i16, I16), Pixels::I32(_) => mk!(i32, I32), Pixels::I64(_) => mk!(i64, I64),
                Pixels::F32(_) => mk!(f32, F32), Pixels::F64(_) => mk!(f64, F64) }
}

/// `seg.max().astype('int')` for any pixel type (float NaN/inf -> INT64_MIN).
fn seg_max_int(seg: &Pixels) -> i64 {
    match seg {
        Pixels::F32(v) => { if v.iter().any(|x| x.is_nan()) { i64::MIN } else { np_i64(v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64) } }
        Pixels::F64(v) => { if v.iter().any(|x| x.is_nan()) { i64::MIN } else { np_i64(v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))) } }
        other => pixels_f64(other).into_iter().map(|x| x as i64).max().unwrap_or(i64::MIN),
    }
}

fn load_img(p: &std::path::Path) -> Result<(Image, crate::pyfits::Header), String> {
    let (d, h, _) = get_data_from_fits(p, 0).map_err(|e| format!("{e:?}"))?;
    Ok((d.ok_or("TypeError: 'NoneType' object has no attribute 'shape'")?, h))
}

fn cube_header_values(h: &crate::pyfits::Header) -> Result<(Vec<f64>, [crate::pyfits::Value; 3]), String> {
    let wave: Vec<f64> = match get_wave_from_header(h, Some(3)).map_err(|e| format!("{e:?}"))? { Wave::Int(v) => v.iter().map(|&x| x as f64).collect(), Wave::Float(v) => v };
    let g = |k: &str| h.get(k).cloned().ok_or(format!("KeyError: \"Keyword '{k}' not found.\""));
    Ok((wave, [g("CRVAL3")?, g("CDELT3")?, g("CRPIX3")?]))
}

fn write_wcs1(path: &std::path::Path, vals: &[crate::pyfits::Value; 3], version: &str, now: f64) -> Result<(), String> {
    for (k, v) in ["CRVAL1", "CDELT1", "CRPIX1"].iter().zip(vals) {
        crate::pyfits::write_img_header(path, &[k], &[Some(v.clone())], &[None], None, version, now).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

/// numpy `savetxt` `'%.18g'`.
fn g18(x: f64) -> String { crate::npcompat::py_format_g(x, 18) }

/// `spec_extract_cube(input_fits, segmentation_fits, output_rss_fits, diffuse_output)` with `now`/`version` as in
/// `array_to_fits`. Label-0 spaxels are added to `out[-1]` (the last spectrum), as NumPy's wrap-around makes the
/// reference do; non-finite cube values are zeroed. Prints are not reproduced; the dimension check returns
/// "SystemExit"; `ns <= 0` reproduces the reference's UnboundLocalError after writing the `.pt.txt` header line.
pub fn spec_extract_cube(input: &std::path::Path, seg_fits: &std::path::Path, output_rss_fits: &str, diffuse_output: Option<&str>, version: &str, now: f64)
                         -> Result<(), String> {
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let diffuse = diffuse_output.unwrap_or("diffuse.fits");
    let (d, h) = load_img(input)?;
    let (_wave, wcs) = cube_header_values(&h)?;
    if d.shape.len() != 3 { return Err(format!("ValueError: not enough values to unpack (expected 3, got {})", d.shape.len())); }
    let (nw, ny, nx) = (d.shape[0], d.shape[1], d.shape[2]);
    let (seg, _) = load_img(seg_fits)?;
    if seg.shape.len() != 2 { return Err("Unsupported: segmentation is not 2-D".into()); }
    let (nys, nxs) = (seg.shape[0], seg.shape[1]);
    if nx > nxs || ny > nys { return Err("SystemExit".into()); }
    let segv = pixels_f64(&seg.pixels);
    let ns = seg_max_int(&seg.pixels);
    let data: Vec<f64> = match &d.pixels { Pixels::F32(_) | Pixels::F64(_) => pixels_f64(&d.pixels), _ => return Err("Unsupported: integer cube".into()) };
    let plane = ny * nx;
    let mut inv: Vec<(usize, u8)> = Vec::new();
    let (mut x, mut y, mut npt) = (vec![0i64; ns.max(0) as usize], vec![0i64; ns.max(0) as usize], vec![0i64; ns.max(0) as usize]);
    if ns > 0 {
        let nsu = ns as usize;
        let mut out = vec![0.0f64; nsu * nw];
        for ix in 0..nx {
            for iy in 0..ny {
                let spec_i = crate::pyfit3d_stats::py_int(segv[iy * nxs + ix])?;
                if spec_i == 0 { inv.push((iy * nxs + ix, 1)); }
                let o = spec_i - 1;
                let row = if o < 0 { o + ns } else { o };
                if row < 0 || row >= ns { return Err(format!("IndexError: index {o} is out of bounds for axis 0 with size {ns}")); }
                for w in 0..nw {
                    let v = data[w * plane + iy * nx + ix];
                    out[row as usize * nw + w] += if v.is_finite() { v } else { 0.0 };
                }
                if o >= 0 { x[o as usize] += ix as i64; y[o as usize] += iy as i64; npt[o as usize] += 1; }
            }
        }
        if nsu < 2 { return Err(format!("IndexError: index 1 is out of bounds for axis 0 with size {nsu}")); }
        let rss = Image { shape: vec![nsu, nw], pixels: Pixels::F64(out) };
        array_to_fits(std::path::Path::new(output_rss_fits), &rss, false, HeaderArg::None, true, true, version, now).map_err(fe)?;
        write_wcs1(std::path::Path::new(output_rss_fits), &wcs, version, now)?;
        let invimg = Image { shape: seg.shape.clone(), pixels: labels_like(&seg.pixels, segv.len(), &inv) };
        array_to_fits(std::path::Path::new(diffuse), &invimg, false, HeaderArg::None, true, true, version, now).map_err(fe)?;
    }
    let size = (((nx * nx + ny * ny) as f64).sqrt()) / (2 * ns) as f64;
    let txt = output_rss_fits.replace("fits", "pt.txt");
    let mut body = format!("C {} {} 0\n", crate::npcompat::py_repr_f64(size), crate::npcompat::py_repr_f64(size));
    if ns <= 0 {
        std::fs::write(&txt, body).map_err(|e| format!("OSError: {e}"))?;
        return Err("UnboundLocalError: cannot access local variable 'x' where it is not associated with a value".into());
    }
    for k in 0..ns as usize {
        body.push_str(&format!("{} {} {} 1\n", k, g18(x[k] as f64 / npt[k] as f64), g18(y[k] as f64 / npt[k] as f64)));
    }
    std::fs::write(&txt, body).map_err(|e| format!("OSError: {e}"))
}

/// `spec_extract_diffuse(input_fits, Ha_map_fits, segmentation_diffuse_fits, output_rss_fits, lower_limit)` with
/// `now`/`version`. Float32/float64 flux maps; `Ha * seg` follows NumPy promotion. The statistics (mean, std, the
/// 0.5*sig bands) are evaluated in that dtype with the Python scalars weak (NEP 50). Writes `test.int.fits`,
/// the RSS, its `.spec` text and `seg.<segmentation_diffuse_fits>`, like the reference. Maps whose shape differs
/// from the segmentation are refused (Python would raise a broadcasting ValueError or broadcast).
#[allow(clippy::too_many_arguments)]
pub fn spec_extract_diffuse(input: &std::path::Path, ha_fits: &std::path::Path, seg_fits: &str, output_rss_fits: &str, lower_limit: Option<f64>,
                            version: &str, now: f64) -> Result<(), String> {
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let lower = lower_limit.unwrap_or(0.0);
    let spec_out = output_rss_fits.replace("fits", "spec").replace(".gz", "");
    let (d, h) = load_img(input)?;
    let (wave, wcs) = cube_header_values(&h)?;
    if d.shape.len() != 3 { return Err(format!("ValueError: not enough values to unpack (expected 3, got {})", d.shape.len())); }
    let (nw, ny, nx) = (d.shape[0], d.shape[1], d.shape[2]);
    let (ha, _) = load_img(ha_fits)?;
    let (seg, _) = load_img(std::path::Path::new(seg_fits))?;
    if ha.shape.len() != 2 || seg.shape.len() != 2 { return Err("Unsupported: maps are not 2-D".into()); }
    if ha.shape != seg.shape { return Err("Unsupported: flux map and segmentation shapes differ".into()); }
    let (nys, nxs) = (seg.shape[0], seg.shape[1]);
    let n = nys * nxs;
    let segv = pixels_f64(&seg.pixels);
    // result dtype of Ha * seg: float32 only for float32 maps with float32/uint8/int16 segmentations
    let f32_out = matches!(ha.pixels, Pixels::F32(_)) && matches!(seg.pixels, Pixels::F32(_) | Pixels::U8(_) | Pixels::I16(_));
    let hav = match &ha.pixels { Pixels::F32(_) | Pixels::F64(_) => pixels_f64(&ha.pixels), _ => return Err("Unsupported: integer flux map".into()) };
    let tmp: Vec<f64> = (0..n).map(|k| if f32_out { (hav[k] as f32 * segv[k] as f32) as f64 } else { hav[k] * segv[k] }).collect();
    let tmp_img = Image { shape: seg.shape.clone(), pixels: if f32_out { Pixels::F32(tmp.iter().map(|&v| v as f32).collect()) } else { Pixels::F64(tmp.clone()) } };
    array_to_fits(std::path::Path::new("test.int.fits"), &tmp_img, false, HeaderArg::None, true, true, version, now).map_err(fe)?;
    let lim = if f32_out { lower as f32 as f64 } else { lower };
    let fsel: Vec<f64> = tmp.iter().copied().filter(|&v| v > lim).collect();
    let (med, mut sig) = if f32_out {
        let f: Vec<f32> = fsel.iter().map(|&v| v as f32).collect();
        let nf = f.len() as f32;
        let m = crate::npcompat::np_sum(&f) / nf;
        let dev: Vec<f32> = f.iter().map(|&v| { let t = v - m; t * t }).collect();
        (m as f64, ((crate::npcompat::np_sum(&dev) / nf).sqrt()) as f64)
    } else {
        let nf = fsel.len() as f64;
        let m = crate::npcompat::np_sum(&fsel) / nf;
        let dev: Vec<f64> = fsel.iter().map(|&v| { let t = v - m; t * t }).collect();
        (m, (crate::npcompat::np_sum(&dev) / nf).sqrt())
    };
    if med < sig { sig = if f32_out { (0.95f32 * med as f32) as f64 } else { 0.95 * med }; }
    let half = if f32_out { (0.5f32 * sig as f32) as f64 } else { 0.5 * sig };
    let (lo_b, hi_b) = if f32_out { ((med as f32 - half as f32) as f64, (med as f32 + half as f32) as f64) } else { (med - half, med + half) };
    let data: Vec<f64> = match &d.pixels { Pixels::F32(_) | Pixels::F64(_) => pixels_f64(&d.pixels), _ => return Err("Unsupported: integer cube".into()) };
    let plane = ny * nx;
    let mut out = vec![0.0f64; 3 * nw];
    let mut set: Vec<(usize, u8)> = Vec::new();
    for ix in 0..nx {
        for iy in 0..ny {
            if iy >= nys || ix >= nxs { return Err(format!("IndexError: index {} is out of bounds for axis {} with size {}", if iy >= nys { iy } else { ix }, if iy >= nys { 0 } else { 1 }, if iy >= nys { nys } else { nxs })); }
            let k = iy * nxs + ix;
            let hv = tmp[k];
            let mut o: i64 = -1;
            if hv > lim && hv < lo_b { o = 0; set.push((k, 1)); }
            let dist = if f32_out { (hv as f32 - med as f32).abs() as f64 } else { (hv - med).abs() };
            if dist <= half { o = 1; set.push((k, 2)); }
            if hv > hi_b { o = 2; set.push((k, 3)); }
            if o >= 0 {
                for w in 0..nw { let v = data[w * plane + iy * nx + ix]; out[o as usize * nw + w] += if v.is_finite() { v } else { 0.0 }; }
            }
        }
    }
    let rss = Image { shape: vec![3, nw], pixels: Pixels::F64(out.clone()) };
    array_to_fits(std::path::Path::new(output_rss_fits), &rss, false, HeaderArg::None, true, true, version, now).map_err(fe)?;
    write_wcs1(std::path::Path::new(output_rss_fits), &wcs, version, now)?;
    let mut body = String::new();
    for w in 0..nw {
        let s = ((0.0 + out[w]) + out[nw + w]) + out[2 * nw + w];
        let wl = wave.get(w).copied().ok_or_else(|| format!("IndexError: index {w} is out of bounds"))?;
        body.push_str(&format!("{} {} {}\n", w + 1, crate::pyfit3d_stats::py_int(wl)?, g18(s)));
    }
    std::fs::write(&spec_out, body).map_err(|e| format!("OSError: {e}"))?;
    let segimg = Image { shape: seg.shape.clone(), pixels: labels_like(&seg.pixels, n, &set) };
    array_to_fits(std::path::Path::new(&format!("seg.{seg_fits}")), &segimg, false, HeaderArg::None, true, true, version, now).map_err(fe)
}

const SOLAR_Z: f64 = 0.02; // __solar_metallicity__

fn idx_err(i: usize, axis: usize, n: usize) -> String { format!("IndexError: index {i} is out of bounds for axis {axis} with size {n}") }

fn write_map(name: &str, ny: usize, nx: usize, v: &[f64], version: &str, now: f64) -> Result<(), String> {
    let img = Image { shape: vec![ny, nx], pixels: Pixels::F64(v.to_vec()) };
    array_to_fits(std::path::Path::new(name), &img, false, HeaderArg::None, true, true, version, now).map_err(|e| format!("{e:?}"))
}

fn set_key(name: &str, key: &str, v: f64, version: &str, now: f64) -> Result<(), String> {
    crate::pyfits::write_img_header(std::path::Path::new(name), &[key], &[Some(crate::pyfits::Value::NpFloat(v))], &[None], None, version, now)
        .map_err(|e| format!("{e:?}"))
}

fn load_seg2(p: &std::path::Path) -> Result<(Vec<f64>, Pixels, usize, usize), String> {
    let (s, _) = load_img(p)?;
    if s.shape.len() != 2 { return Err(format!("ValueError: {} values to unpack (expected 2, got {})", if s.shape.len() < 2 { "not enough" } else { "too many" }, s.shape.len())); }
    Ok((pixels_f64(&s.pixels), s.pixels, s.shape[0], s.shape[1]))
}

/// `map_auto_ssp_AGE_MET_rnd_seg(auto_ssp_output_filename, segmentation_fits, output_prefix, central_wavelength,
/// inst_disp)` with `now`/`version`. Reads `coeffs_<auto_ssp_output_filename>` (prefix on the whole string) and
/// the comma-separated fit table, then writes the 25 maps and the NORM/eNORM planes with AGE/MET keywords, in
/// the reference order. A one-row table makes the per-region columns scalars ("invalid index to scalar variable").
pub fn map_auto_ssp_age_met_rnd_seg(auto_ssp_output: &str, seg_fits: &std::path::Path, prefix: &str, central_wavelength: f64, inst_disp: f64,
                                    version: &str, now: f64) -> Result<(), String> {
    let (seg, _, ny, nx) = load_seg2(seg_fits)?;
    let n = ny * nx;
    let co = read_coeffs_cs(std::path::Path::new(&format!("coeffs_{auto_ssp_output}")))?;
    let (nc, ns) = co.shape;
    let at = |v: &Vec<f64>, c: usize, s: usize| v[c * ns + s];
    let sum_mass: Vec<f64> = (0..ns).map(|s| crate::npcompat::np_sum(&(0..nc).map(|c| at(&co.coeff_mass, c, s)).collect::<Vec<f64>>())).collect();
    let m = loadtxt_columns_delim(std::path::Path::new(auto_ssp_output), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14], Some(','))?;
    let nr = m[0].len();
    let scalar = nr == 1;
    let vel_s: Vec<f64> = m[7].iter().map(|&v| v * C_KMS).collect();
    let e_vel_s: Vec<f64> = m[8].iter().map(|&v| v * C_KMS).collect();
    let disp_s: Vec<f64> = m[9].iter().zip(&m[7]).map(|(&d, &v)| d / (1.0 + v)).collect();
    let e_disp_s: Vec<f64> = m[10].iter().map(|v| v.abs()).collect();
    let z = || vec![0.0f64; n];
    let (mut chi, mut age, mut age_mass, mut e_age, mut age_lum, mut e_age_lum, mut age_lum_m) = (z(), z(), z(), z(), z(), z(), z());
    let (mut met_lum, mut met_mass, mut met_lum1, mut met_lum2, mut e_met_lum2, mut met, mut e_met) = (z(), z(), z(), z(), z(), z(), z());
    let (mut av, mut e_av, mut disp, mut vel, mut e_disp, mut e_vel, mut flux, mut e_flux) = (z(), z(), z(), z(), z(), z(), z(), z());
    let (mut ml, mut mass, mut disp_km, mut e_disp_km) = (z(), z(), z(), z());
    let mut norm = vec![0.0f64; nc * n];
    let mut e_norm = vec![0.0f64; nc * n];
    for ix in 0..nx {
        for iy in 0..ny {
            let k = iy * nx + ix;
            let si = crate::pyfit3d_stats::py_int(seg[k])?;
            if si <= 0 { continue; }
            let s = (si - 1) as usize;
            if scalar { return Err("IndexError: invalid index to scalar variable.".into()); }
            if s >= nr { return Err(idx_err(s, 0, nr)); }
            chi[k] = m[0][s]; age[k] = m[1][s]; met[k] = m[3][s]; av[k] = m[5][s]; vel[k] = vel_s[s]; disp[k] = disp_s[s];
            disp_km[k] = if disp_s[s] > inst_disp { (disp_s[s] * disp_s[s] - inst_disp * inst_disp).abs().sqrt() / central_wavelength * C_KMS } else { 0.0 };
            flux[k] = m[11][s]; e_age[k] = m[2][s]; e_met[k] = m[4][s]; e_av[k] = m[6][s]; e_vel[k] = e_vel_s[s]; e_disp[k] = e_disp_s[s];
            e_disp_km[k] = e_disp_s[s] / central_wavelength * C_KMS;
            e_flux[k] = m[12][s];
            if nc > 0 && s >= ns { return Err(idx_err(s, 1, ns)); }
            for c in 0..nc {
                let (cf, cm) = (at(&co.coeff, c, s), at(&co.coeff_mass, c, s));
                norm[c * n + k] = cf;
                e_norm[c * n + k] = at(&co.e_norm, c, s);
                let (age_now, met_now) = (at(&co.age, c, 0), at(&co.met, c, 0));
                age_lum[k] += cf * age_now.log10();
                if sum_mass[s] > 0.0 {
                    age_mass[k] += cm * (age_now.log10() / sum_mass[s]);
                    ml[k] += cf * at(&co.ml, c, s);
                    mass[k] += cf * crate::redshift::np_scalar_pow(10.0, at(&co.ml, c, s)) * m[11][s] * 1e-16;
                }
                met_lum[k] += cf * met_now;
                met_lum1[k] += at(&co.norm, c, s) * (met_now / SOLAR_Z).log10();
                met_lum2[k] += cf * (met_now / SOLAR_Z).log10();
                if sum_mass[s] > 0.0 { met_mass[k] += cm * (met_now / SOLAR_Z).log10() / sum_mass[s]; }
            }
            if met[k] > 0.0 { e_met_lum2[k] = e_met[k] / met[k]; }
            if age_lum[k] > 0.0 { e_age_lum[k] = e_age[k] / age_lum[k]; }
            age_lum[k] = 9.0 + age_lum[k];
            age_lum_m[k] = 9.0 + age_mass[k];
            met_lum[k] = (met_lum[k] / SOLAR_Z).log10();
        }
    }
    let maps: [(&str, &Vec<f64>); 25] = [("chi_ssp", &chi), ("age_ssp", &age), ("age_mass_ssp", &age_mass), ("e_age_ssp", &e_age), ("log_age_yr_ssp", &age_lum),
        ("e_log_age_yr_ssp", &e_age_lum), ("log_age_yr_mass_ssp", &age_lum_m), ("met_ssp", &met), ("met_ZH_mass_ssp", &met_mass), ("met_ZH_ssp", &met_lum2),
        ("e_met_ZH_ssp", &e_met_lum2), ("Av_ssp", &av), ("disp_ssp", &disp), ("disp_km_h_ssp", &disp_km), ("vel_ssp", &vel), ("flux_ssp", &flux),
        ("e_met_ssp", &e_met), ("e_Av_ssp", &e_av), ("e_disp_ssp", &e_disp), ("e_disp_km_h_ssp", &e_disp_km), ("e_vel_ssp", &e_vel), ("e_flux_ssp", &e_flux),
        ("mass_ssp", &mass), ("ml_ssp", &ml), ("", &met_lum1)];
    for (suffix, v) in maps.iter().take(24) { write_map(&format!("{prefix}_{suffix}.fits"), ny, nx, v, version, now)?; }
    let _ = &maps[24]; // met_lumI is computed but never written by the reference
    for c in 0..nc {
        for (tag, src) in [("NORM", &norm), ("eNORM", &e_norm)] {
            let f = format!("{prefix}_{tag}_{c}_ssp.fits");
            write_map(&f, ny, nx, &src[c * n..(c + 1) * n], version, now)?;
            set_key(&f, "AGE", at(&co.age, c, 0), version, now)?;
            set_key(&f, "MET", at(&co.met, c, 0), version, now)?;
        }
    }
    Ok(())
}

/// Python `eval` of a numeric token: int literal, float literal (via the readers' float eval) or a bare name
/// (NameError). Anything else is refused.
#[derive(Clone, Copy, Debug)]
enum PyNum { Int(i64), Float(f64) }
impl PyNum { fn f(self) -> f64 { match self { PyNum::Int(i) => i as f64, PyNum::Float(x) => x } } }

fn eval_num(tok: &str) -> Result<PyNum, String> {
    let body = tok.trim_start_matches(['+', '-']);
    if !body.is_empty() && body.chars().all(|c| c.is_ascii_digit() || c == '_') && body.as_bytes()[0] != b'_' && !body.ends_with('_') && !body.contains("__") {
        let digits: String = body.chars().filter(|&c| c != '_').collect();
        if digits.len() > 1 && digits.starts_with('0') && digits.chars().any(|c| c != '0') {
            return Err("SyntaxError: leading zeros in decimal integer literals are not permitted; use an 0o prefix for octal integers".into());
        }
        let neg = tok[..tok.len() - body.len()].matches('-').count() % 2 == 1;
        let v: i64 = digits.parse().map_err(|_| format!("Unsupported: eval of {tok:?}"))?;
        return Ok(PyNum::Int(if neg { -v } else { v }));
    }
    if tok.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && tok.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("NameError: name '{tok}' is not defined"));
    }
    crate::fit3d_cube_readers::eval_float_pub(tok).map(PyNum::Float)
}

/// `int(x)` of an evaluated number.
fn py_int_num(x: PyNum) -> Result<i64, String> {
    match x { PyNum::Int(i) => Ok(i), PyNum::Float(f) if f.is_infinite() => Err("OverflowError: cannot convert float infinity to integer".into()),
              PyNum::Float(f) => crate::pyfit3d_stats::py_int(f) }
}

struct Eline { cw: PyNum, flux: f64, e_flux: f64, sigma: f64, e_sigma: f64, v0: f64, e_v0: f64 }

/// `map_auto_ssp_rnd_seg(input_elines, segmentation_fits, output_prefix, inst_disp, wave_norm)` with
/// `now`/`version`: runs `map_auto_ssp_AGE_MET_rnd_seg` on `input_elines.replace('elines_', '')` and then writes
/// the per-line flux/eflux/disp/disp_km_h/vel maps with CRVAL1. The reference parser (comment skipping inside
/// the `for` loop, `eval` of tokens, model sets without 'eline' giving KeyError) is followed.
#[allow(clippy::too_many_arguments)]
pub fn map_auto_ssp_rnd_seg(input_elines: &str, seg_fits: &std::path::Path, prefix: &str, inst_disp: Option<f64>, wave_norm: Option<f64>,
                            version: &str, now: f64) -> Result<(), String> {
    let inst_disp = inst_disp.unwrap_or(2.45);
    let wave_norm = wave_norm.unwrap_or(4275.0);
    let (seg, segpix, ny, nx) = load_seg2(seg_fits)?;
    let n = ny * nx;
    map_auto_ssp_age_met_rnd_seg(&input_elines.replace("elines_", ""), seg_fits, prefix, wave_norm, inst_disp, version, now)?;
    let text = std::fs::read_to_string(input_elines).map_err(|e| format!("FileNotFoundError: {e}"))?;
    // Python text-mode universal newlines: lines keep a trailing '\n'
    let norm_text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<&str> = norm_text.split_inclusive('\n').collect();
    lines.reverse(); // pop() from the end gives the next line
    let mut models: Vec<Option<Vec<Eline>>> = Vec::new();
    while let Some(first) = lines.pop() {
        let mut line = first;
        while line.starts_with('#') { line = lines.pop().unwrap_or(""); }
        if line.is_empty() { continue; }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() != 2 { return Err(format!("ValueError: {} values to unpack (expected 2{})", if toks.len() < 2 { "not enough" } else { "too many" },
                                                  if toks.len() < 2 { format!(", got {}", toks.len()) } else { String::new() })); }
        let nm = match eval_num(toks[0])? { PyNum::Int(i) => i, PyNum::Float(_) => return Err("TypeError: 'float' object cannot be interpreted as an integer".into()) };
        let mut el: Option<Vec<Eline>> = None;
        for _ in 0..nm.max(0) {
            let l = lines.pop().unwrap_or("");
            let s: Vec<&str> = l.split_whitespace().collect();
            let model = *s.first().ok_or("IndexError: list index out of range")?;
            let g = |i: usize| -> Result<PyNum, String> { eval_num(s.get(i).ok_or("IndexError: list index out of range")?) };
            if model == "eline" {
                let vals = (1..=8).map(g).collect::<Result<Vec<_>, _>>()?;
                el.get_or_insert_with(Vec::new).push(Eline { cw: vals[0], flux: vals[2].f(), e_flux: vals[3].f(), sigma: vals[4].f(), e_sigma: vals[5].f(),
                                                           v0: vals[6].f(), e_v0: vals[7].f() });
            } else if model == "poly1d" { g(1)?; g(2)?; }
        }
        models.push(el);
    }
    let n_models = models.len();
    let ns = seg_max_int(&segpix);
    let q = n_models as f64 / ns as f64;
    if q.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if q.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    let nms = q.trunc() as i64;
    let elines = |i: usize| -> Result<&Vec<Eline>, String> {
        models.get(i).ok_or("IndexError: list index out of range")?.as_ref().ok_or_else(|| "KeyError: 'eline'".to_string())
    };
    let mut n_el = 0usize;
    for i in 0..nms.max(0) as usize { n_el += elines(i)?.len(); }
    if nms <= 0 { return Err("TypeError: 'float' object cannot be interpreted as an integer".into()); }
    let nsu = ns as usize;
    let mut wave = vec![0.0f64; n_el];
    let mut name: Vec<Option<String>> = vec![None; n_el];
    let z = || vec![0.0f64; n_el * nsu];
    let (mut fl, mut efl, mut sig, mut esig, mut vl, mut evl) = (z(), z(), z(), z(), z(), z());
    let (mut i_s, mut i_el) = (0usize, 0usize);
    for i_mod in 0..n_models {
        let prev = i_s;
        i_s = i_mod / nms as usize;
        if i_s != prev { i_el = 0; }
        for e in elines(i_mod)? {
            if i_el >= n_el { return Err(idx_err(i_el, 0, n_el)); }
            wave[i_el] = e.cw.f();
            if wave[i_el] != 0.0 { name[i_el] = Some(py_int_num(e.cw)?.to_string()); }
            if i_s >= nsu { return Err(idx_err(i_s, 1, nsu)); }
            let p = i_el * nsu + i_s;
            fl[p] = e.flux; efl[p] = e.e_flux; sig[p] = e.sigma; esig[p] = e.e_sigma; vl[p] = e.v0; evl[p] = e.e_v0;
            i_el += 1;
        }
    }
    let zz = || vec![0.0f64; n_el * n];
    let (mut f_m, mut ef_m, mut v_m, mut d_m, mut dk_m) = (zz(), zz(), zz(), zz(), zz());
    for ix in 0..nx {
        for iy in 0..ny {
            let k = iy * nx + ix;
            let si = crate::pyfit3d_stats::py_int(seg[k])?;
            if si <= 0 { continue; }
            let s = (si - 1) as usize;
            for im in 0..n_el {
                if s >= nsu { return Err(idx_err(s, 1, nsu)); }
                let p = im * nsu + s;
                f_m[im * n + k] = fl[p]; ef_m[im * n + k] = efl[p]; d_m[im * n + k] = sig[p];
                dk_m[im * n + k] = if sig[p] > inst_disp {
                    let w = match &name[im] { Some(t) => t.parse::<i64>().map_err(|_| format!("Unsupported: eval of {t:?}"))?,
                                              None => return Err("TypeError: eval() arg 1 must be a string, bytes or code object".into()) };
                    (sig[p] * sig[p] - inst_disp * inst_disp).sqrt() / w as f64 * C_KMS
                } else { 0.0 };
                v_m[im * n + k] = vl[p];
            }
        }
    }
    let _ = (&esig, &evl); // e_sigma/e_v0 are collected but never written by the reference
    for im in 0..n_el {
        let wn = name[im].clone().unwrap_or_else(|| "None".into());
        for (tag, src) in [("flux", &f_m), ("eflux", &ef_m), ("disp", &d_m), ("disp_km_h", &dk_m), ("vel", &v_m)] {
            let f = format!("{prefix}_{tag}_{wn}.fits");
            write_map(&f, ny, nx, &src[im * n..(im + 1) * n], version, now)?;
            set_key(&f, "CRVAL1", wave[im], version, now)?;
        }
    }
    Ok(())
}

/// Python `format(x, '.4f')`.
fn f4(x: f64) -> String { if x.is_nan() { "nan".into() } else if x.is_infinite() { if x > 0.0 { "inf".into() } else { "-inf".into() } } else { format!("{x:.4}") } }

/// `np.unique` of float64 values: sorted, duplicates removed, NaNs collapsed into one trailing NaN.
fn np_unique_f64(v: &[f64]) -> Vec<f64> {
    let mut a: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    a.dedup_by(|x, y| x == y);
    if v.iter().any(|x| x.is_nan()) { a.push(f64::NAN); }
    a
}

fn load_any(path: &str) -> Result<(Vec<f64>, Vec<usize>), String> {
    let (img, _) = load_img(std::path::Path::new(path)).map_err(|e| if std::path::Path::new(path).exists() { e } else { format!("FileNotFoundError: [Errno 2] No such file or directory: '{path}'") })?;
    Ok((pixels_f64(&img.pixels), img.shape))
}

/// `sum_mass_age(name, output_csv_filename)` with `now`/`version`. Writes the Mass/eMass/Mass_dust_cor/ML,
/// per-age and per-metallicity maps and `sum_mass_age.<name>.pack.csv`. The summary goes to
/// `output_csv_filename`, or is returned (stdout) for `None`. Only float64 flux maps are supported; maps of
/// another shape than the flux map are refused (NumPy would broadcast or raise). The coefficient filter
/// keeps the first row per ID string, as the reference does.
pub fn sum_mass_age(name: &str, output_csv: Option<&str>, version: &str, now: f64) -> Result<Option<String>, String> {
    if let Some(p) = output_csv { std::fs::write(p, "").map_err(|e| format!("OSError: {e}"))?; }
    let fpath = format!("map.CS.{name}_flux_ssp.fits.gz");
    if !std::path::Path::new(&fpath).is_file() { return Err("AttributeError: 'str' object has no attribute 'shape'".into()); }
    let (fimg, _) = load_img(std::path::Path::new(&fpath))?;
    if fimg.shape.len() != 2 { return Err("Unsupported: flux map is not 2-D".into()); }
    let flux = match &fimg.pixels { Pixels::F64(v) => v.clone(), _ => return Err("Unsupported: non-float64 flux map".into()) };
    let (ny, nx) = (fimg.shape[0], fimg.shape[1]);
    let n = ny * nx;
    let mf = format!("mask.{name}.V.fits.gz");
    let mask = if std::path::Path::new(&mf).is_file() {
        let (m, sh) = load_any(&mf)?;
        if sh != fimg.shape { return Err("Unsupported: mask shape differs from the flux map".into()); }
        m
    } else { vec![1.0; n] };
    let zcol = loadtxt_columns_delim(std::path::Path::new(&format!("auto_ssp.CS.{name}.rss.out")), &[7], Some(','))?;
    let redshift = crate::npcompat::np_median(&zcol[0]);
    let cosmo = crate::dap_misc::get_cosmo(redshift, 71.0, 0.27, 0.73).map_err(|e| format!("{e:?}"))?;
    let ld = crate::redshift::np_scalar_pow(10.0, (cosmo.dm - 25.0) / 5.0) * 3.08567758e+24;
    let lf = 4.0 * std::f64::consts::PI * (ld * ld) * 1e-16 / 3.826e33;
    let mut pack = String::from("# (1) ID\n# (2) File\n# (3) Description\n# (4) Type\n# (5) units\n");
    let pack_path = format!("sum_mass_age.{name}.pack.csv");
    std::fs::write(&pack_path, "").map_err(|e| format!("OSError: {e}"))?;
    // filter_coeffs + genfromtxt(usecols=(1, 2, 5))
    let text = std::fs::read_to_string(format!("coeffs_auto_ssp.CS.{name}.rss.out")).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let (mut seen, mut ages, mut mets, mut mls) = (Vec::<String>::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ncols = None;
    for raw in text.replace("\r\n", "\n").replace('\r', "\n").split_inclusive('\n') {
        if raw.starts_with('#') { continue; }
        let line = raw.replace('\t', " ");
        let line = line.trim();
        let toks: Vec<&str> = line.split(' ').filter(|t| !t.is_empty()).collect();
        let id = toks.first().ok_or("IndexError: list index out of range")?.to_string();
        if seen.contains(&id) { continue; }
        seen.push(id);
        let c = toks.len();
        if c < 6 || *ncols.get_or_insert(c) != c { return Err("Unsupported: coefficient rows with fewer than 6 or varying columns".into()); }
        let g = |i: usize| crate::redshift::py_float_token(toks[i]).unwrap_or(f64::NAN);
        ages.push(g(1)); mets.push(g(2)); mls.push(g(5));
    }
    let (age_u, met_u) = (np_unique_f64(&ages), np_unique_f64(&mets));
    let nm = ages.len();
    if nm == 1 { return Err("TypeError: len() of unsized object".into()); }
    let mut out = format!("# N={nm} models\n# N.AGE={}\n# N.MET={}\n", age_u.len(), met_u.len());
    let flush = |out: &str| -> Result<Option<String>, String> {
        match output_csv { Some(p) => { std::fs::write(p, out).map_err(|e| format!("OSError: {e}"))?; Ok(None) } None => Ok(Some(out.to_string())) }
    };
    let (mut ml_yx, mut mass, mut e_mass) = (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    let mut cube = vec![0.0f64; nm * n];
    let mut e_cube = vec![0.0f64; nm * n];
    let mut i_pack = 1;
    for im in 0..nm {
        let (mut m, sh) = load_any(&format!("map.CS.{name}_NORM_{im}_ssp.fits.gz"))?;
        let (mut em, esh) = load_any(&format!("map.CS.{name}_eNORM_{im}_ssp.fits.gz"))?;
        if sh != fimg.shape || esh != fimg.shape { return Err("Unsupported: NORM map shape differs from the flux map".into()); }
        for x in m.iter_mut().chain(em.iter_mut()) { if !x.is_finite() { *x = 0.0; } }
        let fact = crate::redshift::np_scalar_pow(10.0, mls[im]);
        for k in 0..n {
            let fy = fact * flux[k];
            ml_yx[k] += m[k] * fact;
            mass[k] += m[k] * fy;
            e_mass[k] += em[k] * fy;
        }
        cube[im * n..(im + 1) * n].copy_from_slice(&m);
        e_cube[im * n..(im + 1) * n].copy_from_slice(&em);
        pack.push_str(&format!("{i_pack},map.CS.NAME_NORM_{im}_ssp.fits.gz,Luminosity Fraction for age-met {}-{} SSP, flux, fraction\n", f4(ages[im]), f4(mets[im])));
        i_pack += 1;
    }
    if nm == 0 {
        flush(&out)?;
        std::fs::write(&pack_path, &pack).map_err(|e| format!("OSError: {e}"))?;
        return Err("UnboundLocalError: cannot access local variable 'cube__myx' where it is not associated with a value".into());
    }
    for im in 0..nm { for k in 0..n { cube[im * n + k] *= mask[k]; e_cube[im * n + k] *= mask[k]; } }
    let (av, ash) = load_any(&format!("map.CS.{name}_Av_ssp.fits.gz"))?;
    if ash != fimg.shape { return Err("Unsupported: Av map shape differs from the flux map".into()); }
    let lum: Vec<f64> = flux.iter().map(|&f| f * lf * 3500.0).collect();
    for x in mass.iter_mut() { *x *= lf; }
    let m2l: Vec<f64> = (0..n).map(|k| if lum[k] != 0.0 { mass[k] / lum[k] } else { 0.0 }).collect();
    for x in e_mass.iter_mut() { *x *= lf; }
    let log10e = 1.0f64.exp().log10();
    let loge10 = 10.0f64.ln();
    let mut log_mass: Vec<f64> = (0..n).map(|k| mass[k].ln() / loge10 * mask[k]).collect();
    let w = |nm: &str, v: &[f64]| write_map(&format!("map.CS.{name}_{nm}.fits.gz"), ny, nx, v, version, now);
    w("Mass_ssp", &log_mass)?;
    let e_log: Vec<f64> = (0..n).map(|k| (if mass[k] != 0.0 { log10e * e_mass[k] / mass[k] } else { 0.0 }) * mask[k]).collect();
    w("eMass_ssp", &e_log)?;
    let mut lmdc: Vec<f64> = (0..n).map(|k| log_mass[k] + log10e * av[k]).collect();
    w("Mass_dust_cor_ssp", &lmdc)?;
    let log_ml: Vec<f64> = m2l.iter().map(|&x| x.ln() / loge10).collect();
    w("ML_ssp", &log_ml)?;
    let mass_sum = crate::npcompat::np_sum(&mass);
    let e_mass_sum = crate::npcompat::np_sum(&e_mass);
    let log_mass_sum = mass_sum.log10();
    let loge_mass_sum = log10e * e_mass_sum / mass_sum;
    for x in log_mass.iter_mut().chain(lmdc.iter_mut()) { if !x.is_finite() { *x = 0.0; } }
    let msdc: Vec<f64> = (0..n).map(|k| {
        let (a, b) = (lmdc[k].abs(), log_mass[k].abs());
        if a > 0.0 { crate::redshift::np_scalar_pow(10.0, a) } else if b > 0.0 { crate::redshift::np_scalar_pow(10.0, b) } else { 0.0 }
    }).collect();
    let log_mass_dc = crate::npcompat::np_sum(&msdc).log10();
    out.push_str(&format!("# name, log10(Mass)\nMass,{name},{},{},{}\n", crate::npcompat::py_repr_f64(log_mass_sum),
                          crate::npcompat::py_repr_f64(log_mass_dc), crate::npcompat::py_repr_f64(loge_mass_sum)));
    for (kind, uniq, vals, width) in [("age", &age_u, &ages, 7usize), ("met", &met_u, &mets, 6usize)] {
        for &u in uniq.iter() {
            let t = format!("{:0>width$}", f4(u));
            let (mut s, mut e) = (vec![0.0f64; n], vec![0.0f64; n]);
            for im in 0..nm {
                if u == vals[im] { for k in 0..n { s[k] += cube[im * n + k]; let q = e_cube[im * n + k]; e[k] += q * q; } }
            }
            w(&format!("{t}_NORM_{kind}"), &s)?;
            w(&format!("{t}_eNORM_{kind}"), &e.iter().map(|x| x.sqrt()).collect::<Vec<f64>>())?;
            pack.push_str(&format!("{i_pack},map.CS.NAME_{t}_NORM_{kind}.fits.gz,Luminosity Fraction for {kind} {} SSP, flux, fraction\n", f4(u)));
            i_pack += 1;
        }
    }
    std::fs::write(&pack_path, &pack).map_err(|e| format!("OSError: {e}"))?;
    flush(&out)
}

/// `pack_results_name(name, pack_filename, prefix)` with `now`/`version`: stacks the listed maps (with
/// 'NAME' replaced) into `<name>.<prefix>.cube.fits.gz`, with the dtype of the first map, and writes
/// COMMENT/OBJECT and ID_i/FILE_i/DESC_i/TYPE_i/UNITS_i keywords. Header strings that need CONTINUE cards or
/// new HIERARCH keys are refused by the header writer. So are maps whose shape differs from the first, or float
/// maps cast into an integer cube.
pub fn pack_results_name(name: &str, pack_filename: &str, prefix: &str, version: &str, now: f64) -> Result<(), String> {
    use crate::pyfits::Value;
    let output = format!("{name}.{prefix}.cube.fits.gz");
    let text = std::fs::read_to_string(pack_filename).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut rows: Vec<(i64, [String; 4])> = Vec::new();
    for line in text.split('\n') {
        let l = line.split('#').next().unwrap_or("");
        if l.trim().is_empty() { continue; }
        let f: Vec<&str> = l.split(',').collect();
        if f.len() != 5 {
            return Err(format!("ValueError: the dtype passed requires 5 columns but {} were found at row {}; use `usecols` to select a subset and avoid this error", f.len(), rows.len() + 1));
        }
        let id: i64 = f[0].trim().parse().map_err(|_| format!("ValueError: could not convert string '{}' to int64 at row {}, column 1.", f[0], rows.len()))?;
        rows.push((id, [f[1].to_string(), f[2].to_string(), f[3].to_string(), f[4].to_string()]));
    }
    if rows.len() == 1 { return Err("Unsupported: single-row pack file (0-d structured array)".into()); }
    let mut keys: Vec<String> = vec!["COMMENT".into(), "OBJECT".into()];
    let mut vals: Vec<Option<Value>> = vec![Some(Value::Str("FITs header".into())), Some(Value::Str(name.into()))];
    let mut cube: Option<(Pixels, usize, usize)> = None;
    let np_ = rows.len();
    for (ip, (id, f)) in rows.iter_mut().enumerate() {
        f[0] = f[0].replace("NAME", name);
        if !std::path::Path::new(&f[0]).is_file() {
            // get_data_from_fits returns (filename, None) for a missing file
            return Err(match &cube {
                None => "TypeError: 'NoneType' object is not subscriptable".to_string(),
                Some((Pixels::F32(_) | Pixels::F64(_), _, _)) => format!("ValueError: could not convert string to float: '{}'", f[0]),
                Some(_) => format!("ValueError: invalid literal for int() with base 10: '{}'", f[0]),
            });
        }
        let (img, h) = load_img(std::path::Path::new(&f[0]))?;
        if cube.is_none() {
            let g = |k: &str| match h.get(k) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => Ok(*v as usize), _ => Err(format!("KeyError: \"Keyword '{k}' not found.\"")) };
            let (nx, ny) = (g("NAXIS1")?, g("NAXIS2")?);
            let z = np_ * ny * nx;
            let px = match &img.pixels { Pixels::U8(_) => Pixels::U8(vec![0; z]), Pixels::I16(_) => Pixels::I16(vec![0; z]), Pixels::I32(_) => Pixels::I32(vec![0; z]),
                                         Pixels::I64(_) => Pixels::I64(vec![0; z]), Pixels::F32(_) => Pixels::F32(vec![0.0; z]), Pixels::F64(_) => Pixels::F64(vec![0.0; z]) };
            cube = Some((px, ny, nx));
        }
        let (px, ny, nx) = cube.as_mut().unwrap();
        let m = *ny * *nx;
        if img.shape != vec![*ny, *nx] { return Err("Unsupported: map shape differs from the first map".into()); }
        let src = pixels_f64(&img.pixels);
        let float_src = matches!(img.pixels, Pixels::F32(_) | Pixels::F64(_));
        let o = ip * m;
        match px {
            Pixels::F64(d) => d[o..o + m].copy_from_slice(&src),
            Pixels::F32(d) => for k in 0..m { d[o + k] = src[k] as f32; },
            _ if float_src => return Err("Unsupported: float map cast into an integer cube".into()),
            Pixels::I64(d) => for k in 0..m { d[o + k] = src[k] as i64; },
            Pixels::I32(d) => for k in 0..m { d[o + k] = src[k] as i64 as i32; },
            Pixels::I16(d) => for k in 0..m { d[o + k] = src[k] as i64 as i16; },
            Pixels::U8(d) => for k in 0..m { d[o + k] = src[k] as i64 as u8; },
        }
        for (key, v) in [("ID", Value::NpInt(*id)), ("FILE", Value::Str(f[0].clone())), ("DESC", Value::Str(f[1].clone())), ("TYPE", Value::Str(f[2].clone())),
                         ("UNITS", Value::Str(f[3].clone()))] {
            keys.push(format!("{key}_{ip}"));
            vals.push(Some(v));
        }
    }
    let (px, ny, nx) = cube.ok_or("Unsupported: empty pack file")?;
    let img = Image { shape: vec![np_, ny, nx], pixels: px };
    array_to_fits(std::path::Path::new(&output), &img, false, HeaderArg::None, true, true, version, now).map_err(|e| format!("{e:?}"))?;
    let kr: Vec<&str> = keys.iter().map(|s| s.as_str()).collect();
    let comments: Vec<Option<&str>> = vec![None; kr.len()];
    crate::pyfits::write_img_header(std::path::Path::new(&output), &kr, &vals, &comments, None, version, now).map_err(|e| format!("{e:?}"))
}

/// `pack_NAME(name, ssp_pack_filename, elines_pack_filename, sfh_pack_filename, mass_out_filename)` with the
/// reference defaults. Returns the `sum_mass_age` stdout (always `None` here, as a file name is always passed).
pub fn pack_name(name: &str, ssp: Option<&str>, elines: Option<&str>, sfh: Option<&str>, mass_out: Option<&str>, version: &str, now: f64) -> Result<(), String> {
    pack_results_name(name, ssp.unwrap_or("../legacy/pack_CS_inst_disp.csv"), "SSP", version, now)?;
    pack_results_name(name, elines.unwrap_or("../legacy/pack_elines_v1.5.csv"), "ELINES", version, now)?;
    let mo = mass_out.map(|s| s.to_string()).unwrap_or_else(|| format!("Mass.{name}.csv"));
    sum_mass_age(name, Some(&mo), version, now)?;
    pack_results_name(name, sfh.unwrap_or("../legacy/pack_SFH.csv"), "SFH", version, now)
}
