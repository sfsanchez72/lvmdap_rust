//! File-level helpers of `pyFIT3D/common/tools.py`: `get_CS_slice`, `imarith`, `csv_to_map_seg`.
use crate::npcompat::py_format_g;
use crate::pyfits::{get_data_from_fits, Image, Pixels};
use crate::pyfit3d_stats::py_int;

fn as_f64(img: &Image) -> Vec<f64> {
    match &img.pixels {
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::F64(v) => v.clone(),
    }
}

/// `get_CS_slice(input_name)`: reads `cont_seg.<name>.fits.gz` and `<name>.V.fits.gz` (relative to the working
/// directory) and writes `CS.<name>.slice` with np.savetxt. Flux-weighted centroids use the map dtype for
/// `ix * Ha` (NEP 50: float32 maps multiply in float32). Rows pair IDs 1..ns-1 with array entries 0..ns-2, as
/// the reference's `zip` does. Integer flux maps are refused.
pub fn get_cs_slice(input_name: &str) -> Result<(), String> {
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let seg_path = format!("cont_seg.{input_name}.fits.gz");
    let ha_path = format!("{input_name}.V.fits.gz");
    let output_file = format!("CS.{input_name}.slice");
    let (seg, _, _) = get_data_from_fits(std::path::Path::new(&seg_path), 0).map_err(fe)?;
    let seg = seg.ok_or("Unsupported: segmentation without data")?;
    if seg.shape.len() != 2 { return Err("Unsupported: segmentation is not 2-D".into()); }
    let (ny, nx) = (seg.shape[0], seg.shape[1]);
    let segv = as_f64(&seg);
    if segv.is_empty() || segv.iter().any(|v| v.is_nan()) { return Err("Unsupported: empty or NaN segmentation".into()); }
    let smax = segv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ns = py_int(smax)? + 1;
    if ns < 0 { return Err("ValueError: negative dimensions are not allowed".into()); }
    let ns = ns as usize;
    let (ha, _, _) = get_data_from_fits(std::path::Path::new(&ha_path), 0).map_err(fe)?;
    let ha = ha.ok_or("Unsupported: flux map without data")?;
    if ha.shape.len() != 2 { return Err("Unsupported: flux map is not 2-D".into()); }
    let (hny, hnx) = (ha.shape[0], ha.shape[1]);
    let (mut x_s, mut y_s, mut flux_s, mut area_s) = (vec![0.0; ns], vec![0.0; ns], vec![0.0; ns], vec![0.0; ns]);
    for ix in 0..nx {
        for iy in 0..ny {
            let spec_i = py_int(segv[iy * nx + ix])?;
            if spec_i > 0 {
                if iy >= hny || ix >= hnx { return Err(format!("IndexError: index {} is out of bounds for axis {} with size {}",
                                                                if iy >= hny { iy } else { ix }, if iy >= hny { 0 } else { 1 }, if iy >= hny { hny } else { hnx })); }
                let s = spec_i as usize;
                let p = iy * hnx + ix;
                let (h, xh, yh) = match &ha.pixels {
                    Pixels::F32(v) => { let h = v[p]; if h == 0.0 { (1.0, ix as f64, iy as f64) } else { (h as f64, (ix as f32 * h) as f64, (iy as f32 * h) as f64) } }
                    Pixels::F64(v) => { let h = v[p]; if h == 0.0 { (1.0, ix as f64, iy as f64) } else { (h, ix as f64 * h, iy as f64 * h) } }
                    _ => return Err("Unsupported: integer flux map".into()),
                };
                flux_s[s] += h;
                x_s[s] += xh;
                y_s[s] += yh;
                area_s[s] += 1.0;
            }
        }
    }
    let x: Vec<f64> = (0..ns).map(|i| if flux_s[i] > 0.0 { x_s[i] / flux_s[i] } else { x_s[i] }).collect();
    let y: Vec<f64> = (0..ns).map(|i| if flux_s[i] > 0.0 { y_s[i] / flux_s[i] } else { y_s[i] }).collect();
    let nrows = ns.saturating_sub(1);
    let mut out = String::from("#  (1) ID\n#  (2) X\n#  (3) Y\n#  (4) Flux\n#  (5) Area\n");
    if nrows == 0 {
        std::fs::write(&output_file, "").map_err(|e| format!("OSError: {e}"))?;
        return Err("AttributeError: fmt has wrong shape.  ['%d', '%.18g', '%.18g', '%.18g', '%d']".into());
    }
    for k in 0..nrows {
        out.push_str(&format!("{} {} {} {} {}\n", k + 1, py_format_g(x[k], 18), py_format_g(y[k], 18), py_format_g(flux_s[k], 18), py_int(area_s[k])?));
    }
    std::fs::write(&output_file, out).map_err(|e| format!("OSError: {e}"))
}

/// Second operand of `imarith`: a FITS file name (`str`) or a Python number.
pub enum ImarithOperand<'a> { File(&'a std::path::Path), Float(f64), Int(i64) }

fn apply<T: Copy>(a: &mut [T], b: &[T], op: &str, f: impl Fn(T, T, &str) -> T) { for (x, &y) in a.iter_mut().zip(b) { *x = f(*x, y, op); } }
fn arith64(x: f64, y: f64, op: &str) -> f64 { match op { "+" => x + y, "-" => x - y, "/" => x / y, "*" => x * y, _ => x } }
fn arith32(x: f32, y: f32, op: &str) -> f32 { match op { "+" => x + y, "-" => x - y, "/" => x / y, "*" => x * y, _ => x } }

/// `imarith(in1_file, operator, in2_file, out_file)` with `now` = `time.time()` and `version` = pyFIT3D
/// `__version__`. Float32/float64 images only. The in-place operation follows NumPy's casting: a float32 image
/// with a float64 operand array is computed in float64 and stored as float32, and Python scalars are weak
/// (NEP 50). Operand arrays must have the image's shape. Unknown operators write the image unchanged.
pub fn imarith(in1: &std::path::Path, operator: &str, in2: ImarithOperand, out_file: &std::path::Path, version: &str, now: f64) -> Result<(), String> {
    use crate::pyfits::{array_to_fits, HeaderArg};
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let (a, mut h, _) = get_data_from_fits(in1, 0).map_err(fe)?;
    let mut a = a.ok_or("Unsupported: image without data")?;
    let op = if ["+", "-", "/", "*"].contains(&operator) { operator } else { "" };
    let b: Option<Image> = match in2 { ImarithOperand::File(p) => get_data_from_fits(p, 0).map_err(fe)?.0, _ => None };
    if let Some(b) = &b { if b.shape != a.shape { return Err("Unsupported: operand shape differs from the image".into()); } }
    match (&mut a.pixels, b.as_ref().map(|b| &b.pixels), &in2) {
        (Pixels::F64(x), Some(Pixels::F64(y)), _) => apply(x, y, op, arith64),
        (Pixels::F64(x), Some(Pixels::F32(y)), _) => { let y: Vec<f64> = y.iter().map(|&v| v as f64).collect(); apply(x, &y, op, arith64) }
        (Pixels::F32(x), Some(Pixels::F32(y)), _) => apply(x, y, op, arith32),
        (Pixels::F32(x), Some(Pixels::F64(y)), _) => { for (v, &w) in x.iter_mut().zip(y.iter()) { *v = arith64(*v as f64, w, op) as f32; } }
        (Pixels::F64(x), None, ImarithOperand::Float(s)) => { let s = *s; for v in x.iter_mut() { *v = arith64(*v, s, op); } }
        (Pixels::F64(x), None, ImarithOperand::Int(s)) => { let s = *s as f64; for v in x.iter_mut() { *v = arith64(*v, s, op); } }
        (Pixels::F32(x), None, ImarithOperand::Float(s)) => { let s = *s as f32; for v in x.iter_mut() { *v = arith32(*v, s, op); } }
        (Pixels::F32(x), None, ImarithOperand::Int(s)) => { let s = *s as f64 as f32; for v in x.iter_mut() { *v = arith32(*v, s, op); } }
        _ => return Err("Unsupported: imarith on integer images or operands".into()),
    }
    array_to_fits(out_file, &a, false, HeaderArg::Header(&mut h), true, true, version, now).map_err(fe)
}

/// `np.genfromtxt(path, comments='#', delimiter=',')` (dtype float): rows of floats, invalid or empty fields NaN,
/// with NumPy's column-count error text. Returns (values, nrows, ncols) before squeezing.
pub fn genfromtxt_csv(path: &std::path::Path) -> Result<(Vec<f64>, usize, usize), String> {
    let raw = std::fs::read(path).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let text = String::from_utf8(raw).map_err(|_| "Unsupported: non-UTF-8 text".to_string())?.replace("\r\n", "\n").replace('\r', "\n");
    let split = |line: &str| -> Vec<String> {
        let l = line.split('#').next().unwrap_or("");
        let l = l.trim_matches(|c| c == ' ' || c == '\r' || c == '\n');
        if l.is_empty() { vec![] } else { l.split(',').map(str::to_string).collect() }
    };
    let lines: Vec<&str> = text.split('\n').collect();
    let Some(first) = lines.iter().position(|l| !split(l).is_empty()) else { return Ok((vec![], 0, 0)); };
    let ncols = split(lines[first]).len();
    let (mut vals, mut nrows, mut bad) = (Vec::new(), 0, Vec::new());
    for (i, line) in lines[first..].iter().enumerate() {
        let v = split(line);
        if v.is_empty() { continue; }
        if v.len() != ncols { bad.push(format!("    Line #{} (got {} columns instead of {ncols})", i + 1, v.len())); continue; }
        vals.extend(v.iter().map(|t| crate::dap_models::py_float(t).unwrap_or(f64::NAN)));
        nrows += 1;
    }
    if !bad.is_empty() { return Err(format!("ValueError: Some errors were detected !\n{}", bad.join("\n"))); }
    Ok((vals, nrows, ncols))
}

/// NumPy float64 -> int32 cast on x86-64 (cvttsd2si: INT32_MIN for NaN and out-of-range values).
fn np_f64_to_i32(v: f64) -> i32 { if v.is_finite() && v > -2147483649.0 && v < 2147483648.0 { v as i32 } else { i32::MIN } }

/// `csv_to_map_seg(csvfile, column, seg_file_fits, map_fits)` with `now`/`version` as in `array_to_fits`.
/// Writes `map_fits`, `'norm_' + map_fits` and `'area_' + map_fits` with the segmentation header, which the
/// three writes update in turn. Float32/float64/int32/int64 segmentations.
pub fn csv_to_map_seg(csvfile: &std::path::Path, column: i64, seg_file_fits: &std::path::Path, map_fits: &str, version: &str, now: f64) -> Result<(), String> {
    use crate::pyfits::{array_to_fits, HeaderArg};
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let (seg, mut h, _) = get_data_from_fits(seg_file_fits, 0).map_err(fe)?;
    let seg = seg.ok_or("Unsupported: segmentation without data")?;
    let (vals, nrows, ncols) = genfromtxt_csv(csvfile)?;
    let dims = if nrows == 0 { 1 } else { (nrows > 1) as usize + (ncols > 1) as usize };
    if dims < 2 { return Err(format!("IndexError: too many indices for array: array is {dims}-dimensional, but 2 were indexed")); }
    let c = if column < 0 { column + ncols as i64 } else { column };
    if c < 0 || c >= ncols as i64 { return Err(format!("IndexError: index {column} is out of bounds for axis 1 with size {ncols}")); }
    let sn: Vec<f64> = (0..nrows).map(|r| vals[r * ncols + c as usize]).collect();
    let shape = seg.shape.clone();
    let idx_err = |n: usize| move |_e| format!("IndexError: index {n} is out of bounds for axis 0 with size {n}");
    let (map, norm, area) = match &seg.pixels {
        Pixels::F64(s) => { let (m, n, a) = crate::seg_tools::sn_map_seg(&sn, s).map_err(idx_err(sn.len()))?; (Pixels::F64(m), Pixels::F64(n), Pixels::F64(a)) }
        Pixels::F32(s) => { let (m, n, a) = crate::seg_tools::sn_map_seg(&sn, s).map_err(idx_err(sn.len()))?; (Pixels::F32(m), Pixels::F32(n), Pixels::F32(a)) }
        Pixels::I64(s) => { let (m, n, a) = crate::seg_tools::sn_map_seg_int(&sn, s).map_err(idx_err(sn.len()))?; (Pixels::I64(m), Pixels::F64(n), Pixels::I64(a)) }
        Pixels::I32(s) => {
            let s64: Vec<i64> = s.iter().map(|&v| v as i64).collect();
            let (_, _, a) = crate::seg_tools::sn_map_seg_int(&sn, &s64).map_err(idx_err(sn.len()))?;
            // values cast float64 -> int32 directly (not through int64)
            let mut ids: Vec<i32> = s.iter().copied().filter(|&v| v != 0).collect();
            ids.sort_unstable();
            ids.dedup();
            let mut m = vec![0i32; s.len()];
            for (i, r) in ids.iter().enumerate() { let v = np_f64_to_i32(sn[i]); for k in 0..s.len() { if s[k] == *r { m[k] = v; } } }
            let a32: Vec<i32> = a.iter().map(|&v| v as i32).collect();
            let n: Vec<f64> = m.iter().zip(&a32).map(|(&x, &y)| x as f64 / y as f64).collect();
            (Pixels::I32(m), Pixels::F64(n), Pixels::I32(a32))
        }
        _ => return Err("Unsupported: 8/16-bit segmentation".into()),
    };
    for (name, px) in [(map_fits.to_string(), map), (format!("norm_{map_fits}"), norm), (format!("area_{map_fits}"), area)] {
        let img = Image { shape: shape.clone(), pixels: px };
        array_to_fits(std::path::Path::new(&name), &img, false, HeaderArg::Header(&mut h), true, true, version, now).map_err(fe)?;
    }
    Ok(())
}
