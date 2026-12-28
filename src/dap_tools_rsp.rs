//! `lvmdap/dap_tools.py` readers of the RSP text outputs: `header_columns_space` (`:3192`), `read_coeffs_RSP`
//! (`:3234`) and `read_elines_RSP` (`:3284`). Files are read in Python text mode (UTF-8, universal newlines).
//! Tables are returned as `MTable`, with the column order and dtypes of the astropy Table. The `model` string
//! column of `read_elines_RSP` has NumPy width `U<longest cell of the whole array>`; only values are represented.
//! Numeric tokens follow Python `float()` for ordinary decimal/exponent/inf/nan spellings (`lines::py_float`).
use crate::lines::{py_float, py_text_lines};
use crate::strong_priority::{MCol, MData, MTable};

fn pyspace(c: char) -> bool { c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) }
/// Python `str.split()` (no argument).
fn pysplit(s: &str) -> Vec<String> { s.split(pyspace).filter(|t| !t.is_empty()).map(|t| t.to_string()).collect() }
fn lines(path: &str) -> Result<Vec<String>, String> {
    if !std::path::Path::new(path).exists() { return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: '{path}'")); }
    py_text_lines(path).map_err(|e| e.to_string())
}
fn fl(s: &str) -> Result<f64, String> { py_float(s).map_err(|e| e.to_string()) }

/// Python `int(str)` for the tokens these files hold (optional sign, ASCII digits, single underscores between digits).
fn py_int_str(s: &str) -> Result<i64, String> {
    let err = || format!("ValueError: invalid literal for int() with base 10: '{s}'");
    let t = s.trim_matches(pyspace);
    let (neg, body) = match t.as_bytes().first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") || !body.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return Err(err());
    }
    let v: i64 = body.replace('_', "").parse().map_err(|_| "Unsupported: integer outside int64".to_string())?;
    Ok(if neg { -v } else { v })
}

/// `header_columns_space(filename, column)`.
pub fn header_columns_space(filename: &str, column: i64) -> Result<Vec<String>, String> {
    let mut names: Vec<String> = vec![];
    for line in lines(filename)? {
        if line.starts_with('#') && !line.contains("HEADER") && line.contains(')') {
            let body = line.strip_suffix('\n').unwrap_or(&line);
            let body = body.trim_end_matches('\n');
            let info: Vec<&str> = body.split(' ').collect::<Vec<_>>();
            // re.split(' +', s): runs of spaces are one separator (empty strings only at the ends)
            let mut parts: Vec<&str> = vec![];
            let mut cur_start = 0usize;
            let bytes = body.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if bytes[i] == b' ' {
                    parts.push(&body[cur_start..i]);
                    while i < bytes.len() && bytes[i] == b' ' { i += 1; }
                    cur_start = i;
                } else { i += 1; }
            }
            parts.push(&body[cur_start..]);
            let _ = info;
            let n = parts.len() as i64;
            let idx = |k: i64| -> Result<usize, String> {
                let j = if k < 0 { k + n } else { k };
                if j < 0 || j >= n { Err("IndexError: list index out of range".into()) } else { Ok(j as usize) }
            };
            let mut now = parts[idx(column)?].to_string();
            let mut k = column + 1;
            while k < n {
                let p = parts[idx(k)?];
                if !p.is_empty() && !p.contains(')') { now = format!("{now}_{p}"); }
                k += 1;
            }
            names.push(now);
        }
    }
    // duplicate names: the last occurrence gets str(count-1), ..., the second "1", the first none
    let mut counts: Vec<(String, i64)> = vec![];
    for nm in &names {
        if let Some(e) = counts.iter_mut().find(|(k, _)| k == nm) { e.1 += 1; } else { counts.push((nm.clone(), 1)); }
    }
    counts.retain(|(_, v)| *v > 1);
    let mut out = names.clone();
    for i in (0..names.len()).rev() {
        if let Some(e) = counts.iter_mut().find(|(k, _)| *k == names[i]) {
            if e.1 != 0 {
                if e.1 > 1 { out[i] += &(e.1 - 1).to_string(); }
                e.1 -= 1;
            }
        }
    }
    Ok(out)
}

/// `read_coeffs_RSP(coeffs_file)`.
pub fn read_coeffs_rsp(coeffs_file: &str) -> Result<MTable, String> {
    let mut cols: Option<Vec<String>> = None;
    let mut rows: Vec<Vec<String>> = vec![];
    for line in lines(coeffs_file)? {
        if line.starts_with('#') {
            let mut c = pysplit(&line);
            c.remove(0);
            if c.is_empty() { return Err("IndexError: list assignment index out of range".into()); }
            c[0] = "rsp".into();
            cols = Some(c);
        } else {
            rows.push(pysplit(&line));
        }
    }
    if rows.is_empty() { return Err("IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed".into()); }
    let w = rows[0].len();
    if rows.iter().any(|r| r.len() != w) {
        return Err(format!("ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was ({},) + inhomogeneous part.", rows.len()));
    }
    let mut a = vec![0.0f64; rows.len() * w];
    for (r, row) in rows.iter().enumerate() { for (c, t) in row.iter().enumerate() { a[r * w + c] = fl(t)?; } }
    if w == 0 { return Err("IndexError: index 0 is out of bounds for axis 1 with size 0".into()); }
    let nr = rows.len();
    let col0: Vec<f64> = (0..nr).map(|r| a[r * w]).collect();
    let mx = if col0.iter().any(|v| v.is_nan()) { f64::NAN } else { col0.iter().cloned().fold(f64::NEG_INFINITY, f64::max) };
    let n_models = crate::pyfit3d_stats::py_int(mx)?;
    if n_models == 0 { return Err("ZeroDivisionError: division by zero".into()); }
    let mut id_fib = vec![];
    let mut i_fib = 0i64;
    for &v in &col0 { if v == 0.0 { i_fib += 1; } id_fib.push(i_fib - 1); }
    let cols = cols.ok_or("UnboundLocalError: cannot access local variable 'cols' where it is not associated with a value")?;
    let mut t = MTable { len: nr, cols: vec![MCol { name: "id_fib".into(), data: MData::I64(id_fib), mask: None }] };
    for (i, name) in cols.iter().enumerate() {
        if i >= w { return Err(format!("IndexError: index {i} is out of bounds for axis 1 with size {w}")); }
        let v: Vec<f64> = (0..nr).map(|r| a[r * w + i]).collect();
        if t.cols.iter().any(|c| &c.name == name) { return Err(format!("ValueError: Cannot replace column '{name}'.  Use Table.replace_column() instead.")); }
        let data = if name == "rsp" {
            if v.iter().any(|x| !x.is_finite() || x.abs() >= 9.2e18) { return Err("Unsupported: non-finite value cast to int".into()); }
            MData::I64(v.iter().map(|x| x.trunc() as i64).collect())
        } else { MData::F64(v) };
        t.cols.push(MCol { name: name.clone(), data, mask: None });
    }
    Ok(t)
}

/// `read_elines_RSP(elines_file)`.
pub fn read_elines_rsp(elines_file: &str) -> Result<MTable, String> {
    let mut id_fib = 0i64;
    let mut rows: Vec<Vec<String>> = vec![];
    for line in lines(elines_file)? {
        if line.starts_with('#') {
            let c = pysplit(&line);
            if c.len() < 2 { return Err("IndexError: list index out of range".into()); }
            id_fib = py_int_str(&c[1])?;
        } else {
            let v = pysplit(&line);
            if v.is_empty() { return Err("IndexError: index 0 is out of bounds for axis 0 with size 0".into()); }
            if v[0] == "eline" || v[0] == "poly1d" { rows.push(pysplit(&format!("{id_fib} {line}"))); }
        }
    }
    if rows.is_empty() { return Err("IndexError: too many indices for array: array is 1-dimensional, but 2 were indexed".into()); }
    let w = rows[0].len();
    if rows.iter().any(|r| r.len() != w) {
        return Err(format!("ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. The detected shape was ({},) + inhomogeneous part.", rows.len()));
    }
    let w10 = w.min(10);
    let col = |k: usize| -> Result<Vec<&String>, String> {
        if k >= w10 { return Err(format!("IndexError: index {k} is out of bounds for axis 1 with size {w10}")); }
        Ok(rows.iter().map(|r| &r[k]).collect())
    };
    let nr = rows.len();
    let ints: Vec<i64> = col(0)?.iter().map(|s| py_int_str(s)).collect::<Result<_, _>>()?;
    let model: Vec<String> = col(1)?.iter().map(|s| s.to_string()).collect();
    let mut t = MTable { len: nr, cols: vec![MCol { name: "id_fib".into(), data: MData::I64(ints), mask: None },
                                             MCol { name: "model".into(), data: MData::Str(model), mask: None }] };
    for (k, name) in [(2, "wl"), (4, "flux"), (5, "e_flux"), (6, "disp"), (7, "e_disp"), (8, "vel"), (9, "e_vel")] {
        let v: Vec<f64> = col(k)?.iter().map(|s| fl(s)).collect::<Result<_, _>>()?;
        t.cols.push(MCol { name: name.into(), data: MData::F64(v), mask: None });
    }
    Ok(t)
}

/// `fit_legendre_polynomial(x, y, degree)` on the verified `legendre` replication: `x_n = 2*(x - x_min)/(x_max - x_min) - 1`,
/// `Legendre.fit(x_n, y, degree).convert().coef`, then `Legendre(coeffs)(x_n)` (default domain = window = [-1, 1]).
#[cfg(feature = "openblas64")]
pub fn fit_legendre_polynomial(x: &[f64], y: &[f64], degree: i64) -> Result<Vec<f64>, String> {
    if x.is_empty() { return Err("ValueError: zero-size array to reduction operation minimum which has no identity".into()); }
    let nan = x.iter().any(|v| v.is_nan());
    let xmin = if nan { f64::NAN } else { x.iter().copied().fold(f64::INFINITY, f64::min) };
    let xmax = if nan { f64::NAN } else { x.iter().copied().fold(f64::NEG_INFINITY, f64::max) };
    let xn: Vec<f64> = x.iter().map(|&v| 2.0 * (v - xmin) / (xmax - xmin) - 1.0).collect();
    let (c, dom) = crate::legendre::legendre_fit(&xn, y, degree)?;
    let coef = crate::legendre::legendre_convert(&c, dom);
    Ok(crate::legendre::legendre_call_unit(&coef, &xn))
}

/// `fit_legendre_polynomial(x, y, degree)` on float32 arrays (an lvmSFrame WAVE row and a float32 residual): the
/// normalisation `2*(x - x_min)/(x_max - x_min) - 1` is float32 (numpy float32 scalars, weak Python ints), the fit
/// domain is float32, the fit and the evaluation are float64. Returns the float64 values.
#[cfg(feature = "openblas64")]
pub fn fit_legendre_polynomial_f32(x: &[f32], y: &[f32], degree: i64) -> Result<Vec<f64>, String> {
    if x.is_empty() { return Err("ValueError: zero-size array to reduction operation minimum which has no identity".into()); }
    let nan = x.iter().any(|v| v.is_nan());
    let xmin = if nan { f32::NAN } else { x.iter().copied().fold(f32::INFINITY, f32::min) };
    let xmax = if nan { f32::NAN } else { x.iter().copied().fold(f32::NEG_INFINITY, f32::max) };
    let xn: Vec<f32> = x.iter().map(|&v| 2.0f32 * (v - xmin) / (xmax - xmin) - 1.0f32).collect();
    let (c, dom) = crate::legendre::legendre_fit_f32(&xn, y, degree)?;
    let coef = crate::legendre::legendre_convert_dom32(&c, dom);
    let xn64: Vec<f64> = xn.iter().map(|&v| v as f64).collect();
    Ok(crate::legendre::legendre_call_unit(&coef, &xn64))
}

/// `list_columns(obj, cols, columnwise, gap)` for `obj` already converted with `str()`; returns the printed text
/// (including print's newline). Keeps the reference's padding of the last row to `len(sobj)` entries (zip truncates).
pub fn list_columns(sobj: &[String], cols: i64, columnwise: bool, gap: i64) -> Result<String, String> {
    let n = sobj.len() as i64;
    let mut cols = if cols > n { n } else { cols };
    if n == 0 { return Err("ValueError: max() iterable argument is empty".into()); }
    let clen = |s: &String| s.chars().count() as i64;
    let max_len = sobj.iter().map(clen).max().unwrap();
    if columnwise {
        if cols == 0 { return Err("ZeroDivisionError: float division by zero".into()); }
        cols = (n as f64 / cols as f64).ceil() as i64;
    }
    if cols == 0 { return Err("ValueError: range() arg 3 must not be zero".into()); }
    let mut plist: Vec<Vec<String>> = vec![];
    if cols > 0 { let mut i = 0; while i < n { plist.push(sobj[i as usize..(i + cols).min(n) as usize].to_vec()); i += cols; } }
    if columnwise {
        let last = plist.last_mut().ok_or("IndexError: list index out of range")?;
        if last.len() as i64 != cols { let pad = n - last.len() as i64; for _ in 0..pad.max(0) { last.push(String::new()); } }
        let m = plist.iter().map(|r| r.len()).min().unwrap_or(0);
        plist = (0..m).map(|j| plist.iter().map(|r| r[j].clone()).collect()).collect();
    }
    let width = max_len + gap;
    let rows: Vec<String> = plist.iter().map(|p| p.iter().map(|c| {
        let l = clen(c);
        if width > l { format!("{c}{}", " ".repeat((width - l) as usize)) } else { c.clone() }
    }).collect::<String>()).collect();
    Ok(rows.join("\n") + "\n")
}

/// The 22 lines `dap_tools.rsp_print_header` writes before it reaches `self.filename` (undefined in the function).
const RSP_HEADER_LINES: [&str; 22] = ["# (1) MIN_CHISQ", "# (2) LW Age (Gyr)", "# (3) LW Age error", "# (4) LW metallicity",
    "# (5) LW metallicity error", "# (6) Av", "# (7) AV error", "# (8) redshift", "# (9) redshift error",
    "# (10) velocity dispersion sigma, in AA", "# (11) velocity dispersion error", "# (12) median_FLUX", "# (13) redshift_ssp",
    "# (14) med_flux", "# (15) StdDev_residual", "# (16) MW Age (Gyr)", "# (17) MW Age error", "# (18) MW metallicity",
    "# (19) MW metallicity error", "# (20) Systemic Velocity km/s ", "# (21) Log10 Average Mass-to-Light Ratio", "# (22) Log10 Mass"];

/// `dap_tools.rsp_print_header(stream, wavenorm)` with an open text stream: the 22 column lines are printed, then the
/// `self.filename` reference raises `NameError` (existing behaviour; the function never completes). Returns that error.
pub fn rsp_print_header_stream(stream: &mut dyn std::io::Write) -> String {
    for l in RSP_HEADER_LINES { if let Err(e) = writeln!(stream, "{l}") { return format!("OSError: {e}"); } }
    "NameError: name 'self' is not defined".into()
}

/// `dap_tools.rsp_print_header(filename, wavenorm)` with a path: `open(filename, 'a')` (errors as Python's), the 22 lines
/// appended, then the `NameError` (the file object is left to the garbage collector, which flushes it).
pub fn rsp_print_header(filename: &str) -> String {
    let mut f = match std::fs::OpenOptions::new().append(true).create(true).open(filename) {
        Ok(f) => f,
        Err(e) => return crate::yaml_edit::os_err(e, filename),
    };
    rsp_print_header_stream(&mut f)
}
