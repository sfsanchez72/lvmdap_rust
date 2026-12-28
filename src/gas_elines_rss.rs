//! `gas_cube_extractor.read_fit_elines_rss`, a reader for emission-line RSS fit output.
//!
//! Replicates the pinned Python exactly:
//! - the `for line in f` / `f.readline()` interleaving, and `[:-1]`, which removes the last character even
//!   without a newline;
//! - `ns = last_seg + 1`, which drops the final segment;
//! - list/dict aliasing while the segment id is unchanged, and per-segment dicts keyed by the eval'd wavelength;
//! - `np.unique(np.concatenate(...))`, including its int64 dtype when every wavelength list is a nonempty
//!   list of ints;
//! - the error classes and their order.
//!
//! `eval` runs with the module globals and the function locals. A token naming any resolvable object (builtin,
//! keyword, module global or local) is refused as Unsupported. Any other identifier is a NameError. Tokens
//! other than Python numeric literals with unary signs are refused as Unsupported.

/// Names `eval` resolves in the pinned module (builtins, keywords, module globals, function locals, genexpr `v`).
const RESOLVED: &[&str] = &[
    "ArithmeticError", "AssertionError", "AttributeError", "BaseException", "BaseExceptionGroup", "BlockingIOError",
    "BrokenPipeError", "BufferError", "BytesWarning", "CUBE_PATTERN", "CWD", "ChildProcessError",
    "ConnectionAbortedError", "ConnectionError", "ConnectionRefusedError", "ConnectionResetError",
    "DeprecationWarning", "EMISSION_LINES_LIST", "EOFError", "Ellipsis", "EncodingWarning", "EnvironmentError",
    "Exception", "ExceptionGroup", "False", "FileExistsError", "FileNotFoundError", "FloatingPointError",
    "FutureWarning", "GeneratorExit", "HALPHA_WL", "IOError", "ImportError", "ImportWarning", "IndentationError",
    "IndexError", "InterruptedError", "IsADirectoryError", "KIND_CHOICES", "KIND_DEFAULT", "KeyError",
    "KeyboardInterrupt", "LookupError", "MANGA_PSF", "MANGA_SCALE", "MUSE_PSF", "MUSE_SCALE", "MemoryError",
    "ModuleNotFoundError", "N_MC", "NameError", "None", "NotADirectoryError", "NotImplemented",
    "NotImplementedError", "OSError", "OverflowError", "PendingDeprecationWarning", "PermissionError",
    "ProcessLookupError", "RGB_ELINES", "RecursionError", "ReferenceError", "ResourceWarning", "RuntimeError",
    "RuntimeWarning", "SLICE_CONFIG_PATH", "StopAsyncIteration", "StopIteration", "SyntaxError", "SyntaxWarning",
    "SystemError", "SystemExit", "TabError", "TimeoutError", "True", "TypeError", "UnboundLocalError",
    "UnicodeDecodeError", "UnicodeEncodeError", "UnicodeError", "UnicodeTranslateError", "UnicodeWarning",
    "UserWarning", "ValueError", "Warning", "ZeroDivisionError", "_", "__annotations__", "__build_class__",
    "__builtins__", "__cached__", "__debug__", "__doc__", "__file__", "__import__", "__loader__", "__name__",
    "__package__", "__sigma_to_FWHM__", "__spec__", "_main", "_no_traceback", "abs", "aiter", "all", "and", "anext",
    "any", "argparse", "array_to_fits", "as", "ascii", "assert", "async", "await", "bin", "bool", "break",
    "breakpoint", "bytearray", "bytes", "callable", "chr", "class", "classmethod", "compile", "complex", "continue",
    "copy", "copyright", "credits", "def", "del", "delattr", "dict", "dir", "divmod", "e_flx", "e_sig", "e_vel",
    "eflux__ms", "eflux__s", "elif", "else", "enumerate", "esig__ms", "esig__s", "eval", "evel__ms", "evel__s",
    "except", "exec", "exit", "f", "filename", "filter", "finally", "fits", "float", "flux__ms", "flux__s",
    "flux_elines_cube_EW", "flx", "for", "format", "from", "frozenset", "gaussian_filter", "get_cs_map",
    "get_gas_cube", "get_slice", "get_wave_from_header", "getattr", "global", "globals", "griddata", "hasattr",
    "hash", "help", "hex", "id", "if", "import", "in", "input", "int", "is", "iseg", "isinstance", "issubclass",
    "iter", "iwl", "lambda", "last_seg", "len", "license", "line", "line_model", "list", "locals", "make_lupton_rgb",
    "map", "max", "median_filter", "memoryview", "min", "mtype", "mtypes", "next", "nmod", "nonlocal", "not", "np",
    "ns", "object", "oct", "open", "or", "ord", "os", "pass", "plt", "pow", "pprint", "print", "property", "quit",
    "raise", "range", "read_fit_elines_rss", "repr", "return", "reversed", "round", "rss_seg2cube", "set", "setattr",
    "sig", "sig__ms", "sig__s", "slice", "smooth_spec_clip_cube", "sorted", "spec_extract_cube_mean", "staticmethod",
    "str", "sum", "super", "sys", "tqdm", "try", "tuple", "type", "v", "vars", "vel", "vel__ms", "vel__s", "wave__m",
    "wave__s", "while", "with", "wl", "wlc", "yield", "zip",
];

/// A Python int or float produced by `eval` of a numeric token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PyNum { Int(i64), Float(f64) }

impl PyNum {
    /// float(value). Ints are limited to |i| <= 2^53, so the conversion is exact.
    pub fn f(self) -> f64 { match self { PyNum::Int(i) => i as f64, PyNum::Float(x) => x } }
}

/// Output: `(wave__m, flux__ms, eflux__ms, vel__ms, evel__ms, sig__ms, esig__ms)`; matrices are row-major (nw, ns).
#[derive(Debug, PartialEq)]
pub struct ElinesRss {
    pub wave: Vec<f64>,
    /// `wave__m` has dtype int64 (every wavelength list nonempty and all ints) instead of float64.
    pub wave_int: bool,
    pub ns: usize,
    pub flux: Vec<f64>,
    pub eflux: Vec<f64>,
    pub vel: Vec<f64>,
    pub evel: Vec<f64>,
    pub sig: Vec<f64>,
    pub esig: Vec<f64>,
}

/// `str.isspace`: Unicode White_Space plus the separators U+001C..U+001F.
fn py_space(c: char) -> bool { c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) }

/// `str.split()`.
fn split(s: &str) -> Vec<&str> { s.split(py_space).filter(|t| !t.is_empty()).collect() }

fn unsupported(tok: &str) -> String { format!("Unsupported: eval of {tok:?}") }

/// `digitpart`: digit (["_"] digit)*, given the radix predicate. Returns the byte length consumed.
fn digitpart(b: &[u8], ok: fn(u8) -> bool) -> usize {
    if b.is_empty() || !ok(b[0]) { return 0; }
    let mut i = 1;
    while i < b.len() {
        if ok(b[i]) { i += 1; } else if b[i] == b'_' && i + 1 < b.len() && ok(b[i + 1]) { i += 2; } else { break; }
    }
    i
}

const LIMIT: i64 = 1 << 53;

/// A Python numeric literal (no sign). Ok(None): not a literal Python would accept as int or float.
fn literal(s: &str) -> Result<Option<PyNum>, String> {
    let b = s.as_bytes();
    let int = |digits: &str, radix: u32| -> Result<Option<PyNum>, String> {
        match i64::from_str_radix(&digits.replace('_', ""), radix) {
            Ok(v) if v <= LIMIT => Ok(Some(PyNum::Int(v))),
            _ => Err(format!("Unsupported: integer literal {s:?} beyond 2**53")),
        }
    };
    if b.len() > 2 && b[0] == b'0' && matches!(b[1], b'x' | b'X' | b'o' | b'O' | b'b' | b'B') {
        let (radix, ok): (u32, fn(u8) -> bool) = match b[1] {
            b'x' | b'X' => (16, |c: u8| c.is_ascii_hexdigit()),
            b'o' | b'O' => (8, |c: u8| (b'0'..=b'7').contains(&c)),
            _ => (2, |c: u8| c == b'0' || c == b'1'),
        };
        // 0x_1f is valid: an optional underscore after the prefix.
        let start = if b[2] == b'_' { 3 } else { 2 };
        let n = digitpart(&b[start..], ok);
        return if n > 0 && start + n == b.len() { int(&s[start..], radix) } else { Ok(None) };
    }
    let dig = |c: u8| c.is_ascii_digit();
    let mut i = digitpart(b, dig);
    let int_part = i;
    let mut is_float = false;
    if i < b.len() && b[i] == b'.' {
        is_float = true;
        i += 1;
        i += digitpart(&b[i..], dig);
        if int_part == 0 && i == 1 { return Ok(None); }
    } else if int_part == 0 {
        return Ok(None);
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') { j += 1; }
        let n = digitpart(&b[j..], dig);
        if n == 0 { return Ok(None); }
        is_float = true;
        i = j + n;
    }
    if i != b.len() { return Ok(None); }
    if !is_float {
        // decinteger: nonzero digit first, or all zeros; "01" is a SyntaxError.
        if b[0] == b'0' && s.bytes().any(|c| c != b'0' && c != b'_') { return Ok(None); }
        return int(s, 10);
    }
    let x: f64 = s.replace('_', "").parse().map_err(|_| unsupported(s))?;
    Ok(Some(PyNum::Float(x)))
}

/// `eval(tok)` in the pinned function's scope.
pub fn py_eval(tok: &str) -> Result<PyNum, String> {
    // `#` starts a comment: eval("1#x") == 1, and an empty or sign-only expression is a SyntaxError.
    let code = tok.find('#').map_or(tok, |i| &tok[..i]);
    if code.trim_start_matches(['+', '-']).is_empty() {
        return Err("SyntaxError: invalid syntax".into());
    }
    if code.len() != tok.len() { return py_eval(code); }
    let mut s = tok;
    let mut neg = false;
    while let Some(c) = s.chars().next() {
        match c { '-' => neg = !neg, '+' => {}, _ => break }
        s = &s[1..];
    }
    if let Some(v) = literal(s)? {
        return Ok(match (v, neg) {
            (PyNum::Int(i), true) => PyNum::Int(-i),
            (PyNum::Float(x), true) => PyNum::Float(-x),
            (v, false) => v,
        });
    }
    let ident = s.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ident && !RESOLVED.contains(&s) { return Err(format!("NameError: name '{s}' is not defined")); }
    Err(unsupported(tok))
}

/// `int(str)`, base 10: optional sign, ASCII digits with single underscores, surrounding whitespace.
fn py_int(tok: &str) -> Result<i64, String> {
    let err = || format!("ValueError: invalid literal for int() with base 10: '{tok}'");
    let t = tok.trim_matches(py_space);
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t),
    };
    if d.is_empty() { return Err(err()); }
    if !d.is_ascii() { return Err(format!("Unsupported: non-ASCII int literal {tok:?}")); }
    if digitpart(d.as_bytes(), |c| c.is_ascii_digit()) != d.len() { return Err(err()); }
    let v: i64 = d.replace('_', "").parse().map_err(|_| format!("Unsupported: segment id {tok:?} beyond i64"))?;
    Ok(if neg { -v } else { v })
}

/// The mutable lists and dicts created by one reset (`mtypes, wlc, flx, ... = [], [], {}, ...`).
#[derive(Default)]
struct Group {
    wlc: Vec<PyNum>,
    /// flx, e_flx, sig, e_sig, vel, e_vel: insertion-ordered dicts keyed by wl (Python equality 1 == 1.0).
    d: [Vec<(PyNum, PyNum)>; 6],
}

fn dict_set(d: &mut Vec<(PyNum, PyNum)>, k: PyNum, v: PyNum) {
    match d.iter_mut().find(|(key, _)| key.f() == k.f()) { Some(e) => e.1 = v, None => d.push((k, v)) }
}

fn os_error(e: std::io::Error, path: &str) -> String {
    let class = match e.raw_os_error() {
        Some(2) => "FileNotFoundError", Some(13) => "PermissionError", Some(21) => "IsADirectoryError", _ => "OSError",
    };
    format!("{class}: {e}: '{path}'")
}

/// `read_fit_elines_rss(filename)`.
pub fn read_fit_elines_rss(filename: &str) -> Result<ElinesRss, String> {
    let bytes = std::fs::read(filename).map_err(|e| os_error(e, filename))?;
    // Text mode, UTF-8, strict. Python decodes in 8 KiB chunks, so its decode error can follow an earlier
    // parse error; this reader reports the decode error first (documented in port/discrepancies.md).
    let text = String::from_utf8(bytes).map_err(|e| format!("UnicodeDecodeError: {e}"))?;
    // Universal newlines: \r\n and a lone \r become \n.
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut idx = 0usize;
    let readline = |idx: &mut usize| -> &str {
        if *idx < lines.len() { *idx += 1; lines[*idx - 1] } else { "" }
    };
    // `[:-1]`: drop the last character, whatever it is.
    let chop = |s: &str| -> String { let mut c = s.chars(); c.next_back(); c.as_str().to_string() };

    let mut groups = vec![Group::default()];
    let mut cur = 0usize;
    let mut entries: Vec<usize> = Vec::new();
    let mut iseg: i64 = 0;
    let mut last_seg: Option<i64> = None;
    while idx < lines.len() {
        let line = lines[idx];
        idx += 1;
        if line.starts_with('#') {
            last_seg = Some(iseg);
            let toks = split(line);
            iseg = py_int(toks.last().ok_or("IndexError: list index out of range")?)?;
            if Some(iseg) != last_seg {
                groups.push(Group::default());
                cur = groups.len() - 1;
            }
        }
        let head = chop(readline(&mut idx));
        let vals: Vec<PyNum> = split(&head).into_iter().map(py_eval).collect::<Result<_, _>>()?;
        if vals.len() > 2 { return Err("ValueError: too many values to unpack (expected 2)".into()); }
        if vals.len() < 2 {
            return Err(format!("ValueError: not enough values to unpack (expected 2, got {})", vals.len()));
        }
        let nmod = match vals[0] {
            PyNum::Int(n) => n,
            PyNum::Float(_) => return Err("TypeError: 'float' object cannot be interpreted as an integer".into()),
        };
        for _ in 0..nmod.max(0) {
            let model = chop(readline(&mut idx));
            let lm = split(&model);
            let get = |i: usize| lm.get(i).copied().ok_or_else(|| "IndexError: list index out of range".to_string());
            if get(0)? == "eline" {
                let wl = py_eval(get(1)?)?;
                let g = &mut groups[cur];
                g.wlc.push(wl);
                for (k, col) in [3usize, 4, 5, 6, 7, 8].into_iter().enumerate() {
                    let v = py_eval(get(col)?)?;
                    dict_set(&mut groups[cur].d[k], wl, v);
                }
            }
        }
        entries.push(cur);
    }
    let ns = last_seg.ok_or("UnboundLocalError: cannot access local variable 'last_seg' where it is not                               associated with a value")? + 1;
    // np.concatenate of np.asarray(list) per entry: int64 only if every list is nonempty and all ints.
    let wave_int = entries.iter().all(|&e| {
        let w = &groups[e].wlc;
        !w.is_empty() && w.iter().all(|v| matches!(v, PyNum::Int(_)))
    });
    let mut wave: Vec<f64> = entries.iter().flat_map(|&e| groups[e].wlc.iter().map(|v| v.f())).collect();
    wave.sort_by(|a, b| a.partial_cmp(b).unwrap());
    wave.dedup_by(|a, b| a == b);
    if ns < 0 { return Err("ValueError: negative dimensions are not allowed".into()); }
    let ns = ns as usize;
    let nw = wave.len();
    let mut m: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; nw * ns]);
    for (iwl, &w) in wave.iter().enumerate() {
        for s in 0..ns {
            let g = &groups[*entries.get(s).ok_or("IndexError: list index out of range")?];
            for k in 0..6 {
                m[k][iwl * ns + s] = g.d[k].iter().find(|(key, _)| key.f() == w).map_or(0.0, |(_, v)| v.f());
            }
        }
    }
    let [flux, eflux, sig, esig, vel, evel] = m;
    Ok(ElinesRss { wave, wave_int, ns, flux, eflux, vel, evel, sig, esig })
}

/// `gas_cube_extractor.get_gas_cube(org_cube__wyx, err_cube__wyx, org_wave__w, out_rss__tsw, wave_rss__w,
/// seg_map__yx, label, slice_conf, spatial_psf)`.
///
/// The pinned function first evaluates `f'img_{label}'` and `copy(org_cube__wyx)` (a deepcopy of an ndarray,
/// which cannot fail), then calls `get_slice`. Under the pinned NumPy 2.x, `get_slice` raises AttributeError on
/// `np.int` before it reads `slice_conf`. Every call therefore ends with that error, and nothing after the first
/// `get_slice` is reachable. The Rust port replicates exactly that and accepts the arguments only for interface parity.
#[allow(clippy::too_many_arguments)]
pub fn get_gas_cube(_org_cube__wyx: &[f64], _err_cube__wyx: &[f64], _org_wave__w: &[f64], _out_rss__tsw: &[f64],
                    _wave_rss__w: &[f64], _seg_map__yx: &[i64], _label: &str, _slice_conf: &str, _spatial_psf: f64)
                    -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    crate::fit3d_radial::get_slice()?;
    unreachable!("get_slice always raises under the pinned NumPy")
}

fn np_shape(s: &[usize]) -> String {
    match s.len() { 1 => format!("({},)", s[0]), _ => format!("({})", s.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")) }
}

/// `gas_cube_extractor.get_cs_map(filename, good_pix_mask)`.
///
/// Mirrors `fits.open(filename)[0].data`, then the pixel selection: pixels with `data > 0` become (x, y)
/// points carrying their values, and pixels with `data < 9999` become the query positions, both in row-major
/// `np.where` order. The interpolation is `griddata(method="nearest")`, i.e. `NearestNDInterpolator`:
/// `cKDTree` with default options, a k = 1 query, NaN where no neighbour exists, and a float64 result. After
/// that come the `reshape` to the map shape and the product with `good_pix_mask.astype(int)` (equal shapes; any
/// other broadcastable shape is refused).
/// Returns (values, shape). The errors are the Python exception texts.
pub fn get_cs_map(filename: &std::path::Path, good_pix_mask: &[bool], mask_shape: &[usize]) -> Result<(Vec<f64>, Vec<usize>), String> {
    use crate::pyfits::{read_hdus, Pixels};
    if !filename.exists() {
        return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: {}", crate::dap_models::py_repr_str(&filename.to_string_lossy())));
    }
    let hdus = read_hdus(filename).map_err(|e| format!("Unsupported: {e:?}"))?;
    let img = match hdus.into_iter().next().and_then(|h| h.data) {
        Some(i) => i,
        None => return Err("TypeError: '>' not supported between instances of 'NoneType' and 'int'".into()),
    };
    // astropy shape is the reverse of NAXISn
    let shape: Vec<usize> = img.shape.clone();
    if shape.len() > 2 { return Err("ValueError: too many values to unpack (expected 2)".into()); }
    if shape.len() < 2 { return Err(format!("ValueError: not enough values to unpack (expected 2, got {})", shape.len())); }
    let (ny, nx) = (shape[0], shape[1]);
    let n = ny * nx;
    // (data > 0, data < 9999, float64 value) per pixel, compared in the native dtype
    let cmp: Vec<(bool, bool, f64)> = match &img.pixels {
        Pixels::U8(v) => v.iter().map(|&x| (x > 0, true, x as f64)).collect(),
        Pixels::I16(v) => v.iter().map(|&x| (x > 0, x < 9999, x as f64)).collect(),
        Pixels::I32(v) => v.iter().map(|&x| (x > 0, x < 9999, x as f64)).collect(),
        Pixels::I64(v) => v.iter().map(|&x| (x > 0, x < 9999, x as f64)).collect(),
        Pixels::F32(v) => v.iter().map(|&x| (x > 0.0, x < 9999.0, x as f64)).collect(),
        Pixels::F64(v) => v.iter().map(|&x| (x > 0.0, x < 9999.0, x)).collect(),
    };
    debug_assert_eq!(cmp.len(), n);
    let mut pts = Vec::new();
    let mut vals = Vec::new();
    let mut xi = Vec::new();
    for (k, &(gt, lt, v)) in cmp.iter().enumerate() {
        let (y, x) = ((k / nx) as f64, (k % nx) as f64);
        if gt { pts.push(x); pts.push(y); vals.push(v); }
        if lt { xi.push(x); xi.push(y); }
    }
    let tree = crate::ckdtree::CKDTree::new(pts, vals.len(), 2, 16, true, true)?;
    let (dist, idx) = tree.query(&xi, &[1], 0.0, f64::INFINITY)?;
    let out: Vec<f64> = dist.iter().zip(idx.iter()).map(|(d, &i)| if d.is_finite() { vals[i] } else { f64::NAN }).collect();
    if out.len() != n {
        return Err(format!("ValueError: cannot reshape array of size {} into shape {}", out.len(), np_shape(&[ny, nx])));
    }
    if mask_shape != [ny, nx] {
        return Err(if mask_shape.len() > 2 || mask_shape.iter().rev().zip([nx, ny]).all(|(&a, b)| a == b || a == 1 || b == 1) {
            "Unsupported: broadcast good_pix_mask shape".to_string()
        } else {
            format!("ValueError: operands could not be broadcast together with shapes {} {} ", np_shape(&[ny, nx]), np_shape(mask_shape))
        });
    }
    let res = out.iter().zip(good_pix_mask.iter()).map(|(&v, &m)| v * (m as i64) as f64).collect();
    Ok((res, vec![ny, nx]))
}
