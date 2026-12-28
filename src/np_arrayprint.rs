//! `str(ndarray)` for 1-D float64 arrays under NumPy 2.3.5 default print options: precision 8, floatmode
//! 'maxprec', suppress False, sign '-', linewidth 75, threshold 1000, edgeitems 3, nanstr 'nan', infstr 'inf'.
//!
//! Transcribed from `numpy/_core/arrayprint.py`:
//! - `FloatingFormat.fillFormat` / `__call__`;
//! - `_formatArray` with `_extendLine`;
//! - summarisation via `_leading_trailing`.
//!
//! Dragon4 digits:
//! - `unique=True` with a precision cutoff is the shortest round-trip digit string when that fits within the
//!   cutoff.
//! - Otherwise it is the exact value rounded half-even at the cutoff, as Dragon4's final-digit comparison does.
//!   Rust's `{:e}` (shortest) and `{:.N}` / `{:.Ne}` (exact, half-even) give these digits.

/// Shortest round-trip digits and decimal exponent: `x = 0.D1D2... * 10^(e+1)` with `D1 != 0` (x finite, non-zero).
fn shortest(x: f64) -> (String, i32) {
    let s = format!("{:e}", x.abs());
    let (m, e) = s.split_once('e').unwrap();
    (m.replace('.', ""), e.parse().unwrap())
}

/// `dragon4_positional(x, precision=p, unique=True, fractional=True, trim='.')` -> (int part with sign, frac part).
fn positional(x: f64, p: usize) -> (String, String) {
    let neg = x.is_sign_negative();
    let (int, frac) = if x == 0.0 {
        ("0".to_string(), String::new())
    } else {
        let (d, e) = shortest(x);
        let nfrac = (d.len() as i64 - 1 - e as i64).max(0) as usize;
        if nfrac <= p {
            if e >= 0 {
                let e = e as usize;
                let int = if d.len() > e + 1 { d[..e + 1].to_string() } else { format!("{}{}", d, "0".repeat(e + 1 - d.len())) };
                let frac = if d.len() > e + 1 { d[e + 1..].to_string() } else { String::new() };
                (int, frac)
            } else {
                ("0".to_string(), format!("{}{}", "0".repeat((-e - 1) as usize), d))
            }
        } else {
            let s = format!("{:.*}", p, x.abs());
            let (i, f) = s.split_once('.').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or((s.clone(), String::new()));
            (i, f.trim_end_matches('0').to_string())
        }
    };
    (if neg { format!("-{int}") } else { int }, frac)
}

/// `dragon4_scientific(x, precision=p, unique=True, trim='.')` -> (int digit with sign, frac digits, exponent).
fn scientific(x: f64, p: usize) -> (String, String, i32) {
    let neg = x.is_sign_negative();
    let (int, frac, e) = if x == 0.0 {
        ("0".to_string(), String::new(), 0)
    } else {
        let (d, e) = shortest(x);
        if d.len() - 1 <= p {
            (d[..1].to_string(), d[1..].to_string(), e)
        } else {
            let s = format!("{:.*e}", p, x.abs());
            let (m, ee) = s.split_once('e').unwrap();
            let (i, f) = m.split_once('.').unwrap_or((m, ""));
            (i.to_string(), f.trim_end_matches('0').to_string(), ee.parse().unwrap())
        }
    };
    (if neg { format!("-{int}") } else { int }, frac, e)
}

fn exp_str(e: i32, digits: usize) -> String {
    format!("{}{:0w$}", if e < 0 { '-' } else { '+' }, e.unsigned_abs(), w = digits)
}

/// `str(np.asarray(a, float64))` for a 1-D array under the default print options.
pub fn array_str_f64(a: &[f64]) -> String { array_str_f64_opts(a, 8, false, 75) }

/// The same under `np.set_printoptions(precision=p, suppress=suppress, linewidth=linewidth)`. pyFIT3D's
/// modelling/gas.py sets (4, True, 200) at import. With `suppress`, only `max >= 1e8` selects the exponential
/// format (`FloatingFormat.fillFormat`).
pub fn array_str_f64_opts(a: &[f64], p: usize, suppress: bool, linewidth: usize) -> String {
    if a.is_empty() { return "[]".into(); }
    let summarize = a.len() > 1000;
    let data: Vec<f64> = if summarize { a[..3].iter().chain(&a[a.len() - 3..]).copied().collect() } else { a.to_vec() };
    let finite: Vec<f64> = data.iter().copied().filter(|x| x.is_finite()).collect();
    let nz: Vec<f64> = finite.iter().filter(|&&x| x != 0.0).map(|x| x.abs()).collect();
    let mut exp_format = false;
    if !nz.is_empty() {
        let maxv = nz.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let minv = nz.iter().copied().fold(f64::INFINITY, f64::min);
        if maxv >= 1e8 || (!suppress && (minv < 0.0001 || maxv / minv > 1000.0)) { exp_format = true; }
    }
    let (mut pad_left, pad_right, precision, exp_size);
    if finite.is_empty() {
        pad_left = 0; pad_right = 0; precision = p; exp_size = 0;
    } else if exp_format {
        let parts: Vec<(String, String, i32)> = finite.iter().map(|&x| scientific(x, p)).collect();
        exp_size = parts.iter().map(|(_, _, e)| exp_str(*e, 2).len() - 1).max().unwrap();
        precision = parts.iter().map(|(_, f, _)| f.len()).max().unwrap();
        pad_left = parts.iter().map(|(i, _, _)| i.len()).max().unwrap();
        pad_right = exp_size + 2 + precision;
    } else {
        let parts: Vec<(String, String)> = finite.iter().map(|&x| positional(x, p)).collect();
        pad_left = parts.iter().map(|(i, _)| i.len()).max().unwrap();
        pad_right = parts.iter().map(|(_, f)| f.len()).max().unwrap();
        precision = p; exp_size = 0;
    }
    if data.len() != finite.len() {
        let neginf = data.iter().any(|&x| x.is_infinite() && x < 0.0) as usize;
        let offset = pad_right as i64 + 1;
        pad_left = (pad_left as i64).max(3 - offset).max(3 + neginf as i64 - offset) as usize;
    }
    let fmt = |x: f64| -> String {
        if !x.is_finite() {
            let ret = if x.is_nan() { "nan".to_string() } else if x < 0.0 { "-inf".to_string() } else { "inf".to_string() };
            let w = (pad_left + pad_right + 1).saturating_sub(ret.len());
            return format!("{}{}", " ".repeat(w), ret);
        }
        if exp_format {
            let (i, f, e) = scientific(x, precision);
            format!("{:>pl$}.{:0<pr$}e{}", i, f, exp_str(e, exp_size), pl = pad_left, pr = precision)
        } else {
            let (i, f) = positional(x, precision);
            format!("{:>pl$}.{:<pr$}", i, f, pl = pad_left, pr = pad_right)
        }
    };
    // _formatArray, 1-D: hanging indent ' ', elem width linewidth - len(']')
    let elem_width = linewidth - 1;
    let indent = " ";
    let (mut s, mut line) = (String::new(), indent.to_string());
    let mut extend = |s: &mut String, line: &mut String, word: &str| {
        let mut wrap = line.len() + word.len() > elem_width;
        if line.len() <= indent.len() { wrap = false; }
        if wrap {
            s.push_str(line.trim_end());
            s.push('\n');
            *line = indent.to_string();
        }
        line.push_str(word);
    };
    let n = a.len();
    let (lead, trail) = if summarize { (3usize, 3usize) } else { (0, n) };
    for i in 0..lead { extend(&mut s, &mut line, &fmt(a[i])); line.push(' '); }
    if summarize { extend(&mut s, &mut line, "..."); line.push(' '); }
    for i in (2..=trail).rev() { extend(&mut s, &mut line, &fmt(a[n - i])); line.push(' '); }
    extend(&mut s, &mut line, &fmt(a[n - 1]));
    s.push_str(&line);
    format!("[{}]", &s[indent.len()..])
}
