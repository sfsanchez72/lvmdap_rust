//! `lvmdap/dap_core.py` thread configuration: `_configure_lvmdap_threads` (run at import, before NumPy) and
//! `_limit_lvmdap_loaded_threadpools` (the threadpoolctl limiter kept in `_lvmdap_threadpool_limiter`).
//!
//! Replicated:
//! - `_configure_lvmdap_threads`: `LVMDAP_NUM_THREADS`, when set, must satisfy `str.isdecimal()` and `int() >= 1`
//!   (else "ValueError: LVMDAP_NUM_THREADS must be a positive integer"). It then overwrites the six library
//!   variables with `str(int(master))`. Otherwise each unset variable defaults to "1" (`os.environ.setdefault`).
//! - `_limit_lvmdap_loaded_threadpools`:
//!   - without threadpoolctl: the RuntimeWarning text and `None`;
//!   - with `LVMDAP_NUM_THREADS`: one global limit `int(master)`;
//!   - otherwise, for each loaded pool in `threadpool_info()` order, the pool's API variable (openblas, mkl, blis,
//!     openmp) parsed with Python `int()`. Unparsable values are skipped and values `> 0` are kept per prefix
//!     (dict semantics: the first insertion fixes the order, a later pool with the same prefix overwrites the value).
//!   - An empty result is `None`.
//! The pool list and the threadpoolctl availability are inputs. [`own_pools`] lists the pools of a Rust binary
//! built with `openblas64`: NumPy's ILP64 and SciPy's LP64 OpenBLAS, the libraries it links. [`apply`] sets their
//! thread counts.
//! Refused (Unsupported): non-ASCII variable values (Python's Unicode `isdecimal`/`int` digit tables) and integers
//! beyond int64.

use std::collections::BTreeMap;

pub const THREAD_ENV_VARS: [&str; 6] =
    ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"];

pub const NO_THREADPOOLCTL_WARNING: &str = "RuntimeWarning: threadpoolctl is not installed: already-loaded BLAS/OpenMP thread pools cannot be adjusted dynamically. Install threadpoolctl to enable this safeguard.";

/// The environment as `os.environ` (only the variables these functions read or write matter).
pub type Env = BTreeMap<String, String>;

fn non_ascii(s: &str) -> Result<(), String> {
    if s.is_ascii() { Ok(()) } else { Err("Unsupported: non-ASCII thread-count text".into()) }
}

/// Python `int(text)` for ASCII text: `None` where Python raises ValueError.
fn py_int_ascii(s: &str) -> Result<Option<i64>, String> {
    non_ascii(s)?;
    let t = s.trim_matches(crate::py_textio::py_isspace);
    let (neg, body) = match t.as_bytes().first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    let b = body.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() || !b[b.len() - 1].is_ascii_digit() { return Ok(None); }
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            if !(b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()) { return Ok(None); }
        } else if !c.is_ascii_digit() {
            return Ok(None);
        }
    }
    let digits = body.replace('_', "");
    let v: i64 = digits.parse().map_err(|_| "Unsupported: thread count beyond int64".to_string())?;
    Ok(Some(if neg { -v } else { v }))
}

/// Python `repr(str)` of ASCII text.
fn py_repr_ascii(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::from(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => { o.push('\\'); o.push(c); }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

/// `_configure_lvmdap_threads()` on `env`.
pub fn configure_lvmdap_threads(env: &mut Env) -> Result<(), String> {
    if let Some(master) = env.get("LVMDAP_NUM_THREADS").cloned() {
        non_ascii(&master)?;
        let err = || "ValueError: LVMDAP_NUM_THREADS must be a positive integer".to_string();
        if master.is_empty() || !master.bytes().all(|c| c.is_ascii_digit()) { return Err(err()); }
        let v: i64 = master.parse().map_err(|_| "Unsupported: thread count beyond int64".to_string())?;
        if v < 1 { return Err(err()); }
        for k in THREAD_ENV_VARS { env.insert(k.to_string(), v.to_string()); }
    } else {
        for k in THREAD_ENV_VARS { env.entry(k.to_string()).or_insert_with(|| "1".to_string()); }
    }
    Ok(())
}

/// One entry of `threadpool_info()`: `internal_api` and `prefix` (`None` when the key is absent or empty).
#[derive(Clone, Debug, PartialEq)]
pub struct Pool { pub internal_api: Option<String>, pub prefix: Option<String> }

/// The argument of `threadpool_limits(limits=...)`.
#[derive(Clone, Debug, PartialEq)]
pub enum Limits { All(i64), ByPrefix(Vec<(String, i64)>) }

/// `_limit_lvmdap_loaded_threadpools()`: `Ok((limits, warning))`.
pub fn limit_lvmdap_loaded_threadpools(env: &Env, pools: &[Pool], threadpoolctl: bool) -> Result<(Option<Limits>, Option<String>), String> {
    if !threadpoolctl { return Ok((None, Some(NO_THREADPOOLCTL_WARNING.to_string()))); }
    if let Some(master) = env.get("LVMDAP_NUM_THREADS") {
        // validated and normalized by configure_lvmdap_threads; int() of it here
        let v = py_int_ascii(master)?.ok_or_else(|| format!("ValueError: invalid literal for int() with base 10: {}", py_repr_ascii(master)))?;
        return Ok((Some(Limits::All(v)), None));
    }
    let mut by: Vec<(String, i64)> = Vec::new();
    for p in pools {
        let env_name = match p.internal_api.as_deref() {
            Some("openblas") => "OPENBLAS_NUM_THREADS",
            Some("mkl") => "MKL_NUM_THREADS",
            Some("blis") => "BLIS_NUM_THREADS",
            Some("openmp") => "OMP_NUM_THREADS",
            _ => continue,
        };
        let Some(prefix) = p.prefix.as_deref().filter(|s| !s.is_empty()) else { continue };
        let Some(value) = env.get(env_name) else { continue }; // int(None): TypeError, skipped
        let Some(n) = py_int_ascii(value)? else { continue };
        if n > 0 {
            match by.iter_mut().find(|(k, _)| k == prefix) {
                Some(e) => e.1 = n,
                None => by.push((prefix.to_string(), n)),
            }
        }
    }
    Ok((if by.is_empty() { None } else { Some(Limits::ByPrefix(by)) }, None))
}

/// The pools a Rust binary built with `openblas64` loads: NumPy's ILP64 and SciPy's LP64 OpenBLAS.
pub fn own_pools() -> Vec<Pool> {
    ["libscipy_openblas64_", "libscipy_openblas"].iter()
        .map(|p| Pool { internal_api: Some("openblas".into()), prefix: Some(p.to_string()) }).collect()
}

#[cfg(feature = "openblas64")]
mod ffi {
    use std::os::raw::c_int;
    #[link(name = "scipy_openblas64_")]
    extern "C" {
        #[link_name = "scipy_openblas_set_num_threads64_"]
        pub fn set64(n: c_int);
        #[link_name = "scipy_openblas_get_num_threads64_"]
        pub fn get64() -> c_int;
    }
    #[link(name = "scipy_openblas")]
    extern "C" {
        #[link_name = "scipy_openblas_set_num_threads"]
        pub fn set32(n: c_int);
        #[link_name = "scipy_openblas_get_num_threads"]
        pub fn get32() -> c_int;
    }
}

/// Apply `limits` to the binary's own OpenBLAS libraries (threadpoolctl's `set_num_threads` on each matching pool).
#[cfg(feature = "openblas64")]
pub fn apply(limits: &Limits) {
    let n_for = |prefix: &str| match limits {
        Limits::All(n) => Some(*n),
        Limits::ByPrefix(v) => v.iter().find(|(k, _)| k == prefix).map(|e| e.1),
    };
    // threadpoolctl passes the int to openblas_set_num_threads unchanged (beyond C int: clamped here)
    let clamp = |n: i64| n.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    unsafe {
        if let Some(n) = n_for("libscipy_openblas64_") { ffi::set64(clamp(n)); }
        if let Some(n) = n_for("libscipy_openblas") { ffi::set32(clamp(n)); }
    }
}

/// Current thread counts of NumPy's and SciPy's OpenBLAS in this process.
#[cfg(feature = "openblas64")]
pub fn own_num_threads() -> (i64, i64) { unsafe { (ffi::get64() as i64, ffi::get32() as i64) } }
