//! `lvmdap.fiber_parallel._limit_native_pools()`: set the thread count of every loaded BLAS/OpenMP runtime to 1
//! in a forked worker.
//!
//! Replicated:
//! - `/proc/self/maps` is read as text (universal newlines). The set of `fields[5].strip()` of the lines with six
//!   `split(maxsplit=5)` fields whose path starts with '/' is visited in sorted order.
//! - For each library, each backend in the dict order (openblas, mkl_rt, blis, libgomp, libomp, libiomp,
//!   flexiblas) whose name is a substring of the lower-cased basename:
//!   - `CDLL(path, RTLD_NOLOAD | RTLD_LOCAL)`; ctypes adds `RTLD_NOW`, and a failure is
//!     `OSError: <dlerror() or 'dlopen() error'>`;
//!   - the first existing setter symbol is called with 1;
//!   - "RuntimeError: Cannot limit worker thread pool for {name}" when none of the backend's symbols exists and
//!     the path was not limited before.
//! The loader is the [`Dl`] trait, so the decisions can be replayed on synthetic maps; [`SystemDl`] uses
//! `dlopen`/`dlsym` (handles are not closed, as ctypes keeps them).
//! Refused (Unsupported): non-UTF-8 maps text and any non-ASCII basename (Python's Unicode `lower()` could create a match).

pub const SETTERS: [(&str, &[&str]); 7] = [
    ("openblas", &["openblas_set_num_threads", "openblas_set_num_threads64_", "scipy_openblas_set_num_threads", "scipy_openblas_set_num_threads64_"]),
    ("mkl_rt", &["MKL_Set_Num_Threads", "mkl_set_num_threads"]),
    ("blis", &["bli_thread_set_num_threads"]),
    ("libgomp", &["omp_set_num_threads"]),
    ("libomp", &["omp_set_num_threads"]),
    ("libiomp", &["omp_set_num_threads"]),
    ("flexiblas", &["flexiblas_set_num_threads"]),
];

/// Library access as `ctypes.CDLL` gives it.
pub trait Dl {
    /// `CDLL(path, mode=RTLD_NOLOAD | RTLD_LOCAL)`: `Err(message)` is the OSError text.
    fn open(&mut self, path: &str) -> Result<(), String>;
    /// `getattr(library, symbol, None)`, and when it exists, `setter(1)`. Returns whether it existed.
    fn call_setter(&mut self, path: &str, symbol: &str) -> bool;
}

/// Python `str.split(maxsplit=5)` fields.
fn split6(line: &str) -> Vec<&str> {
    let ws = crate::py_textio::py_isspace;
    let mut out = Vec::new();
    let mut rest = line.trim_start_matches(ws);
    while !rest.is_empty() {
        if out.len() == 5 { out.push(rest); break; }
        let end = rest.find(ws).unwrap_or(rest.len());
        out.push(&rest[..end]);
        rest = rest[end..].trim_start_matches(ws);
    }
    // the last field keeps its trailing whitespace (stripped by the caller)
    out
}

/// `_limit_native_pools()` on the maps text with the loader `dl`.
pub fn limit_native_pools_with(maps: &str, dl: &mut dyn Dl) -> Result<(), String> {
    let text = maps.replace("\r\n", "\n").replace('\r', "\n");
    let mut libs: Vec<String> = Vec::new();
    for line in text.split_inclusive('\n') {
        let f = split6(line);
        if f.len() == 6 && f[5].starts_with('/') {
            libs.push(f[5].trim_matches(crate::py_textio::py_isspace).to_string());
        }
    }
    libs.sort();
    libs.dedup();
    let mut limited: Vec<String> = Vec::new();
    for path in &libs {
        let base = path.rsplit('/').next().unwrap_or("");
        if !base.is_ascii() { return Err("Unsupported: non-ASCII library name (Unicode lower())".into()); }
        let name = base.to_ascii_lowercase();
        let matches: Vec<_> = SETTERS.iter().filter(|(b, _)| name.contains(b)).collect();
        for (_, names) in matches {
            dl.open(path).map_err(|m| format!("OSError: {m}"))?;
            for sym in names.iter() {
                if dl.call_setter(path, sym) {
                    if !limited.contains(path) { limited.push(path.clone()); }
                    break;
                }
            }
            if !limited.contains(path) { return Err(format!("RuntimeError: Cannot limit worker thread pool for {name}")); }
        }
    }
    Ok(())
}

/// The process's own libraries through `dlopen(RTLD_NOW | RTLD_NOLOAD | RTLD_LOCAL)` / `dlsym`.
pub struct SystemDl { handles: Vec<(String, usize)> }

mod ffi {
    use std::os::raw::{c_char, c_int, c_void};
    extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlerror() -> *mut c_char;
    }
    pub const RTLD_NOW: c_int = 2;
    pub const RTLD_NOLOAD: c_int = 4;
    pub const RTLD_LOCAL: c_int = 0;
}

impl SystemDl {
    pub fn new() -> Self { SystemDl { handles: Vec::new() } }
}

impl Default for SystemDl { fn default() -> Self { Self::new() } }

impl Dl for SystemDl {
    fn open(&mut self, path: &str) -> Result<(), String> {
        let c = std::ffi::CString::new(path).map_err(|_| "embedded null character".to_string())?;
        let h = unsafe { ffi::dlopen(c.as_ptr(), ffi::RTLD_NOW | ffi::RTLD_NOLOAD | ffi::RTLD_LOCAL) };
        if h.is_null() {
            let e = unsafe { ffi::dlerror() };
            let msg = if e.is_null() { "dlopen() error".to_string() } else { unsafe { std::ffi::CStr::from_ptr(e) }.to_string_lossy().into_owned() };
            return Err(msg);
        }
        self.handles.retain(|(p, _)| p != path);
        self.handles.push((path.to_string(), h as usize));
        Ok(())
    }
    fn call_setter(&mut self, path: &str, symbol: &str) -> bool {
        let Some(&(_, h)) = self.handles.iter().find(|(p, _)| p == path) else { return false };
        let c = std::ffi::CString::new(symbol).unwrap();
        let f = unsafe { ffi::dlsym(h as *mut std::os::raw::c_void, c.as_ptr()) };
        if f.is_null() { return false; }
        let setter: extern "C" fn(std::os::raw::c_int) = unsafe { std::mem::transmute(f) };
        setter(1);
        true
    }
}

/// `_limit_native_pools()` on this process.
pub fn limit_native_pools() -> Result<(), String> {
    let bytes = std::fs::read("/proc/self/maps").map_err(|e| format!("OSError: {e}"))?;
    let text = String::from_utf8(bytes).map_err(|_| "Unsupported: non-UTF-8 /proc/self/maps".to_string())?;
    limit_native_pools_with(&text, &mut SystemDl::new())
}
