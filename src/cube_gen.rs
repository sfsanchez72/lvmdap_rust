//! `_cmdline/cube_gen.py`: `make_spatial_grid`, `generate_cube` and `main` (`lvm-dap-3dcube-gen`).
//!
//! Replicated:
//! - `SkyCoord(ra, dec, unit=deg).cartesian` (ERFA `s2c`: `cos(lon)*cos(lat)`, `sin(lon)*cos(lat)`, `sin(lat)` with
//!   lon/lat in radians as `deg * 0.017453292519943295`), the NumPy pairwise mean over the fibres, and the reference
//!   direction `SkyCoord(x, y, z, representation_type='cartesian').spherical` (ERFA `p2s`/`c2s`: `atan2(y, x)` unless
//!   `x*x + y*y == 0`, `atan2(z, sqrt(x*x + y*y))` unless `z == 0`; the longitude wrapped by `Longitude._wrap_at` in
//!   radians; degrees as `rad * 57.29577951308232`).
//! - `wcs.world_to_pixel` / `wcs.all_pix2world` for the RA---TAN/DEC--TAN grid through the `fits-well` crate (owner
//!   decision of 24 Dec 2026: no WCSLIB; WCS-computed coordinates within 1e-8 arcsec of astropy, everything else
//!   bit-identical). `make_spatial_grid_with` takes Python's projected positions instead, for the bit-identical check
//!   of everything downstream.
//! - `np.unique(projected, axis=0)` and `cKDTree(distinct).query(distinct, k=2)[0][:, 1]`: the minimum over the
//!   distinct points of the nearest other distinct point, `sqrt(dx*dx + dy*dy)` (the same sums cKDTree forms in two
//!   dimensions; sqrt is monotonic, so the minimum is the same value).
//! - `generate_cube`: the checks and messages, the scratch-space test (`shutil.disk_usage`: statvfs `f_bavail *
//!   f_frsize`), footprints, wavelength blocks, the block reconstruction (fibre pool as ordered threads, in groups of
//!   `workers` blocks so that only one group of blocks is in memory), float32/uint8 scratch cubes on disk in the
//!   output directory (`.lvmdap-cubegen-*`, removed afterwards), the primary header edits, `wcs.to_header()` (the
//!   WCSLIB cards of `cube_write::celestial_to_header`), the image, WAVE and SLITMAP HDUs, and the staged write with
//!   `os.replace`.
//! - `main`: the argparse parser (Python 3.12 algorithm, help verbatim at 80 columns), `worker_count`, and
//!   `parser.exit(1, f'{exc}\n')` for OSError/ValueError.
//!
//! Refused (Unsupported): output names ending in `.gz` (astropy would gzip the file), flux units other than the one
//! `read_frame` accepts, and `BINNED` header values that are not int, float, bool or decimal text.

use crate::cube_frame::{read_frame, Frame};
use crate::pyfits::{Card, Header, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const FIBER_RADIUS: f64 = 35.3 / 2.0;
pub const KERNEL_SIGMA: f64 = 18.5;
pub const MAX_BLOCK_WAVE: usize = 256;
pub const BLOCK_ACCUMULATOR_BYTES: usize = 64 * (1 << 20);
const SPECTRAL_IMAGES: [&str; 5] = ["FLUX", "IVAR", "MASK", "LSF", "SKY"];
const DEG2RAD: f64 = 0.017453292519943295;
const RAD2DEG: f64 = 57.29577951308232;
/// `u.degree.to(u.rad, 360.0)`.
const A360_RAD: f64 = 6.283185307179586;

fn fe(e: crate::pyfits::FitsError) -> String { format!("{e:?}") }

/// The tangent-plane grid `make_spatial_grid` returns: the WCS (`crval`, `crpix`, `cdelt`, as `wcs.wcs` holds them
/// after the final scaling), the shape, the fibre positions in grid pixels (`projected / pixel_size - minimum`,
/// x then y per fibre), the spaxel size and the kernel cutoff; `warnings` holds the UserWarning texts.
#[derive(Clone, Debug)]
pub struct Grid {
    pub crval: [f64; 2],
    pub crpix: [f64; 2],
    pub cdelt: [f64; 2],
    pub ny: usize,
    pub nx: usize,
    pub xy: Vec<[f64; 2]>,
    pub pixel_size: f64,
    pub kernel_radius: f64,
    pub warnings: Vec<String>,
}

/// `Longitude(angle_in_rad)` wrapping at 360 deg (`Longitude._wrap_at`, NumPy >= 2 branch, scalar).
fn wrap_lon_rad(v: f64) -> f64 {
    let (wrap_angle, floor) = (A360_RAD, A360_RAD - A360_RAD);
    if !(v < floor || v >= wrap_angle) { return v; }
    let wraps = crate::cube_frame::np_floor_divide(v - floor, A360_RAD);
    let mut a = v - wraps * A360_RAD;
    if a >= wrap_angle { a -= A360_RAD; }
    if a < floor { a += A360_RAD; }
    a
}

/// The reference direction of `make_spatial_grid`: (lon, lat) in degrees.
pub fn reference_direction(ra: &[f64], dec: &[f64]) -> [f64; 2] {
    let n = ra.len();
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut zs = Vec::with_capacity(n);
    for (&a, &d) in ra.iter().zip(dec) {
        let (theta, phi) = (a * DEG2RAD, d * DEG2RAD);
        let cp = phi.cos();
        xs.push(theta.cos() * cp);
        ys.push(theta.sin() * cp);
        zs.push(phi.sin());
    }
    let mean = |v: &[f64]| crate::npcompat::pairwise_sum(v) / n as f64;
    let (x, y, z) = (mean(&xs), mean(&ys), mean(&zs));
    let d2 = x * x + y * y;
    let theta = if d2 == 0.0 { 0.0 } else { y.atan2(x) };
    let phi = if z == 0.0 { 0.0 } else { z.atan2(d2.sqrt()) };
    [wrap_lon_rad(theta) * RAD2DEG, phi * RAD2DEG]
}

/// A RA---TAN/DEC--TAN `fits_well::wcs::Wcs` with the given reference values (RADESYS ICRS, CUNIT deg).
#[cfg(feature = "wcs")]
fn tan_wcs(crval: [f64; 2], crpix: [f64; 2], cdelt: [f64; 2]) -> Result<fits_well::wcs::Wcs, String> {
    let mut h = fits_well::header::Header::new();
    let e = |e: fits_well::FitsError| format!("Unsupported: fits-well WCS: {e}");
    h.set("WCSAXES", 2i64).map_err(e)?;
    h.set("CTYPE1", "RA---TAN").map_err(e)?;
    h.set("CTYPE2", "DEC--TAN").map_err(e)?;
    h.set("CUNIT1", "deg").map_err(e)?;
    h.set("CUNIT2", "deg").map_err(e)?;
    h.set("CRVAL1", crval[0]).map_err(e)?;
    h.set("CRVAL2", crval[1]).map_err(e)?;
    h.set("CRPIX1", crpix[0]).map_err(e)?;
    h.set("CRPIX2", crpix[1]).map_err(e)?;
    h.set("CDELT1", cdelt[0]).map_err(e)?;
    h.set("CDELT2", cdelt[1]).map_err(e)?;
    h.set("RADESYS", "ICRS").map_err(e)?;
    fits_well::wcs::Wcs::from_header(&h, None).map_err(e)
}

/// `wcs.world_to_pixel(SkyCoord(ra, dec))` (0-based pixels; NaN where the projection fails, as WCSLIB flags it).
#[cfg(feature = "wcs")]
pub fn tan_world_to_pixel(crval: [f64; 2], crpix: [f64; 2], cdelt: [f64; 2], ra: &[f64], dec: &[f64]) -> Result<Vec<[f64; 2]>, String> {
    let w = tan_wcs(crval, crpix, cdelt)?;
    let mut out = Vec::with_capacity(ra.len());
    for (&a, &d) in ra.iter().zip(dec) {
        let mut p = [0.0; 2];
        match w.world_to_pixel(&[a, d], &mut p) {
            Ok(()) => out.push([p[0] - 1.0, p[1] - 1.0]),
            Err(_) => out.push([f64::NAN, f64::NAN]),
        }
    }
    Ok(out)
}

/// `wcs.all_pix2world(x, y, 0)` for 0-based pixel coordinates.
#[cfg(feature = "wcs")]
pub fn tan_pixel_to_world(crval: [f64; 2], crpix: [f64; 2], cdelt: [f64; 2], xy: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, String> {
    let w = tan_wcs(crval, crpix, cdelt)?;
    let mut out = Vec::with_capacity(xy.len());
    for p in xy {
        let mut s = [0.0; 2];
        match w.pixel_to_world(&[p[0] + 1.0, p[1] + 1.0], &mut s) {
            Ok(()) => out.push(s),
            Err(_) => out.push([f64::NAN, f64::NAN]),
        }
    }
    Ok(out)
}

/// `int(frame.header.get('BINNED', 1) or 1)`.
fn binned(h: &Header) -> Result<i64, String> {
    Ok(match h.get("BINNED") {
        None | Some(Value::Undefined) => 1,
        Some(Value::Bool(b)) => if *b { 1 } else { 1 },
        Some(Value::Int(v) | Value::NpInt(v)) => if *v == 0 { 1 } else { *v },
        Some(Value::Float(v) | Value::NpFloat(v)) => {
            let v = if *v == 0.0 { 1.0 } else { *v };
            if !v.is_finite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
            v.trunc() as i64
        }
        Some(Value::Str(s)) if s.is_empty() => 1,
        Some(Value::Str(s)) => crate::py_textio::py_int(s.trim_matches(crate::py_textio::py_isspace))
            .map_err(|_| format!("ValueError: invalid literal for int() with base 10: {}", crate::pyyaml_dump::py_repr_string(s).unwrap_or_default()))?,
    })
}

/// Python's `min(a, b)` / `max(a, b)`: the first argument unless the second is strictly smaller / larger.
fn py_min(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
fn py_max(a: f64, b: f64) -> f64 { if b > a { b } else { a } }

/// `make_spatial_grid(frames, pixel_size)` with the projection through fits-well.
#[cfg(feature = "wcs")]
pub fn make_spatial_grid(frames: &[Frame], pixel_size: Option<f64>) -> Result<Grid, String> {
    let ra: Vec<f64> = frames.iter().flat_map(|f| f.ra.iter().copied()).collect();
    let dec: Vec<f64> = frames.iter().flat_map(|f| f.dec.iter().copied()).collect();
    let crval = reference_direction(&ra, &dec);
    let projected = tan_world_to_pixel(crval, [1.0, 1.0], [-1.0 / 3600.0, 1.0 / 3600.0], &ra, &dec)?;
    make_spatial_grid_with(frames, pixel_size, projected)
}

/// `make_spatial_grid` from given projected positions (0-based pixels of the 1-arcsec grid, one per fibre).
pub fn make_spatial_grid_with(frames: &[Frame], pixel_size: Option<f64>, projected: Vec<[f64; 2]>) -> Result<Grid, String> {
    let ra: Vec<f64> = frames.iter().flat_map(|f| f.ra.iter().copied()).collect();
    let dec: Vec<f64> = frames.iter().flat_map(|f| f.dec.iter().copied()).collect();
    if projected.len() != ra.len() { return Err("internal: projected positions do not match the fibres".into()); }
    let crval = reference_direction(&ra, &dec);
    if !projected.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return Err("ValueError: Input positions cannot be projected onto a single tangent plane".into());
    }
    // np.unique(projected, axis=0): rows compared by value (-0.0 == 0.0)
    let mut distinct = projected.clone();
    distinct.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap().then(a[1].partial_cmp(&b[1]).unwrap()));
    distinct.dedup_by(|a, b| a[0] == b[0] && a[1] == b[1]);
    let mut min_b = i64::MAX;
    for f in frames { min_b = min_b.min(binned(&f.header)?); }
    if frames.is_empty() { return Err("ValueError: min() arg is an empty sequence".into()); }
    let aperture_radius = FIBER_RADIUS * (min_b as f64).sqrt();
    let (min_spacing, default) = if distinct.len() >= 2 {
        let mut best_sq = f64::INFINITY;
        for (i, p) in distinct.iter().enumerate() {
            let mut nearest = f64::INFINITY;
            for (j, q) in distinct.iter().enumerate() {
                if i == j { continue; }
                let (dx, dy) = (p[0] - q[0], p[1] - q[1]);
                let s = dx * dx + dy * dy;
                if s < nearest { nearest = s; }
            }
            if nearest < best_sq { best_sq = nearest; }
        }
        let ms = best_sq.sqrt();
        (ms, py_min(aperture_radius, 0.5 * ms))
    } else {
        (0.0, aperture_radius)
    };
    let kernel_radius = 1.2 * py_max(2.0 * FIBER_RADIUS, min_spacing);
    let mut warnings = Vec::new();
    let pixel_size = match pixel_size {
        None => default,
        Some(p) => {
            if !p.is_finite() || p <= 0.0 { return Err("ValueError: Spaxel size must be finite and positive".into()); }
            warnings.push(format!("Using {} arcsec spaxels. The sampling rule gives {} arcsec for these input frames.",
                                  crate::npcompat::py_format_g(p, 6), crate::npcompat::py_format_g(default, 6)));
            p
        }
    };
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in &projected {
        for k in 0..2 {
            if p[k] < lo[k] { lo[k] = p[k]; }
            if p[k] > hi[k] { hi[k] = p[k]; }
        }
    }
    let minimum = [((lo[0] - kernel_radius) / pixel_size).floor(), ((lo[1] - kernel_radius) / pixel_size).floor()];
    let maximum = [((hi[0] + kernel_radius) / pixel_size).ceil(), ((hi[1] + kernel_radius) / pixel_size).ceil()];
    let nx = (maximum[0] as i64 - minimum[0] as i64 + 1) as usize;
    let ny = (maximum[1] as i64 - minimum[1] as i64 + 1) as usize;
    let cdelt = [(-1.0 / 3600.0) * pixel_size, (1.0 / 3600.0) * pixel_size];
    let crpix = [1.0 - minimum[0], 1.0 - minimum[1]];
    let xy = projected.iter().map(|p| [p[0] / pixel_size - minimum[0], p[1] / pixel_size - minimum[1]]).collect();
    Ok(Grid { crval, crpix, cdelt, ny, nx, xy, pixel_size, kernel_radius, warnings })
}

/// `Path.resolve()` (strict=False): the longest existing prefix through `realpath`, the rest appended lexically.
fn resolve(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(p) };
    let mut parts: Vec<std::ffi::OsString> = Vec::new();
    for c in abs.components() {
        match c {
            std::path::Component::RootDir | std::path::Component::Prefix(_) => parts.clear(),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => { parts.pop(); }
            std::path::Component::Normal(s) => parts.push(s.to_os_string()),
        }
    }
    for k in (0..=parts.len()).rev() {
        let mut head = PathBuf::from("/");
        for s in &parts[..k] { head.push(s); }
        if let Ok(real) = std::fs::canonicalize(&head) {
            let mut out = real;
            for s in &parts[k..] { out.push(s); }
            return out;
        }
    }
    abs
}

/// `str(pathlib.Path(s))` for a POSIX path.
pub fn py_path_str(s: &str) -> String {
    if s.is_empty() { return ".".into(); }
    let lead = if s.starts_with("//") && !s.starts_with("///") { "//" } else if s.starts_with('/') { "/" } else { "" };
    let body: Vec<&str> = s.split('/').filter(|c| !c.is_empty() && *c != ".").collect();
    let out = format!("{lead}{}", body.join("/"));
    if out.is_empty() { ".".into() } else { out }
}

/// `pathlib.Path(s).parent` as a path string.
fn py_parent(s: &str) -> String {
    let n = py_path_str(s);
    match n.rfind('/') {
        None => ".".into(),
        Some(0) => "/".into(),
        Some(1) if n.starts_with("//") => "//".into(),
        Some(i) => n[..i].to_string(),
    }
}

/// `shutil.disk_usage(path).free`.
#[cfg(feature = "wcs")]
fn disk_free(path: &Path) -> Result<u64, String> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|e| format!("ValueError: {e}"))?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid NUL-terminated path and `st` a properly sized output buffer.
    let r = unsafe { libc::statvfs(c.as_ptr(), &mut st) };
    if r != 0 {
        let e = std::io::Error::last_os_error();
        return Err(format!("OSError: [Errno {}] {}: {}", e.raw_os_error().unwrap_or(0), strerror(&e), crate::pyyaml_dump::py_repr_string(&path.to_string_lossy()).unwrap_or_default()));
    }
    Ok(st.f_bavail as u64 * st.f_frsize as u64)
}

/// `Unit.to_string('fits')` of the flux unit, its `**-2`, as astropy 7.2 writes them.
fn fits_units(flux_unit: &str) -> Result<(&'static str, &'static str), String> {
    match flux_unit {
        "erg / (Angstrom s cm2)" => Ok(("erg Angstrom-1 s-1 cm-2", "cm4 Angstrom2 s2 erg-2")),
        u => Err(format!("Unsupported: flux unit {u:?} (astropy.units FITS strings not ported)")),
    }
}

/// `header.remove(key, ignore_missing=True, remove_all=True)`.
fn remove_all(h: &mut Header, key: &str) -> Result<(), String> {
    while h.contains(key) { h.remove(key, true).map_err(fe)?; }
    Ok(())
}

/// The scratch directory of `TemporaryDirectory(prefix='.lvmdap-cubegen-', dir=parent)`, removed on drop.
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

/// The C `strerror` text of an OS error (Rust's Display without the " (os error N)" suffix).
fn strerror(e: &std::io::Error) -> String {
    let t = e.to_string();
    match t.rfind(" (os error ") { Some(i) => t[..i].to_string(), None => t }
}

fn os_err(e: std::io::Error, path: &Path) -> String {
    match e.raw_os_error() {
        Some(n) => format!("OSError: [Errno {n}] {}: {}", strerror(&e), crate::pyyaml_dump::py_repr_string(&path.to_string_lossy()).unwrap_or_default()),
        None => format!("OSError: {e}"),
    }
}

fn make_scratch(parent: &Path) -> Result<Scratch, String> {
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) ^ (std::process::id() as u128) << 32;
    let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    for attempt in 0..100u128 {
        let mut x = seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let name: String = (0..8).map(|_| { let c = alphabet[(x % alphabet.len() as u128) as usize] as char; x /= alphabet.len() as u128; c }).collect();
        let dir = parent.join(format!(".lvmdap-cubegen-{name}"));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
                return Ok(Scratch(dir));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(os_err(e, &dir)),
        }
    }
    Err("FileExistsError: No usable temporary directory name found".into())
}

/// `generate_cube(inputs, output, pixel_size, workers)`; returns the printed text and the UserWarnings.
#[cfg(all(feature = "wcs", feature = "openblas64"))]
pub fn generate_cube(inputs: &[String], output: &str, pixel_size: Option<f64>, workers: usize) -> Result<(String, Vec<String>), String> {
    generate_cube_with(inputs, output, pixel_size, workers, None)
}

/// `generate_cube` with optional Python projections (`projected`: the 1-arcsec-grid positions of
/// `make_spatial_grid`, `sky`: the SLITMAP ra/dec of `all_pix2world`), for the bit-identical check of the rest.
#[cfg(all(feature = "wcs", feature = "openblas64"))]
pub fn generate_cube_with(inputs: &[String], output: &str, pixel_size: Option<f64>, workers: usize,
                          python_wcs: Option<(Vec<[f64; 2]>, Vec<[f64; 2]>)>) -> Result<(String, Vec<String>), String> {
    let out_path = PathBuf::from(py_path_str(output));
    let out_res = resolve(&out_path);
    if inputs.iter().any(|p| resolve(Path::new(&py_path_str(p))) == out_res) {
        return Err("ValueError: Cube output must be separate from the input lvmSFrames".into());
    }
    let frames: Vec<Frame> = inputs.iter().map(|p| read_frame(Path::new(&py_path_str(p)))).collect::<Result<_, _>>()?;
    let first = frames.first().ok_or("IndexError: list index out of range")?;
    for f in &frames[1..] {
        if f.wave_type != first.wave_type || f.flux_unit != first.flux_unit {
            return Err(format!("ValueError: {}: inconsistent wavelength convention or flux units", f.path));
        }
    }
    let (units_flux, units_ivar) = fits_units(&first.flux_unit)?;
    if output.ends_with(".gz") { return Err("Unsupported: gzip-compressed cube output (astropy writeto of a .gz name)".into()); }
    let (grid, sky_py) = match python_wcs {
        None => (make_spatial_grid(&frames, pixel_size)?, None),
        Some((proj, sky)) => (make_spatial_grid_with(&frames, pixel_size, proj)?, Some(sky)),
    };
    let (ny, nx) = (grid.ny, grid.nx);
    let parent = PathBuf::from(py_parent(output));
    std::fs::create_dir_all(&parent).map_err(|e| os_err(e, &parent))?;
    let nw = first.wave.len();
    let n_bytes = (ny * nx * nw * (4 * 4 + 1)) as u64;
    if n_bytes > disk_free(&parent)? {
        return Err(format!("ValueError: The {nx} × {ny} grid requires at least {:.1} GiB of scratch space. Specify --spaxel-size.",
                           n_bytes as f64 / (1u64 << 30) as f64));
    }
    // footprints per frame, in fibre order
    let mut footprints: Vec<Vec<(Vec<usize>, Vec<f64>)>> = Vec::new();
    let mut off = 0usize;
    for f in &frames {
        let pos: Vec<f64> = grid.xy[off..off + f.rows.len()].iter().flat_map(|p| [p[0], p[1]]).collect();
        off += f.rows.len();
        let (idx, w, counts) = crate::local_candidates::fiber_footprints::fiber_footprints(&pos, ny, nx, grid.pixel_size, grid.kernel_radius)
            .ok_or("ValueError: negative dimensions are not allowed")?;
        let mut fp = Vec::with_capacity(counts.len());
        let mut k = 0usize;
        for &c in &counts {
            let c = c as usize;
            fp.push((idx[k..k + c].iter().map(|&i| i as usize).collect(), w[k..k + c].to_vec()));
            k += c;
        }
        footprints.push(fp);
    }
    let w0 = first.wave[0];
    let step = first.wave[1] - first.wave[0];
    let wave: Vec<f64> = (0..nw).map(|i| w0 + i as f64 * step).collect();
    let bytes_per_plane = ny * nx * 7 * 8;
    let block_size = MAX_BLOCK_WAVE.min((BLOCK_ACCUMULATOR_BYTES / bytes_per_plane).max(1));
    let blocks: Vec<(usize, usize)> = (0..nw).step_by(block_size).map(|s| (s, (s + block_size).min(nw))).collect();
    let mut printed = format!("# Reconstructing {} fibers onto {nx} × {ny} spaxels at {} arcsec with a {} arcsec cutoff and {workers} worker(s)\n",
                              grid.xy.len(), crate::npcompat::py_format_g(grid.pixel_size, 6), crate::npcompat::py_format_g(grid.kernel_radius, 6));
    let cframes: Vec<crate::cube_resample::CubeFrame> = frames.iter().map(|f| f.cube_frame()).collect();
    let scratch = make_scratch(&parent)?;
    let names_paths: Vec<PathBuf> = SPECTRAL_IMAGES.iter().map(|n| scratch.0.join(n)).collect();
    let mut files: Vec<std::fs::File> = names_paths.iter().map(|p| std::fs::File::create(p).map_err(|e| os_err(e, p))).collect::<Result<_, _>>()?;
    let np_ = ny * nx;
    let mut has_data = vec![false; np_];
    let profile = crate::memory_diagnostics::enabled(std::env::var("LVMDAP_MEM_PROFILE").ok().as_deref());
    let parallel = workers > 1 && blocks.len() >= 2;
    let nwork = workers.min(blocks.len()).max(1);
    let mut peak = 0i64;
    let run_block = |b: usize| crate::cube_resample::reconstruct_block(&cframes, &footprints, &wave[blocks[b].0..blocks[b].1], ny, nx, grid.pixel_size);
    let mut start = 0usize;
    while start < blocks.len() {
        let end = if parallel { (start + nwork).min(blocks.len()) } else { start + 1 };
        let results: Vec<Result<crate::cube_resample::CubeBlock, String>> = if parallel {
            let (r, p) = crate::fiber_parallel::ordered_parallel_profiled(end - start, nwork, |k| run_block(start + k), profile);
            peak = peak.max(p);
            r
        } else {
            vec![run_block(start)]
        };
        for r in results {
            let (flux, ivar, mask, lsf, sky) = r?;
            let f32be = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|&x| (x as f32).to_be_bytes()).collect() };
            let planes: [Vec<u8>; 5] = [f32be(&flux), f32be(&ivar), mask.iter().map(|&m| m as u8).collect(), f32be(&lsf), f32be(&sky)];
            for (file, (plane, path)) in files.iter_mut().zip(planes.iter().zip(&names_paths)) { file.write_all(plane).map_err(|e| os_err(e, path))?; }
            let nb = mask.len() / np_;
            for j in 0..nb { for p in 0..np_ { if !mask[j * np_ + p] { has_data[p] = true; } } }
        }
        start = end;
    }
    if parallel && profile {
        printed.push_str(&format!("# MEM cube_reconstruction: sampled parent + worker peak PSS={:.1} MiB\n", peak as f64 / 1024.0));
    }
    for (f, p) in files.iter_mut().zip(&names_paths) { f.flush().map_err(|e| os_err(e, p))?; }
    drop(files);

    // primary header
    let mut primary = first.header.clone();
    for key in ["WAVE HELIORV_SCI", "HELIORV_SCI", "HVCOR"] { remove_all(&mut primary, key)?; }
    if frames.len() > 1 {
        for key in ["EXPOSURE", "EXPNUM", "TILE_ID", "MJD", "DATE-OBS", "EXPTIME", "POSCIPA"] { remove_all(&mut primary, key)?; }
    }
    primary.setitem("HVCOR", Value::Float(0.0)).map_err(fe)?;
    primary.setitem("SPECSYS", Value::Str("HELIOCEN".into())).map_err(fe)?;
    primary.setitem("POSCIRA", Value::NpFloat(grid.crval[0])).map_err(fe)?;
    primary.setitem("POSCIDE", Value::NpFloat(grid.crval[1])).map_err(fe)?;
    primary.setitem("LVMCUBE", Value::Bool(true)).map_err(fe)?;
    primary.set("PIXSCALE", Some(Value::Float(grid.pixel_size)), Some("arcsec per spatial pixel"), None, None).map_err(fe)?;
    primary.set("KERSIGMA", Some(Value::Float(KERNEL_SIGMA)), Some("Gaussian kernel sigma in arcsec"), None, None).map_err(fe)?;
    primary.set("KERRAD", Some(Value::Float(grid.kernel_radius)), Some("kernel cutoff radius in arcsec"), None, None).map_err(fe)?;
    for f in &frames {
        let name = Path::new(&f.path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let text = format!("Input {name}; wavelength factor {}", crate::npcompat::py_format_g(f.shift, 12));
        if text.len() > 72 || !text.is_ascii() { return Err("Unsupported: long HISTORY text".into()); }
        primary.set("HISTORY", Some(Value::Str(text)), None, None, None).map_err(fe)?;
    }
    // wcs.to_header() and the spectral axis
    let mut wh = Header::default();
    wh.cards.push(Card::new("CTYPE1", Value::Str("RA---TAN".into()), ""));
    wh.cards.push(Card::new("CTYPE2", Value::Str("DEC--TAN".into()), ""));
    wh.cards.push(Card::new("CRVAL1", Value::Float(grid.crval[0]), ""));
    wh.cards.push(Card::new("CRVAL2", Value::Float(grid.crval[1]), ""));
    wh.cards.push(Card::new("CRPIX1", Value::Float(grid.crpix[0]), ""));
    wh.cards.push(Card::new("CRPIX2", Value::Float(grid.crpix[1]), ""));
    wh.cards.push(Card::new("CDELT1", Value::Float(grid.cdelt[0]), ""));
    wh.cards.push(Card::new("CDELT2", Value::Float(grid.cdelt[1]), ""));
    wh.cards.push(Card::new("RADESYS", Value::Str("ICRS".into()), ""));
    let mut header = crate::cube_write::celestial_to_header(&wh)?;
    header.setitem("WCSAXES", Value::Int(3)).map_err(fe)?;
    header.setitem("CRPIX3", Value::Float(1.0)).map_err(fe)?;
    header.setitem("CRVAL3", Value::Float(wave[0])).map_err(fe)?;
    header.setitem("CDELT3", Value::Float(wave[1] - wave[0])).map_err(fe)?;
    header.setitem("CTYPE3", Value::Str(first.wave_type.clone())).map_err(fe)?;
    header.setitem("CUNIT3", Value::Str("Angstrom".into())).map_err(fe)?;
    header.setitem("SPECSYS", Value::Str("HELIOCEN".into())).map_err(fe)?;
    let units: [Option<&str>; 5] = [Some(units_flux), Some(units_ivar), None, Some("Angstrom"), Some(units_flux)];

    // SLITMAP
    let n = np_;
    let xs: Vec<i64> = (0..n).map(|k| (k % nx) as i64).collect();
    let ys: Vec<i64> = (0..n).map(|k| (k / nx) as i64).collect();
    let sky = match sky_py {
        Some(s) => s,
        None => {
            let pix: Vec<[f64; 2]> = (0..n).map(|k| [xs[k] as f64, ys[k] as f64]).collect();
            tan_pixel_to_world(grid.crval, grid.crpix, grid.cdelt, &pix)?
        }
    };
    if sky.len() != n { return Err("internal: SLITMAP coordinates do not match the grid".into()); }
    use crate::fits_table::OutCol;
    let slit = vec![
        ("fiberid".to_string(), OutCol::I64((1..=n as i64).collect(), None)),
        ("xpix".to_string(), OutCol::I64(xs, None)),
        ("ypix".to_string(), OutCol::I64(ys, None)),
        ("ra".to_string(), OutCol::F64(sky.iter().map(|s| s[0]).collect(), None)),
        ("dec".to_string(), OutCol::F64(sky.iter().map(|s| s[1]).collect(), None)),
        ("targettype".to_string(), OutCol::Text(vec!["science".into(); n], None)),
        ("telescope".to_string(), OutCol::Text(vec!["Sci".into(); n], None)),
        ("fibstatus".to_string(), OutCol::U8(has_data.iter().map(|&h| (!h) as u8).collect(), None)),
    ];
    let (th, td) = crate::fits_table::bintable_hdu(&slit, Some("SLITMAP")).map_err(fe)?;

    // staged write: PRIMARY, FLUX, IVAR, MASK, WAVE, LSF, SKY, SLITMAP
    let out_name = out_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let staged = scratch.0.join(format!("staged-{out_name}"));
    {
        let mut w = std::io::BufWriter::new(std::fs::File::create(&staged).map_err(|e| os_err(e, &staged))?);
        let io = |e: std::io::Error| os_err(e, &staged);
        w.write_all(crate::bin_frame::primary_header(&primary).tostring().map_err(fe)?.as_bytes()).map_err(io)?;
        let axes = [nx, ny, nw];
        let pad = |w: &mut std::io::BufWriter<std::fs::File>, len: u64| -> std::io::Result<()> {
            let p = ((2880 - len % 2880) % 2880) as usize;
            w.write_all(&vec![0u8; p])
        };
        for (k, name) in SPECTRAL_IMAGES.iter().enumerate() {
            if k == 3 {
                let mut wh = crate::bin_frame::image_header(&Header::default(), -64, &[nw], "WAVE")?;
                wh.setitem("BUNIT", Value::Str("Angstrom".into())).map_err(fe)?;
                w.write_all(wh.tostring().map_err(fe)?.as_bytes()).map_err(io)?;
                let bytes: Vec<u8> = wave.iter().flat_map(|x| x.to_be_bytes()).collect();
                w.write_all(&bytes).map_err(io)?;
                pad(&mut w, bytes.len() as u64).map_err(io)?;
            }
            let bitpix = if *name == "MASK" { 8 } else { -32 };
            let mut ih = crate::bin_frame::image_header(&header, bitpix, &axes, name)?;
            if let Some(u) = units[k] { ih.setitem("BUNIT", Value::Str(u.into())).map_err(fe)?; }
            w.write_all(ih.tostring().map_err(fe)?.as_bytes()).map_err(io)?;
            let mut src = std::fs::File::open(&names_paths[k]).map_err(|e| os_err(e, &names_paths[k]))?;
            let len = std::io::copy(&mut src, &mut w).map_err(io)?;
            pad(&mut w, len).map_err(io)?;
        }
        w.write_all(&crate::fits_table::hdu_bytes(&th, &td).map_err(fe)?).map_err(io)?;
        w.flush().map_err(io)?;
    }
    std::fs::rename(&staged, &out_path).map_err(|e| os_err(e, &staged))?;
    drop(scratch);
    Ok((printed, grid.warnings))
}

const CLI_OPT_PARTS: [&str; 4] = ["[-h]", "--output OUTPUT", "[--spaxel-size SPAXEL_SIZE]", "[--fiber-workers FIBER_WORKERS]"];
const CLI_POS_PARTS: [&str; 1] = ["lvm_sframes [lvm_sframes ...]"];
const CLI_OPTIONS: [&[&str]; 4] = [&["-h", "--help"], &["--output"], &["--spaxel-size"], &["--fiber-workers"]];
const CLI_NARGS: [usize; 4] = [0, 1, 1, 1];
/// The pinned parser's help after the usage line, at 80 terminal columns (`COLUMNS=80`).
const CLI_HELP_BODY: &str = r#"
Reconstruct a named-extension LVM cube from one or more lvmSFrames.

positional arguments:
  lvm_sframes

options:
  -h, --help            show this help message and exit
  --output OUTPUT
  --spaxel-size SPAXEL_SIZE
                        spatial pixel size in arcsec
  --fiber-workers FIBER_WORKERS
"#;

/// Result of `lvm-dap-3dcube-gen`.
pub struct CubeGenCli { pub outcome: crate::info_yaml::Outcome, pub stdout: String, pub stderr: String }

/// `lvmdap._cmdline.cube_gen:main(argv)` with `sys.argv[0]` basename `prog`.
#[cfg(all(feature = "wcs", feature = "openblas64"))]
pub fn cube_gen_main(prog: &str, argv: &[String]) -> CubeGenCli {
    use crate::info_yaml::Outcome;
    use crate::py_argparse::{CheckErr, ParseErr, Parser, PosNargs};
    let usage = crate::py_argparse::wrap_usage(prog, &CLI_OPT_PARTS, &CLI_POS_PARTS, 78);
    let help = format!("{usage}{CLI_HELP_BODY}");
    let rs = |s: &str| crate::pyyaml_dump::py_repr_string(s).unwrap_or_default();
    let float_of = |s: &str| crate::astropy_ecsv::py_float(s).ok();
    let int_of = |s: &str| crate::py_textio::py_int(s.trim_matches(crate::py_textio::py_isspace)).ok();
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        for a in args {
            if k == 2 && float_of(a).is_none() { return Err(CheckErr::Arg(format!("invalid float value: {}", rs(a)))); }
            if k == 3 && int_of(a).is_none() { return Err(CheckErr::Arg(format!("invalid int value: {}", rs(a)))); }
        }
        Ok(())
    };
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &["lvm_sframes"], options: &CLI_OPTIONS,
                          known: false, nargs: &CLI_NARGS, check: Some(&check), required: &[1] };
    let res = |outcome, stdout: String, stderr: String| CubeGenCli { outcome, stdout, stderr };
    let (p, missing) = match parser.parse_raw_pos(argv, &[PosNargs::Plus], None) {
        Ok(x) => x,
        Err(ParseErr::Exit((c, o, e))) => return res(Outcome::Exit(c), o, e),
        Err(ParseErr::Exception(e)) => return res(Outcome::Exception(e), String::new(), String::new()),
    };
    let perr = |msg: &str| res(Outcome::Exit(2), String::new(), format!("{usage}{prog}: error: {msg}\n"));
    if !missing.is_empty() { return perr(&format!("the following arguments are required: {}", missing.join(", "))); }
    if !p.extras.is_empty() { return perr(&format!("unrecognized arguments: {}", p.extras.join(" "))); }
    let inputs: Vec<String> = p.pos_values.first().cloned().unwrap_or_default();
    let output = p.values[1].as_ref().map(|v| v[0].clone()).unwrap_or_default();
    let spaxel = p.values[2].as_ref().map(|v| float_of(&v[0]).expect("checked by the parser"));
    let fw = p.values[3].as_ref().map(|v| int_of(&v[0]).expect("checked by the parser")).unwrap_or(1);
    let workers = match crate::fiber_parallel::worker_count(crate::fiber_parallel::WorkerArg::Int(fw), None) {
        Ok(w) => w as usize,
        Err(e) => return match e.strip_prefix("ValueError: ") {
            Some(m) => res(Outcome::Exit(1), String::new(), format!("{m}\n")),
            None => res(Outcome::Exception(e), String::new(), String::new()),
        },
    };
    match generate_cube(&inputs, &output, spaxel, workers) {
        Ok((printed, warnings)) => {
            let stderr: String = warnings.iter().map(|w| format!("UserWarning: {w}\n")).collect();
            res(Outcome::Exit(0), format!("{printed}{}\n", py_path_str(&output)), stderr)
        }
        Err(e) => {
            // except (OSError, ValueError): parser.exit(1, f'{exc}\n'), OSError subclasses included
            const CAUGHT: [&str; 12] = ["ValueError", "OSError", "FileNotFoundError", "FileExistsError", "PermissionError",
                                        "IsADirectoryError", "NotADirectoryError", "UnicodeDecodeError", "BlockingIOError",
                                        "InterruptedError", "TimeoutError", "ConnectionError"];
            for t in CAUGHT {
                if let Some(m) = e.strip_prefix(t).and_then(|r| r.strip_prefix(": ")) {
                    return res(Outcome::Exit(1), String::new(), format!("{m}\n"));
                }
            }
            res(Outcome::Exception(e), String::new(), String::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paths() {
        assert_eq!(py_path_str("./a//b/"), "a/b");
        assert_eq!(py_path_str("//x"), "//x");
        assert_eq!(py_parent("cube.fits"), ".");
        assert_eq!(py_parent("/cube.fits"), "/");
        assert_eq!(py_parent("a/b/c.fits"), "a/b");
    }
    #[test]
    fn wrap() {
        assert_eq!(wrap_lon_rad(1.0), 1.0);
        assert_eq!(wrap_lon_rad(-1.0), -1.0 + A360_RAD);
    }
}
