//! `lvmdap/bin_frame.py`: `axial`, `hexdist` and `assign` (hexagonal apertures on the axial fibre lattice).
use std::collections::HashMap;

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_dgesv_64_"]
    fn dgesv(n: *const i64, nrhs: *const i64, a: *mut f64, lda: *const i64, ipiv: *mut i64, b: *mut f64, ldb: *const i64,
             info: *mut i64);
}

/// `DEFAULT_HEX_RADIUS`.
pub const DEFAULT_HEX_RADIUS: i64 = 2;

/// `hexdist(dq, dr)` = (|dq| + |dr| + |dq + dr|) // 2.
pub fn hexdist(dq: i64, dr: i64) -> i64 { (dq.abs() + dr.abs() + (dq + dr).abs()).div_euclid(2) }

/// `assign(qr, radius)` -> (aperture index per fibre, aperture centres in axial coordinates).
/// `np.linalg.solve(basis, qr.T)` is one LAPACK dgesv call with all fibres as right-hand sides, as in NumPy.
/// A non-integer radius (ValueError in Python) is not representable.
pub fn assign(qr: &[[i64; 2]], radius: i64) -> Result<(Vec<i64>, Vec<[i64; 2]>), String> {
    if radius < 1 { return Err("ValueError: hex radius must be a positive integer".into()); }
    let g1 = [2 * radius + 1, -radius];
    let g2 = [radius, radius + 1];
    let n = qr.len();
    let mut ab = vec![0.0f64; 2 * n]; // column-major 2 x n
    for (i, p) in qr.iter().enumerate() { ab[2 * i] = p[0] as f64; ab[2 * i + 1] = p[1] as f64; }
    if n > 0 {
        let mut a = [g1[0] as f64, g1[1] as f64, g2[0] as f64, g2[1] as f64]; // column-major column_stack([g1, g2])
        let (two, nrhs) = (2i64, n as i64);
        let mut ipiv = [0i64; 2];
        let mut info = 0i64;
        // SAFETY: 2 x 2 column-major A; 2 x n column-major B with ldb 2.
        unsafe { dgesv(&two, &nrhs, a.as_mut_ptr(), &two, ipiv.as_mut_ptr(), ab.as_mut_ptr(), &two, &mut info) };
        if info > 0 { return Err("LinAlgError: Singular matrix".into()); }
    }
    let mut best = vec![-1i64; n];
    let mut centres: Vec<[i64; 2]> = Vec::new();
    let mut keys: HashMap<(i64, i64), i64> = HashMap::new();
    for (i, p) in qr.iter().enumerate() {
        let base = [ab[2 * i].floor() as i64, ab[2 * i + 1].floor() as i64];
        'outer: for da in [-1i64, 0, 1, 2] {
            for db in [-1i64, 0, 1, 2] {
                let (a, b) = (base[0] + da, base[1] + db);
                let c = [a * g1[0] + b * g2[0], a * g1[1] + b * g2[1]];
                if hexdist(p[0] - c[0], p[1] - c[1]) <= radius {
                    let k = *keys.entry((a, b)).or_insert_with(|| { centres.push(c); centres.len() as i64 - 1 });
                    best[i] = k;
                    break 'outer;
                }
            }
        }
    }
    if best.iter().any(|&b| b < 0) { return Err("ValueError: some fibers were not assigned to a hexagon".into()); }
    Ok((best, centres))
}

/// `cKDTree(xy).query(xy, k=2)[0][:, 1]`: the distance of each point to its second-nearest point (itself first).
/// Exact k-nearest distances do not depend on the tree layout, so a brute-force scan with scipy's 2-D
/// `sqeuclidean_distance_double` ((0 + dx*dx) + dy*dy) followed by sqrt gives the same values. Neighbour indices
/// (tie-dependent) are not needed by the callers. Needs at least two points.
pub fn knn2_distances(xy: &[[f64; 2]]) -> Vec<f64> {
    xy.iter().map(|u| {
        let (mut d1, mut d2) = (f64::INFINITY, f64::INFINITY);
        for v in xy {
            let (dx, dy) = (u[0] - v[0], u[1] - v[1]);
            let d = (0.0 + dx * dx) + dy * dy;
            if d < d1 { d2 = d1; d1 = d; } else if d < d2 { d2 = d; }
        }
        d2.sqrt()
    }).collect()
}

/// `np.median` of finite values: the middle element, or `np.mean` of the two middle elements.
fn np_median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (0.0 + ((-0.0 + s[n / 2 - 1]) + s[n / 2])) / 2.0 }
}

/// NumPy `np.mod` for float64 (npy_divmod).
fn np_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 { if (b < 0.0) != (m < 0.0) { m + b } else { m } } else { 0.0f64.copysign(b) }
}

/// Result of `axial(xy)`: (rounded axial coordinates, centred positions, a1, a2).
pub type Axial = (Vec<[i64; 2]>, Vec<[f64; 2]>, [f64; 2], [f64; 2]);

/// `axial(xy)`: axial lattice coordinates of finite, distinct fibre positions (at least two; the caller
/// `aperture_layout` checks this).
/// `xy.mean(0)` is the sequential axis-0 sum divided by n; the centre is the first point nearest the mean;
/// the pitch is the median nearest-neighbour distance; theta the smallest neighbour angle modulo 60 degrees;
/// `np.linalg.solve` is one dgesv call with all points as right-hand sides; `np.rint` rounds half to even.
pub fn axial(xy: &[[f64; 2]]) -> Result<Axial, String> {
    let n = xy.len() as f64;
    let mut sum = [0.0f64; 2];
    for p in xy { sum[0] += p[0]; sum[1] += p[1]; }
    let mean = [sum[0] / n, sum[1] / n];
    let mut c = 0usize;
    let mut best = f64::INFINITY;
    for (i, p) in xy.iter().enumerate() {
        let h = (p[0] - mean[0]).hypot(p[1] - mean[1]);
        if i == 0 || h < best { best = h; c = i; }
    }
    let centre = xy[c];
    let centred: Vec<[f64; 2]> = xy.iter().map(|p| [p[0] - centre[0], p[1] - centre[1]]).collect();
    let pitch = np_median(&knn2_distances(xy));
    let third = std::f64::consts::PI / 3.0;
    let mut theta: Option<f64> = None;
    for p in &centred {
        let d = p[0].hypot(p[1]);
        if d > 0.5 * pitch && d < 1.5 * pitch {
            let t = np_mod(p[1].atan2(p[0]), third);
            theta = Some(match theta { None => t, Some(m) => if t < m { t } else { m } });
        }
    }
    let theta = theta.ok_or("ValueError: zero-size array to reduction operation minimum which has no identity")?;
    let a1 = [pitch * theta.cos(), pitch * theta.sin()];
    let a2 = [pitch * (theta + third).cos(), pitch * (theta + third).sin()];
    let mut a = [a1[0], a1[1], a2[0], a2[1]]; // column-major column_stack([a1, a2])
    let mut b: Vec<f64> = centred.iter().flat_map(|p| [p[0], p[1]]).collect();
    let (two, nrhs) = (2i64, centred.len() as i64);
    let mut ipiv = [0i64; 2];
    let mut info = 0i64;
    // SAFETY: 2 x 2 column-major A; 2 x n column-major B with ldb 2.
    unsafe { dgesv(&two, &nrhs, a.as_mut_ptr(), &two, ipiv.as_mut_ptr(), b.as_mut_ptr(), &two, &mut info) };
    if info > 0 { return Err("LinAlgError: Singular matrix".into()); }
    let mut worst = f64::NEG_INFINITY;
    let mut rounded = Vec::with_capacity(centred.len());
    for q in b.chunks_exact(2) {
        let r = [q[0].round_ties_even(), q[1].round_ties_even()];
        for k in 0..2 {
            let e = (q[k] - r[k]).abs();
            if e.is_nan() || e > worst { worst = if worst.is_nan() { worst } else { e }; }
        }
        rounded.push([r[0] as i64, r[1] as i64]);
    }
    if worst > 0.1 { return Err("ValueError: fiber positions are not on a single hexagonal lattice".into()); }
    Ok((rounded, centred, a1, a2))
}

/// Result of `aperture_layout`: (kind 'hex'/'square', nominal members, lattice coordinates, aperture per row,
/// aperture centres).
pub type Layout = (&'static str, i64, Vec<[i64; 2]>, Vec<i64>, Vec<[i64; 2]>);

/// Number of distinct rows (`len(np.unique(rows, axis=0))`) under `==` comparison.
fn distinct_rows<T: PartialOrd + Copy>(rows: &[[T; 2]]) -> usize {
    let mut s = rows.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s.dedup_by(|a, b| a == b);
    s.len()
}

/// NumPy int64 `floor_divide` (division by zero gives 0, with a RuntimeWarning in NumPy).
fn floor_div(a: i64, b: i64) -> i64 {
    if b == 0 { return 0; }
    let q = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) { q - 1 } else { q }
}

/// `aperture_layout(slit, radius)`: `xpmm_ypmm` / `x_y` are the SLITMAP columns as float64 when present.
/// A hexagonal xpmm/ypmm lattice (at least two finite distinct positions, accepted by `axial`, distinct axial
/// coordinates) gives hexagonal apertures; otherwise a regular X/Y grid gives (2r+1)^2 blocks; otherwise
/// ValueError. Errors of `assign` and `square_coordinates` propagate.
pub fn aperture_layout(xpmm_ypmm: Option<(&[f64], &[f64])>, x_y: Option<(&[f64], &[f64])>, radius: i64) -> Result<Layout, String> {
    if let Some((xp, yp)) = xpmm_ypmm {
        let xy: Vec<[f64; 2]> = xp.iter().zip(yp).map(|(&a, &b)| [a, b]).collect();
        if xy.len() >= 2 && xy.iter().all(|p| p[0].is_finite() && p[1].is_finite()) && distinct_rows(&xy) == xy.len() {
            if let Ok((coordinates, _, _, _)) = axial(&xy) {
                if distinct_rows(&coordinates) == coordinates.len() {
                    let (group, centres) = assign(&coordinates, radius)?;
                    return Ok(("hex", 1 + 3 * radius * (radius + 1), coordinates, group, centres));
                }
            }
        }
    }
    if let Some((x, y)) = x_y {
        let flat = crate::recipe_ports::square_coordinates(x, y).ok_or_else(|| {
            // square_coordinates raises one of four ValueErrors; report which, as Python does
            square_coordinates_error(x, y)
        })?;
        let coordinates: Vec<[i64; 2]> = flat.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let width = 2 * radius + 1;
        let keys: Vec<[i64; 2]> = coordinates.iter().map(|c| [floor_div(c[0], width), floor_div(c[1], width)]).collect();
        let mut blocks = keys.clone();
        blocks.sort();
        blocks.dedup();
        let group = keys.iter().map(|k| blocks.binary_search(k).unwrap() as i64).collect();
        let centres = blocks.iter().map(|b| [b[0] * width + radius, b[1] * width + radius]).collect();
        return Ok(("square", width * width, coordinates, group, centres));
    }
    Err("ValueError: Unsupported SLITMAP layout: expected one hexagonal xpmm/ypmm lattice or a regular square X/Y grid".into())
}

/// The ValueError text `square_coordinates` raises for an input it rejects.
fn square_coordinates_error(x: &[f64], y: &[f64]) -> String {
    let msg = if !x.iter().chain(y).all(|v| v.is_finite()) {
        "SLITMAP X/Y positions must be finite"
    } else {
        let count = |a: &[f64]| { let mut u = a.to_vec(); u.sort_by(|p, q| p.partial_cmp(q).unwrap()); u.dedup(); u.len() };
        if count(x).min(count(y)) < 2 { "SLITMAP X/Y need at least two positions on each axis" }
        else {
            let rows: Vec<[f64; 2]> = x.iter().zip(y).map(|(&a, &b)| [a, b]).collect();
            // square_coordinates rejects either a non-constant pitch or duplicate grid cells; the grid cells are
            // distinct exactly when the positions are (each axis maps values to unique ranks)
            if distinct_rows(&rows) != rows.len() && pitch_ok(x, y) { "SLITMAP X/Y contain duplicate grid positions" }
            else { "SLITMAP X/Y do not share one constant square-grid pitch" }
        }
    };
    format!("ValueError: {msg}")
}

/// Whether the X/Y steps share one pitch (`np.allclose(steps, np.median(steps), rtol=1e-4, atol=0)`).
fn pitch_ok(x: &[f64], y: &[f64]) -> bool {
    let uniq = |a: &[f64]| { let mut u = a.to_vec(); u.sort_by(|p, q| p.partial_cmp(q).unwrap()); u.dedup(); u };
    let (ux, uy) = (uniq(x), uniq(y));
    let steps: Vec<f64> = ux.windows(2).chain(uy.windows(2)).map(|w| w[1] - w[0]).collect();
    let med = crate::npcompat::np_median(&steps);
    steps.iter().all(|&s| (s - med).abs() <= 1e-4 * med.abs())
}

// ---------------------------------------------------------------------------------------------------------------
// bin_sframe

use crate::fits_table::{bintable_hdu, hdu_bytes, OutCol};
use crate::pyfits::{read_hdus_raw, Card, Header, Value};
use std::path::{Path, PathBuf};

fn fe(e: crate::pyfits::FitsError) -> String { format!("{e:?}") }

fn hint(h: &Header, key: &str) -> Option<i64> {
    match h.get(key) { Some(Value::Int(v)) | Some(Value::NpInt(v)) => Some(*v), _ => None }
}

/// astropy `Header._strip()`: drop the structural keywords before a header is reused for a new HDU.
fn strip_header(h: &Header) -> Header {
    let naxis = hint(h, "NAXIS").unwrap_or(0);
    let tfields = hint(h, "TFIELDS").unwrap_or(0);
    let mut drop: Vec<String> = (1..=naxis).map(|i| format!("NAXIS{i}")).collect();
    for name in ["TFORM", "TSCAL", "TZERO", "TNULL", "TTYPE", "TUNIT", "TDISP", "TDIM", "THEAP", "TBCOL"] {
        for i in 1..=tfields { drop.push(format!("{name}{i}")); }
    }
    for name in ["SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "GROUPS", "THEAP", "TFIELDS"] {
        drop.push(name.into());
    }
    let mut out = h.clone();
    for k in drop { let _ = out.remove(&k, true); }
    out
}

/// `fits.ImageHDU(data, header=src.copy(), name=name)` header for data of `bitpix` and `axes` (NAXIS1 first):
/// template cards with astropy's standard comments, the stripped source cards, then update_header's NAXISn.
pub(crate) fn image_header(src: &Header, bitpix: i64, axes: &[usize], name: &str) -> Result<Header, String> {
    let mut cards = vec![
        Card::new("XTENSION", Value::Str("IMAGE".into()), "Image extension"),
        Card::new("BITPIX", Value::Int(bitpix), "array data type"),
        Card::new("NAXIS", Value::Int(axes.len() as i64), "number of array dimensions"),
    ];
    for (i, &n) in axes.iter().enumerate() { cards.push(Card::new(&format!("NAXIS{}", i + 1), Value::Int(n as i64), "")); }
    cards.push(Card::new("PCOUNT", Value::Int(0), "number of parameters"));
    cards.push(Card::new("GCOUNT", Value::Int(1), "number of groups"));
    let mut h = Header { cards };
    h.cards.extend(strip_header(src).cards);
    if ["BSCALE", "BZERO", "BLANK"].iter().any(|k| h.contains(k)) {
        return Err(format!("Unsupported: scaled image header in {name}"));
    }
    match h.get("EXTNAME") {
        Some(Value::Str(s)) if s == name => {}
        Some(_) => h.setitem("EXTNAME", Value::Str(name.into())).map_err(fe)?,
        None => h.set("EXTNAME", Some(Value::Str(name.into())), Some("extension name"), None, None).map_err(fe)?,
    }
    Ok(h)
}

/// `fits.PrimaryHDU(header=src.copy())` as written by `HDUList.writeto` (update_extend adds EXTEND after NAXIS).
pub(crate) fn primary_header(src: &Header) -> Header {
    let mut cards = vec![
        Card::new("SIMPLE", Value::Bool(true), "conforms to FITS standard"),
        Card::new("BITPIX", Value::Int(8), "array data type"),
        Card::new("NAXIS", Value::Int(0), "number of array dimensions"),
        Card::new("EXTEND", Value::Bool(true), ""),
    ];
    cards.extend(strip_header(src).cards);
    Header { cards }
}

/// One SLITMAP column as `Table(h['SLITMAP'].data)` exposes it.
#[derive(Clone, Debug)]
pub(crate) enum SCol { I64(Vec<i64>), I32(Vec<i32>), I16(Vec<i16>), U8(Vec<u8>), Bool(Vec<bool>), F32(Vec<f32>), F64(Vec<f64>), Text(Vec<String>, usize) }

/// BINTABLE columns with scalar numeric and character formats (astropy strips trailing blanks from text).
pub(crate) fn read_slitmap(h: &Header, raw: &[u8]) -> Result<Vec<(String, SCol)>, String> {
    let width = hint(h, "NAXIS1").ok_or("Unsupported: SLITMAP without NAXIS1")? as usize;
    let nrows = hint(h, "NAXIS2").ok_or("Unsupported: SLITMAP without NAXIS2")? as usize;
    let nf = hint(h, "TFIELDS").ok_or("Unsupported: SLITMAP without TFIELDS")?;
    let mut cols = Vec::new();
    let mut off = 0usize;
    for j in 1..=nf {
        let name = match h.get(&format!("TTYPE{j}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => return Err("Unsupported: SLITMAP column without TTYPE".into()) };
        let tform = match h.get(&format!("TFORM{j}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err("Unsupported: SLITMAP column without TFORM".into()) };
        if h.contains(&format!("TSCAL{j}")) || h.contains(&format!("TZERO{j}")) { return Err(format!("Unsupported: scaled SLITMAP column {name}")); }
        let split = tform.find(|c: char| !c.is_ascii_digit()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { tform[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = &tform[split..split + 1];
        let size = match code { "K" | "D" => 8, "J" | "E" => 4, "I" => 2, "B" | "L" | "A" => 1, _ => return Err(format!("Unsupported: TFORM {tform}")) };
        if code != "A" && repeat != 1 { return Err(format!("Unsupported: vector column {name}")); }
        let at = |i: usize, k: usize| -> &[u8] { &raw[i * width + off..i * width + off + k] };
        let col = match code {
            "K" => SCol::I64((0..nrows).map(|i| i64::from_be_bytes(at(i, 8).try_into().unwrap())).collect()),
            "J" => SCol::I32((0..nrows).map(|i| i32::from_be_bytes(at(i, 4).try_into().unwrap())).collect()),
            "I" => SCol::I16((0..nrows).map(|i| i16::from_be_bytes(at(i, 2).try_into().unwrap())).collect()),
            "B" => SCol::U8((0..nrows).map(|i| at(i, 1)[0]).collect()),
            "L" => SCol::Bool((0..nrows).map(|i| at(i, 1)[0] == b'T').collect()),
            "E" => SCol::F32((0..nrows).map(|i| f32::from_be_bytes(at(i, 4).try_into().unwrap())).collect()),
            "D" => SCol::F64((0..nrows).map(|i| f64::from_be_bytes(at(i, 8).try_into().unwrap())).collect()),
            _ => {
                let mut v = Vec::with_capacity(nrows);
                for i in 0..nrows {
                    let b = at(i, repeat);
                    let end = b.iter().rposition(|&c| c != b' ' && c != 0).map_or(0, |p| p + 1);
                    v.push(std::str::from_utf8(&b[..end]).map_err(|_| format!("Unsupported: non-ASCII text in {name}"))?.to_string());
                }
                SCol::Text(v, repeat)
            }
        };
        cols.push((name, col));
        off += size * repeat;
    }
    if off != width { return Err("Unsupported: SLITMAP row width mismatch".into()); }
    Ok(cols)
}

pub(crate) fn scol_f64(c: &SCol, i: usize) -> Option<f64> {
    Some(match c { SCol::I64(v) => v[i] as f64, SCol::I32(v) => v[i] as f64, SCol::I16(v) => v[i] as f64, SCol::U8(v) => v[i] as f64,
                   SCol::Bool(v) => v[i] as i32 as f64, SCol::F32(v) => v[i] as f64, SCol::F64(v) => v[i], SCol::Text(..) => return None })
}

/// Python `str(header.get('EXPOSURE', ''))`.
fn exposure_text(h: &Header) -> String {
    match h.get("EXPOSURE") {
        None | Some(Value::Undefined) => String::new(),
        Some(Value::Int(v)) | Some(Value::NpInt(v)) => v.to_string(),
        Some(Value::Float(v)) | Some(Value::NpFloat(v)) => crate::npcompat::py_repr_f64(*v),
        Some(Value::Bool(b)) => if *b { "True".into() } else { "False".into() },
        Some(Value::Str(s)) => s.clone(),
    }
}

/// Python `pathlib.Path(outdir) / name` rendered with `str()` (redundant '.' components and slashes dropped).
fn py_join(outdir: &Path, name: &str) -> String {
    use std::path::Component;
    let mut parts: Vec<String> = Vec::new();
    let mut root = false;
    for c in outdir.components() {
        match c {
            Component::RootDir => root = true,
            Component::CurDir => {}
            other => parts.push(other.as_os_str().to_string_lossy().into_owned()),
        }
    }
    parts.push(name.to_string());
    format!("{}{}", if root { "/" } else { "" }, parts.join("/"))
}

/// `bin_sframe(source, outdir, hex_radius=hex_radius)`: writes `outdir/lvmSFrame-bin-<expnum>.fits` and returns
/// the printed summary line. SLITMAP needs targettype, fibstatus and fiberid; FLUX/IVAR/LSF/SKY must be float32
/// images and MASK uint8 (other image types and scaled data refused).
pub fn bin_sframe(source: &Path, outdir: &Path, hex_radius: i64) -> Result<String, String> {
    if hex_radius < 1 { return Err("ValueError: hex radius must be a positive integer".into()); }
    let hdus = read_hdus_raw(source).map_err(fe)?;
    let ext = |name: &str| hdus.iter().position(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(name)));
    let src_primary = &hdus[0].0;
    let mut primary = primary_header(src_primary);
    let src_name = source.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ev = match src_primary.get("EXPOSURE") {
        None => crate::recipe_ports::HeaderValue::Missing,
        Some(Value::Int(v)) | Some(Value::NpInt(v)) => crate::recipe_ports::HeaderValue::Int(*v),
        Some(Value::Float(v)) | Some(Value::NpFloat(v)) => crate::recipe_ports::HeaderValue::Float(*v),
        Some(Value::Bool(b)) => crate::recipe_ports::HeaderValue::Bool(*b),
        Some(Value::Str(s)) => crate::recipe_ports::HeaderValue::Str(s),
        Some(_) => return Err("Unsupported: EXPOSURE value type".into()),
    };
    let expnum = crate::recipe_ports::exposure_number(&src_name, ev)?;
    let out = py_join(outdir, &format!("lvmSFrame-bin-{expnum}.fits"));
    let et = exposure_text(&primary);
    let et = et.trim_matches(|c: char| c.is_whitespace());
    if !(1..=8).contains(&et.len()) || !et.bytes().all(|b| b.is_ascii_digit()) {
        let n: i64 = expnum.parse().map_err(|_| "Unsupported: non-ASCII exposure digits".to_string())?;
        primary.setitem("EXPOSURE", Value::Int(n)).map_err(fe)?;
    }

    let si = ext("SLITMAP").ok_or("KeyError: \"Extension 'SLITMAP' not found.\"")?;
    let slit = read_slitmap(&hdus[si].0, &hdus[si].1)?;
    let col = |name: &str| slit.iter().find(|(n, _)| n == name).map(|(_, c)| c);
    let nslit = match slit.first() { Some((_, SCol::I64(v))) => v.len(), Some((_, c)) => match c {
        SCol::I32(v) => v.len(), SCol::I16(v) => v.len(), SCol::U8(v) => v.len(), SCol::Bool(v) => v.len(),
        SCol::F32(v) => v.len(), SCol::F64(v) => v.len(), SCol::Text(v, _) => v.len(), SCol::I64(v) => v.len() }, None => 0 };
    let Some(SCol::Text(tt, _)) = col("targettype") else { return Err("Unsupported: SLITMAP targettype column".into()) };
    let source_rows: Vec<usize> = (0..nslit).filter(|&i| tt[i] == "science").collect();
    if source_rows.is_empty() { return Err("ValueError: SLITMAP contains no science rows".into()); }
    let sci_f64 = |name: &str| -> Option<Vec<f64>> { let c = col(name)?; source_rows.iter().map(|&i| scol_f64(c, i)).collect() };
    let xp = sci_f64("xpmm").zip(sci_f64("ypmm"));
    let xy = sci_f64("X").zip(sci_f64("Y"));
    let (grid, aperture_size, coordinates, group, centres) = aperture_layout(
        xp.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())), xy.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())), hex_radius)?;

    // _field_center(primary.header, slit if grid == 'hex' else science)
    let fc_rows: Vec<usize> = if grid == "hex" { (0..nslit).collect() } else { source_rows.clone() };
    let hval = |k: &str| match primary.get(k) {
        Some(Value::Int(v)) | Some(Value::NpInt(v)) => Some(*v as f64),
        Some(Value::Float(v)) | Some(Value::NpFloat(v)) => Some(*v),
        Some(Value::Bool(b)) => Some(*b as i32 as f64),
        _ => None,
    };
    let fcol = |name: &str| -> Result<Vec<f64>, String> {
        let c = col(name).ok_or(format!("KeyError: '{name}'"))?;
        fc_rows.iter().map(|&i| scol_f64(c, i).ok_or(format!("Unsupported: text {name}"))).collect()
    };
    let (binra, bindec) = (hval("BINRA"), hval("BINDEC"));
    let (ra, dec) = match (binra, bindec) {
        (Some(a), Some(b)) if a.is_finite() && b.is_finite() => (a, b),
        _ => {
            let ras = fcol("ra")?; let decs = fcol("dec")?;
            let sci: Vec<bool> = match col("telescope") {
                Some(SCol::Text(t, _)) => fc_rows.iter().map(|&i| t[i].trim().to_lowercase() == "sci").collect(),
                Some(_) => return Err("Unsupported: non-text telescope column".into()),
                None => vec![true; fc_rows.len()],
            };
            crate::local_candidates::_field_center::_field_center(None, None, &ras, &decs, &sci)
                .ok_or("ValueError: No finite science SLITMAP sky positions")?
        }
    };

    let Some(SCol::I64(fibstatus)) = col("fibstatus") else { return Err("Unsupported: SLITMAP fibstatus column".into()) };
    let active: Vec<bool> = source_rows.iter().map(|&i| fibstatus[i] == 0).collect();
    let mut coverage = vec![0i64; centres.len()];
    for (g, &a) in group.iter().zip(&active) { if a { coverage[*g as usize] += 1; } }
    let keep: Vec<usize> = (0..centres.len()).filter(|&c| 2 * coverage[c] >= aperture_size).collect();
    let dropped = centres.len() - keep.len();
    if keep.is_empty() {
        return Err(format!("ValueError: All {dropped} {grid} apertures have less than half their members in service"));
    }

    let mut spectral = vec!["FLUX", "IVAR", "MASK", "LSF"];
    if ext("SKY").is_some() { spectral.push("SKY"); }
    let mut shapes = Vec::new();
    for name in &spectral {
        let i = ext(name).ok_or(format!("KeyError: \"Extension '{name}' not found.\""))?;
        let h = &hdus[i].0;
        let naxis = hint(h, "NAXIS").unwrap_or(0);
        let axes: Vec<i64> = (1..=naxis).map(|k| hint(h, &format!("NAXIS{k}")).unwrap_or(0)).collect();
        shapes.push(axes);
    }
    if shapes[0].len() != 2 || shapes[0][1] as usize != nslit || shapes.iter().any(|s| *s != shapes[0]) {
        return Err("ValueError: Spectral images must have matching shapes and one row per SLITMAP entry".into());
    }
    let ncol = shapes[0][0] as usize;
    let img = |name: &str, bitpix: i64| -> Result<&[u8], String> {
        let (h, d) = &hdus[ext(name).unwrap()];
        if hint(h, "BITPIX") != Some(bitpix) || h.contains("BZERO") || h.contains("BSCALE") || h.contains("BLANK") {
            return Err(format!("Unsupported: {name} image type"));
        }
        Ok(d)
    };
    let (flux, ivar, mask, lsf) = (img("FLUX", -32)?, img("IVAR", -32)?, img("MASK", 8)?, img("LSF", -32)?);
    let sky = if spectral.contains(&"SKY") { Some(img("SKY", -32)?) } else { None };
    let f32at = |d: &[u8], r: usize, c: usize| f32::from_be_bytes(d[(r * ncol + c) * 4..(r * ncol + c) * 4 + 4].try_into().unwrap());

    let nk = keep.len();
    let mut b_flux = vec![0f32; nk * ncol];
    let mut b_ivar = vec![0f32; nk * ncol];
    let mut b_mask = vec![0u8; nk * ncol];
    let mut b_lsf = vec![0f32; nk * ncol];
    let mut b_sky = vec![0f32; if sky.is_some() { nk * ncol } else { 0 }];
    let positions: Vec<&str> = ["ra", "dec", "xpmm", "ypmm", "X", "Y"].into_iter().filter(|n| col(n).is_some()).collect();
    let mut rows: Vec<(usize, Vec<(String, f64)>, i64, i64, String, i64, f64)> = Vec::new(); // centre, means, fiberid, fibstatus, members, ngood, corr
    let Some(fiberid_col) = col("fiberid") else { return Err("KeyError: 'fiberid'".into()) };
    for (k, &aperture) in keep.iter().enumerate() {
        let members: Vec<usize> = (0..group.len()).filter(|&i| group[i] as usize == aperture).collect();
        let good_members: Vec<usize> = members.iter().copied().filter(|&m| active[m]).collect();
        let index: Vec<usize> = good_members.iter().map(|&m| source_rows[m]).collect();
        let correction = aperture_size as f64 / good_members.len() as f64;
        let (cf, cf2) = (correction as f32, (correction * correction) as f32);
        let mut any = false;
        for c in 0..ncol {
            let (mut count, mut var, mut fs, mut ls, mut ss) = (0i64, 0f32, 0f32, 0f32, 0f32);
            for &r in &index {
                let (fv, iv) = (f32at(flux, r, c), f32at(ivar, r, c));
                let g = mask[r * ncol + c] == 0 && fv.is_finite() && iv.is_finite() && iv > 0.0;
                if g { count += 1; }
                var += if g { 1.0f32 / iv } else { 0.0 };
                fs += if g { fv } else { 0.0 };
                ls += if g { f32at(lsf, r, c) } else { 0.0 };
                if let Some(s) = sky { ss += if g { f32at(s, r, c) } else { 0.0 }; }
            }
            let o = k * ncol + c;
            b_flux[o] = fs * cf;
            let den = var * cf2;
            b_ivar[o] = if var > 0.0 { 1.0f32 / den } else { 0.0 };
            b_lsf[o] = if count > 0 { (ls as f64 / count as f64) as f32 } else {
                // np.nanmean(lsf, axis=0): NaN -> 0, f32 sum, float32(float64 / count)
                let (mut tot, mut cnt) = (0f32, 0i64);
                for &r in &index { let v = f32at(lsf, r, c); if v.is_nan() { tot += 0.0; } else { tot += v; cnt += 1; } }
                (tot as f64 / cnt as f64) as f32
            };
            b_mask[o] = (count < good_members.len() as i64) as u8;
            if sky.is_some() { b_sky[o] = ss * cf; }
            if count > 0 { any = true; }
        }
        let centre = members.iter().copied().min_by_key(|&m| {
            let off = [coordinates[m][0] - centres[aperture][0], coordinates[m][1] - centres[aperture][1]];
            if grid == "hex" { hexdist(off[0], off[1]) } else { off[0].abs().max(off[1].abs()) }
        }).unwrap();
        let means = positions.iter().map(|&p| {
            let c = col(p).unwrap();
            let vals: Vec<f64> = good_members.iter().map(|&m| scol_f64(c, source_rows[m]).unwrap()).collect();
            (p.to_string(), crate::npcompat::np_sum(&vals) / vals.len() as f64)
        }).collect();
        let fids: Vec<String> = members.iter().map(|&m| match fiberid_col {
            SCol::Text(v, _) => v[source_rows[m]].clone(),
            c => { let x = scol_f64(c, source_rows[m]).unwrap(); if matches!(c, SCol::F32(_) | SCol::F64(_)) { crate::npcompat::py_repr_f64(x) } else { (x as i64).to_string() } }
        }).collect();
        rows.push((centre, means, k as i64 + 1, if any { 0 } else { 1 }, fids.join(","), good_members.len() as i64, correction));
    }

    // SLITMAP output table
    let mut cols: Vec<(String, OutCol)> = Vec::new();
    for (name, c) in &slit {
        let pick = |_: usize, r: &(usize, Vec<(String, f64)>, i64, i64, String, i64, f64)| source_rows[r.0];
        let mean = |r: &(usize, Vec<(String, f64)>, i64, i64, String, i64, f64)| r.1.iter().find(|(n, _)| n == name).map(|x| x.1);
        let is_pos = positions.contains(&name.as_str());
        let oc = match (name.as_str(), c) {
            ("fiberid", SCol::I64(_)) => OutCol::I64(rows.iter().map(|r| r.2).collect(), None),
            ("fibstatus", SCol::I64(_)) => OutCol::I64(rows.iter().map(|r| r.3).collect(), None),
            ("targettype", SCol::Text(_, w)) => OutCol::TextW(vec!["science".to_string(); rows.len()], *w),
            (_, SCol::Text(v, w)) => OutCol::TextW(rows.iter().map(|r| v[pick(0, r)].clone()).collect(), *w),
            (_, SCol::I64(_)) if is_pos => OutCol::F64(rows.iter().map(|r| mean(r).unwrap()).collect(), None),
            (_, SCol::I32(_) | SCol::I16(_) | SCol::U8(_)) if is_pos => OutCol::F64(rows.iter().map(|r| mean(r).unwrap()).collect(), None),
            (_, SCol::F64(v)) => OutCol::F64(rows.iter().map(|r| mean(r).unwrap_or(v[pick(0, r)])).collect(), None),
            (_, SCol::F32(v)) => OutCol::F32(rows.iter().map(|r| mean(r).map_or(v[pick(0, r)], |m| m as f32)).collect(), None),
            (_, SCol::I64(v)) => OutCol::I64(rows.iter().map(|r| v[pick(0, r)]).collect(), None),
            (_, SCol::I32(v)) => OutCol::I32(rows.iter().map(|r| v[pick(0, r)]).collect(), None),
            (_, SCol::I16(v)) => OutCol::I16(rows.iter().map(|r| v[pick(0, r)]).collect(), None),
            (_, SCol::U8(v)) => OutCol::U8(rows.iter().map(|r| v[pick(0, r)]).collect(), None),
            (_, SCol::Bool(v)) => OutCol::Bool(rows.iter().map(|r| v[pick(0, r)]).collect(), None),
        };
        if matches!(name.as_str(), "fiberid" | "fibstatus") && !matches!(c, SCol::I64(_)) {
            return Err(format!("Unsupported: non-int64 {name} column"));
        }
        cols.push((name.clone(), oc));
    }
    cols.push(("nmember".into(), OutCol::I64(keep.iter().map(|&a| group.iter().filter(|&&g| g as usize == a).count() as i64).collect(), None)));
    cols.push(("members".into(), OutCol::Text(rows.iter().map(|r| r.4.clone()).collect(), None)));
    cols.push(("ngood".into(), OutCol::I64(rows.iter().map(|r| r.5).collect(), None)));
    cols.push(("areacorr".into(), OutCol::F64(rows.iter().map(|r| r.6).collect(), None)));
    let (th, td) = bintable_hdu(&cols, Some("SLITMAP")).map_err(fe)?;

    let set = |h: &mut Header, k: &str, v: Value, c: &str| h.set(k, Some(v), Some(c), None, None).map_err(fe);
    set(&mut primary, "BINNED", Value::Int(aperture_size), "members per complete aperture")?;
    set(&mut primary, "BINSRC", Value::Str(src_name.clone()), "unbinned input frame")?;
    set(&mut primary, "NBIN", Value::Int(nk as i64), "number of written apertures")?;
    set(&mut primary, "BINGRID", Value::Str(grid.into()), "SLITMAP binning geometry")?;
    set(&mut primary, "BINRULE", Value::Str("area-corrected flux; mask bad active members".into()), "full aperture")?;
    set(&mut primary, "BINAREA", Value::Str("flux*BINNED/ngood".into()), "full-aperture flux scaling")?;
    set(&mut primary, "BINMINCV", Value::Float(0.5), "minimum in-service aperture fraction")?;
    set(&mut primary, "NBINDROP", Value::Int(dropped as i64), "apertures dropped below minimum coverage")?;
    set(&mut primary, "BINRA", Value::Float(ra), "original field centre RA [deg]")?;
    set(&mut primary, "BINDEC", Value::Float(dec), "original field centre Dec [deg]")?;

    let be32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_be_bytes()).collect() };
    let hdr = |name: &str| &hdus[ext(name).unwrap()].0;
    let mut bytes = hdu_bytes(&primary, &[]).map_err(fe)?;
    let axes = [ncol, nk];
    bytes.extend(hdu_bytes(&image_header(hdr("FLUX"), -32, &axes, "FLUX")?, &be32(&b_flux)).map_err(fe)?);
    bytes.extend(hdu_bytes(&image_header(hdr("IVAR"), -32, &axes, "IVAR")?, &be32(&b_ivar)).map_err(fe)?);
    bytes.extend(hdu_bytes(&image_header(hdr("MASK"), 8, &axes, "MASK")?, &b_mask).map_err(fe)?);
    let wi = ext("WAVE").ok_or("KeyError: \"Extension 'WAVE' not found.\"")?;
    let (wh, wd) = &hdus[wi];
    let wbitpix = hint(wh, "BITPIX").unwrap_or(8);
    let waxes: Vec<usize> = (1..=hint(wh, "NAXIS").unwrap_or(0)).map(|k| hint(wh, &format!("NAXIS{k}")).unwrap_or(0) as usize).collect();
    bytes.extend(hdu_bytes(&image_header(wh, wbitpix, &waxes, "WAVE")?, wd).map_err(fe)?);
    bytes.extend(hdu_bytes(&image_header(hdr("LSF"), -32, &axes, "LSF")?, &be32(&b_lsf)).map_err(fe)?);
    if sky.is_some() { bytes.extend(hdu_bytes(&image_header(hdr("SKY"), -32, &axes, "SKY")?, &be32(&b_sky)).map_err(fe)?); }
    bytes.extend(hdu_bytes(&th, &td).map_err(fe)?);
    std::fs::create_dir_all(outdir).map_err(|e| format!("OSError: {e}"))?;
    std::fs::write(PathBuf::from(&out), bytes).map_err(|e| format!("OSError: {e}"))?;

    let mut sizes: Vec<i64> = keep.iter().map(|&a| coverage[a]).collect();
    let full = sizes.iter().filter(|&&s| s == aperture_size).count();
    let (mn, mx) = (*sizes.iter().min().unwrap(), *sizes.iter().max().unwrap());
    sizes.sort();
    let n = sizes.len();
    let med = if n % 2 == 1 { sizes[n / 2] as f64 } else { (0.0 + ((-0.0 + sizes[n / 2 - 1] as f64) + sizes[n / 2] as f64)) / 2.0 };
    Ok(format!("{out}: {nk} {grid} apertures ({dropped} dropped; in-service members per aperture: min {mn}, median {}, max {mx}; {full} full)\n", med.trunc() as i64))
}

const CLI_OPT_PARTS: [&str; 2] = ["[-h]", "[--hex-radius RINGS]"];
const CLI_POS_PARTS: [&str; 2] = ["INPUT.fits", "OUTPUT_DIR"];
const CLI_OPTIONS: [&[&str]; 2] = [&["-h", "--help"], &["--hex-radius"]];
const CLI_NARGS: [usize; 2] = [0, 1];
/// The pinned parser's help after the usage line, at 80 terminal columns (`COLUMNS=80`).
const CLI_HELP_BODY: &str = r#"Bin an LVM frame into hexagonal or square apertures using its SLITMAP.

positional arguments:
  INPUT.fits
  OUTPUT_DIR

options:
  -h, --help          show this help message and exit
  --hex-radius RINGS  Rings around each bin centre. Radius 1 gives 7 hex or 9
                      square members. Radius 2 gives 19 hex or 25 square
                      members (default).
"#;

/// `int(s)` as argparse `type=int` applies it; `None`: ValueError.
fn cli_int(s: &str) -> Result<Option<i64>, String> {
    let t = s.trim_matches(crate::py_textio::py_isspace);
    match crate::py_textio::py_int(t) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.starts_with("ValueError") => Ok(None),
        Err(e) => Err(format!("Unsupported: {e}")),
    }
}

/// Result of `lvm-dap-bin-frame`: the outcome (`Exit(code)` or an uncaught exception `Type: message`),
/// stdout and stderr.
pub struct BinFrameCli { pub outcome: crate::info_yaml::Outcome, pub stdout: String, pub stderr: String }

/// `lvmdap._cmdline.bin_frame:main(argv)`, with `sys.argv[0]` basename `prog`.
///
/// Replicated:
/// - the argparse parser (Python 3.12 algorithm via `py_argparse`, help verbatim at 80 columns);
/// - `type=int` for `--hex-radius`, and `parser.error` for a radius < 1;
/// - `bin_sframe` (validated port), with its printed summary line, and `parser.error(str(exc))` for a ValueError;
/// - other exceptions propagate (traceback, status 1), reported as `Type: message`.
/// A FileNotFoundError from opening the source is classified from the I/O error.
pub fn bin_frame_main(prog: &str, argv: &[String]) -> BinFrameCli {
    use crate::info_yaml::Outcome;
    use crate::py_argparse::{CheckErr, ParseErr, Parser};
    let usage = crate::py_argparse::wrap_usage(prog, &CLI_OPT_PARTS, &CLI_POS_PARTS, 78);
    let help = format!("{usage}\n{CLI_HELP_BODY}");
    let rs = |s: &str| crate::pyyaml_dump::py_repr_string(s).unwrap_or_default();
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        if k == 1 {
            for a in args {
                match cli_int(a) {
                    Ok(Some(_)) => {}
                    Ok(None) => return Err(CheckErr::Arg(format!("invalid int value: {}", rs(a)))),
                    Err(e) => return Err(CheckErr::Exc(e)),
                }
            }
        }
        Ok(())
    };
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &CLI_POS_PARTS, options: &CLI_OPTIONS,
                          known: false, nargs: &CLI_NARGS, check: Some(&check), required: &[] };
    let res = |outcome, stdout: String, stderr: String| BinFrameCli { outcome, stdout, stderr };
    let p = match parser.parse_ex(argv) {
        Ok(p) => p,
        Err(ParseErr::Exit((c, o, e))) => return res(Outcome::Exit(c), o, e),
        Err(ParseErr::Exception(e)) => return res(Outcome::Exception(e), String::new(), String::new()),
    };
    let perr = |msg: &str| res(Outcome::Exit(2), String::new(), format!("{usage}{prog}: error: {msg}\n"));
    let hex_radius = match &p.values[1] {
        Some(v) => cli_int(&v[0]).ok().flatten().expect("checked by the parser"),
        None => DEFAULT_HEX_RADIUS,
    };
    if hex_radius < 1 { return perr("--hex-radius must be a positive integer"); }
    let (source, outdir) = (&p.positionals[0], &p.positionals[1]);
    match bin_sframe(Path::new(source), Path::new(outdir), hex_radius) {
        // bin_sframe returns the printed summary line including its newline.
        Ok(line) => res(Outcome::Exit(0), line, String::new()),
        Err(e) => match e.strip_prefix("ValueError: ") {
            Some(msg) => perr(msg),
            None if e.contains("NotFound") || e.contains("code: 2,") => {
                res(Outcome::Exception(format!("FileNotFoundError: {source}")), String::new(), String::new())
            }
            None => res(Outcome::Exception(e), String::new(), String::new()),
        },
    }
}
