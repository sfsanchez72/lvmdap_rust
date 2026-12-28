//! `lvmdap/magellanic_star_cleaning.py` helpers ported by Claude (`fiber_adjacency`).
use crate::pyfits::{bintable_columns, read_hdus_raw, Column, Value};

/// scipy `sqeuclidean_distance_double` for 2 or 3 dimensions: `((0 + d0²) + d1²) [+ d2²]`.
fn sqdist(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for k in 0..a.len() { let d = a[k] - b[k]; s += d * d; }
    s
}

/// `np.median` of finite values (as `bin_frame::np_median`): the middle element, or the mean of the two middle ones.
fn np_median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (0.0 + ((-0.0 + s[n / 2 - 1]) + s[n / 2])) / 2.0 }
}

/// Text cells of a SLITMAP `nA` column, compared like astropy's chararray (trailing NULs and whitespace ignored).
fn text_col(h: &crate::pyfits::Header, raw: &[u8], name: &str) -> Result<Option<Vec<String>>, String> {
    let int = |k: &str| match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Ok(*v as usize), _ => Err(format!("Unsupported: {k}")) };
    let (row, nrows, nf) = (int("NAXIS1")?, int("NAXIS2")?, int("TFIELDS")?);
    let mut off = 0usize;
    for k in 1..=nf {
        let ttype = match h.get(&format!("TTYPE{k}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => String::new() };
        let form = match h.get(&format!("TFORM{k}")) { Some(Value::Str(s)) => s.trim().to_string(), _ => return Err("Unsupported: TFORM".into()) };
        let split = form.find(|c: char| c.is_ascii_alphabetic()).ok_or("Unsupported: TFORM")?;
        let repeat: usize = if split == 0 { 1 } else { form[..split].parse().map_err(|_| "Unsupported: TFORM")? };
        let code = form.as_bytes()[split];
        let size = match code { b'L' | b'B' | b'A' => 1, b'I' => 2, b'J' | b'E' => 4, b'K' | b'D' => 8, _ => return Err(format!("Unsupported: TFORM {form}")) };
        if ttype == name {
            if code != b'A' { return Err(format!("Unsupported: {name} is not a string column")); }
            return Ok(Some((0..nrows).map(|r| {
                let cell = &raw[r * row + off..r * row + off + repeat];
                String::from_utf8_lossy(cell).trim_end_matches(|c: char| c == '\0' || c.is_ascii_whitespace()).to_string()
            }).collect()));
        }
        off += repeat * size;
    }
    Ok(None)
}

/// `fiber_adjacency(lvm_file)`: science fibres (`targettype == 'science'`) of the SLITMAP; positions from
/// `xpmm`/`ypmm`, else `gaia_stars.unit_vectors` of `ra`/`dec` or `fib_ra`/`fib_dec`; the pitch is the `np.median` of
/// the cKDTree k=2 neighbour distances (exact distances: brute force with scipy's distance order); neighbours are the
/// points within `pitch * (1 + sqrt(3)) / 2` (`query_ball_point`, squared distance `<= r*r`), excluding the fibre.
/// Returns `(fiberid, sorted neighbour fiberids)` in SLITMAP order (the Python dict of sets).
pub fn fiber_adjacency(lvm_file: &str) -> Result<Vec<(i64, Vec<i64>)>, String> {
    let hdus = read_hdus_raw(std::path::Path::new(lvm_file)).map_err(|e| format!("Unsupported: FITS read: {e:?}"))?;
    let (sh, sraw) = hdus.iter().skip(1).find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case("SLITMAP")))
        .ok_or("KeyError: \"Extension 'SLITMAP' not found.\"")?;
    let cols = bintable_columns(sh, sraw).map_err(|e| format!("Unsupported: SLITMAP columns: {e:?}"))?;
    let tt = text_col(sh, sraw, "targettype")?.ok_or("KeyError: \"Key 'targettype' does not exist.\"")?;
    let science: Vec<bool> = tt.iter().map(|s| s == "science").collect();
    let num = |n: &str| -> Option<Vec<f64>> {
        cols.iter().find(|(c, _)| c == n).map(|(_, c)| match c {
            Column::F64(v) => v.clone(), Column::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Column::I64(v) => v.iter().map(|&x| x as f64).collect(), Column::I32(v) => v.iter().map(|&x| x as f64).collect(),
            Column::I16(v) => v.iter().map(|&x| x as f64).collect(), Column::U8(v) => v.iter().map(|&x| x as f64).collect(),
            Column::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        })
    };
    let pick = |v: &[f64]| -> Vec<f64> { v.iter().zip(&science).filter(|x| *x.1).map(|x| *x.0).collect() };
    let ids: Vec<i64> = match cols.iter().find(|(c, _)| c == "fiberid") {
        Some((_, Column::I64(v))) => v.iter().zip(&science).filter(|x| *x.1).map(|x| *x.0).collect(),
        Some((_, Column::I32(v))) => v.iter().zip(&science).filter(|x| *x.1).map(|x| *x.0 as i64).collect(),
        Some((_, Column::I16(v))) => v.iter().zip(&science).filter(|x| *x.1).map(|x| *x.0 as i64).collect(),
        Some(_) => return Err("Unsupported: non-integer fiberid".into()),
        None => return Err("KeyError: \"Key 'fiberid' does not exist.\"".into()),
    };
    let has = |n: &str| cols.iter().any(|(c, _)| c == n);
    let pos: Vec<Vec<f64>> = if has("xpmm") && has("ypmm") {
        if matches!(cols.iter().find(|(c, _)| c == "xpmm").unwrap().1, Column::F32(_)) != matches!(cols.iter().find(|(c, _)| c == "ypmm").unwrap().1, Column::F32(_)) {
            return Err("Unsupported: mixed xpmm/ypmm precision".into());
        }
        let (x, y) = (pick(&num("xpmm").unwrap()), pick(&num("ypmm").unwrap()));
        x.iter().zip(&y).map(|(a, b)| vec![*a, *b]).collect()
    } else {
        let pair = [("ra", "dec"), ("fib_ra", "fib_dec")].into_iter().find(|(a, b)| has(a) && has(b))
            .ok_or("ValueError: SLITMAP requires focal-plane or sky coordinates for Gaia cleaning")?;
        for n in [pair.0, pair.1] {
            if !matches!(cols.iter().find(|(c, _)| c == n).unwrap().1, Column::F64(_)) { return Err(format!("Unsupported: {n} is not float64")); }
        }
        let (ra, dec) = (pick(&num(pair.0).unwrap()), pick(&num(pair.1).unwrap()));
        let uv = crate::local_candidates::unit_vectors::unit_vectors(&ra, &dec);
        (0..ra.len()).map(|k| uv[3 * k..3 * k + 3].to_vec()).collect()
    };
    let mut sorted = ids.clone(); sorted.sort(); sorted.dedup();
    if ids.len() < 2 || sorted.len() != ids.len() || pos.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
        return Err("ValueError: Invalid science-fiber geometry for Gaia cleaning".into());
    }
    let nearest: Vec<f64> = pos.iter().map(|u| {
        let (mut d1, mut d2) = (f64::INFINITY, f64::INFINITY);
        for v in &pos { let d = sqdist(u, v); if d < d1 { d2 = d1; d1 = d; } else if d < d2 { d2 = d; } }
        d2.sqrt()
    }).collect();
    if nearest.iter().any(|&d| d <= 0.0) { return Err("ValueError: Duplicate science-fiber positions in SLITMAP".into()); }
    let pitch = np_median(&nearest);
    let r = pitch * (1.0 + 3f64.sqrt()) / 2.0;
    let r2 = r * r;
    Ok((0..ids.len()).map(|i| {
        let mut nb: Vec<i64> = (0..ids.len()).filter(|&j| j != i && sqdist(&pos[i], &pos[j]) <= r2).map(|j| ids[j]).collect();
        nb.sort();
        (ids[i], nb)
    }).collect())
}
