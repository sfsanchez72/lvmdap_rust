//! pyFIT3D `common/tools.py` file utilities that rewrite FITS images: `clean_nan` and `create_mask_map`.
//! Paths are plain FITS files (the Rust FITS layer does not write gzip; `.gz` names return Err).

use crate::pyfits::{array_to_fits, get_data_from_fits, HeaderArg, Image, Pixels};
use std::path::Path;

fn plain(p: &Path) -> Result<(), String> {
    if p.to_string_lossy().ends_with(".gz") { Err("gzip FITS output is not supported by the Rust FITS layer".into()) } else { Ok(()) }
}

/// NumPy assignment of a Python float into an integer array: ValueError for NaN, OverflowError for inf or a
/// truncated value outside `[lo, hi)`.
fn int_scalar(v: f64, lo: f64, hi: f64) -> Result<(), String> {
    if v.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    let t = v.trunc();
    if !(t >= lo && t < hi) { return Err("OverflowError: Python integer out of bounds for the array dtype".into()); }
    Ok(())
}

/// `clean_nan(in_file, badval)`: `a[np.isnan(a)] = badval` (a Python float assigned into a float32 array is cast
/// to float32; integer images have no NaN but the scalar is still converted, so NaN or out-of-range values raise) and rewrite `in_file` with its own primary header.
pub fn clean_nan(in_file: &Path, badval: f64, version: &str, now: f64) -> Result<(), String> {
    plain(in_file)?;
    let (img, mut h, _) = get_data_from_fits(in_file, 0).map_err(|e| format!("{e:?}"))?;
    let mut img = img.ok_or("TypeError: primary HDU has no data")?;
    match &mut img.pixels {
        Pixels::F32(v) => { let b = badval as f32; v.iter_mut().filter(|x| x.is_nan()).for_each(|x| *x = b); }
        Pixels::F64(v) => v.iter_mut().filter(|x| x.is_nan()).for_each(|x| *x = badval),
        // integer images: NumPy converts the scalar even for an empty mask (int(badval), then a range check)
        Pixels::U8(_) => int_scalar(badval, 0.0, 256.0)?,
        Pixels::I16(_) => int_scalar(badval, -32768.0, 32768.0)?,
        Pixels::I32(_) => int_scalar(badval, -2147483648.0, 2147483648.0)?,
        Pixels::I64(_) => int_scalar(badval, -9223372036854775808.0, 9223372036854775808.0)?,
    }
    array_to_fits(in_file, &img, false, HeaderArg::Header(&mut h), true, true, version, now).map_err(|e| format!("{e:?}"))
}

/// `create_mask_map(input_file, cut, output_file)`: `(a > cut).astype(int)` (int64), written with the input
/// primary header. NEP 50: the Python float `cut` is cast to float32 for float32 images; integer images compare
/// in float64.
pub fn create_mask_map(input_file: &Path, cut: f64, output_file: &Path, version: &str, now: f64) -> Result<(), String> {
    plain(output_file)?;
    let (img, mut h, _) = get_data_from_fits(input_file, 0).map_err(|e| format!("{e:?}"))?;
    let img = img.ok_or("TypeError: primary HDU has no data")?;
    let out: Vec<i64> = match &img.pixels {
        Pixels::F32(v) => { let c = cut as f32; v.iter().map(|&x| (x > c) as i64).collect() }
        Pixels::F64(v) => v.iter().map(|&x| (x > cut) as i64).collect(),
        Pixels::U8(v) => v.iter().map(|&x| (x as f64 > cut) as i64).collect(),
        Pixels::I16(v) => v.iter().map(|&x| (x as f64 > cut) as i64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| (x as f64 > cut) as i64).collect(),
        Pixels::I64(v) => v.iter().map(|&x| (x as f64 > cut) as i64).collect(),
    };
    let im = Image { shape: img.shape.clone(), pixels: Pixels::I64(out) };
    array_to_fits(output_file, &im, false, HeaderArg::Header(&mut h), true, true, version, now).map_err(|e| format!("{e:?}"))
}

/// `med2df(input_fits, output_fits, x_width, y_width)`: `median_filter(image, size=(y_width, x_width),
/// mode='reflect')` on the primary image (2-D; dtype preserved, since the filter returns input elements), written
/// with `array_to_fits(output, overwrite=True)` and no input header.
pub fn med2df(input_fits: &Path, output_fits: &Path, x_width: usize, y_width: usize, version: &str, now: f64) -> Result<(), String> {
    plain(output_fits)?;
    let (img, _h, _) = get_data_from_fits(input_fits, 0).map_err(|e| format!("{e:?}"))?;
    let img = img.ok_or("TypeError: primary HDU has no data")?;
    if img.shape.len() != 2 {
        return Err("RuntimeError: sequence argument must have length equal to input rank".into());
    }
    let (ny, nx) = (img.shape[0], img.shape[1]);
    let f = |v: Vec<f64>| crate::npcompat::median_filter_2d(&v, ny, nx, y_width, x_width);
    let pixels = match &img.pixels {
        Pixels::F32(v) => Pixels::F32(f(v.iter().map(|&x| x as f64).collect())?.into_iter().map(|x| x as f32).collect()),
        Pixels::F64(v) => Pixels::F64(f(v.clone())?),
        Pixels::U8(v) => Pixels::U8(f(v.iter().map(|&x| x as f64).collect())?.into_iter().map(|x| x as u8).collect()),
        Pixels::I16(v) => Pixels::I16(f(v.iter().map(|&x| x as f64).collect())?.into_iter().map(|x| x as i16).collect()),
        Pixels::I32(v) => Pixels::I32(f(v.iter().map(|&x| x as f64).collect())?.into_iter().map(|x| x as i32).collect()),
        Pixels::I64(_) => return Err("int64 images: NI_RankFilter's double buffer would round values beyond 2^53 (outside domain)".into()),
    };
    let im = Image { shape: img.shape.clone(), pixels };
    array_to_fits(output_fits, &im, false, HeaderArg::None, true, true, version, now).map_err(|e| format!("{e:?}"))
}

/// `read_img_header(input_fits, header_cards, filename)`: the printed line `"{input_fits} " + "{value} "` for each
/// card with `h.get(card) is not None`, then `"\n"`, using the primary header. Values print with Python `str()`
/// (floats as repr, bools as True/False). The caller writes the line to stdout or the file. Keywords are matched
/// like astropy for plain keywords (trimmed, case-insensitive, first occurrence). These return Err:
/// - commentary keywords (COMMENT/HISTORY/blank print a card-list object);
/// - HIERARCH and record-valued (dotted) keywords (not covered by the header layer);
/// - Undefined values, which print an object address.
/// Long-string values continued on CONTINUE cards are joined as astropy 7.2 does (`long_string_value`).
pub fn read_img_header(input_fits: &str, header_cards: &[&str]) -> Result<String, String> {
    let (_d, h, _) = get_data_from_fits(Path::new(input_fits), 0).map_err(|e| format!("{e:?}"))?;
    let mut out = format!("{input_fits} ");
    for card in header_cards {
        let k = card.trim().to_uppercase();
        if k.is_empty() || k == "COMMENT" || k == "HISTORY" || k.starts_with("HIERARCH") || k.contains('.') || k.len() > 8 {
            return Err(format!("keyword {card:?} is outside the replicated lookup domain"));
        }
        if let Some(i) = h.index_of(card) {
            if h.cards.get(i + 1).is_some_and(|c| c.keyword == "CONTINUE") && matches!(&h.cards[i].value, crate::pyfits::Value::Str(s) if s.trim_end().ends_with('&')) {
                out.push_str(&long_string_value(&h, i)?);
                out.push(' ');
                continue;
            }
        }
        if let Some(v) = h.get(card) {
            use crate::pyfits::Value;
            let s = match v {
                Value::Bool(b) => if *b { "True".to_string() } else { "False".to_string() },
                Value::Int(i) | Value::NpInt(i) => i.to_string(),
                Value::Float(x) | Value::NpFloat(x) => crate::npcompat::py_repr_f64(*x),
                // astropy Card.value: str values are rstripped (conf.strip_header_whitespace)
                Value::Str(s) => s.trim_end_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)).to_string(),
                Value::Undefined => return Err("Undefined header value prints an object address (not replicable)".into()),
            };
            out.push_str(&s);
            out.push(' ');
        }
    }
    out.push('\n');
    Ok(out)
}

/// astropy `_strg_comment_RE` match on a stripped value/comment field: an optional quoted string
/// (`'([ -~]+?|''|) *?'(?=$|/| )`, lazy), then spaces and an optional `/ *comment`, then the end.
/// Returns (string content, comment) or None when the field does not match.
fn strg_comment(vc: &str) -> Option<(String, String)> {
    let b = vc.as_bytes();
    let rest_ok = |r: &str| -> Option<String> {
        let t = r.trim_start_matches(' ');
        if t.is_empty() { Some(String::new()) } else if let Some(c) = t.strip_prefix('/') { Some(c.trim_start_matches(' ').to_string()) } else { None }
    };
    if b.first() != Some(&b'\'') {
        return rest_ok(vc).map(|c| (String::new(), c));
    }
    let printable = |k: usize| b[1..k].iter().all(|&c| (b' '..=b'~').contains(&c));
    let try_q = |q: usize| -> Option<(String, String)> {
        if b[q] != b'\'' || !printable(q) { return None; }
        if q + 1 < b.len() && !matches!(b[q + 1], b'/' | b' ') { return None; }
        rest_ok(&vc[q + 1..]).map(|c| (vc[1..q].to_string(), c))
    };
    (2..b.len()).find_map(try_q).or_else(|| if b.len() >= 2 { try_q(1) } else { None })
}

/// astropy 7.2 long-string value of card `i` and its CONTINUE cards. Each subcard's stripped field is matched with
/// `_strg_comment_RE`, the string is rstripped and one trailing `&` dropped, and the pieces are joined (no
/// unescaping yet). Comments are rstripped and joined with spaces. `'{joined}' / {comments}` is then re-parsed:
/// the same lazy string match, `''` -> `'` once, and the `rstrip()` applied on value access.
pub(crate) fn long_string_value(h: &crate::pyfits::Header, i: usize) -> Result<String, String> {
    let unsupported = || "long-string card outside the replicated parse".to_string();
    let first = h.cards[i].raw_image().ok_or_else(unsupported)?;
    let mut fields = vec![first.split_once("= ").ok_or_else(unsupported)?.1.trim().to_string()];
    for c in h.cards[i + 1..].iter().take_while(|c| c.keyword == "CONTINUE") {
        let img = c.raw_image().ok_or_else(unsupported)?;
        fields.push(img.split_once(' ').ok_or_else(unsupported)?.1.trim().to_string());
    }
    let (mut values, mut comments) = (String::new(), vec![]);
    for f in &fields {
        let (v, c) = strg_comment(f).ok_or_else(unsupported)?;
        let mut v = v.trim_end().to_string();
        if v.ends_with('&') { v.pop(); }
        values.push_str(&v);
        if !c.is_empty() { comments.push(c.trim_end().to_string()); }
    }
    let vc = format!("'{values}' / {}", comments.join(" "));
    let (v, _) = strg_comment(&vc).ok_or_else(unsupported)?;
    Ok(v.replace("''", "'").trim_end().to_string())
}

/// Row `index` (Python indexing, negative allowed) of a 2-D float image as f64 values plus whether it is float32.
fn float_row(img: &Image, index: i64) -> Result<(Vec<f64>, bool), String> {
    if img.shape.len() < 2 {
        return Err("2-D image expected".into());
    }
    let (ns, nw) = (img.shape[0] as i64, img.shape[img.shape.len() - 1]);
    if img.shape.len() != 2 {
        return Err("only 2-D images are in the replicated domain".into());
    }
    let r = if index < 0 { index + ns } else { index };
    if r < 0 || r >= ns {
        return Err(format!("IndexError: index {index} is out of bounds for axis 0 with size {ns}"));
    }
    let r = r as usize;
    match &img.pixels {
        Pixels::F32(v) => Ok((v[r * nw..(r + 1) * nw].iter().map(|&x| x as f64).collect(), true)),
        Pixels::F64(v) => Ok((v[r * nw..(r + 1) * nw].to_vec(), false)),
        _ => Err("integer spectra are outside the replicated domain".into()),
    }
}

/// `img2spec_e(input_fits, index_image, output)`: row `index_image` of the image and of `e_{input_fits}` (the prefix
/// is applied to the whole path string, as in Python), the wavelength from `get_wave_from_header(h, wave_axis=1)`,
/// non-finite fluxes filled with 0 and errors with 1e12 (in each array's dtype), `sqrt(|flux|)` in the flux dtype,
/// errors capped at that value (`np.where(e > s, s, e)`), and `output_spectra(wave, [flux, error], output)`.
#[cfg(feature = "openblas64")]
pub fn img2spec_e(input_fits: &str, index_image: i64, output: &Path) -> Result<(), String> {
    let (img, h, _) = get_data_from_fits(Path::new(input_fits), 0).map_err(|e| format!("{e:?}"))?;
    let img = img.ok_or("TypeError: primary HDU has no data")?;
    let (flux, f32_flux) = float_row(&img, index_image)?;
    let (eimg, _, _) = get_data_from_fits(Path::new(&format!("e_{input_fits}")), 0).map_err(|e| format!("{e:?}"))?;
    let (err, f32_err) = float_row(&eimg.ok_or("TypeError: error HDU has no data")?, index_image)?;
    let wave = match crate::pyfits::get_wave_from_header(&h, Some(1)).map_err(|e| format!("{e:?}"))? {
        crate::pyfits::Wave::Int(v) => v.into_iter().map(|x| x as f64).collect::<Vec<f64>>(),
        crate::pyfits::Wave::Float(v) => v,
    };
    let flux: Vec<f64> = flux.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }).collect();
    let sq: Vec<f64> = flux.iter().map(|&x| if f32_flux { (x.abs() as f32).sqrt() as f64 } else { x.abs().sqrt() }).collect();
    let fill = if f32_err { 1e12f32 as f64 } else { 1e12 };
    let err: Vec<f64> = err.into_iter().zip(&sq).map(|(e, &s)| { let e = if e.is_finite() { e } else { fill }; if e > s { s } else { e } }).collect();
    let n = wave.len().min(flux.len()).min(err.len());
    crate::gas_output::output_spectra(&wave[..n], &[&flux[..n], &err[..n]], output).map_err(|e| format!("{e:?}"))
}

/// Mean and median over axis 0 of rows `i0..i1` of a (nw, npix) C-contiguous cube in the cube dtype `T`:
/// `mean(axis=0)` sums from +0.0 sequentially (pairwise via `np_sum` when npix == 1) and divides by the count;
/// `np.median(axis=0)` per column (NaN if any NaN). Results are widened to f64.
fn slice_mean_median<T: crate::npcompat::Real>(c: &[T], npix: usize, i0: usize, i1: usize) -> (Vec<f64>, Vec<f64>) {
    let k = i1.saturating_sub(i0);
    let mut mean = Vec::with_capacity(npix);
    let mut med = Vec::with_capacity(npix);
    for p in 0..npix {
        let col: Vec<T> = (i0..i1).map(|w| c[w * npix + p]).collect();
        let s = if k == 0 { T::NAN } else if npix == 1 { crate::npcompat::np_sum(&col) } else { col.iter().fold(T::ZERO, |a, &b| a + b) };
        mean.push((if k == 0 { T::NAN } else { s / T::from_usize(k) }).to_f64());
        med.push(crate::npcompat::np_median(&col).to_f64());
    }
    (mean, med)
}

/// `get_Ha(input_fits, redshift, output_fits)`: H-alpha flux, continuum and EW maps from three 60 A boxes at
/// (6562, 6462, 6662) * (1 + z). Slice indices are `int((w - CRVAL3) / CDELT3)` (+1 for the end), with the mean and
/// median in the cube dtype times the box width (float64). The maps are computed with non-finite values set to 0,
/// and `NAXIS = 2` with NAXIS3 popped, all on the same header, which each `array_to_fits` call also updates. Outputs
/// go to `output_fits`, `cont.{output_fits}` and `EW.{output_fits}` (prefix on the whole string). A box outside the
/// cube leaves that plane of `np.ndarray` uninitialised (undefined values in Python), so it returns Err.
pub fn get_ha(input_fits: &Path, redshift: f64, output_fits: &str, version: &str, now: f64) -> Result<(), String> {
    let tmp = [6562i64, 6462, 6662];
    let start_w: Vec<f64> = tmp.iter().map(|&t| (t - 30) as f64 * (1.0 + redshift)).collect();
    let end_w: Vec<f64> = tmp.iter().map(|&t| (t + 30) as f64 * (1.0 + redshift)).collect();
    let (img, mut h, _) = get_data_from_fits(input_fits, 0).map_err(|e| format!("{e:?}"))?;
    let img = img.ok_or("TypeError: primary HDU has no data")?;
    crate::pyfits::get_wave_from_header(&h, Some(3)).map_err(|e| format!("{e:?}"))?;
    if img.shape.len() != 3 {
        return Err("ValueError: cube must be 3-D".into());
    }
    let (nw, ny, nx) = (img.shape[0], img.shape[1], img.shape[2]);
    let num = |k: &str| h.get(k).and_then(|v| v.as_f64()).ok_or(format!("KeyError: {k}"));
    let (crval, cdelt) = (num("CRVAL3")?, num("CDELT3")?);
    let toint = |x: f64| -> Result<i64, String> {
        if x.is_nan() { Err("ValueError: cannot convert float NaN to integer".into()) }
        else if x.is_infinite() { Err("OverflowError: cannot convert float infinity to integer".into()) } else { Ok(x.trunc() as i64) }
    };
    let npix = ny * nx;
    let mut map = vec![]; let mut map_med = vec![];
    for i in 0..3 {
        let i_st = toint((start_w[i] - crval) / cdelt)?;
        let i_en = toint((end_w[i] - crval) / cdelt)? + 1;
        if !(i_st > 0 && i_en < nw as i64) {
            return Err(format!("get_Ha: slice {i} out of range leaves np.ndarray memory uninitialised (undefined in Python)"));
        }
        let (a, b) = (i_st as usize, (i_en.max(i_st)) as usize);
        let (mean, med) = match &img.pixels {
            Pixels::F32(v) => slice_mean_median(v, npix, a, b),
            Pixels::F64(v) => slice_mean_median(v, npix, a, b),
            _ => return Err("integer cubes are outside the replicated domain".into()),
        };
        let width = end_w[i] - start_w[i];
        map.push(mean.into_iter().map(|x| x * width).collect::<Vec<f64>>());
        map_med.push(med.into_iter().map(|x| x * width).collect::<Vec<f64>>());
    }
    let cont: Vec<f64> = (0..npix).map(|p| 0.5 * (map_med[1][p] + map_med[2][p])).collect();
    let ha: Vec<f64> = (0..npix).map(|p| map[0][p] - cont[p]).collect();
    let dw = start_w[0] - end_w[0];
    let ew: Vec<f64> = (0..npix).map(|p| ha[p] / (cont[p] / dw)).collect();
    let z = |v: Vec<f64>| -> Vec<f64> { v.into_iter().map(|x| if x.is_finite() { x } else { 0.0 }).collect() };
    let (ha, cont, ew) = (z(ha), z(cont), z(ew));
    h.setitem("NAXIS", crate::pyfits::Value::Int(2)).map_err(|e| format!("{e:?}"))?;
    h.remove("NAXIS3", false).map_err(|e| format!("{e:?}"))?;
    for (name, data) in [(output_fits.to_string(), ha), (format!("cont.{output_fits}"), cont), (format!("EW.{output_fits}"), ew)] {
        plain(Path::new(&name))?;
        let im = Image { shape: vec![ny, nx], pixels: Pixels::F64(data) };
        array_to_fits(Path::new(&name), &im, false, HeaderArg::Header(&mut h), true, true, version, now).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

/// Wavelength selection shared by `get_SN_cube` / `get_SN_rss`, including the pinned precedence quirk:
/// `(wmin is None and wmax is None) or wmin == wmax` -> 5589..5680; a given wmin with wmax None leaves wmax None
/// and `trim_waves` then raises a TypeError (`float <= None`).
fn sn_selection(wave: &[f64], wmin: Option<f64>, wmax: Option<f64>) -> Result<Vec<bool>, String> {
    let (mut lo, mut hi) = (wmin, wmax);
    if (lo.is_none() && hi.is_none()) || lo == hi {
        lo = Some(5589.0);
        hi = Some(5680.0);
    }
    if lo.is_none() {
        lo = Some(wave[0]);
        // `wmax = wave__w[-1] if wmin is None else wmax`: wmin was just set, so wmax is kept
    }
    match (lo, hi) {
        (Some(a), Some(b)) => Ok(crate::pyio::trim_waves(wave, Some((a, b)))),
        _ => Err("TypeError: '<=' not supported between instances of 'numpy.ndarray' and 'NoneType'".into()),
    }
}

/// `scipy.ndimage.median_filter(row, size=k, mode='reflect')` for a 1-D float64 row. For finite data every SciPy
/// 1.17 branch (copy for k = 1, maximum filter for k = 2, `_rank_filter_1d`, `NI_RankFilter`) returns the same order
/// statistic, which is what `median_filter_rows` selects. NaN windows depend on the heap order of `_rank_filter_1d`
/// and are not modelled (Err); k = 0 is SciPy's "rank not within filter footprint size".
fn median_filter_1d_finite(rows: &[f64], ncol: usize, k: usize) -> Result<Vec<f64>, String> {
    if k == 0 {
        return Err("RuntimeError: rank not within filter footprint size".into());
    }
    if rows.iter().any(|x| x.is_nan()) {
        return Err("median_filter over NaN values (SciPy _rank_filter_1d heap order) is not modelled".into());
    }
    Ok(crate::npcompat::median_filter_rows(rows, ncol, k))
}

/// `np.ma` mean and std of one reduction lane (`vals`, `valid`), with `sum` the reduction of `filled(0)` along the
/// axis (pairwise for a contiguous lane, sequential otherwise). mean = dsum * 1. / count; var = sum(filled(0) of
/// (x - mean)**2) / (count - ddof); std = sqrt(var). None means masked.
fn ma_mean_std(vals: &[f64], valid: &[bool], ddof: f64, sum: &dyn Fn(&[f64]) -> f64) -> (Option<f64>, Option<f64>) {
    let cnt = valid.iter().filter(|&&v| v).count();
    if cnt == 0 {
        return (None, None);
    }
    let filled: Vec<f64> = vals.iter().zip(valid).map(|(&x, &v)| if v { x } else { 0.0 }).collect();
    let mean = sum(&filled) * 1.0 / cnt as f64;
    let dan: Vec<f64> = vals.iter().zip(valid).map(|(&x, &v)| if v { let d = x - mean; d * d } else { 0.0 }).collect();
    let c = cnt as f64 - ddof;
    let std = if c <= 0.0 { None } else { Some((sum(&dan) / c).sqrt()) };
    (Some(mean), std)
}

/// `get_SN_rss(org_rss__sw, wave__w, wmin, wmax)` for a (ns, nw) C-order RSS: residual of a running median of
/// size int(nsel / 10), then masked mean (axis 1) and masked std (ddof = 1); masked means become 0 and masked or zero
/// sigmas become 1. Returns (SN, mean, sigma).
pub fn get_sn_rss(rss: &[f64], nw: usize, wave: &[f64], wmin: Option<f64>, wmax: Option<f64>)
                  -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let sel = sn_selection(wave, wmin, wmax)?;
    let idx: Vec<usize> = (0..nw).filter(|&j| sel[j]).collect();
    let m = idx.len();
    let ns = if nw == 0 { 0 } else { rss.len() / nw };
    let sub: Vec<f64> = (0..ns).flat_map(|s| idx.iter().map(move |&j| rss[s * nw + j])).collect();
    let k = m / 10;
    // rss[:, sel] is an F-ordered fancy-index copy; zeros_like and np.ma filled(0) keep that layout, so the axis-1
    // reductions add sequentially from +0.0 when ns > 1 (a single spectrum is also C-contiguous: pairwise)
    let seq = |a: &[f64]| a.iter().fold(0.0, |s, &x| s + x);
    let pair = |a: &[f64]| crate::npcompat::np_sum(a);
    let sum: &dyn Fn(&[f64]) -> f64 = if ns == 1 { &pair } else { &seq };
    let (mut sn, mut mean, mut sig) = (Vec::with_capacity(ns), Vec::with_capacity(ns), Vec::with_capacity(ns));
    for s in 0..ns {
        let row = &sub[s * m..(s + 1) * m];
        let smooth = median_filter_1d_finite(row, m, k)?;
        let res: Vec<f64> = row.iter().zip(&smooth).map(|(a, b)| a - b).collect();
        let vf: Vec<bool> = row.iter().map(|x| x.is_finite()).collect();
        let vr: Vec<bool> = res.iter().map(|x| x.is_finite()).collect();
        let (mf, _) = ma_mean_std(row, &vf, 0.0, sum);
        let (_, sd) = ma_mean_std(&res, &vr, 1.0, sum);
        let mf = mf.unwrap_or(0.0);
        let sd = match sd { Some(v) if v != 0.0 => v, _ => 1.0 };
        mean.push(mf);
        sig.push(sd);
        sn.push(mf / sd);
    }
    Ok((sn, mean, sig))
}

/// `get_SN_cube(org_cube__wyx, wave__w, wmin, wmax)` for a (nw, ny, nx) C-order cube: per-spaxel residual of a running
/// median of size int(nsel / 10), then masked mean / std (ddof = 0) along axis 0. The axis-0 reductions of a C-order
/// cube add the wavelength planes sequentially from +0.0, or pairwise when the cube has a single spaxel.
pub fn get_sn_cube(cube: &[f64], nw: usize, ny: usize, nx: usize, wave: &[f64], wmin: Option<f64>, wmax: Option<f64>)
                   -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let sel = sn_selection(wave, wmin, wmax)?;
    let idx: Vec<usize> = (0..nw).filter(|&j| sel[j]).collect();
    let m = idx.len();
    let npix = ny * nx;
    let k = m / 10;
    let seq = |a: &[f64]| a.iter().fold(0.0, |s, &x| s + x);
    let pair = |a: &[f64]| crate::npcompat::np_sum(a);
    let sum: &dyn Fn(&[f64]) -> f64 = if npix == 1 { &pair } else { &seq };
    let (mut sn, mut mean, mut sig) = (vec![0.0; npix], vec![0.0; npix], vec![0.0; npix]);
    // itertools.product(range(nx), range(ny)) visits every spaxel once; the order does not affect the results
    for p in 0..npix {
        let lane: Vec<f64> = idx.iter().map(|&w| cube[w * npix + p]).collect();
        let smooth = median_filter_1d_finite(&lane, m.max(1), k)?;
        let res: Vec<f64> = lane.iter().zip(&smooth).map(|(a, b)| a - b).collect();
        let vf: Vec<bool> = lane.iter().map(|x| x.is_finite()).collect();
        let vr: Vec<bool> = res.iter().map(|x| x.is_finite()).collect();
        let (mf, _) = ma_mean_std(&lane, &vf, 0.0, sum);
        let (_, sd) = ma_mean_std(&res, &vr, 0.0, sum);
        let mf = mf.unwrap_or(0.0);
        let sd = match sd { Some(v) if v != 0.0 => v, _ => 1.0 };
        mean[p] = mf;
        sig[p] = sd;
        sn[p] = mf / sd;
    }
    Ok((sn, mean, sig))
}
