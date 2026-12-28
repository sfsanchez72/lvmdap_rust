//! pyFIT3D packed-cube readers (`pyFIT3D/common/tools.py`): `read_SSP`, `read_ELINES`, `read_SFH`,
//! `read_flux_elines` and `read_indices`. Python dicts are ordered `(key, value)` vectors (assigning an existing
//! key keeps its position); planes keep the FITS dtype.
use crate::pyfits::{get_data_from_fits, Header, Image, Pixels, Value};

/// Ordered dict insert/replace.
fn put<K: PartialEq, V>(d: &mut Vec<(K, V)>, k: K, v: V) {
    match d.iter_mut().find(|(key, _)| *key == k) { Some(e) => e.1 = v, None => d.push((k, v)) }
}

fn key_err(k: &str) -> String { format!("KeyError: \"Keyword '{}' not found.\"", k.to_uppercase()) }

fn hstr(h: &Header, k: &str) -> Result<String, String> {
    match h.get(k) {
        Some(Value::Str(s)) => Ok(s.trim_end_matches(' ').to_string()),
        Some(_) => Err(format!("Unsupported: non-string {k}")),
        None => Err(key_err(k)),
    }
}

fn hint(h: &Header, k: &str) -> Result<i64, String> {
    match h.get(k) {
        Some(Value::Int(v)) | Some(Value::NpInt(v)) => Ok(*v),
        Some(_) => Err(format!("Unsupported: non-integer {k}")),
        None => Err(key_err(k)),
    }
}

/// `data[i]` of an (n, ...) array as a plane with the array dtype (negative indices wrap).
pub fn plane(img: &Image, i: i64) -> Result<Pixels, String> {
    let n = img.shape.first().copied().unwrap_or(0) as i64;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n { return Err(format!("IndexError: index {i} is out of bounds for axis 0 with size {n}")); }
    let sz: usize = img.shape[1..].iter().product();
    let r = j as usize * sz..(j as usize + 1) * sz;
    Ok(match &img.pixels {
        Pixels::U8(v) => Pixels::U8(v[r].to_vec()), Pixels::I16(v) => Pixels::I16(v[r].to_vec()), Pixels::I32(v) => Pixels::I32(v[r].to_vec()),
        Pixels::I64(v) => Pixels::I64(v[r].to_vec()), Pixels::F32(v) => Pixels::F32(v[r].to_vec()), Pixels::F64(v) => Pixels::F64(v[r].to_vec()),
    })
}

fn load(path: &std::path::Path) -> Result<(Image, Header), String> {
    let (d, h, _) = get_data_from_fits(path, 0).map_err(|e| format!("{e:?}"))?;
    Ok((d.ok_or("TypeError: 'NoneType' object is not subscriptable")?, h))
}

/// Return value of `read_SSP` / `read_ELINES` / `read_indices`: planes, header, ids, desc and units by name.
pub struct Packed { pub planes: Vec<(String, Pixels)>, pub header: Header, pub ids: Vec<(String, i64)>, pub desc: Vec<(String, String)>,
                    pub units: Vec<(String, String)> }

/// `read_SSP(filename)`.
pub fn read_ssp(path: &std::path::Path) -> Result<Packed, String> {
    let (d, h) = load(path)?;
    let mut p = Packed { planes: vec![], header: h.clone(), ids: vec![], desc: vec![], units: vec![] };
    for (k, i) in [("V", 0), ("cont_seg", 1), ("scale_seg", 2)] { put(&mut p.planes, k.to_string(), plane(&d, i)?); }
    for (k, i) in [("V", 0), ("cont_seg", 1), ("scale_seg", 2)] { put(&mut p.ids, k.to_string(), i); }
    for (k, i) in [("V", 0), ("cont_seg", 1), ("scale_seg", 2)] { put(&mut p.units, k.to_string(), hstr(&h, &format!("UNITS_{i}"))?.trim().to_string()); }
    for (k, i) in [("V", 0), ("cont_seg", 1), ("scale_seg", 2)] { put(&mut p.desc, k.to_string(), hstr(&h, &format!("DESC_{i}"))?.trim().to_string()); }
    for i in 3..hint(&h, "NAXIS3")? {
        let file = hstr(&h, &format!("FILE_{i}"))?;
        let parts: Vec<&str> = file.trim().split('.').collect();
        let third = parts.get(2).ok_or("IndexError: list index out of range")?;
        let s: Vec<&str> = third.split('_').collect();
        let tmp = if s.len() >= 2 { s[1..s.len() - 1].join("_") } else { String::new() };
        put(&mut p.planes, tmp.clone(), plane(&d, i)?);
        put(&mut p.ids, tmp.clone(), i);
        put(&mut p.units, tmp.clone(), hstr(&h, &format!("UNITS_{i}"))?.trim().to_string());
        put(&mut p.desc, tmp, hstr(&h, &format!("DESC_{i}"))?.trim().to_string());
    }
    Ok(p)
}

/// `read_ELINES(filename)`.
pub fn read_elines(path: &std::path::Path) -> Result<Packed, String> {
    let (d, h) = load(path)?;
    let n = hint(&h, "NAXIS3")?;
    let mut p = Packed { planes: vec![], header: h.clone(), ids: vec![("v_Halpha".into(), 0), ("disp_Halpha".into(), 1)], desc: vec![], units: vec![] };
    put(&mut p.planes, "v_Halpha".into(), plane(&d, 0)?);
    put(&mut p.planes, "disp_Halpha".into(), plane(&d, 1)?);
    put(&mut p.units, "v_Halpha".into(), hstr(&h, "UNITS_0")?.trim().to_string());
    put(&mut p.units, "disp_Halpha".into(), hstr(&h, "UNITS_1")?.trim().to_string());
    put(&mut p.desc, "v_Halpha".into(), hstr(&h, "DESC_0")?.trim().to_string());
    put(&mut p.desc, "disp_Halpha".into(), hstr(&h, "DESC_1")?.trim().to_string());
    for i in 2..n {
        let desc = hstr(&h, &format!("DESC_{i}"))?;
        let tmp = desc.trim().split(' ').next().unwrap_or("").to_string();
        put(&mut p.planes, tmp.clone(), plane(&d, i)?);
        put(&mut p.units, tmp.clone(), hstr(&h, &format!("UNITS_{i}"))?.trim().to_string());
        put(&mut p.desc, tmp.clone(), desc.trim().to_string());
        put(&mut p.ids, tmp, i);
    }
    Ok(p)
}

/// `read_indices(filename)`: planes and ids by INDEXi name; `desc` is the last INDEX name (units None).
pub fn read_indices(path: &std::path::Path) -> Result<(Vec<(String, Pixels)>, Header, Vec<(String, i64)>, Option<String>), String> {
    let (d, h) = load(path)?;
    let n = hint(&h, "NAXIS3")?;
    let (mut planes, mut ids, mut desc) = (vec![], vec![], None);
    for i in 0..n {
        let k = hstr(&h, &format!("INDEX{i}"))?;
        put(&mut planes, k.clone(), plane(&d, i)?);
        put(&mut ids, k.clone(), i);
        desc = Some(k);
    }
    Ok((planes, h, ids, desc))
}

/// A `read_flux_elines` wavelength key: header WAVEi floats, or the strings (dtype `<U(max(32, len))`) NumPy makes once a text token
/// from `filename_lines` has been appended.
#[derive(Clone, Debug, PartialEq)]
pub enum WlKey { F(f64), S(String) }

/// NumPy float64 -> str cast (shortest repr, Python spelling).
fn np_float_str(x: f64) -> String { crate::npcompat::py_repr_f64(x) }

/// Result of `read_flux_elines`: per wavelength, per property planes (float64 zeros for absent ones), ids,
/// desc and units (None when UNITi is missing).
pub struct FluxElines { pub flux: Vec<(WlKey, Vec<(String, Vec<f64>)>)>, pub header: Header, pub ids: Vec<(WlKey, Vec<(String, i64)>)>,
                        pub desc: Vec<(WlKey, Vec<(String, Option<String>)>)>, pub units: Vec<(WlKey, Vec<(String, Option<String>)>)> }

fn to_f64(p: &Pixels) -> Vec<f64> {
    match p {
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I64(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::F64(v) => v.clone(),
    }
}

/// `read_flux_elines(filename, filename_lines, cube)`. Returns None for the "missing wavelength information"
/// case. Planes are returned as float64 values (the FITS dtype is float in these products).
pub fn read_flux_elines(path: &std::path::Path, filename_lines: Option<&std::path::Path>, cube: bool) -> Result<Option<FluxElines>, String> {
    let (d, h) = load(path)?;
    let (n, dim_len, rows): (i64, usize, Vec<Vec<f64>>) = if cube {
        let n = hint(&h, "NAXIS3")?;
        let (nx, ny) = (hint(&h, "NAXIS1")? as usize, hint(&h, "NAXIS2")? as usize);
        let rows = (0..d.shape[0] as i64).map(|i| plane(&d, i).map(|p| to_f64(&p))).collect::<Result<Vec<_>, _>>()?;
        (n, ny * nx, rows)
    } else {
        let n = hint(&h, "NAXIS1")?;
        let ns = hint(&h, "NAXIS2")? as usize;
        if d.shape.len() != 2 { return Err("Unsupported: RSS flux_elines must be 2-D".into()); }
        let all = to_f64(&Pixels::clone(&d.pixels));
        let (r, c) = (d.shape[0], d.shape[1]);
        let rows = (0..c).map(|j| (0..r).map(|i| all[i * c + j]).collect()).collect();
        (n, ns, rows)
    };
    // wavelengths: float array, or <U32 strings after the first text append
    let mut wf: Vec<f64> = vec![];
    let mut ws: Option<Vec<String>> = None;
    let push_s = |ws: &mut Option<Vec<String>>, wf: &mut Vec<f64>, s: String| {
        let v = ws.get_or_insert_with(|| wf.iter().map(|&x| np_float_str(x)).collect());
        v.push(s);
    };
    if let Some(fl) = filename_lines {
        let text = std::fs::read_to_string(fl).map_err(|e| format!("FileNotFoundError: {e}"))?;
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        for line in text.split_inclusive('\n') {
            if line.starts_with('#') { continue; }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() > 1 { push_s(&mut ws, &mut wf, toks[0].to_string()); }
            else if let Some(v) = ws.as_mut() { v.push("0".into()); } else { wf.push(0.0); }
        }
    } else if !h.contains("WAVE0") {
        return Ok(None);
    } else {
        for i in 0..n {
            match h.get(&format!("WAVE{i}")) {
                Some(Value::Float(x)) | Some(Value::NpFloat(x)) => match ws.as_mut() { Some(v) => v.push(np_float_str(*x)), None => wf.push(*x) },
                Some(Value::Int(x)) | Some(Value::NpInt(x)) => match ws.as_mut() { Some(v) => v.push(x.to_string()), None => wf.push(*x as f64) },
                Some(Value::Str(s)) => push_s(&mut ws, &mut wf, s.trim_end_matches(' ').to_string()),
                Some(_) => return Err("Unsupported: WAVEi value".into()),
                None => return Err(key_err(&format!("WAVE{i}"))),
            }
        }
    }
    let orig: Vec<WlKey> = match &ws { Some(v) => v.iter().cloned().map(WlKey::S).collect(), None => wf.iter().map(|&x| WlKey::F(x)).collect() };
    let mut names = Vec::new();
    for i in 0..n { names.push(hstr(&h, &format!("NAME{i}"))?); }
    let mut props: Vec<String> = names.iter().map(|s| s.split(' ').next().unwrap_or("").to_string()).collect();
    props.sort();
    props.dedup();
    let mut uniq = orig.clone();
    match &ws {
        Some(_) => { uniq.sort_by(|a, b| match (a, b) { (WlKey::S(x), WlKey::S(y)) => x.cmp(y), _ => std::cmp::Ordering::Equal }); uniq.dedup(); }
        None => {
            uniq.sort_by(|a, b| match (a, b) { (WlKey::F(x), WlKey::F(y)) => x.total_cmp(y), _ => std::cmp::Ordering::Equal });
            uniq.dedup_by(|a, b| matches!((a, b), (WlKey::F(x), WlKey::F(y)) if x == y || (x.is_nan() && y.is_nan())));
            if uniq.iter().any(|k| matches!(k, WlKey::F(x) if x.is_nan() || *x == 0.0 && x.is_sign_negative())) { return Err("Unsupported: NaN or -0.0 wavelength keys".into()); }
        }
    }
    let mut out = FluxElines { flux: vec![], header: h.clone(), ids: vec![], desc: vec![], units: vec![] };
    for l in &uniq {
        out.flux.push((l.clone(), props.iter().map(|p| (p.clone(), vec![0.0; dim_len])).collect()));
        out.units.push((l.clone(), vec![]));
        out.desc.push((l.clone(), vec![]));
        out.ids.push((l.clone(), vec![]));
    }
    for i in 0..n as usize {
        let wl = orig.get(i).ok_or_else(|| format!("IndexError: index {i} is out of bounds for axis 0 with size {}", orig.len()))?.clone();
        let parts: Vec<&str> = names[i].split(' ').collect();
        if parts.len() < 2 { continue; }
        let p = parts[0].to_string();
        let row = rows.get(i).ok_or_else(|| format!("IndexError: index {i} is out of bounds for axis 0 with size {}", rows.len()))?.clone();
        let slot = out.flux.iter().position(|(k, _)| *k == wl).unwrap();
        put(&mut out.flux[slot].1, p.clone(), row);
        put(&mut out.ids[slot].1, p.clone(), i as i64);
        let unit = match h.get(&format!("UNIT{i}")) { None => None, Some(Value::Str(s)) => Some(s.trim_end_matches(' ').to_string()), Some(_) => return Err("Unsupported: non-string UNITi".into()) };
        put(&mut out.units[slot].1, p.clone(), unit);
        put(&mut out.desc[slot].1, p, Some(names[i].clone()));
    }
    Ok(Some(out))
}

/// Python `eval` of the age/metallicity strings `read_SFH` meets: a float literal with an optional sign.
/// Shared float-literal `eval` (see `eval_float`).
pub(crate) fn eval_float_pub(s: &str) -> Result<f64, String> { eval_float(s) }

fn eval_float(s: &str) -> Result<f64, String> {
    let t = s.trim_matches(|c| c == ' ' || c == '\t');
    let body = t.trim_start_matches(['+', '-']);
    let ok = !body.is_empty() && body.contains(['.', 'e', 'E']) && body.chars().all(|c| c.is_ascii_digit() || ".eE+-_".contains(c));
    if !ok { return Err(format!("Unsupported: eval of {t:?}")); }
    crate::dap_models::py_float(t).ok_or_else(|| format!("Unsupported: eval of {t:?}"))
}

/// Python `str.strip(chars)` (character set).
fn strip_set(s: &str, set: &str) -> String { s.trim_matches(|c| set.contains(c)).to_string() }

/// Result of `read_SFH`: model/age/met plane stacks (float64), header, ids/desc/units per group, and
/// models_metainfo = (age-met string pairs, (age indices, met indices) per model, age values, met values).
pub struct Sfh { pub models: Vec<Vec<f64>>, pub age: Vec<Vec<f64>>, pub met: Vec<Vec<f64>>, pub header: Header,
                 pub ids: [Vec<i64>; 3], pub desc: [Vec<Option<String>>; 3], pub units: [Vec<String>; 3],
                 pub age_met_models: Vec<Vec<String>>, pub age_met_index: Vec<(Vec<usize>, Vec<usize>)>, pub age_models: Vec<f64>, pub met_models: Vec<f64> }

/// `read_SFH(filename)`. The reference looks up the literal key `'UNITS_{i}'` (missing f-string), so every unit
/// is 'fraction'.
pub fn read_sfh(path: &std::path::Path) -> Result<Sfh, String> {
    let (d, h) = load(path)?;
    let name = hstr(&h, "OBJECT")?.trim().to_string();
    let n3 = hint(&h, "NAXIS3")?;
    let files: Vec<String> = (0..n3).map(|i| hstr(&h, &format!("FILE_{i}"))).collect::<Result<_, _>>()?;
    let tag = format!("{name}_NORM");
    let n_models = files.iter().filter(|f| f.contains(&tag)).count();
    let field1 = |f: &String| -> Result<String, String> { f.split('_').nth(1).map(str::to_string).ok_or("IndexError: list index out of range".to_string()) };
    let mets: Vec<String> = files.iter().filter(|f| f.contains("NORM_met")).map(field1).collect::<Result<_, _>>()?;
    let ages: Vec<String> = files.iter().filter(|f| f.contains("NORM_age")).map(field1).collect::<Result<_, _>>()?;
    let age_models: Vec<f64> = ages.iter().map(|x| eval_float(x)).collect::<Result<_, _>>()?;
    let met_models: Vec<f64> = mets.iter().map(|x| eval_float(x)).collect::<Result<_, _>>()?;
    let mut amm = Vec::new();
    for i in 0..n3 as usize {
        if files[i].contains(&tag) {
            let desc = hstr(&h, &format!("DESC_{i}"))?;
            let s = strip_set(&strip_set(&desc, "Luminosity Fraction for age-met "), " SSP");
            amm.push(s.split('-').map(str::to_string).collect::<Vec<String>>());
        }
    }
    let mut idx = Vec::new();
    for pair in &amm {
        if pair.len() != 2 {
            return Err(if pair.len() > 2 { "ValueError: too many values to unpack (expected 2)".into() }
                       else { format!("ValueError: not enough values to unpack (expected 2, got {})", pair.len()) });
        }
        let (a, m) = (eval_float(&pair[0])?, eval_float(&pair[1])?);
        idx.push(((0..age_models.len()).filter(|&k| age_models[k] == a).collect(), (0..met_models.len()).filter(|&k| met_models[k] == m).collect()));
    }
    let (nx, ny) = (hint(&h, "NAXIS1")? as usize, hint(&h, "NAXIS2")? as usize);
    let z = vec![0.0; nx * ny];
    let mut s = Sfh { models: vec![z.clone(); n_models], age: vec![z.clone(); age_models.len()], met: vec![z; met_models.len()], header: h.clone(),
                      ids: [vec![], vec![], vec![]], desc: [vec![], vec![], vec![]], units: [vec![], vec![], vec![]],
                      age_met_models: amm, age_met_index: idx, age_models, met_models };
    let (mut j, mut k, mut l) = (0usize, 0usize, 0usize);
    for i in 0..n3 as usize {
        let id = hint(&h, &format!("ID_{i}"))? - 1;
        let val = to_f64(&plane(&d, id)?);
        if val.len() != nx * ny { return Err("Unsupported: plane size differs from NAXIS1*NAXIS2".into()); }
        let desc = match h.get(&format!("DESC_{i}")) { None => None, Some(Value::Str(x)) => Some(x.trim_end_matches(' ').to_string()), Some(_) => return Err("Unsupported: non-string DESC".into()) };
        let file = &files[i];
        let (grp, cnt, stack) = if file.contains(&format!("{name}_NORM_{id}")) { (0, &mut j, &mut s.models) }
                                else if file.contains("NORM_age") { (1, &mut k, &mut s.age) }
                                else if file.contains("NORM_met") { (2, &mut l, &mut s.met) }
                                else { continue };
        let size = stack.len();
        *stack.get_mut(*cnt).ok_or(format!("IndexError: index {} is out of bounds for axis 0 with size {size}", *cnt))? = val;
        s.units[grp].push("fraction".into());
        s.desc[grp].push(desc);
        s.ids[grp].push(i as i64);
        *cnt += 1;
    }
    Ok(s)
}
