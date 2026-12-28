//! Exact translations of the emission-line list handling and the general wavelength mask:
//! `read_tab_EL` (`dap_tools.py:2396`), `find_closest_indices` (`:6353`), `find_closest_indices_different`
//! (`:6377`), `cluster_emission_lines` (`:9526`), `select_pm_strong_clusters` (`dap_core.py:6603`) and
//! `load_general_wavelength_mask` (`dap_core.py:2785`).
use std::error::Error;
use std::fs;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Python text-mode reading (universal newlines): `\r\n` and `\r` become `\n`; lines keep their `\n`.
pub fn py_text_lines(path: &str) -> Result<Vec<String>> {
    let raw = fs::read(path).map_err(|e| format!("FileNotFoundError: [Errno 2] No such file or directory: '{path}' ({e})"))?;
    let text = String::from_utf8(raw).map_err(|_| format!("UnicodeDecodeError in {path}"))?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if ch == '\n' {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Python `float(s)` for the tokens these readers see (strip, optional sign, decimal/exponent, inf/nan).
pub fn py_float(s: &str) -> Result<f64> {
    let t = s.trim();
    let low = t.to_ascii_lowercase();
    let body = low.trim_start_matches(['+', '-']);
    let ok_special = matches!(body, "inf" | "infinity" | "nan");
    if !ok_special && (t.is_empty() || t.contains('_') || !t.chars().all(|c| c.is_ascii_digit() || "+-.eE".contains(c))) {
        return Err(format!("ValueError: could not convert string to float: '{s}'").into());
    }
    t.parse::<f64>().map_err(|_| format!("ValueError: could not convert string to float: '{s}'").into())
}

/// One row of the emission-line table (`Table(names=('id','wl'), dtype=('U64','f4'))` plus later columns).
#[derive(Clone, Debug, PartialEq)]
pub struct ElRow {
    pub id: String,
    pub wl: f32,
    pub blended: i64,
    pub lsf: f32,
}

/// `read_tab_EL(el_file)`: each line, `\n` removed, split on runs of spaces; `id = a[1]`, `wl = a[0]` converted
/// string -> float64 -> float32 (astropy/NumPy path, verified empirically). astropy widens the `U64` id column
/// when a longer id is inserted (no truncation), so the id width is `max(64, longest id)`: see `el_id_width`.
pub fn read_tab_el(path: &str) -> Result<Vec<ElRow>> {
    let mut rows = Vec::new();
    for line in py_text_lines(path)? {
        let line = line.replace('\n', "");
        let a: Vec<&str> = split_spaces(&line);
        if a.len() < 2 {
            return Err("IndexError: list index out of range".into());
        }
        let id: String = a[1].to_string();
        let wl = py_float(a[0]).map_err(|_| format!(
            "ValueError: Unable to insert row because of exception in column 'wl':\ncould not convert string to float: '{}'", a[0]))? as f32;
        rows.push(ElRow { id, wl, blended: 0, lsf: 0.0 });
    }
    Ok(rows)
}

/// NumPy `<U{n}` width of the id column after `read_tab_EL` (and of any row subset of it).
pub fn el_id_width(rows: &[ElRow]) -> usize {
    rows.iter().map(|r| r.id.chars().count()).max().unwrap_or(0).max(64)
}

/// `re.split(' +', s)`: split on runs of the space character only, keeping empty leading/trailing fields.
fn split_spaces(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b' ' {
            let mut j = i;
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
            out.push(&s[start..i]);
            start = j;
            i = j;
        } else {
            i += 1;
        }
    }
    out.push(&s[start..]);
    out
}

/// `find_closest_indices(array, target)` with a float64 array and a float32 target (promoted to float64).
pub fn find_closest_indices(array: &[f64], target: f64) -> Vec<usize> {
    let diff: Vec<f64> = array.iter().map(|&a| (a - target).abs()).collect();
    let m = np_min(&diff);
    (0..diff.len()).filter(|&i| diff[i] == m).collect()
}

/// `np.min`: NaN propagates.
fn np_min(v: &[f64]) -> f64 {
    let mut m = v[0];
    for &x in &v[1..] {
        if x.is_nan() || m.is_nan() {
            return f64::NAN;
        }
        if x < m {
            m = x;
        }
    }
    m
}

/// `find_closest_indices_different(array, target)` on a float32 array with a float32 target.
pub fn find_closest_indices_different(array: &[f32], target: f32) -> Vec<usize> {
    let idx: Vec<usize> = (0..array.len()).filter(|&i| array[i] != target).collect();
    if idx.is_empty() {
        return vec![];
    }
    let diff: Vec<f32> = idx.iter().map(|&i| (array[i] - target).abs()).collect();
    let mut m = diff[0];
    for &x in &diff[1..] {
        if x.is_nan() || m.is_nan() {
            m = f32::NAN;
            break;
        }
        if x < m {
            m = x;
        }
    }
    idx.iter().zip(&diff).filter(|(_, &d)| d == m).map(|(&i, _)| i).collect()
}

/// The dap.py loop that adds `blended` and `lsf` to the long line list.
pub fn tag_lines(tab: &mut [ElRow], wl: &[f64], lsf_mean: &[f32], sigma_gas: f64) -> Result<()> {
    let wls: Vec<f32> = tab.iter().map(|r| r.wl).collect();
    for k in 0..tab.len() {
        let wl_el = wls[k];
        let i = find_closest_indices(wl, wl_el as f64);
        let i0 = *i.first().ok_or("IndexError: index 0 is out of bounds for axis 0 with size 0")?;
        let lsf_now = lsf_mean[i0];
        let near = find_closest_indices_different(&wls, wl_el);
        let j = *near.first().ok_or("IndexError: index 0 is out of bounds for axis 0 with size 0")?;
        let dist_abs = (wl_el - wls[j]).abs();
        // float32 compared with a Python float: the scalar is cast to float32 (NEP 50)
        tab[k].blended = if dist_abs < (4.0 * sigma_gas) as f32 { 1 } else { 0 };
        tab[k].lsf = lsf_now;
    }
    Ok(())
}

/// `cluster_emission_lines(tab_el, max_cluster_span, max_adjacent_distance)`; returns the cluster tables
/// (rows in wavelength order) and the cluster id of each original row. Repeated wavelengths follow NumPy 2.3.5's
/// AVX2 argsort tie order (`np_argsort`, D8; D4 resolved).
pub fn cluster_emission_lines(tab: &[ElRow], max_span: f64, max_adj: f64) -> Result<(Vec<Vec<ElRow>>, Vec<i64>)> {
    let n = tab.len();
    if n == 0 {
        return Ok((vec![], vec![]));
    }
    let wl: Vec<f64> = tab.iter().map(|r| r.wl as f64).collect();
    // order = np.argsort(np.asarray(tab_el['wl'], dtype=float)) (default kind, float64): AVX2 tie order (D8)
    let order: Vec<usize> = crate::np_argsort::np_argsort_f64(&wl);
    let ws: Vec<f64> = order.iter().map(|&i| wl[i]).collect();
    let mut cid = vec![0i64; n];
    let mut cluster = 0i64;
    let mut start = ws[0];
    for i in 1..n {
        if ws[i] - start > max_span || ws[i] - ws[i - 1] > max_adj {
            cluster += 1;
            start = ws[i];
        }
        cid[i] = cluster;
    }
    let clusters = (0..=cluster)
        .map(|k| (0..n).filter(|&i| cid[i] == k).map(|i| tab[order[i]].clone()).collect())
        .collect();
    let mut ids = vec![0i64; n];
    for (s, &o) in order.iter().enumerate() {
        ids[o] = cid[s];
    }
    Ok((clusters, ids))
}

/// `select_pm_strong_clusters(tab_el, tab_el_strong, max_cluster_span, max_adjacent_distance)`.
pub fn select_pm_strong_clusters(tab: &[ElRow], strong: &[ElRow], max_span: f64, max_adj: f64) -> Result<Vec<Vec<ElRow>>> {
    if strong.is_empty() {
        return Err("ValueError: PM strong emission-line list is empty".into());
    }
    let all: Vec<f64> = tab.iter().map(|r| r.wl as f64).collect();
    let mut selected = vec![false; tab.len()];
    let mut unmatched = Vec::new();
    for w in strong.iter().map(|r| r.wl as f64) {
        if all.is_empty() {
            unmatched.push(w);
            continue;
        }
        // np.argmin: first minimum, NaN wins
        let d: Vec<f64> = all.iter().map(|&a| (a - w).abs()).collect();
        let mut j = 0;
        for i in 1..d.len() {
            if d[j].is_nan() {
                break;
            }
            if d[i].is_nan() || d[i] < d[j] {
                j = i;
            }
        }
        if (all[j] - w).abs() > 0.05 {
            unmatched.push(w);
        } else {
            selected[j] = true;
        }
    }
    if !unmatched.is_empty() {
        let s: Vec<String> = unmatched.iter().map(|w| format!("{w:.3}")).collect();
        return Err(format!("ValueError: PM strong lines missing from long line list: {}", s.join(", ")).into());
    }
    let sub: Vec<ElRow> = tab.iter().zip(&selected).filter(|(_, &s)| s).map(|(r, _)| r.clone()).collect();
    Ok(cluster_emission_lines(&sub, max_span, max_adj)?.0)
}

fn active(p: &Option<String>) -> bool {
    p.as_ref().map(|s| !matches!(s.trim().to_lowercase().as_str(), "" | "none")).unwrap_or(false)
}

/// `load_general_wavelength_mask(wl, mask_file, sky_lines_file, sky_half_width, sky_lsf, sky_lsf_factor)`.
pub fn load_general_wavelength_mask(wave: &[f64], mask_file: &Option<String>, sky_lines_file: &Option<String>,
                                    sky_half_width: Option<f64>, sky_lsf: Option<&[f64]>, sky_lsf_factor: f64)
    -> Result<Vec<bool>> {
    let mut ex = vec![false; wave.len()];
    if active(mask_file) {
        let f = mask_file.as_ref().unwrap();
        for (ln, raw) in py_text_lines(f)?.iter().enumerate() {
            let values: Vec<&str> = raw.split('#').next().unwrap().split_whitespace().collect();
            if values.is_empty() {
                continue;
            }
            if values.len() != 2 {
                return Err(format!("ValueError: {f}:{}: expected two wavelength bounds", ln + 1).into());
            }
            let (low, high) = (py_float(values[0])?, py_float(values[1])?);
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err(format!("ValueError: {f}:{}: invalid wavelength bounds", ln + 1).into());
            }
            for (e, &w) in ex.iter_mut().zip(wave) {
                *e |= w >= low && w <= high;
            }
        }
    }
    if let Some(l) = sky_lsf {
        if l.len() != wave.len() {
            return Err("ValueError: sky_lsf must match wavelength shape".into());
        }
        if !sky_lsf_factor.is_finite() || sky_lsf_factor <= 0.0 {
            return Err("ValueError: sky_lsf_factor must be positive and finite".into());
        }
    }
    if active(sky_lines_file) {
        let f = sky_lines_file.as_ref().unwrap();
        let mut edges: Vec<f64> = Vec::new();
        let half = match sky_half_width {
            None => {
                if wave.len() < 2 || !wave.windows(2).all(|w| w[1] - w[0] > 0.0) {
                    return Err("ValueError: Sky-line masking requires increasing wavelengths".into());
                }
                let n = wave.len();
                edges.push(wave[0] - (wave[1] - wave[0]) / 2.0);
                for i in 1..n {
                    edges.push((wave[i] + wave[i - 1]) / 2.0);
                }
                edges.push(wave[n - 1] + (wave[n - 1] - wave[n - 2]) / 2.0);
                None
            }
            Some(h) => {
                if !h.is_finite() || h <= 0.0 {
                    return Err("ValueError: sky_mask_half_width must be positive Angstrom".into());
                }
                Some(h)
            }
        };
        for (ln, raw) in py_text_lines(f)?.iter().enumerate() {
            let values: Vec<&str> = raw.split('#').next().unwrap().split_whitespace().collect();
            if values.is_empty() {
                continue;
            }
            let center = py_float(values[0]).map_err(|_| format!("ValueError: {f}:{}: invalid sky wavelength", ln + 1))?;
            if !center.is_finite() {
                return Err(format!("ValueError: {f}:{}: invalid sky wavelength", ln + 1).into());
            }
            match (half, sky_lsf) {
                (None, Some(l)) => {
                    for i in 0..wave.len() {
                        ex[i] |= l[i].is_finite() && l[i] > 0.0 && (wave[i] - center).abs() <= sky_lsf_factor * l[i];
                    }
                }
                (None, None) => {
                    // int(np.searchsorted(edges, center, side='right') - 1)
                    let idx = edges.partition_point(|&e| e <= center) as i64 - 1;
                    if idx >= 0 && (idx as usize) < wave.len() {
                        ex[idx as usize] = true;
                    }
                }
                (Some(h), _) => {
                    for i in 0..wave.len() {
                        ex[i] |= (wave[i] - center).abs() <= h;
                    }
                }
            }
        }
    }
    Ok(ex)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nan_wavelengths_give_no_index() {
        assert!(find_closest_indices(&[1.0, f64::NAN], 1.0).is_empty());
        assert!(find_closest_indices_different(&[1.0, f32::NAN, 2.0], 1.0).is_empty());
    }
    #[test]
    fn re_split_spaces() {
        assert_eq!(split_spaces("3686.83    HI          "), vec!["3686.83", "HI", ""]);
        assert_eq!(split_spaces(" a b"), vec!["", "a", "b"]);
    }
}
