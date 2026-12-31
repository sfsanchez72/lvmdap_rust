//! Milky Way model of the nearest pointing (owner decision of 31 Dec 2026, Rust 3.2.4; no Python counterpart).
//!
//! When a Local Volume frame has galaxy apertures and no background aperture, `lvm-dap-clean-st-mw` 2.1.6 stops
//! ("No MW background fibers outside the detected galaxy region"). With the YAML key `mw_donor_table` set, 3.2.4
//! takes instead the BEST line means of the nearest Milky Way pointing and uses them as the MW measurements of every
//! aperture. The table is an index of the 2.1.6 binned `avg_` DAP files built by the the Slurm controller scheduler
//! (`build_mw_donor_table.py`): `expnum`, `ra`, `dec`, `mwrule`, `mwresult`, `file` (relative to the header card
//! `ROOT`, or to the YAML key `mw_donor_root`). The line means are read from the `AVG_PARAM_STATS` rows of source
//! `BEST` (`flux_<line>_best`, `vel_<line>_best`, `disp_<line>_best`: mean, and the error of the flux mean).

use crate::dap_models::{Tab, TabCol};
use crate::pt_tables::{read_bintable, GCol, GTable};
use crate::pyfits::{read_hdus_raw, Value};
use std::path::{Path, PathBuf};

/// The chosen pointing: exposure, distance (deg), MW rule, its avg_ file and the lines (name, flux, vel, disp,
/// e_flux).
#[derive(Clone, Debug)]
pub struct Donor { pub expnum: i64, pub distance_deg: f64, pub mwrule: String, pub file: PathBuf, pub lines: Vec<(String, f64, f64, f64, f64)> }

fn col_f(c: &GCol) -> Vec<f64> {
    match c {
        GCol::Int(v, _) => v.iter().map(|&x| x as f64).collect(), GCol::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        GCol::F32(v, _) => v.iter().map(|&x| x as f64).collect(), GCol::F64(v, _) => v.clone(), GCol::Str(v, _) => vec![f64::NAN; v.len()],
    }
}
fn col_s(c: &GCol) -> Vec<String> { (0..c.len()).map(|i| match c { GCol::Str(v, _) => v[i].trim().to_string(), o => o.elem_str(i) }).collect() }
fn get<'a>(t: &'a GTable, n: &str) -> Option<&'a GCol> { t.iter().find(|(k, _)| k == n).map(|(_, c)| c) }

/// Great-circle distance in degrees (haversine).
pub fn separation_deg(ra1: f64, dec1: f64, ra2: f64, dec2: f64) -> f64 {
    let (r1, d1, r2, d2) = (ra1.to_radians(), dec1.to_radians(), ra2.to_radians(), dec2.to_radians());
    let a = ((d2 - d1) / 2.0).sin().powi(2) + d1.cos() * d2.cos() * ((r2 - r1) / 2.0).sin().powi(2);
    2.0 * a.sqrt().min(1.0).asin().to_degrees()
}

/// The BEST line means of an avg_ DAP file: (line, flux, vel, disp, e_flux) with finite values and positive
/// dispersion.
pub fn avg_best_lines(file: &Path) -> Result<Vec<(String, f64, f64, f64, f64)>, String> {
    let hdus = read_hdus_raw(file).map_err(|e| format!("MW donor {}: {e:?}", file.display()))?;
    let (h, raw) = hdus.iter().find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == "AVG_PARAM_STATS"))
        .ok_or_else(|| format!("MW donor {} has no AVG_PARAM_STATS", file.display()))?;
    let t = read_bintable(h, raw, "AVG_PARAM_STATS")?;
    let src = col_s(get(&t, "source").ok_or("AVG_PARAM_STATS: no source column")?);
    let par = col_s(get(&t, "parameter").ok_or("AVG_PARAM_STATS: no parameter column")?);
    let mean = col_f(get(&t, "mean").ok_or("AVG_PARAM_STATS: no mean column")?);
    let err = col_f(get(&t, "error").ok_or("AVG_PARAM_STATS: no error column")?);
    let mut vals: std::collections::HashMap<(String, String), (f64, f64)> = std::collections::HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for i in 0..par.len() {
        if src[i] != "BEST" { continue; }
        let Some(stem) = par[i].strip_suffix("_best") else { continue };
        for q in ["flux", "vel", "disp"] {
            if let Some(line) = stem.strip_prefix(&format!("{q}_")) {
                if q == "flux" && !order.iter().any(|l| l == line) { order.push(line.to_string()); }
                vals.insert((q.to_string(), line.to_string()), (mean[i], err[i]));
            }
        }
    }
    let mut lines = Vec::new();
    for line in order {
        let g = |q: &str| vals.get(&(q.to_string(), line.clone())).copied().unwrap_or((f64::NAN, f64::NAN));
        let ((f, e), (v, _), (s, _)) = (g("flux"), g("vel"), g("disp"));
        if f.is_finite() && v.is_finite() && s.is_finite() && s > 0.0 { lines.push((line, f, v, s, e)); }
    }
    Ok(lines)
}

/// The nearest pointing of the index `path` other than exposure `expnum`, with `mwrule` in `rules` and a finite
/// positive BEST Hα flux in its avg_ file (up to the 10 nearest are tried). `root` overrides the header `ROOT`.
pub fn nearest(path: &Path, root: Option<&str>, ra: f64, dec: f64, expnum: Option<i64>, rules: &[String]) -> Result<Donor, String> {
    if !(ra.is_finite() && dec.is_finite()) { return Err("MW donor: the frame has no finite pointing centre".into()); }
    let hdus = read_hdus_raw(path).map_err(|e| format!("MW donor table {}: {e:?}", path.display()))?;
    let (h, raw) = hdus.get(1).ok_or_else(|| format!("MW donor table {} has no table extension", path.display()))?;
    let root = match root { Some(r) => r.to_string(), None => match h.get("ROOT") { Some(Value::Str(s)) => s.trim_end().to_string(), _ => return Err(format!("MW donor table {} has no ROOT card", path.display())) } };
    let t = read_bintable(h, raw, "MW donor table")?;
    let exp = col_f(get(&t, "expnum").ok_or("MW donor table: no expnum column")?);
    let tra = col_f(get(&t, "ra").ok_or("MW donor table: no ra column")?);
    let tdec = col_f(get(&t, "dec").ok_or("MW donor table: no dec column")?);
    let rule = col_s(get(&t, "mwrule").ok_or("MW donor table: no mwrule column")?);
    let file = col_s(get(&t, "file").ok_or("MW donor table: no file column")?);
    let mut cand: Vec<(f64, usize)> = (0..exp.len())
        .filter(|&i| Some(exp[i] as i64) != expnum && rules.iter().any(|r| *r == rule[i]) && tra[i].is_finite() && tdec[i].is_finite())
        .map(|i| (separation_deg(ra, dec, tra[i], tdec[i]), i)).collect();
    cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut tried = Vec::new();
    for &(d, i) in cand.iter().take(10) {
        let f = Path::new(&root).join(&file[i]);
        match avg_best_lines(&f) {
            Ok(lines) if lines.iter().any(|l| l.0 == "Halpha_6562.85" && l.1 > 0.0) =>
                return Ok(Donor { expnum: exp[i] as i64, distance_deg: d, mwrule: rule[i].clone(), file: f, lines }),
            Ok(_) => tried.push(format!("{:08}: no positive Halpha", exp[i] as i64)),
            Err(e) => tried.push(e),
        }
    }
    Err(format!("MW donor table {}: no usable pointing among the 10 nearest (rules {:?}): {}", path.display(), rules, tried.join("; ")))
}

/// The donor lines as BEST measurements of component `component` for `nrow` apertures (the same values in every
/// row), in the column layout `mw_line_groups::subtract_line_groups` reads.
pub fn donor_tab(donor: &Donor, component: i64, nrow: usize) -> Tab {
    let sfx = format!("_best_C{component:02}");
    let mut names = Vec::new();
    let mut cols = Vec::new();
    for (line, f, v, s, e) in &donor.lines {
        for (p, x) in [("flux", f), ("vel", v), ("disp", s), ("e_flux", e)] {
            names.push(format!("{p}_{line}{sfx}"));
            cols.push(TabCol::Num(vec![*x; nrow], None));
        }
    }
    Tab { names, cols, len: nrow }
}

/// The frame centre from the primary header (POSCIRA, POSCIDE).
pub fn header_centre(h: &crate::pyfits::Header) -> (f64, f64) {
    let num = |k: &str| match h.get(k) { Some(Value::Int(i)) => *i as f64, Some(Value::Float(f) | Value::NpFloat(f)) => *f, _ => f64::NAN };
    (num("POSCIRA"), num("POSCIDE"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separation() {
        assert!((separation_deg(10.0, 0.0, 11.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((separation_deg(0.0, 89.0, 180.0, 89.0) - 2.0).abs() < 1e-9);
        assert!((separation_deg(359.5, 0.0, 0.5, 0.0) - 1.0).abs() < 1e-9);
    }
    #[test]
    fn tab_layout() {
        let d = Donor { expnum: 1, distance_deg: 0.5, mwrule: "gaia".into(), file: PathBuf::new(), lines: vec![("Halpha_6562.85".into(), 10.0, -12.0, 0.7, 1.0)] };
        let t = donor_tab(&d, 2, 3);
        assert_eq!(t.names, ["flux_Halpha_6562.85_best_C02", "vel_Halpha_6562.85_best_C02", "disp_Halpha_6562.85_best_C02", "e_flux_Halpha_6562.85_best_C02"]);
        assert_eq!(t.len, 3);
    }
}
