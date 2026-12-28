//! `lvmdap.dap_tools.get_DAP_tab(tab_PT, tab_RSP, tab_COEFFS, tab_PE, tab_NPE_B, tab_NPE_R, tab_NPE_I, tab_KEL,
//! kel_ext, verbose)`: the joined per-fibre DAP table of the legacy (v1.x) products.
//!
//! Replicated:
//! - The column renames of RSP, PE, KEL (when `kel_ext == 1`) and COEFFS, in order, with astropy's
//!   `rename_column` KeyErrors.
//! - Left joins on `id` (`crate::read_dap::join_left`, the verified astropy emulation). The PE and KEL pivots run
//!   over `np.unique(wl)` with `wl > 0`, and the COEFFS pivot over `np.unique(id_rsp)`. Suffixes are
//!   `f'{col}_{value}'` with `str(np.float64)` / `str(np.int64)`.
//! - A missing pivot (no positive `wl`, no coefficients) is the reference UnboundLocalError.
//! - `verbose` prints the column lists through `list_columns` (`crate::dap_tools_rsp::list_columns`).
//! - Refused: a non-text `model` column, and float32 or text `wl` / `id_rsp` values (absent from DAP products).
//!
//! Also `read_DAP_file_v120` ([`read_dap_file_v120`]): the same body on the tables of a DAP 1.2 product, plus the
//! optional ELINES_SIGMA_CHI join.

use crate::pt_tables::GCol;
use crate::read_dap::{col, filter_rows, join_left, rename, ACol, ATable};

fn unbound(name: &str) -> String {
    format!("UnboundLocalError: cannot access local variable '{name}' where it is not associated with a value")
}

/// `tab[names]` (astropy KeyError for a missing column).
fn select(t: &ATable, names: &[&str]) -> Result<ATable, String> {
    names.iter().map(|n| Ok((n.to_string(), col(t, n)?.clone()))).collect()
}

fn list(t: &ATable, cols: i64) -> Result<String, String> {
    let names: Vec<String> = t.iter().map(|c| c.0.clone()).collect();
    crate::dap_tools_rsp::list_columns(&names, cols, true, 2)
}

/// Sorted unique values of `np.unique` for float64 (one NaN, last) as (value, `str(value)`).
fn unique_f64(v: &[f64]) -> Vec<f64> {
    let mut u: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    u.sort_by(|a, b| a.partial_cmp(b).unwrap());
    u.dedup_by(|a, b| a == b);
    if v.iter().any(|x| x.is_nan()) { u.push(f64::NAN); }
    u
}

/// One pivot: for each key value, the rows with that value, the `cols` selection, the non-id columns suffixed,
/// left-joined in turn.
fn pivot(tab: &ATable, key: &str, cols: &[&str], values: &[(f64, String)], keyvals: &dyn Fn(usize) -> f64,
         unbound_name: &str) -> Result<ATable, String> {
    let n = tab.first().map_or(0, |c| c.1.len());
    let mut ord: Option<ATable> = None;
    for (v, s) in values {
        let keep: Vec<bool> = (0..n).map(|i| keyvals(i) == *v).collect();
        let now = filter_rows(tab, &keep);
        let mut tmp = select(&now, cols)?;
        for c in cols.iter().filter(|c| **c != "id") { rename(&mut tmp, c, &format!("{c}_{s}"))?; }
        ord = Some(match ord { None => tmp, Some(o) => join_left(&o, &tmp, "id")? });
    }
    let _ = key;
    ord.ok_or_else(|| unbound(unbound_name))
}

pub(crate) fn rename_rsp(tab_rsp: &ATable) -> Result<ATable, String> {
    let mut rsp = tab_rsp.clone();
    for (a, b) in [("Av", "Av_st"), ("e_Av", "e_Av_st"), ("z", "z_st"), ("e_z", "e_z_st"), ("disp", "disp_st"), ("e_disp", "e_disp_st"),
                   ("flux", "flux_st"), ("redshift", "redshift_st"), ("med_flux", "med_flux_st"), ("e_med_flux", "e_med_flux_st"),
                   ("sys_vel", "vel_st")] { rename(&mut rsp, a, b)?; }
    Ok(rsp)
}

pub(crate) fn pivot_rsp_coefficients(tab_coeffs: &ATable) -> Result<ATable, String> {
    let mut coeffs = tab_coeffs.clone();
    for (a, b) in [("rsp", "id_rsp"), ("TEFF", "Teff_rsp"), ("LOGG", "Log_g_rsp"), ("META", "Fe_rsp"), ("ALPHAM", "alpha_rsp"), ("COEFF", "W_rsp"),
                   ("Min.Coeff", "min_W_rsp"), ("log(M/L)", "log_ML_rsp"), ("AV", "Av_rsp"), ("N.Coeff", "n_W_rsp"), ("Err.Coeff", "e_W_rsp")] {
        rename(&mut coeffs, a, b)?;
    }
    let ids = match &col(&coeffs, "id_rsp")?.data { GCol::Int(v, _) => v.clone(), _ => return Err("Unsupported: id_rsp that is not an integer column".into()) };
    let mut u = ids.clone();
    u.sort();
    u.dedup();
    let values: Vec<(f64, String)> = u.iter().map(|&v| (v as f64, v.to_string())).collect();
    if u.iter().any(|&v| (v as f64) as i64 != v) { return Err("Unsupported: id_rsp beyond 2**53".into()); }
    let ccols = ["id", "Teff_rsp", "Log_g_rsp", "Fe_rsp", "alpha_rsp", "W_rsp", "min_W_rsp", "log_ML_rsp", "Av_rsp", "n_W_rsp", "e_W_rsp"];
    pivot(&coeffs, "id_rsp", &ccols, &values, &|i| ids[i] as f64, "tab_C_ord")
}

/// `get_DAP_tab(...)`: the joined table and the printed text.
#[allow(clippy::too_many_arguments)]
pub fn get_dap_tab(tab_pt: &ATable, tab_rsp: &ATable, tab_coeffs: &ATable, tab_pe: &ATable, npe_b: &ATable, npe_r: &ATable,
                   npe_i: &ATable, tab_kel: Option<&ATable>, kel_ext: i64, verbose: bool) -> Result<(ATable, String), String> {
    let rsp = rename_rsp(tab_rsp)?;
    let mut pe = tab_pe.clone();
    for (a, b) in [("flux", "flux_pe"), ("e_flux", "e_flux_pe"), ("disp", "disp_pe"), ("e_disp", "e_disp_pe"), ("vel", "vel_pe"), ("e_vel", "e_vel_pe")] {
        rename(&mut pe, a, b)?;
    }
    let mut kel = None;
    if kel_ext == 1 {
        let mut k = tab_kel.ok_or("AttributeError: 'NoneType' object has no attribute 'rename_column'")?.clone();
        for (a, b) in [("flux", "flux_pek"), ("e_flux", "e_flux_pek"), ("disp", "disp_pek"), ("e_disp", "e_disp_pek"), ("vel", "vel_pek"), ("e_vel", "e_vel_pek")] {
            rename(&mut k, a, b)?;
        }
        kel = Some(k);
    }
    let mut dap = join_left(tab_pt, &rsp, "id")?;
    for t in [npe_b, npe_r, npe_i] { dap = join_left(&dap, t, "id")?; }

    // Emission-line pivots (PE, then KEL): rows with model == 'eline', one block per positive wl.
    let line_pivot = |t: &ATable, suf: &str, name: &str| -> Result<ATable, String> {
        let model = match &col(t, "model")?.data { GCol::Str(v, _) => v.clone(), _ => return Err("Unsupported: non-text model column".into()) };
        let keep: Vec<bool> = model.iter().map(|m| m == "eline").collect();
        let t = filter_rows(t, &keep);
        let wl = match &col(&t, "wl")?.data { GCol::F64(v, _) => v.clone(), _ => return Err("Unsupported: wl column that is not float64".into()) };
        let values: Vec<(f64, String)> = unique_f64(&wl).into_iter().filter(|v| *v > 0.0).map(|v| (v, crate::npcompat::py_repr_f64(v))).collect();
        let cols = ["id".to_string(), format!("flux_{suf}"), format!("e_flux_{suf}"), format!("disp_{suf}"), format!("e_disp_{suf}"),
                    format!("vel_{suf}"), format!("e_vel_{suf}")];
        let cols: Vec<&str> = cols.iter().map(|s| s.as_str()).collect();
        pivot(&t, "wl", &cols, &values, &|i| wl[i], name)
    };
    let pe_ord = line_pivot(&pe, "pe", "tab_PE_ord")?;
    dap = join_left(&dap, &pe_ord, "id")?;
    let mut kel_ord = None;
    if let Some(k) = &kel {
        let o = line_pivot(k, "pek", "tab_KEL_ord")?;
        dap = join_left(&dap, &o, "id")?;
        kel_ord = Some(o);
    }
    let c_ord = pivot_rsp_coefficients(tab_coeffs)?;
    dap = join_left(&dap, &c_ord, "id")?;
    let mut out = String::new();
    if verbose {
        let bar = |s: &mut String, title: &str, wide: bool| {
            let dash = if wide { "----------------------------------" } else { "-------------------------------" };
            s.push_str(&format!("{dash}\n{title}\n{dash}\n"));
        };
        out.push_str("---- ALL Table Columns -----\n");
        bar(&mut out, "|        PT                   |", false);
        out.push_str(&list(tab_pt, 4)?);
        bar(&mut out, "|        RSP                      |", true);
        out.push_str(&list(&rsp, 4)?);
        bar(&mut out, "|        PE_ord                   |", true);
        out.push_str(&list(&pe_ord, 4)?);
        if let Some(o) = &kel_ord {
            bar(&mut out, "|        PEK_ord                   |", true);
            out.push_str(&list(o, 4)?);
        }
        bar(&mut out, "|        NPE_B                    |", true);
        out.push_str(&list(npe_b, 3)?);
        bar(&mut out, "|        NPE_R                    |", true);
        out.push_str(&list(npe_r, 3)?);
        bar(&mut out, "|        NPE_I                    |", true);
        out.push_str(&list(npe_i, 3)?);
        bar(&mut out, "|        C_ord                    |", true);
        out.push_str(&list(&c_ord, 4)?);
    }
    Ok((dap, out))
}

/// `Table(hdus[name].data)` of a FITS file, as the replay builds the inputs.
pub fn fits_table(path: &std::path::Path, name: &str) -> Result<ATable, String> {
    let hdus = crate::pyfits::read_hdus_raw(path).map_err(|e| format!("Unsupported: {e:?}"))?;
    for (i, (h, raw)) in hdus.iter().enumerate() {
        if i == 0 { continue; }
        if matches!(h.get("EXTNAME"), Some(crate::pyfits::Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(name)) {
            return Ok(crate::pt_tables::read_bintable(h, raw, name)?.into_iter().map(|(k, c)| (k, ACol::plain(c))).collect());
        }
    }
    Err(format!("KeyError: \"Extension '{name}' not found.\""))
}

/// `lvmdap.dap_tools.read_DAP_file_v120(dap_file, verbose)`: the joined table and the printed text.
/// - Reads PT, RSP, COEFFS, PM_ELINES and NP_ELINES_B/R/I (a missing one is astropy's KeyError).
/// - PM_KEL and ELINES_SIGMA_CHI are read inside bare `except:` blocks, which print 'No PM_KEL extension' and
///   'No SIGMA_CHI extension' (Rust refusals of unreadable tables propagate instead of being swallowed).
/// - Then the body of `get_DAP_tab` (same statements, in order; `tab_DAP` is a fresh `Table(PT)`).
/// - With SIGMA_CHI, a final left join on `id`, and the verbose output ends with its column list.
pub fn read_dap_file_v120(path: &std::path::Path, verbose: bool) -> Result<(ATable, String), String> {
    let mut out = String::new();
    let t = |n: &str| fits_table(path, n);
    let (pt, rsp, coeffs, pe) = (t("PT")?, t("RSP")?, t("COEFFS")?, t("PM_ELINES")?);
    let (npe_b, npe_r, npe_i) = (t("NP_ELINES_B")?, t("NP_ELINES_R")?, t("NP_ELINES_I")?);
    let optional = |n: &str, msg: &str, out: &mut String| -> Result<Option<ATable>, String> {
        match t(n) {
            Ok(x) => Ok(Some(x)),
            Err(e) if e.starts_with("Unsupported") => Err(e),
            Err(_) => { out.push_str(msg); out.push('\n'); Ok(None) }
        }
    };
    let kel = optional("PM_KEL", "No PM_KEL extension", &mut out)?;
    let sigma = optional("ELINES_SIGMA_CHI", "No SIGMA_CHI extension", &mut out)?;
    let kel_ext = i64::from(kel.is_some());
    let (mut dap, text) = get_dap_tab(&pt, &rsp, &coeffs, &pe, &npe_b, &npe_r, &npe_i, kel.as_ref(), kel_ext, verbose)?;
    if let Some(s) = &sigma { dap = join_left(&dap, s, "id")?; }
    out.push_str(&text);
    if verbose {
        if let Some(s) = &sigma {
            out.push_str("----------------------------------\n|        SIGMA_CHI                   |\n----------------------------------\n");
            out.push_str(&list(s, 4)?);
        }
    }
    Ok((dap, out))
}
