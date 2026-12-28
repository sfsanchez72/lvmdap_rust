//! `lvmdap/dap_core.py::initialize_dap_parameters(args)` and `create_dap_info_hdu(args, extra)` on an
//! `argparse.Namespace` modelled as its ordered
//! `__dict__` (attribute name, value).
use crate::pyyaml_dump::PyVal;

/// The `defaults` dict of `initialize_dap_parameters`, in source (insertion) order.
pub fn dap_parameter_defaults() -> Vec<(&'static str, PyVal)> {
    use PyVal::*;
    vec![
        ("ny_range", None), ("nx_range", None), ("cube_x_range", None), ("cube_y_range", None), ("create_cube_mask", Bool(true)),
        ("cube_lsf_sigma", None), ("cube_input_scale", None), ("out_plot_format", Str("png".into())), ("only_integrated", Bool(false)),
        ("sky_hack", Bool(false)), ("mask_to_val", Bool(true)), ("remask", Bool(false)), ("auto_redshift", Bool(false)),
        ("auto_z_min", Float(-0.003)), ("auto_z_max", Float(0.005)), ("auto_z_d", Float(0.00001)), ("dump_model", Bool(false)),
        ("SN_CUT", Int(3)), ("SN_CUT_INT", Int(3)), ("auto_z_bg", Bool(true)), ("auto_z_sc", Bool(true)), ("kin_fixed", Int(2)),
        ("N_MC", Int(20)), ("n_loops", Int(5)), ("w_range_FE", Int(30)), ("smooth_size", Int(21)), ("n_leg", Int(11)),
        ("pm_fit_engine", Str("fit3d".into())), ("gas_map_enabled", Bool(true)), ("gas_map_fixed_velocity", Bool(false)),
        ("gas_map_sn_cut", Float(5.0)), ("gas_map_min_matches", Int(2)), ("gas_map_peak_threshold", Float(2.0)),
        ("gas_map_wave_min", Float(6548.05)), ("gas_map_wave_max", Float(6730.82)), ("gas_map_padding", Float(60.0)),
        ("gas_map_velocity_half_range_kms", Float(300.0)), ("gas_map_compare_halpha", Bool(true)), ("gas_map_spatial_peak_seed", Bool(false)),
        ("gas_map_halpha_weighted_seed", Bool(false)), ("gas_map_spatial_halpha_identity_guard", Bool(false)),
        ("gas_map_spatial_peak_sn_cut", None), ("gas_map_spatial_difference_kms", None), ("gas_map_spatial_neighbors", Int(6)),
        ("gas_map_spatial_n_sigma", None), ("gas_map_spatial_velocity_n_sigma", None), ("gas_map_spatial_flux_n_sigma", None),
        ("gas_map_spatial_iterations", Int(1)), ("gas_map_spatial_fit_fraction", Float(0.25)), ("pm_fit3d_recovery", Bool(false)),
        ("fit_PEK", Bool(true)), ("pek_halpha_restart", Bool(false)), ("pek_velocity_start", Str("np_weighted".into())),
        ("pek_np_weighted_halfwidth", Float(20.0)), ("pek_fit_padding", Float(20.0)), ("pek_max_cluster_span", Float(75.0)),
        ("pek_max_adjacent_distance", Float(25.0)), ("verbose", Bool(false)),
    ]
}

fn num(v: &PyVal) -> Option<f64> {
    match v {
        PyVal::Bool(b) | PyVal::NpBool(b) => Some(*b as i64 as f64),
        PyVal::Int(i) | PyVal::NpInt64(i) => Some(*i as f64),
        PyVal::Float(f) | PyVal::NpFloat64(f) => Some(*f),
        _ => None,
    }
}

/// Python `value == k` for a small integer `k` (exact in f64): numbers compare numerically, every other
/// modelled type is unequal; opaque objects (custom `__eq__`) are refused.
fn eq_int(v: &PyVal, k: i64) -> Result<bool, String> {
    if let PyVal::Other(_) = v { return Err("Unsupported: == on an opaque object".into()); }
    Ok(num(v) == Some(k as f64))
}

/// `seq[i]` for `i` in {0, 1} with Python's error texts.
fn index(seq: &PyVal, i: usize) -> Result<PyVal, String> {
    match seq {
        PyVal::List(v) => v.get(i).cloned().ok_or_else(|| "IndexError: list index out of range".into()),
        PyVal::Tuple(v) => v.get(i).cloned().ok_or_else(|| "IndexError: tuple index out of range".into()),
        PyVal::Str(s) => s.chars().nth(i).map(|c| PyVal::Str(c.to_string())).ok_or_else(|| "IndexError: string index out of range".into()),
        PyVal::Dict(d) => d.iter().find(|(k, _)| matches!(num(k), Some(x) if x == i as f64)).map(|(_, v)| v.clone())
            .ok_or_else(|| format!("KeyError: {i}")),
        PyVal::Other(_) => Err("Unsupported: subscript of an opaque object".into()),
        v => Err(format!("TypeError: '{}' object is not subscriptable", crate::yaml_edit::py_type_name(v)?)),
    }
}

/// `list(x)`.
fn to_list(v: &PyVal) -> Result<PyVal, String> {
    Ok(PyVal::List(match v {
        PyVal::List(x) | PyVal::Tuple(x) => x.clone(),
        PyVal::Str(s) => s.chars().map(|c| PyVal::Str(c.to_string())).collect(),
        PyVal::Dict(d) => d.iter().map(|(k, _)| k.clone()).collect(),
        PyVal::Other(_) => return Err("Unsupported: list() of an opaque object".into()),
        x => return Err(format!("TypeError: '{}' object is not iterable", crate::yaml_edit::py_type_name(x)?)),
    }))
}

fn get<'a>(args: &'a [(String, PyVal)], key: &str) -> Result<&'a PyVal, String> {
    args.iter().find(|(k, _)| k == key).map(|(_, v)| v).ok_or_else(|| format!("AttributeError: 'Namespace' object has no attribute '{key}'"))
}

/// `initialize_dap_parameters(args)`: appends each missing default attribute (in `defaults` order, as `setattr`
/// extends `__dict__`), then replaces `flux_scale` by `list(flux_scale_org)` when `flux_scale[0] == -1 and
/// flux_scale[1] == 1` (short-circuit: `[1]` is not read when `[0]` differs). Returns the printed text, or the Python
/// exception as `"ExcType: message"`; on error the defaults already assigned stay in `args` and nothing is printed.
pub fn initialize_dap_parameters(args: &mut Vec<(String, PyVal)>) -> Result<String, String> {
    for (key, value) in dap_parameter_defaults() {
        if !args.iter().any(|(k, _)| k == key) {
            args.push((key.to_string(), value));
        }
    }
    let fs = get(args, "flux_scale")?.clone();
    if eq_int(&index(&fs, 0)?, -1)? && eq_int(&index(&fs, 1)?, 1)? {
        let new = to_list(get(args, "flux_scale_org")?)?;
        args.iter_mut().find(|(k, _)| k == "flux_scale").unwrap().1 = new;
    }
    Ok("# Input parameters initialized ...\n".into())
}

/// Python's `str(UnicodeEncodeError)` for the ASCII codec on `s`, or `None` if `s` is ASCII: the first run of
/// non-ASCII characters (`character '\xe9' in position 3` or `characters in position 3-4`).
pub fn ascii_encode_error(s: &str) -> Option<String> {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.iter().position(|c| !c.is_ascii())?;
    let end = chars[start..].iter().position(|c| c.is_ascii()).map_or(chars.len(), |k| start + k);
    let esc = |c: char| { let u = c as u32; if u < 0x100 { format!("\\x{u:02x}") } else if u < 0x10000 { format!("\\u{u:04x}") } else { format!("\\U{u:08x}") } };
    Some(if end - start == 1 {
        format!("UnicodeEncodeError: 'ascii' codec can't encode character '{}' in position {start}: ordinal not in range(128)", esc(chars[start]))
    } else {
        format!("UnicodeEncodeError: 'ascii' codec can't encode characters in position {start}-{}: ordinal not in range(128)", end - 1)
    })
}

/// `create_dap_info_hdu(args, extra=None)`: `fits.BinTableHDU(dap_info_table({**vars(args), **(extra or {})}), name='INFO')`
/// as (header, data). `extra` replaces the value of an equal existing key in place (the first key object is kept) and
/// appends new keys. The three `dtype=str` columns have NumPy `U` widths (maximum length, at least 1) and are
/// written as ASCII `nA` columns; non-ASCII text raises astropy's UnicodeEncodeError (first failing value in column
/// order).
pub fn create_dap_info_hdu(args: &[(String, PyVal)], extra: Option<&[(PyVal, PyVal)]>) -> Result<(crate::pyfits::Header, Vec<u8>), String> {
    info_hdu_from_rows(&dap_info_rows(args, extra)?)
}

/// The (param, value, value_yaml) rows `create_dap_info_hdu` writes.
pub fn dap_info_rows(args: &[(String, PyVal)], extra: Option<&[(PyVal, PyVal)]>) -> Result<Vec<(String, String, String)>, String> {
    let mut values: Vec<(PyVal, PyVal)> = args.iter().map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
    for (k, v) in extra.unwrap_or(&[]) {
        match values.iter_mut().find(|(x, _)| crate::pyyaml_dump::py_key_equal(x, k)) { Some(e) => e.1 = v.clone(), None => values.push((k.clone(), v.clone())) }
    }
    crate::pyyaml_dump::dap_info_table(&values)
}

/// `fits.BinTableHDU(Table(rows), name='INFO')`: text columns as wide as their longest value (ASCII only).
pub fn info_hdu_from_rows(rows: &[(String, String, String)]) -> Result<(crate::pyfits::Header, Vec<u8>), String> {
    use crate::fits_table::{bintable_hdu, OutCol};
    let cols: [Vec<String>; 3] = [rows.iter().map(|r| r.0.clone()).collect(), rows.iter().map(|r| r.1.clone()).collect(), rows.iter().map(|r| r.2.clone()).collect()];
    for c in &cols { for s in c { if let Some(e) = ascii_encode_error(s) { return Err(e); } } }
    let out: Vec<(String, OutCol)> = ["param", "value", "value_yaml"].iter().zip(cols).map(|(n, c)| {
        let w = c.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1);
        (n.to_string(), OutCol::TextW(c, w))
    }).collect();
    bintable_hdu(&out, Some("INFO")).map_err(|e| format!("Unsupported: BinTableHDU: {e:?}"))
}
