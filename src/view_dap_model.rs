//! `cmdline_tools/LVMview_DAP_model.py`: channel colour/style helpers `channel_group`, `chan_color`,
//! `spectrum_style` (the model viewer's versions, with the two-component palette).

pub const CHANNEL_COLORS: [&str; 10] = ["black", "#265D2C", "#9113A8", "#934A00", "#315F85", "#605800", "#673786", "#006367", "#545454", "#835600"];
pub const PEK_COLORS: [(&str, &str); 3] = [("PEK_model", "#762787"), ("mod_pek_spec", "#9A245B"), ("res_pek_spec", "#65458A")];
pub const PRIMARY_COLOR: &str = "#56B4E9";
pub const SECONDARY_COLOR: &str = "#17549B";
pub const TWO_COMPONENT_COLORS: [(&str, &str); 8] = [("gas_model_second", SECONDARY_COLOR), ("gas_model_total", "#6508A5"), ("model_spec", "#C62828"),
    ("mod_primary_best", "#56B4E9"), ("mod_secondary_best", "#17549B"), ("mod_2c_spec", "#E7B400"), ("res_2c_spec", "#666666"), ("res_primary", "#666666")];
pub const RESIDUAL_CHANNELS: [&str; 4] = ["res_joint_spec", "res_pek_spec", "res_2c_spec", "res_primary"];

fn lookup(table: &[(&'static str, &'static str)], name: &str) -> Option<&'static str> { table.iter().find(|(k, _)| *k == name).map(|(_, v)| *v) }

/// `channel_group(name)`: `'pek'`, `'2c'` or `'base'`.
pub fn channel_group(name: &str) -> &'static str {
    if lookup(&PEK_COLORS, name).is_some() { "pek" } else if lookup(&TWO_COMPONENT_COLORS, name).is_some() { "2c" } else { "base" }
}

/// `chan_color(i, name, two_component=False)`; `CHANNEL_COLORS[i % 10]` with Python's non-negative modulo.
pub fn chan_color(i: i64, name: &str, two_component: bool) -> &'static str {
    if two_component {
        if name == "gas_model_best" { return PRIMARY_COLOR; }
        if name == "mod_joint_spec" { return "#CC79A7"; }
        if RESIDUAL_CHANNELS.contains(&name) { return "#666666"; }
    }
    lookup(&TWO_COMPONENT_COLORS, name).or_else(|| lookup(&PEK_COLORS, name)).unwrap_or(CHANNEL_COLORS[i.rem_euclid(10) as usize])
}

/// A matplotlib keyword value of `spectrum_style`.
#[derive(Clone, Debug, PartialEq)]
pub enum StyleVal { Str(&'static str), Float(f64), Int(i64) }

/// `spectrum_style(i, name, two_component=False)`: the style dict in insertion order (`update` replaces existing
/// keys in place and appends new ones). `i == -1` raises ZeroDivisionError (`1./(1+i)`).
pub fn spectrum_style(i: i64, name: &str, two_component: bool) -> Result<Vec<(&'static str, StyleVal)>, String> {
    if i == -1 { return Err("ZeroDivisionError: float division by zero".into()); }
    let mut style = vec![("color", StyleVal::Str(chan_color(i, name, two_component))), ("lw", StyleVal::Float(1.0 + 1.0 / (1 + i) as f64))];
    let mut update = |kv: &[(&'static str, StyleVal)]| for (k, v) in kv {
        match style.iter_mut().find(|(x, _)| x == k) { Some(e) => e.1 = v.clone(), None => style.push((k, v.clone())) }
    };
    use StyleVal::*;
    if name == "org_spec" {
        update(&[("lw", Float(if two_component { 3.0 } else { 2.0 })), ("zorder", Int(2))]);
    } else if name == "model_spec" {
        update(&[("lw", Float(if two_component { 1.5 } else { 1.0 })), ("zorder", Int(8))]);
    } else if two_component {
        if name == "mod_primary_best" || name == "mod_secondary_best" { update(&[("lw", Float(1.3)), ("zorder", Int(7))]); }
        else if name == "gas_model_best" || name == "gas_model_second" { update(&[("lw", Float(1.5)), ("ls", Str("-")), ("zorder", Int(5))]); }
        else if name == "mod_2c_spec" { update(&[("lw", Float(1.8)), ("zorder", Int(4))]); }
        else if name == "gas_model_total" { update(&[("lw", Float(2.0)), ("ls", Str("-.")), ("zorder", Int(4))]); }
        else if name == "mod_joint_spec" { update(&[("lw", Float(2.0)), ("ls", Str("--")), ("zorder", Int(4))]); }
        else if RESIDUAL_CHANNELS.contains(&name) { update(&[("lw", Float(1.1)), ("ls", Str(if name == "res_2c_spec" { "-" } else { ":" }))]); }
    }
    Ok(style)
}
