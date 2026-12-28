//! Python semantics of the `args` namespace values that `lvm-dap-conf` reads (`getattr(args, name, default)`,
//! `float(v)`, `int(v)`, `bool(v)`, `str(v)` and `dap_core.str_to_bool(v)`), over the `PyVal` values produced by
//! `parse_dap_arguments`.
use crate::pyyaml_dump::{py_repr_string, py_str, PyVal};

/// An argparse `Namespace`: attributes in insertion order.
#[derive(Clone, Debug, Default)]
pub struct Ns(pub Vec<(String, PyVal)>);

impl Ns {
    /// `getattr(args, name)` (None when the attribute is absent).
    pub fn get(&self, name: &str) -> Option<&PyVal> { self.0.iter().find(|(k, _)| k == name).map(|(_, v)| v) }
    /// `getattr(args, name, default)`.
    pub fn get_or(&self, name: &str, default: PyVal) -> PyVal { self.get(name).cloned().unwrap_or(default) }
    /// `args.name` (AttributeError when absent).
    pub fn attr(&self, name: &str) -> Result<&PyVal, String> {
        self.get(name).ok_or_else(|| format!("AttributeError: 'Namespace' object has no attribute '{name}'"))
    }
    /// `args.name = value`.
    pub fn set(&mut self, name: &str, v: PyVal) {
        match self.0.iter_mut().find(|(k, _)| k == name) { Some(e) => e.1 = v, None => self.0.push((name.to_string(), v)) }
    }
    /// `float(getattr(args, name, default))`.
    pub fn float_or(&self, name: &str, default: f64) -> Result<f64, String> {
        match self.get(name) { None => Ok(default), Some(v) => py_float(v) }
    }
    /// `int(getattr(args, name, default))`.
    pub fn int_or(&self, name: &str, default: i64) -> Result<i64, String> {
        match self.get(name) { None => Ok(default), Some(v) => py_int(v) }
    }
    /// `str_to_bool(getattr(args, name, default))`.
    pub fn bool_or(&self, name: &str, default: bool) -> Result<bool, String> {
        match self.get(name) { None => Ok(default), Some(v) => str_to_bool(v) }
    }
    /// `bool(getattr(args, name, default))` (truthiness).
    pub fn truthy_or(&self, name: &str, default: bool) -> Result<bool, String> {
        match self.get(name) { None => Ok(default), Some(v) => truthy(v) }
    }
}

fn type_name(v: &PyVal) -> &'static str {
    match v {
        PyVal::None => "NoneType", PyVal::Bool(_) => "bool", PyVal::Int(_) => "int", PyVal::Float(_) => "float",
        PyVal::Str(_) => "str", PyVal::List(_) => "list", PyVal::Tuple(_) => "tuple", PyVal::Dict(_) => "dict",
        PyVal::NpBool(_) => "numpy.bool", PyVal::NpInt64(_) => "numpy.int64", PyVal::NpFloat64(_) => "numpy.float64",
        PyVal::Other(_) => "object",
    }
}

/// Python `float(v)`.
pub fn py_float(v: &PyVal) -> Result<f64, String> {
    match v {
        PyVal::Float(f) | PyVal::NpFloat64(f) => Ok(*f),
        PyVal::Int(i) | PyVal::NpInt64(i) => Ok(*i as f64),
        PyVal::Bool(b) | PyVal::NpBool(b) => Ok(*b as i64 as f64),
        PyVal::Str(s) => crate::dap_models::py_float(s)
            .ok_or_else(|| format!("ValueError: could not convert string to float: {}", py_repr_string(s).unwrap_or_default())),
        PyVal::Other(_) => Err("Unsupported: float() of an arbitrary object".into()),
        o => Err(format!("TypeError: float() argument must be a string or a real number, not '{}'", type_name(o))),
    }
}

/// Python `int(v)`.
pub fn py_int(v: &PyVal) -> Result<i64, String> {
    match v {
        PyVal::Int(i) | PyVal::NpInt64(i) => Ok(*i),
        PyVal::Bool(b) | PyVal::NpBool(b) => Ok(*b as i64),
        PyVal::Float(f) | PyVal::NpFloat64(f) => {
            if f.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
            if f.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
            let t = f.trunc();
            if t.abs() >= 9.2e18 { return Err("Unsupported: int() beyond 64 bits".into()); }
            Ok(t as i64)
        }
        PyVal::Str(s) => {
            let t = s.trim();
            let body = t.strip_prefix(['+', '-']).unwrap_or(t);
            let ok = !body.is_empty() && body.chars().all(|c| c.is_ascii_digit() || c == '_') && !body.starts_with('_')
                && !body.ends_with('_') && !body.contains("__");
            let parsed = if ok { t.replace('_', "").parse::<i64>().ok() } else { None };
            parsed.ok_or_else(|| format!("ValueError: invalid literal for int() with base 10: {}", py_repr_string(s).unwrap_or_default()))
        }
        PyVal::None => Err("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'".into()),
        PyVal::Other(_) => Err("Unsupported: int() of an arbitrary object".into()),
        o => Err(format!("TypeError: int() argument must be a string, a bytes-like object or a real number, not '{}'", type_name(o))),
    }
}

/// Python `bool(v)`.
pub fn truthy(v: &PyVal) -> Result<bool, String> {
    Ok(match v {
        PyVal::None => false,
        PyVal::Bool(b) | PyVal::NpBool(b) => *b,
        PyVal::Int(i) | PyVal::NpInt64(i) => *i != 0,
        PyVal::Float(f) | PyVal::NpFloat64(f) => *f != 0.0,
        PyVal::Str(s) => !s.is_empty(),
        PyVal::List(l) | PyVal::Tuple(l) => !l.is_empty(),
        PyVal::Dict(d) => !d.is_empty(),
        PyVal::Other(_) => return Err("Unsupported: bool() of an arbitrary object".into()),
    })
}

/// `dap_core.str_to_bool(value)`: a bool as is, anything else through `str(value).lower()`.
pub fn str_to_bool(v: &PyVal) -> Result<bool, String> {
    match v {
        PyVal::Bool(b) => Ok(*b),
        o => {
            let s = py_str(o)?;
            crate::dap_models::str_to_bool(crate::dap_models::BoolArg::Text(&s)).map_err(|m| format!("ArgumentTypeError: {m}"))
        }
    }
}
