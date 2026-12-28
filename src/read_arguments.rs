//! `pyFIT3D.common.io.ReadArguments` (`__init__`, `__getattr__`) and `readFileArgumentParser.__init__`.
//!
//! `ReadArguments` is a base class: its subclasses supply the class attributes `__mandatory__`,
//! `__N_tot_args__`, `__arg_names__`, `__conv_func__`, `__def_optional__` and `__usage_msg__`, here a [`Spec`]
//! where an absent attribute is `None`, as `__getattr__` returns. No subclass exists in LVM-DAP 2.1.6, so the
//! base class itself raises "TypeError: object of type 'NoneType' has no len()" (`len(self.__mandatory__)`).
//!
//! Replicated, in statement order:
//! - `args_list=None` reads `sys.argv[1:]` (passed as `argv1`).
//! - `(N < len(__mandatory__)) | (N > __N_tot_args__)` prints `__usage_msg__` and raises SystemExit(None).
//! - Positional values other than 'none'/'None' are converted with `__conv_func__.get(name, eval)` (an absent
//!   `__conv_func__` is the AttributeError). The remaining names up to `__N_tot_args__` take
//!   `__def_optional__.get(name)` (an absent `__def_optional__` is caught and gives None). Non-text defaults are
//!   set unchanged, and text defaults are converted.
//! - `i += 1` after an empty first loop is the reference UnboundLocalError.
//! - Attribute writes go to one instance dictionary, so an argument named `verbose` changes later verbose output.
//! - The `print_verbose` lines include `str()` of the conversion function.
//! Conversions modelled: `int`, `float`, `str` and `eval`. For `eval`, Python literals (`ast.literal_eval`)
//! are modelled; other expressions are refused (Unsupported).
//! Refused (Unsupported): verbose output that prints a function address (the identity lambda), non-ASCII
//! values, and integers beyond int64.
//!
//! `readFileArgumentParser.__init__(*args, **kwargs)` only calls `argparse.ArgumentParser.__init__`; the parser
//! is a `crate::py_argparse::Parser`, and `fromfile_prefix_chars` (the reason for the subclass) is
//! [`parse_args_fromfile`]. That runs Python 3.12's `_read_args_from_files` with the subclass's
//! `convert_arg_line_to_args` (`crate::pyio::convert_arg_line_to_args`), then the ordinary parse.
//! - Files are read as UTF-8 text (the filesystem encoding); undecodable bytes are refused.
//! - An OSError is the ArgumentError that `parse_known_args` turns into `parser.error(str(err))`.
//! - Nesting beyond 100 levels is refused (Python's RecursionError).

use crate::dap_misc::{print_verbose_should, Verbose};
use crate::pyyaml_dump::{py_repr_string, py_str, PyVal};

/// A conversion function of `__conv_func__`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Conv { Int, Float, Str, Eval }

impl Conv {
    fn repr(self) -> &'static str {
        match self { Conv::Int => "<class 'int'>", Conv::Float => "<class 'float'>", Conv::Str => "<class 'str'>", Conv::Eval => "<built-in function eval>" }
    }
    fn call(self, s: &str) -> Result<PyVal, String> {
        if !s.is_ascii() { return Err("Unsupported: non-ASCII argument text".into()); }
        let r = || py_repr_string(s);
        match self {
            Conv::Str => Ok(PyVal::Str(s.to_string())),
            Conv::Int => match py_int(s)? {
                Some(v) => Ok(PyVal::Int(v)),
                None => Err(format!("ValueError: invalid literal for int() with base 10: {}", r()?)),
            },
            Conv::Float => match crate::dap_models::py_float(s.trim_matches(crate::py_textio::py_isspace)) {
                Some(v) => Ok(PyVal::Float(v)),
                None => Err(format!("ValueError: could not convert string to float: {}", r()?)),
            },
            Conv::Eval => match crate::py_literal_eval::literal_eval(s)? {
                Some(v) => Ok(v),
                None => Err("Unsupported: eval of a non-literal expression".into()),
            },
        }
    }
}

/// Python `int(text)` (ASCII): `None` where Python raises ValueError.
fn py_int(s: &str) -> Result<Option<i64>, String> {
    let t = s.trim_matches(crate::py_textio::py_isspace);
    let (neg, body) = match t.as_bytes().first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    let b = body.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() || !b[b.len() - 1].is_ascii_digit() { return Ok(None); }
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            if !(b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()) { return Ok(None); }
        } else if !c.is_ascii_digit() {
            return Ok(None);
        }
    }
    // int('0012') is 12; int('0_0') is 0
    let v: i64 = body.replace('_', "").parse().map_err(|_| "Unsupported: integer beyond int64".to_string())?;
    Ok(Some(if neg { -v } else { v }))
}

/// The class attributes of a `ReadArguments` subclass (`None`: not defined).
#[derive(Clone, Debug, Default)]
pub struct Spec {
    pub mandatory: Option<Vec<String>>,
    pub n_tot_args: Option<i64>,
    pub arg_names: Option<Vec<String>>,
    pub conv_func: Option<Vec<(String, Conv)>>,
    pub def_optional: Option<Vec<(String, PyVal)>>,
    pub usage_msg: Option<String>,
}

/// The instance after `__init__`: the attribute dictionary in insertion order, and the printed text.
#[derive(Clone, Debug)]
pub struct ReadArguments { pub dict: Vec<(String, PyVal)>, pub stdout: String }

/// How `__init__` ended.
#[derive(Debug)]
pub enum Outcome { Ok(ReadArguments), Exit { stdout: String }, Err { stdout: String, error: String } }

impl ReadArguments {
    fn set(&mut self, k: &str, v: PyVal) {
        match self.dict.iter_mut().find(|e| e.0 == k) { Some(e) => e.1 = v, None => self.dict.push((k.to_string(), v)) }
    }
    /// `__getattr__(attr)` (also the plain lookup of an instance attribute): the value, or None.
    pub fn getattr(&self, attr: &str) -> PyVal {
        self.dict.iter().find(|e| e.0 == attr).map(|e| e.1.clone()).unwrap_or(PyVal::None)
    }
    fn verbose(&self) -> Result<Verbose, String> {
        Ok(match self.getattr("verbose") {
            PyVal::None => Verbose::None,
            PyVal::Bool(b) | PyVal::NpBool(b) => Verbose::Bool(b),
            PyVal::Int(v) | PyVal::NpInt64(v) => Verbose::Int(v),
            PyVal::Float(v) | PyVal::NpFloat64(v) => Verbose::Float(v),
            _ => return Err("Unsupported: verbose of a non-numeric type".into()),
        })
    }
    fn pv(&mut self, text: impl FnOnce() -> Result<String, String>) -> Result<(), String> {
        if print_verbose_should(self.verbose()?, 1).map_err(|e| e.to_string())? {
            let t = text()?;
            self.stdout.push_str(&t);
            self.stdout.push('\n');
        }
        Ok(())
    }
}

fn find<'a, T>(m: &'a [(String, T)], k: &str) -> Option<&'a T> { m.iter().find(|e| e.0 == k).map(|e| &e.1) }

fn list_index(names: &Option<Vec<String>>, i: i64) -> Result<String, String> {
    let n = names.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
    let len = n.len() as i64;
    let j = if i < 0 { i + len } else { i };
    if j < 0 || j >= len { return Err("IndexError: list index out of range".into()); }
    Ok(n[j as usize].clone())
}

/// `ReadArguments.__init__(self, args_list, verbose)` for a subclass described by `spec`.
pub fn read_arguments(spec: &Spec, args_list: Option<&[String]>, argv1: &[String], verbose: PyVal) -> Outcome {
    let mut s = ReadArguments { dict: Vec::new(), stdout: String::new() };
    let r = init(spec, args_list, argv1, verbose, &mut s);
    match r {
        Ok(true) => Outcome::Ok(s),
        Ok(false) => Outcome::Exit { stdout: s.stdout },
        Err(error) => Outcome::Err { stdout: s.stdout, error },
    }
}

fn init(spec: &Spec, args_list: Option<&[String]>, argv1: &[String], verbose: PyVal, s: &mut ReadArguments) -> Result<bool, String> {
    s.set("verbose", verbose);
    let args: Vec<String> = args_list.unwrap_or(argv1).to_vec();
    s.set("args_list", PyVal::List(args.iter().map(|a| PyVal::Str(a.clone())).collect()));
    let n = args.len() as i64;
    s.set("N", PyVal::Int(n));
    let mand = spec.mandatory.as_ref().ok_or("TypeError: object of type 'NoneType' has no len()")?;
    let lt = n < mand.len() as i64;
    let tot = spec.n_tot_args.ok_or("TypeError: '>' not supported between instances of 'int' and 'NoneType'")?;
    if lt | (n > tot) {
        s.stdout.push_str(spec.usage_msg.as_deref().unwrap_or("None"));
        s.stdout.push('\n');
        return Ok(false);
    }
    let mut last: Option<i64> = None;
    for i in 0..n {
        last = Some(i);
        let name = list_index(&spec.arg_names, i)?;
        let value = args[i as usize].clone();
        s.pv(|| Ok(format!("i) arg_name --------- {name}")))?;
        s.pv(|| Ok(format!("i) arg_value -------- {value}")))?;
        if value != "none" && value != "None" {
            let cf = spec.conv_func.as_ref().ok_or("AttributeError: 'NoneType' object has no attribute 'get'")?;
            let c = find(cf, &name).copied().unwrap_or(Conv::Eval);
            s.pv(|| Ok(format!("i) conversion_func -- {}", c.repr())))?;
            let v = c.call(&value)?;
            s.set(&name, v);
        }
    }
    let mut i = last.ok_or("UnboundLocalError: cannot access local variable 'i' where it is not associated with a value")? + 1;
    while i < tot {
        let name = list_index(&spec.arg_names, i)?;
        let value = spec.def_optional.as_ref().and_then(|d| find(d, &name).cloned()).unwrap_or(PyVal::None);
        s.pv(|| Ok(format!("ii) arg_name --------- {name}")))?;
        s.pv(|| Ok(format!("ii) arg_value -------- {}", py_str(&value)?)))?;
        if !matches!(value, PyVal::None) {
            match &value {
                PyVal::Str(text) => {
                    let c = spec.conv_func.as_ref().and_then(|cf| find(cf, &name).copied()).unwrap_or(Conv::Eval);
                    s.pv(|| Ok(format!("ii) conversion_func -- {}", c.repr())))?;
                    let v = c.call(text)?;
                    s.set(&name, v);
                }
                other => {
                    s.pv(|| Err("Unsupported: verbose print of the identity lambda (its repr holds an address)".to_string()))?;
                    s.set(&name, other.clone());
                }
            }
        }
        i += 1;
    }
    Ok(true)
}

/// Python 3.12 `ArgumentParser._read_args_from_files(arg_strings)` with `readFileArgumentParser`'s
/// `convert_arg_line_to_args`. `Err(Ok(msg))`: the ArgumentError message (`str(OSError)`); `Err(Err(e))`: refused.
pub fn read_args_from_files(args: &[String], prefix_chars: &str) -> Result<Vec<String>, Result<String, String>> {
    read_files(args, prefix_chars, 0)
}

fn read_files(args: &[String], prefix_chars: &str, depth: usize) -> Result<Vec<String>, Result<String, String>> {
    if depth > 100 { return Err(Err("Unsupported: fromfile nesting beyond 100 levels (RecursionError)".into())); }
    let mut out = Vec::new();
    for a in args {
        match a.chars().next() {
            Some(c) if prefix_chars.contains(c) => {
                let name = &a[c.len_utf8()..];
                let bytes = std::fs::read(name).map_err(|e| {
                    let text = e.to_string();
                    let msg = text.rsplit_once(" (os error").map(|t| t.0.to_string()).unwrap_or(text);
                    Ok(match e.raw_os_error() {
                        Some(n) => format!("[Errno {n}] {msg}: {}", crate::dap_models::py_repr_str(name)),
                        None => msg,
                    })
                })?;
                let text = String::from_utf8(bytes).map_err(|_| Err("Unsupported: non-UTF-8 argument file (surrogateescape)".to_string()))?;
                let mut words = Vec::new();
                for line in splitlines(&text.replace("\r\n", "\n").replace('\r', "\n")) {
                    words.extend(crate::pyio::convert_arg_line_to_args(&line));
                }
                out.extend(read_files(&words, prefix_chars, depth + 1)?);
            }
            _ => out.push(a.clone()),
        }
    }
    Ok(out)
}

/// `str.splitlines()` (without keepends).
fn splitlines(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\r' => { if it.peek() == Some(&'\n') { it.next(); } out.push(std::mem::take(&mut cur)); }
            '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}' => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

/// `readFileArgumentParser(..., fromfile_prefix_chars=prefix_chars).parse_args(argv)` / `parse_known_args`.
pub fn parse_args_fromfile(parser: &crate::py_argparse::Parser, argv: &[String], prefix_chars: &str)
                           -> Result<crate::py_argparse::Parsed, crate::py_argparse::ParseErr> {
    use crate::py_argparse::ParseErr;
    match read_args_from_files(argv, prefix_chars) {
        Ok(a) => parser.parse_ex(&a),
        Err(Ok(msg)) => Err(ParseErr::Exit((2, String::new(), format!("{}{}: error: {msg}\n", parser.usage, parser.prog)))),
        Err(Err(e)) => Err(ParseErr::Exception(e)),
    }
}
