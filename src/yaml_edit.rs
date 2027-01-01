//! `lvmdap/yaml_edit.py`: `split_path`, `parse_value`, `set_by_path`, `edit_yaml`, `_parse_override_tokens`.

/// One element of a parsed key path: a mapping key or a list index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathPart { Key(String), Index(i64) }

/// `split_path(key_path)`: each '.'-separated segment must fully match `(?P<name>[^.\[\]]+)(?P<idx>(\[[0-9]+\])*)`
/// (ASCII digits); else "ValueError: Invalid key path segment: '<seg>' in '<key_path>'". Indices beyond int64 are
/// refused (Unsupported; Python ints are unbounded).
pub fn split_path(key_path: &str) -> Result<Vec<PathPart>, String> {
    let mut parts = Vec::new();
    for seg in key_path.split('.') {
        let invalid = || format!("ValueError: Invalid key path segment: '{seg}' in '{key_path}'");
        let name_end = seg.find(['[', ']']).unwrap_or(seg.len());
        if name_end == 0 { return Err(invalid()); }
        let (name, mut rest) = seg.split_at(name_end);
        let mut idx = Vec::new();
        while !rest.is_empty() {
            let Some(body) = rest.strip_prefix('[') else { return Err(invalid()) };
            let close = body.find(']').ok_or_else(invalid)?;
            let digits = &body[..close];
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) { return Err(invalid()); }
            idx.push(digits);
            rest = &body[close + 1..];
        }
        parts.push(PathPart::Key(name.to_string()));
        for d in idx {
            parts.push(PathPart::Index(d.parse().map_err(|_| "Unsupported: list index beyond int64".to_string())?));
        }
    }
    Ok(parts)
}

use crate::pyyaml_dump::{py_key_equal, py_repr_string, safe_dump_opts, PyVal};

/// `type(v).__name__`.
pub fn py_type_name(v: &PyVal) -> Result<&'static str, String> {
    Ok(match v {
        PyVal::None => "NoneType", PyVal::Bool(_) => "bool", PyVal::Int(_) => "int", PyVal::Float(_) => "float", PyVal::Str(_) => "str",
        PyVal::List(_) => "list", PyVal::Tuple(_) => "tuple", PyVal::Dict(_) => "dict", PyVal::NpBool(_) => "bool",
        PyVal::NpInt64(_) => "int64", PyVal::NpFloat64(_) => "float64",
        PyVal::Other(_) => return Err("Unsupported: type name of an opaque object".into()),
    })
}

fn py_isspace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1f' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

/// `parse_value(raw)`: `yaml.safe_load(raw)` (any exception → `raw`), then `ast.literal_eval` of a bracketed string,
/// then a tuple becomes a list.
pub fn parse_value(raw: &str) -> Result<PyVal, String> {
    let mut val = match crate::pyyaml_load::safe_load_str(raw) {
        Ok(v) => v,
        Err(e) if e.starts_with("Unsupported:") => return Err(e),
        Err(_) => PyVal::Str(raw.to_string()),
    };
    if let PyVal::Str(v) = &val {
        let s = v.trim_matches(py_isspace);
        let br = |a: char, b: char| s.starts_with(a) && s.ends_with(b);
        if br('(', ')') || br('[', ']') || br('{', '}') {
            if let Some(v2) = crate::py_literal_eval::literal_eval(s)? { val = v2; }
        }
    }
    if let PyVal::Tuple(t) = val { val = PyVal::List(t); }
    Ok(val)
}

fn key_err(msg: String) -> String { format!("KeyError: {}", py_repr_string(&msg).unwrap_or(msg)) }

/// `set_by_path(obj, key_path, value, _SetOptions(create_missing))`.
pub fn set_by_path(obj: &mut PyVal, key_path: &str, value: PyVal, create_missing: bool) -> Result<(), String> {
    let tokens = split_path(key_path)?;
    let mut cur: &mut PyVal = obj;
    for t in &tokens[..tokens.len() - 1] {
        match t {
            PathPart::Index(i) => {
                let tn = py_type_name(cur)?;
                let PyVal::List(l) = cur else { return Err(key_err(format!("Path '{key_path}': expected list, got {tn}"))) };
                if *i < 0 || *i as usize >= l.len() {
                    return Err(format!("IndexError: Path '{key_path}': list index {i} out of range (len={})", l.len()));
                }
                cur = &mut l[*i as usize];
            }
            PathPart::Key(k) => {
                let tn = py_type_name(cur)?;
                let PyVal::Dict(d) = cur else { return Err(key_err(format!("Path '{key_path}': expected dict, got {tn}"))) };
                let key = PyVal::Str(k.clone());
                let pos = match d.iter().position(|(kk, _)| py_key_equal(kk, &key)) {
                    Some(p) => p,
                    None => {
                        if !create_missing { return Err(key_err(format!("Key '{k}' not found while setting '{key_path}'."))); }
                        d.push((key, PyVal::Dict(vec![])));
                        d.len() - 1
                    }
                };
                cur = &mut d[pos].1;
            }
        }
    }
    match tokens.last().unwrap() {
        PathPart::Index(i) => {
            let tn = py_type_name(cur)?;
            let PyVal::List(l) = cur else { return Err(key_err(format!("Path '{key_path}': expected list at final parent, got {tn}"))) };
            if *i < 0 || *i as usize >= l.len() {
                return Err(format!("IndexError: Path '{key_path}': list index {i} out of range (len={})", l.len()));
            }
            l[*i as usize] = value;
        }
        PathPart::Key(k) => {
            let tn = py_type_name(cur)?;
            let PyVal::Dict(d) = cur else { return Err(key_err(format!("Path '{key_path}': expected dict at final parent, got {tn}"))) };
            let key = PyVal::Str(k.clone());
            match d.iter().position(|(kk, _)| py_key_equal(kk, &key)) {
                Some(p) => d[p].1 = value,
                None => {
                    if !create_missing { return Err(key_err(format!("Key '{k}' not found while setting '{key_path}'."))); }
                    d.push((key, value));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn os_err(e: std::io::Error, path: &str) -> String {
    let p = py_repr_string(path).unwrap_or_default();
    match e.raw_os_error() {
        Some(2) => format!("FileNotFoundError: [Errno 2] No such file or directory: {p}"),
        Some(13) => format!("PermissionError: [Errno 13] Permission denied: {p}"),
        Some(21) => format!("IsADirectoryError: [Errno 21] Is a directory: {p}"),
        Some(20) => format!("NotADirectoryError: [Errno 20] Not a directory: {p}"),
        _ => format!("OSError: {e}"),
    }
}

/// `edit_yaml(input_path, output_path, overrides, create_missing=..., parse_values=...)` → the modified structure.
/// The output file is opened (truncated) before dumping, so a representer error leaves it empty, as in Python.
pub fn edit_yaml(input_path: &str, output_path: Option<&str>, overrides: &[(PyVal, PyVal)], create_missing: bool,
                 parse_values: bool) -> Result<PyVal, String> {
    let mut data = crate::pyyaml_load::safe_load_file(input_path)?;
    if !matches!(data, PyVal::Dict(_)) {
        return Err(format!("ValueError: Top-level YAML in '{input_path}' must be a mapping (dict), got {}.", py_type_name(&data)?));
    }
    // `{k: v for k, v in ...}` semantics are the caller's; overrides arrive as the mapping's items in order
    for (k, v) in overrides {
        let PyVal::Str(ks) = k else {
            return Err(format!("TypeError: Override keys must be strings, got {}: {}", py_type_name(k)?, crate::pyyaml_dump::py_repr_value(k)?));
        };
        let v = match (parse_values, v) { (true, PyVal::Str(s)) => parse_value(s)?, _ => v.clone() };
        set_by_path(&mut data, ks, v, create_missing)?;
    }
    if let Some(out) = output_path {
        std::fs::File::create(out).map_err(|e| os_err(e, out))?;
        let text = safe_dump_opts(&data, true)?;
        std::fs::write(out, text.as_bytes()).map_err(|e| os_err(e, out))?;
    }
    Ok(data)
}

/// `_parse_override_tokens(argv)`: `--k=v` and `--k v` pairs.
pub fn parse_override_tokens(argv: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = vec![];
    let mut i = 0;
    while i < argv.len() {
        let tok = &argv[i];
        let Some(t) = tok.strip_prefix("--") else {
            return Err(format!("SystemExit: Unexpected token '{tok}'. Overrides must start with '--'."));
        };
        if let Some((k, v)) = t.split_once('=') { out.push((k.to_string(), v.to_string())); i += 1; continue; }
        if i + 1 >= argv.len() { return Err(format!("SystemExit: Missing value for '--{t}'. Use --{t}=VALUE or --{t} VALUE.")); }
        out.push((t.to_string(), argv[i + 1].clone()));
        i += 2;
    }
    Ok(out)
}

/// The `argparse` usage and help of `yaml_edit.main` / `additional_tools._yaml_edit` for program name `prog`
/// (RawTextHelpFormatter; an 80-column terminal).
fn edit_parser_texts(prog: &str) -> (String, String) {
    let usage = format!("usage: {prog} [-h] [--create-missing] input_yaml output_yaml\n");
    let help = format!("{usage}\nEdit YAML by overriding existing keys from the command line.\n\npositional arguments:\n  input_yaml        Input YAML file\n  output_yaml       Output YAML file\n\noptions:\n  -h, --help        show this help message and exit\n  --create-missing  Allow creating missing keys along a path (default: error if key missing).\n");
    // Rust addition after the Python 2.1.6 help (owner decision 2027-01-01, port/discrepancies.md); parsing unchanged.
    let help = format!("{help}\noverrides:\n  --KEY=VALUE, --KEY VALUE  set KEY; VALUE is read as YAML (numbers, true/false, lists such as [0,4])\n  --A.B=VALUE               nested key B of the mapping A\n  --KEY[i]=VALUE            item i of the list KEY\n  Keys must already exist unless --create-missing is given.\n\nexample:\n  {prog} in.yaml out.yaml --N_MC=25 --sigma[3]=90\n");
    (usage, help)
}

/// `parser.parse_known_args(cmd_args)` of the YAML editors: (input, output, create_missing, unknown).
fn parse_edit_args(prog: &str, argv: &[String]) -> Result<(String, String, bool, Vec<String>), crate::py_argparse::Exit> {
    let (usage, help) = edit_parser_texts(prog);
    let parser = crate::py_argparse::Parser { prog, usage: &usage, help: &help, positionals: &["input_yaml", "output_yaml"],
        options: &[&["-h", "--help"], &["--create-missing"]], known: true, nargs: &[], check: None, required: &[] };
    let p = parser.parse(argv)?;
    Ok((p.positionals[0].clone(), p.positionals[1].clone(), p.given[1], p.extras))
}

fn exit_outcome(e: crate::py_argparse::Exit) -> (crate::info_yaml::Outcome, String, String) { (crate::info_yaml::Outcome::Exit(e.0), e.1, e.2) }

/// `yaml_edit.main(cmd_args)` with `sys.argv[0]` basename `prog`: `--k=v` / `--k v` overrides collected into a dict
/// (a repeated key keeps its first position and its last value), then `edit_yaml(..., parse_values=True)`; returns 0.
/// Exceptions (including `SystemExit` with a message) are reported as `Type: message`.
pub fn yaml_edit_main(prog: &str, argv: &[String]) -> (crate::info_yaml::Outcome, String, String) {
    use crate::info_yaml::Outcome;
    let (input, output, create, unknown) = match parse_edit_args(prog, argv) { Ok(x) => x, Err(e) => return exit_outcome(e) };
    let tokens = if unknown.is_empty() { vec![] } else { match parse_override_tokens(&unknown) { Ok(t) => t, Err(e) => return (Outcome::Exception(e), String::new(), String::new()) } };
    let mut overrides: Vec<(PyVal, PyVal)> = vec![];
    for (k, v) in tokens {
        match overrides.iter_mut().find(|(x, _)| matches!(x, PyVal::Str(s) if *s == k)) { Some(e) => e.1 = PyVal::Str(v), None => overrides.push((PyVal::Str(k), PyVal::Str(v))) }
    }
    match edit_yaml(&input, Some(&output), &overrides, create, true) {
        Ok(_) => (Outcome::Exit(0), String::new(), String::new()),
        Err(e) => (Outcome::Exception(e), String::new(), String::new()),
    }
}

/// `additional_tools._yaml_edit(cmd_args)` (`lvm-dap-yaml-edit`): the same parser; overrides applied in order as a
/// list (repeats applied twice); `_edit_yaml_file`: `SystemExit('Top-level YAML must be a mapping (dict).')` for a
/// non-mapping document, `_set_by_path(data, k, _parse_value(v))` (AST-identical to `set_by_path`/`parse_value`),
/// then the output opened for writing and `safe_dump(sort_keys=False, default_flow_style=False, allow_unicode=True)`.
pub fn additional_yaml_edit(prog: &str, argv: &[String]) -> (crate::info_yaml::Outcome, String, String) {
    use crate::info_yaml::Outcome;
    let fail = |e: String| (Outcome::Exception(e), String::new(), String::new());
    let (input, output, create, unknown) = match parse_edit_args(prog, argv) { Ok(x) => x, Err(e) => return exit_outcome(e) };
    let overrides = if unknown.is_empty() { vec![] } else { match parse_override_tokens(&unknown) { Ok(t) => t, Err(e) => return fail(e) } };
    let mut data = match crate::pyyaml_load::safe_load_file(&input) { Ok(d) => d, Err(e) => return fail(e) };
    if !matches!(data, PyVal::Dict(_)) { return fail("SystemExit: Top-level YAML must be a mapping (dict).".into()); }
    for (k, v) in &overrides {
        let v = match parse_value(v) { Ok(v) => v, Err(e) => return fail(e) };
        if let Err(e) = set_by_path(&mut data, k, v, create) { return fail(e); }
    }
    if let Err(e) = std::fs::File::create(&output) { return fail(os_err(e, &output)); }
    let text = match crate::pyyaml_dump::safe_dump_opts(&data, true) { Ok(t) => t, Err(e) => return fail(e) };
    if let Err(e) = std::fs::write(&output, text.as_bytes()) { return fail(os_err(e, &output)); }
    (Outcome::Exit(0), String::new(), String::new())
}

/// `local_runner.write_yaml(path, config)`: `path.open('w')` (truncating first, so a representer error leaves an empty
/// file) then `yaml.safe_dump(config, stream, sort_keys=False)`.
pub fn local_runner_write_yaml(path: &str, config: &PyVal) -> Result<(), String> {
    std::fs::File::create(path).map_err(|e| os_err(e, path))?;
    let text = crate::pyyaml_dump::safe_dump(config)?;
    std::fs::write(path, text.as_bytes()).map_err(|e| os_err(e, path))
}
