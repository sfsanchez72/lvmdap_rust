//! `lvmdap/_cmdline/info_yaml.py::main` (`lvm-dap-info-yaml`) ported by Claude: argparse 3.12.16 behaviour for its
//! parser (`crate::py_argparse`), the INFO/REPLAY checks, astropy's long-string REPLAY value, `base64.b64decode` (CPython non-strict
//! `a2b_base64`), `.decode('utf-8')` and `Path.write_text`.
use crate::pyfits::{read_hdus_raw, Value};

const PROG: &str = "lvm-dap-info-yaml";
const USAGE: &str = "usage: lvm-dap-info-yaml [-h] DAP_FILE OUT.yaml\n";
const HELP: &str = "usage: lvm-dap-info-yaml [-h] DAP_FILE OUT.yaml\n\npositional arguments:\n  DAP_FILE\n  OUT.yaml\n\noptions:\n  -h, --help  show this help message and exit\n";

/// Outcome of `main(argv)`: `Exit(code)` (return value or SystemExit) or an uncaught `Exception("Type: message")`,
/// with the text written to stdout and stderr.
#[derive(Debug, PartialEq)]
pub enum Outcome { Exit(i32), Exception(String) }

/// CPython `binascii.a2b_base64(data, strict_mode=False)`.
pub fn a2b_base64(data: &[u8]) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Option<u32> { match c { b'A'..=b'Z' => Some((c - b'A') as u32), b'a'..=b'z' => Some((c - b'a' + 26) as u32), b'0'..=b'9' => Some((c - b'0' + 52) as u32), b'+' => Some(62), b'/' => Some(63), _ => None } };
    let (mut out, mut quad, mut left, mut pads, mut nvalid) = (Vec::new(), 0u32, 0u32, 0u32, 0usize);
    for &c in data {
        if c == b'=' {
            if quad >= 2 { pads += 1; if quad + pads >= 4 { return Ok(out); } }
            continue;
        }
        let Some(v) = val(c) else { continue };
        nvalid += 1;
        pads = 0;
        match quad {
            0 => { quad = 1; left = v; }
            1 => { quad = 2; out.push(((left << 2) | (v >> 4)) as u8); left = v & 0x0f; }
            2 => { quad = 3; out.push(((left << 4) | (v >> 2)) as u8); left = v & 0x03; }
            _ => { quad = 0; out.push(((left << 6) | v) as u8); left = 0; }
        }
    }
    match quad {
        0 => Ok(out),
        1 => Err(format!("Error: Invalid base64-encoded string: number of data characters ({nvalid}) cannot be 1 more than a multiple of 4")),
        _ => Err("Error: Incorrect padding".into()),
    }
}

fn exc_path(kind: &str, errno: i32, msg: &str, path: &str) -> String {
    format!("{kind}: [Errno {errno}] {msg}: {}", crate::dap_models::py_repr_str(path))
}

/// `main(argv)`: returns (outcome, stdout, stderr).
pub fn info_yaml_main(argv: &[String]) -> (Outcome, String, String) {
    let parser = crate::py_argparse::Parser { prog: PROG, usage: USAGE, help: HELP, positionals: &["DAP_FILE", "OUT.yaml"],
        options: &[&["-h", "--help"]], known: false, nargs: &[], check: None, required: &[] };
    let parsed = match parser.parse(argv) { Ok(p) => p, Err((c, o, e)) => return (Outcome::Exit(c), o, e) };
    let (dap_file, out_yaml) = (parsed.positionals[0].clone(), parsed.positionals[1].clone());
    let path = std::path::Path::new(&dap_file);
    if !path.exists() { return (Outcome::Exception(exc_path("FileNotFoundError", 2, "No such file or directory", &dap_file)), String::new(), String::new()); }
    let hdus = match read_hdus_raw(path) { Ok(h) => h, Err(e) => return (Outcome::Exception(format!("Unsupported: FITS read: {e:?}")), String::new(), String::new()) };
    let info = hdus.iter().skip(1).find(|(h, _)| matches!(h.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case("INFO")));
    let no_replay = || (Outcome::Exit(1), String::new(), format!("{PROG}: {dap_file} has no replay configuration in INFO.\n"));
    let Some((h, _)) = info else { return no_replay() };
    let Some(i) = h.index_of("REPLAY") else { return no_replay() };
    let value = if h.cards.get(i + 1).is_some_and(|c| c.keyword == "CONTINUE") && matches!(&h.cards[i].value, Value::Str(s) if s.trim_end().ends_with('&')) {
        match crate::fit3d_file_tools::long_string_value(h, i) { Ok(v) => v, Err(e) => return (Outcome::Exception(format!("Unsupported: {e}")), String::new(), String::new()) }
    } else {
        match &h.cards[i].value {
            Value::Str(s) => s.trim_end_matches(crate::py_textio::py_isspace).to_string(),
            _ => return (Outcome::Exception("Unsupported: non-string REPLAY".into()), String::new(), String::new()),
        }
    };
    if !value.is_ascii() { return (Outcome::Exception("ValueError: string argument should contain only ASCII characters".into()), String::new(), String::new()); }
    let raw = match a2b_base64(value.as_bytes()) { Ok(b) => b, Err(e) => return (Outcome::Exception(e), String::new(), String::new()) };
    let contents = match crate::py_textio::decode_strict(&raw, crate::py_textio::Codec::Utf8) { Ok(s) => s, Err(e) => return (Outcome::Exception(e), String::new(), String::new()) };
    if let Err(e) = std::fs::write(&out_yaml, contents.as_bytes()) {
        let (kind, errno, msg) = match e.kind() {
            std::io::ErrorKind::NotFound => ("FileNotFoundError", 2, "No such file or directory"),
            std::io::ErrorKind::PermissionDenied => ("PermissionError", 13, "Permission denied"),
            _ if std::path::Path::new(&out_yaml).is_dir() => ("IsADirectoryError", 21, "Is a directory"),
            _ => return (Outcome::Exception(format!("Unsupported: write: {e}")), String::new(), String::new()),
        };
        return (Outcome::Exception(exc_path(kind, errno, msg, &out_yaml)), String::new(), String::new());
    }
    (Outcome::Exit(0), String::new(), String::new())
}
