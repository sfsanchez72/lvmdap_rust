//! `lvmdap/memory_diagnostics.py`: the import-time settings behind `enabled()` and `every()`, and the Linux
//! /proc and cgroup readers `_status_kib`, `_uss_kib`, `_cgroup_mib` (text parsing replayed, including CPython's
//! `open(..., encoding='ascii')` line iteration). The Python-object reports (`_nbytes` of arbitrary objects,
//! `_table_bytes`, `_report_table_objects` with `sys.getsizeof`, `report`) describe the Python process.

/// Python `str.isspace` for one character: Unicode White_Space plus the ASCII separators U+001C..U+001F.
fn py_space(c: char) -> bool { c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) }

/// Whitespace skipped by Python `int(str)`: the C-locale ASCII spaces, and non-ASCII Unicode spaces (mapped to
/// ' ' by `_PyUnicode_TransformDecimalAndSpaceToASCII`); ASCII U+001C..U+001F are not skipped.
fn int_space(c: char) -> bool { matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r') || (!c.is_ascii() && c.is_whitespace()) }

/// `memory_diagnostics._ENABLED`: `os.environ.get('LVMDAP_MEM_PROFILE', '').strip().lower() in ('1', 'true',
/// 'yes', 'on')`. No non-ASCII character lowercases to the letters of these words, so only stripping matters.
pub fn enabled(profile_env: Option<&str>) -> bool {
    let v = profile_env.unwrap_or("").trim_matches(py_space).to_lowercase();
    matches!(v.as_str(), "1" | "true" | "yes" | "on")
}

/// `memory_diagnostics._EVERY`: `max(1, int(os.environ.get('LVMDAP_MEM_EVERY', '25')))`, 25 when `int` raises
/// ValueError. Non-ASCII digits and values beyond int64 are refused (Unsupported); Python accepts both.
pub fn every(every_env: Option<&str>) -> Result<i64, String> {
    let s = every_env.unwrap_or("25");
    let t = s.trim_matches(int_space);
    if !t.is_ascii() {
        return Err("Unsupported: non-ASCII LVMDAP_MEM_EVERY".into());
    }
    let (neg, body) = match t.as_bytes().first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    let b = body.as_bytes();
    let valid = !b.is_empty() && b[0].is_ascii_digit() && b[b.len() - 1].is_ascii_digit()
        && b.iter().enumerate().all(|(i, &c)| c.is_ascii_digit() || (c == b'_' && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()));
    if !valid { return Ok(25); }
    let digits = body.replace('_', "");
    let v: i64 = digits.parse().map_err(|_| "Unsupported: LVMDAP_MEM_EVERY beyond int64".to_string())?;
    Ok(if neg { 1 } else { v.max(1) })
}

// ---------------------------------------------------------------- /proc and cgroup readers

/// Python `int(token)` for an ASCII token with no surrounding whitespace (sign, digits, single underscores
/// between digits). `Ok(None)` = ValueError; beyond int64 → Unsupported.
fn py_int_token(t: &str) -> Result<Option<i64>, String> {
    let t = t.trim_matches(int_space);
    let (neg, body) = match t.as_bytes().first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    let b = body.as_bytes();
    let valid = !b.is_empty() && b[0].is_ascii_digit() && b[b.len() - 1].is_ascii_digit()
        && b.iter().enumerate().all(|(i, &c)| c.is_ascii_digit() || (c == b'_' && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()));
    if !valid { return Ok(None); }
    let digits = body.replace('_', "");
    let v: i128 = digits.parse().map_err(|_| "Unsupported: integer beyond int64".to_string())?;
    let v = if neg { -v } else { v };
    i64::try_from(v).map(Some).map_err(|_| "Unsupported: integer beyond int64".to_string())
}

/// Python `str.split()` (no argument) on ASCII text.
fn py_split_ascii(s: &str) -> Vec<&str> {
    s.split(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1f')).filter(|x| !x.is_empty()).collect()
}

/// Python `str.strip()` on ASCII text.
fn py_strip_ascii(s: &str) -> &str { s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1f')) }

/// Universal-newline translation (`\r\n` and lone `\r` → `\n`).
fn translate_newlines(s: &str) -> String { s.replace("\r\n", "\n").replace('\r', "\n") }

/// The lines `for line in open(path, encoding='ascii')` yields, and whether iteration ends with
/// UnicodeDecodeError. CPython decodes 8192-byte chunks (`read1(8192)` on a regular file): the lines are those
/// completed in the chunks before the first chunk holding a non-ASCII byte (a trailing `\r` there is still pending).
/// `Err` = the open itself failed (OSError).
fn ascii_lines(path: &std::path::Path) -> Result<(Vec<String>, bool), std::io::Error> {
    let bytes = std::fs::read(path)?;
    let bad = bytes.iter().position(|&b| b >= 0x80);
    let (prefix, decode_error) = match bad { Some(i) => (&bytes[..(i / 8192) * 8192], true), None => (&bytes[..], false) };
    let mut text = String::from_utf8(prefix.to_vec()).expect("ASCII prefix");
    if decode_error && text.ends_with('\r') { text.pop(); }
    let text = translate_newlines(&text);
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_string).collect();
    if decode_error && lines.last().is_some_and(|l| !l.ends_with('\n')) { lines.pop(); }
    Ok((lines, decode_error))
}

/// `open(path, encoding='ascii').read()`: `Ok(None)` = UnicodeDecodeError (a ValueError), `Err` = OSError.
fn ascii_read(path: &std::path::Path) -> Result<Option<String>, std::io::Error> {
    let bytes = std::fs::read(path)?;
    if bytes.iter().any(|&b| b >= 0x80) { return Ok(None); }
    Ok(Some(translate_newlines(&String::from_utf8(bytes).expect("ASCII"))))
}

/// `_status_kib()` reading `path` (`/proc/self/status`): the `VmRSS`, `VmHWM`, `VmSize`, `RssAnon`, `RssFile`
/// lines in file order (a repeated key keeps its first position and takes the last value). OSError, ValueError
/// (including decode errors) and IndexError end the scan, keeping the entries already read.
pub fn status_kib_at(path: &std::path::Path) -> Result<Vec<(String, i64)>, String> {
    let mut out: Vec<(String, i64)> = Vec::new();
    let Ok((lines, _)) = ascii_lines(path) else { return Ok(out) };
    for line in lines {
        if ["VmRSS:", "VmHWM:", "VmSize:", "RssAnon:", "RssFile:"].iter().any(|p| line.starts_with(p)) {
            let (key, rest) = line.split_once(':').unwrap();
            let Some(tok) = py_split_ascii(py_strip_ascii(rest)).first().copied() else { break };
            let Some(v) = py_int_token(tok)? else { break };
            match out.iter_mut().find(|(k, _)| k == key) { Some(e) => e.1 = v, None => out.push((key.to_string(), v)) }
        }
    }
    Ok(out)
}

/// `_status_kib()`.
pub fn status_kib() -> Result<Vec<(String, i64)>, String> { status_kib_at(std::path::Path::new("/proc/self/status")) }

/// `_uss_kib()` reading `path` (`/proc/self/smaps_rollup`): `Private_Clean + Private_Dirty` (missing → 0), `None`
/// on OSError, ValueError (including decode errors) or IndexError.
pub fn uss_kib_at(path: &std::path::Path) -> Result<Option<i64>, String> {
    let Ok((lines, decode_error)) = ascii_lines(path) else { return Ok(None) };
    let mut values: Vec<(String, i64)> = Vec::new();
    for line in lines {
        if line.starts_with("Private_Clean:") || line.starts_with("Private_Dirty:") {
            let (key, rest) = line.split_once(':').unwrap();
            let Some(tok) = py_split_ascii(py_strip_ascii(rest)).first().copied() else { return Ok(None) };
            let Some(v) = py_int_token(tok)? else { return Ok(None) };
            match values.iter_mut().find(|(k, _)| k == key) { Some(e) => e.1 = v, None => values.push((key.to_string(), v)) }
        }
    }
    if decode_error { return Ok(None); }
    let get = |k: &str| values.iter().find(|(x, _)| x == k).map_or(0, |e| e.1);
    get("Private_Clean").checked_add(get("Private_Dirty")).map(Some).ok_or_else(|| "Unsupported: integer beyond int64".to_string())
}

/// `_uss_kib()`.
pub fn uss_kib() -> Result<Option<i64>, String> { uss_kib_at(std::path::Path::new("/proc/self/smaps_rollup")) }

/// `os.path.join(a, b)` for a relative `b` with no leading slash.
fn path_join(a: &str, b: &str) -> String { if a.ends_with('/') || a.is_empty() { format!("{a}{b}") } else { format!("{a}/{b}") } }

/// `_cgroup_mib()` with `/proc/self/cgroup` at `proc_cgroup` and the cgroup filesystem root `/sys/fs/cgroup` at
/// `sys_root` (the Python string paths are formed on `/sys/fs/cgroup` and mapped onto `sys_root`).
/// Returns `(memory.current, memory.max)` in MiB of the first root with a `memory.current` regular file that parses
/// (unified-hierarchy `0::` lines are inserted at the front, so later lines take precedence). A non-ASCII
/// `/proc/self/cgroup` raises UnicodeDecodeError in Python (not caught): returned as `Err("UnicodeDecodeError")`.
pub fn cgroup_mib_at(proc_cgroup: &std::path::Path, sys_root: &std::path::Path) -> Result<(Option<f64>, Option<f64>), String> {
    let mut roots: Vec<String> = vec!["/sys/fs/cgroup".into()];
    match ascii_lines(proc_cgroup) {
        Ok((lines, decode_error)) => {
            for line in lines {
                let f: Vec<&str> = py_strip_ascii(&line).splitn(3, ':').collect();
                if f.len() == 3 && f[1].is_empty() {
                    let path = f[2].trim_start_matches('/');
                    if !path.is_empty() { roots.insert(0, path_join("/sys/fs/cgroup", path)); }
                }
            }
            if decode_error { return Err("UnicodeDecodeError".into()); }
        }
        Err(_) => {}
    }
    let map = |p: &str| -> std::path::PathBuf {
        let rel = p.strip_prefix("/sys/fs/cgroup").unwrap();
        let mut s = sys_root.as_os_str().to_os_string(); s.push(rel); std::path::PathBuf::from(s)
    };
    for base in roots {
        let cur = path_join(&base, "memory.current");
        if !std::fs::metadata(map(&cur)).is_ok_and(|m| m.is_file()) { continue; }
        let current = match ascii_read(&map(&cur)) {
            Ok(Some(t)) => match py_int_token(py_strip_ascii(&t))? { Some(v) => v as f64 / 1048576.0, None => continue },
            _ => continue,
        };
        let maximum = match ascii_read(&map(&path_join(&base, "memory.max"))) {
            Ok(Some(t)) => { let raw = py_strip_ascii(&t); if raw == "max" { None } else { py_int_token(raw)?.map(|v| v as f64 / 1048576.0) } }
            _ => None,
        };
        return Ok((Some(current), maximum));
    }
    Ok((None, None))
}

/// `_cgroup_mib()`.
pub fn cgroup_mib() -> Result<(Option<f64>, Option<f64>), String> {
    cgroup_mib_at(std::path::Path::new("/proc/self/cgroup"), std::path::Path::new("/sys/fs/cgroup"))
}

// ---------------------------------------------------------------- report (OPEN_DECISIONS: option (a))
//
// Owner decision (25 Dec 2026), option (a): the Rust driver prints the same report lines as `report()` (same
// keywords, order, number formats and the same conditions for a line to appear), measured on the Rust process and
// the Rust buffers. The numbers differ from Python's by nature: RSS/USS/cgroup are another process; `nbytes` are
// the Rust element buffers (same dtypes, so the same values wherever Rust keeps the array Python keeps);
// `shallow_MiB` is the size of the Rust table structs instead of `sys.getsizeof` of the Python objects.

use crate::strong_priority::{MData, MTable};
use crate::table_accumulator::TableAccumulator;

/// An entry of `report(arrays=...)`, as `_desc` / `_table_bytes` see it.
pub enum Obj<'a> {
    /// An ndarray: NumPy shape, dtype name and element-buffer bytes (`obj.nbytes`).
    Array { shape: Vec<usize>, dtype: &'static str, nbytes: u64 },
    /// An astropy Table (no `nbytes`; `_table_bytes` sums its column buffers).
    Table(&'a MTable),
    /// Anything with neither `nbytes` nor `columns` (None, a TableAccumulator in `arrays`): no line.
    Opaque,
    /// A table held in another Rust type: rows, columns and the bytes of its column buffers.
    TableInfo { rows: usize, ncols: usize, nbytes: u64 },
}

impl Obj<'_> {
    /// An ndarray of `shape` and `dtype` (`float64`, `float32`, `int64`, `int32`, `int16`, `uint8`, `bool`).
    pub fn array(shape: &[usize], dtype: &'static str) -> Obj<'static> {
        let item: u64 = match dtype { "float64" | "int64" => 8, "float32" | "int32" => 4, "int16" => 2, _ => 1 };
        Obj::Array { shape: shape.to_vec(), dtype, nbytes: shape.iter().product::<usize>() as u64 * item }
    }
}

/// An entry of `report(lists=...)`.
pub enum Seq<'a> {
    /// `None`: skipped.
    None,
    /// A TableAccumulator (`memory_summary` + `profile_tables`).
    Acc(&'a TableAccumulator),
    /// A list of Tables: `len`, element buffers 0 (Tables have no `nbytes`), the last table's column buffers.
    Tables(&'a [MTable]),
    /// A finished Table: `len` = rows, element buffers 0 (Rows have no `nbytes`); `table[-1]` is a Row whose
    /// `columns` are the whole table's, IndexError (no line) when empty.
    Table(&'a MTable),
    /// An ndarray: `len` = first axis, sum of the row buffers = `nbytes`; rows have no `columns`.
    Array { first: usize, nbytes: u64 },
}

/// `Column.nbytes` of one MTable column (a MaskedColumn counts its data only; text is `<U{width}`, width >= 1).
fn column_nbytes(d: &MData) -> u64 {
    match d {
        MData::F64(v) => 8 * v.len() as u64,
        MData::I64(v) => 8 * v.len() as u64,
        MData::F32(v) => 4 * v.len() as u64,
        MData::Bool(v) => v.len() as u64,
        MData::Str(v) => 4 * v.len() as u64 * v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1) as u64,
    }
}

/// `_nbytes(obj)`.
pub fn nbytes(obj: &Obj) -> Option<u64> { match obj { Obj::Array { nbytes, .. } => Some(*nbytes), _ => None } }

/// `_table_bytes(table)`.
pub fn table_bytes(obj: &Obj) -> Option<u64> {
    match obj {
        Obj::Table(t) => Some(t.cols.iter().map(|c| column_nbytes(&c.data)).sum()),
        Obj::TableInfo { nbytes, .. } => Some(*nbytes),
        _ => None,
    }
}

/// A `dap_models::Tab` as a table entry, over its Rust buffers (float64 / int64 values, text as `<U{max width}`).
pub fn tab_obj(t: &crate::dap_models::Tab) -> Obj<'static> {
    use crate::dap_models::TabCol;
    let n = t.len as u64;
    let nbytes = t.cols.iter().map(|c| match c {
        TabCol::Num(..) | TabCol::Int(..) => 8 * n,
        TabCol::Text(v) => 4 * n * v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1) as u64,
        TabCol::Other => 0,
    }).sum();
    Obj::TableInfo { rows: t.len, ncols: t.cols.len(), nbytes }
}

/// Python `repr(shape)`.
fn shape_repr(s: &[usize]) -> String {
    match s.len() { 1 => format!("({},)", s[0]), _ => format!("({})", s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")) }
}

/// `_desc(obj)`.
pub fn desc(obj: &Obj) -> Option<String> {
    match obj {
        Obj::Array { shape, dtype, nbytes } => Some(format!("shape={} dtype={dtype} nbytes_GiB={:.4}", shape_repr(shape), *nbytes as f64 / 1073741824.0)),
        _ => None,
    }
}

/// `_report_table_objects(stage, name, sequence)`: the table count, column count and the shallow size of the table
/// objects (Rust: the MTable and column structs, instead of `sys.getsizeof`).
pub fn report_table_objects<'a>(stage: &str, name: &str, sequence: impl Iterator<Item = &'a MTable>) -> Vec<String> {
    let (mut tables, mut columns, mut shallow) = (0usize, 0usize, 0usize);
    for t in sequence {
        tables += 1;
        columns += t.cols.len();
        shallow += std::mem::size_of::<MTable>() + t.cols.len() * std::mem::size_of::<crate::strong_priority::MCol>();
    }
    if tables > 0 {
        vec![format!("# MEM_OBJECTS {stage} {name} tables={tables} columns={columns} shallow_MiB={:.2}", shallow as f64 / 1048576.0)]
    } else { vec![] }
}

#[repr(C)]
struct Timespec { tv_sec: i64, tv_nsec: i64 }
extern "C" { fn clock_gettime(clk: i32, tp: *mut Timespec) -> i32; }

/// `time.monotonic()` (CLOCK_MONOTONIC).
pub fn monotonic() -> f64 {
    let mut t = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes one timespec into `t`.
    unsafe { clock_gettime(1, &mut t) };
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

/// The process measurements behind the `# MEM` line.
pub struct Proc { pub t: f64, pub status: Vec<(String, i64)>, pub uss: Option<i64>, pub figs_open: Option<usize>, pub cgroup: (Option<f64>, Option<f64>) }

impl Proc {
    /// Measured now. `figs_open` is `Some(0)`: pyplot is imported by the driver's modules (dap_tools), and the
    /// Rust figures are written and dropped at once, so no figure stays open.
    pub fn now() -> Result<Proc, String> {
        Ok(Proc { t: monotonic(), status: status_kib()?, uss: uss_kib()?, figs_open: Some(0), cgroup: cgroup_mib()? })
    }
}

/// `report(stage, arrays, lists, sps, max_arrays=16)` lines for the given measurements (no `_ENABLED` test).
/// `sps` is `sps.spectra` (name, array) in dict order, or None when `sps` is None / has no dict `spectra`.
pub fn report_lines(stage: &str, p: &Proc, arrays: &[(&str, Obj)], lists: &[(&str, Seq)], sps: Option<&[(&str, Obj)]>) -> Vec<String> {
    let get = |k: &str| p.status.iter().find(|(n, _)| n == k).map_or(0, |e| e.1) as f64;
    let mut bits = vec![format!("MEM {stage}"), format!("t={:.1}", p.t),
                        format!("RSS={:.3}GiB", get("VmRSS") / 1048576.0), format!("HWM={:.3}GiB", get("VmHWM") / 1048576.0)];
    if let Some(u) = p.uss { bits.push(format!("USS={:.3}GiB", u as f64 / 1048576.0)); }
    if let Some(n) = p.figs_open { bits.push(format!("FIGS_OPEN={n}")); }
    if let Some(cg) = p.cgroup.0 {
        bits.push(format!("CGROUP={:.3}GiB", cg / 1024.0));
        if let Some(m) = p.cgroup.1 { bits.push(format!("CGROUP_LIMIT={:.3}GiB", m / 1024.0)); }
    }
    let mut out = vec![format!("# {}", bits.join(" "))];
    for (name, obj) in arrays.iter().take(16) {
        if let Some(msg) = desc(obj) {
            out.push(format!("# MEM_ARRAY {stage} {name} {msg}"));
        } else if let (Obj::Table(t), Some(n)) = (obj, table_bytes(obj)) {
            out.push(format!("# MEM_TABLE {stage} {name} rows={} ncols={} column_nbytes_GiB={:.4}", t.len, t.cols.len(), n as f64 / 1073741824.0));
        } else if let Obj::TableInfo { rows, ncols, nbytes } = obj {
            out.push(format!("# MEM_TABLE {stage} {name} rows={rows} ncols={ncols} column_nbytes_GiB={:.4}", *nbytes as f64 / 1073741824.0));
        }
    }
    for (name, seq) in lists {
        let line = |len: usize, count: u64, last: Option<(u64, usize)>| {
            let extra = last.map_or(String::new(), |(b, nc)| format!(" last_table_columns_MiB={:.2} last_ncols={nc}", b as f64 / 1048576.0));
            format!("# MEM_LIST {stage} {name} len={len} ndarray_buffers_GiB={:.4}{extra}", count as f64 / 1073741824.0)
        };
        match seq {
            Seq::None => {}
            Seq::Acc(a) => {
                let s = a.memory_summary();
                out.push(format!("# MEM_ACC {stage} {name} rows={} chunks={} pending_tables={} batch_size={}", s.rows, s.chunks, s.pending_tables, s.batch_size));
                out.extend(report_table_objects(stage, name, a.profile_tables()));
            }
            Seq::Tables(v) => {
                let last = v.last().map(|t| (table_bytes(&Obj::Table(t)).unwrap(), t.cols.len()));
                out.push(line(v.len(), 0, last));
            }
            Seq::Table(t) => {
                if t.len > 0 { out.push(line(t.len, 0, Some((table_bytes(&Obj::Table(t)).unwrap(), t.cols.len())))); }
            }
            Seq::Array { first, nbytes } => out.push(line(*first, if *first > 0 { *nbytes } else { 0 }, None)),
        }
    }
    if let Some(spectra) = sps {
        let mut counted: Vec<(&str, u64, &Obj)> = spectra.iter().map(|(n, v)| (*n, nbytes(v).unwrap_or(0), v)).collect();
        counted.sort_by(|a, b| b.1.cmp(&a.1));
        let total: u64 = counted.iter().map(|c| c.1).sum();
        out.push(format!("# MEM_SPS {stage} spectra_arrays={} element_buffers_GiB={:.4}", counted.len(), total as f64 / 1073741824.0));
        for (name, _, val) in counted.iter().take(6) {
            if let Some(msg) = desc(val) { out.push(format!("# MEM_SPS_ARRAY {stage} {name} {msg}")); }
        }
    }
    out
}

/// `report(...)`: prints the lines when `LVMDAP_MEM_PROFILE` enables profiling.
pub fn report(stage: &str, arrays: &[(&str, Obj)], lists: &[(&str, Seq)], sps: Option<&[(&str, Obj)]>) -> Result<(), String> {
    if !enabled(std::env::var("LVMDAP_MEM_PROFILE").ok().as_deref()) { return Ok(()); }
    let p = Proc::now()?;
    for l in report_lines(stage, &p, arrays, lists, sps) { println!("{l}"); }
    use std::io::Write;
    let _ = std::io::stdout().flush();
    Ok(())
}

#[cfg(test)]
mod report_tests {
    use super::*;
    use crate::strong_priority::MCol;

    #[test]
    fn formats_as_python() {
        let p = Proc { t: 12.34, status: vec![("VmRSS".into(), 1048576), ("VmHWM".into(), 2097152)], uss: Some(524288), figs_open: Some(0), cgroup: (Some(2048.0), None) };
        let t = MTable { len: 2, cols: vec![MCol { name: "a".into(), data: MData::F64(vec![1.0, 2.0]), mask: None },
                                           MCol { name: "s".into(), data: MData::Str(vec!["ab".into(), "".into()]), mask: None }] };
        let tabs = vec![t.clone()];
        let l = report_lines("st", &p, &[("x", Obj::array(&[109, 12401], "float32")), ("v", Obj::array(&[5], "float64")), ("tab", Obj::Table(&t)), ("acc", Obj::Opaque)],
                             &[("m", Seq::Array { first: 109, nbytes: 1000 }), ("n", Seq::None), ("tl", Seq::Tables(&tabs)), ("e", Seq::Tables(&[]))], None);
        assert_eq!(l, vec![
            "# MEM st t=12.3 RSS=1.000GiB HWM=2.000GiB USS=0.500GiB FIGS_OPEN=0 CGROUP=2.000GiB".to_string(),
            "# MEM_ARRAY st x shape=(109, 12401) dtype=float32 nbytes_GiB=0.0050".into(),
            "# MEM_ARRAY st v shape=(5,) dtype=float64 nbytes_GiB=0.0000".into(),
            "# MEM_TABLE st tab rows=2 ncols=2 column_nbytes_GiB=0.0000".into(),
            "# MEM_LIST st m len=109 ndarray_buffers_GiB=0.0000".into(),
            "# MEM_LIST st tl len=1 ndarray_buffers_GiB=0.0000 last_table_columns_MiB=0.00 last_ncols=2".into(),
            "# MEM_LIST st e len=0 ndarray_buffers_GiB=0.0000".into(),
        ]);
        assert_eq!(table_bytes(&Obj::Table(&t)), Some(16 + 16));
    }
}
