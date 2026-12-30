//! Exact translations from `lvmdap._cmdline.local_runner` (LVM-DAP 2.1.6, 8d55494).
use crate::py_csv::{dict_reader, dict_to_list, format_record, split_lines_keepends, RowVal};
use crate::pyfits::{Header, Value};
use std::path::Path;

fn rs(p: &Path) -> String { crate::pyyaml_dump::py_repr_string(&p.to_string_lossy()).unwrap_or_default() }

/// Python `open()` errors as `Class: [Errno n] text: 'path'`.
pub(crate) fn os_err(e: &std::io::Error, p: &Path) -> String {
    match e.raw_os_error() {
        Some(2) => format!("FileNotFoundError: [Errno 2] No such file or directory: {}", rs(p)),
        Some(13) => format!("PermissionError: [Errno 13] Permission denied: {}", rs(p)),
        Some(21) => format!("IsADirectoryError: [Errno 21] Is a directory: {}", rs(p)),
        Some(20) => format!("NotADirectoryError: [Errno 20] Not a directory: {}", rs(p)),
        Some(17) => format!("FileExistsError: [Errno 17] File exists: {}", rs(p)),
        _ => format!("OSError: {e}"),
    }
}

/// Python `str(value)` of a header value.
pub(crate) fn py_str(v: &Value) -> Result<String, String> {
    Ok(match v {
        Value::Str(s) => s.clone(),
        Value::Int(i) | Value::NpInt(i) => i.to_string(),
        Value::Float(f) | Value::NpFloat(f) => crate::npcompat::py_repr_f64(*f),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        _ => return Err("Unsupported: str() of this header value type".into()),
    })
}

/// Python `str.strip()` whitespace.
pub(crate) fn strip(s: &str) -> &str { s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)) }

/// `local_runner.write_exposure_catalog(catalog, destination, header)`; `seed_catalog` is `pointing_type.SEED_CATALOG`.
/// On a DictWriter error the destination keeps the header line already written, as in Python.
pub fn write_exposure_catalog(catalog: &Path, destination: &Path, header: &Header, seed_catalog: &Path) -> Result<(), String> {
    let exposure = match header.get("EXPOSURE") { None => String::new(), Some(v) => strip(&py_str(v)?).to_string() };
    let source = if catalog.exists() { catalog } else { seed_catalog };
    let bytes = std::fs::read(source).map_err(|e| os_err(&e, source))?;
    let text = String::from_utf8(bytes).map_err(|_| "Unsupported: non-UTF-8 catalogue (UnicodeDecodeError text not replicated)".to_string())?;
    let lines = split_lines_keepends(&text);
    let (fields, rows) = dict_reader(&lines)?;
    let mut matches = Vec::new();
    for row in rows {
        match row.get("expnum") {
            None => return Err("KeyError: 'expnum'".into()),
            Some(RowVal::None) => return Err("AttributeError: 'NoneType' object has no attribute 'strip'".into()),
            Some(RowVal::List(_)) => unreachable!(),
            Some(RowVal::Str(s)) => if strip(s) == exposure { matches.push(row.clone()); },
        }
    }
    if matches.len() != 1 {
        return Err(format!("ValueError: Expected one Local Volume row for exposure {exposure} in {}", catalog.display()));
    }
    let mut row = matches.remove(0);
    let object = header.get("OBJECT").ok_or("KeyError: \"Keyword 'OBJECT' not found.\"")?;
    row.set(Some("target"), RowVal::Str(strip(&py_str(object)?).to_string()));
    let fields = fields.expect("rows imply fieldnames");
    let mut out = String::new();
    out.push_str(&format_record(&fields));                // writeheader
    let body = dict_to_list(&fields, &row);
    if let Ok(values) = &body { out.push_str(&format_record(values)); }
    std::fs::write(destination, out.as_bytes()).map_err(|e| os_err(&e, destination))?;
    body.map(|_| ())
}

pub const CLOUDS: [&str; 3] = ["LMC", "SMC", "MagBridge"];

/// Python `shlex.quote` (unsafe characters: anything outside ASCII `\w@%+=:,./-`).
pub fn shlex_quote(s: &str) -> String {
    if s.is_empty() { return "''".into(); }
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c)) { return s.to_string(); }
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

/// `local_runner.run_command(command, env)`: prints `shlex.join(command)` (flushed) and returns the exit status
/// (negative signal number when the child is killed, as subprocess reports it).
pub fn run_command(command: &[String], env: &[(String, String)]) -> Result<i64, String> {
    use std::io::Write;
    println!("{}", command.iter().map(|c| shlex_quote(c)).collect::<Vec<_>>().join(" "));
    std::io::stdout().flush().ok();
    let status = std::process::Command::new(&command[0]).args(&command[1..]).env_clear().envs(env.iter().cloned())
        .status().map_err(|e| os_err(&e, Path::new(&command[0])))?;
    use std::os::unix::process::ExitStatusExt;
    Ok(match status.code() { Some(c) => c as i64, None => -(status.signal().unwrap_or(0) as i64) })
}

fn truthy(v: &crate::pyyaml_dump::PyVal) -> bool {
    use crate::pyyaml_dump::PyVal as P;
    match v {
        P::None => false, P::Bool(b) | P::NpBool(b) => *b, P::Int(i) | P::NpInt64(i) => *i != 0,
        P::Float(f) | P::NpFloat64(f) => *f != 0.0, P::Str(s) => !s.is_empty(),
        P::List(l) | P::Tuple(l) => !l.is_empty(), P::Dict(d) => !d.is_empty(),
        #[allow(unreachable_patterns)] _ => true,
    }
}

fn dict_get<'a>(d: &'a [(crate::pyyaml_dump::PyVal, crate::pyyaml_dump::PyVal)], k: &str) -> Option<&'a crate::pyyaml_dump::PyVal> {
    d.iter().find(|(kk, _)| matches!(kk, crate::pyyaml_dump::PyVal::Str(s) if s == k)).map(|(_, v)| v)
}

fn dict_set(d: &mut Vec<(crate::pyyaml_dump::PyVal, crate::pyyaml_dump::PyVal)>, k: &str, v: crate::pyyaml_dump::PyVal) {
    match d.iter_mut().find(|(kk, _)| matches!(kk, crate::pyyaml_dump::PyVal::Str(s) if s == k)) {
        Some(e) => e.1 = v,
        None => d.push((crate::pyyaml_dump::PyVal::Str(k.into()), v)),
    }
}

/// `tempfile.TemporaryDirectory()`: `<gettempdir()>/tmpXXXXXXXX`, mode 0700, removed afterwards.
struct TempDir(std::path::PathBuf);
impl TempDir {
    fn new() -> Result<Self, String> {
        use std::os::unix::fs::DirBuilderExt;
        let base = std::env::var_os("TMPDIR").map(std::path::PathBuf::from).filter(|p| p.is_dir()).unwrap_or_else(|| "/tmp".into());
        let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789_";
        let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
            ^ (std::process::id() as u64) << 32;
        for _ in 0..100 {
            let name: String = (0..8).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                                alphabet[((seed >> 33) % 37) as usize] as char }).collect();
            let p = base.join(format!("tmp{name}"));
            match std::fs::DirBuilder::new().mode(0o700).create(&p) {
                Ok(()) => return Ok(TempDir(p)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(os_err(&e, &p)),
            }
        }
        Err("FileExistsError: No usable temporary directory name found".into())
    }
}
impl Drop for TempDir { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// `_stellar_sigma_settings` of dap_core (c5c79ca) on a `stellar_sigma` value: None (unset or null) keeps `sigma`,
/// otherwise the four floats [start, step, min, max]. Not gated by a feature, so `lvm-dap-run` can validate it.
pub fn stellar_sigma_values(stellar_sigma: Option<&crate::pyyaml_dump::PyVal>) -> Result<Option<[f64; 4]>, String> {
    use crate::pyyaml_dump::PyVal;
    let Some(values) = stellar_sigma else { return Ok(None) };
    let four = "ValueError: stellar_sigma needs four numbers: start, step, min, max";
    // `[float(value) for value in values]`: lists and tuples by element, strings by character
    let items: Vec<PyVal> = match values {
        PyVal::None => return Ok(None),
        PyVal::List(l) | PyVal::Tuple(l) => l.clone(),
        PyVal::Str(t) => t.chars().map(|c| PyVal::Str(c.to_string())).collect(),
        PyVal::Dict(_) | PyVal::Other(_) => return Err("Unsupported: stellar_sigma given as a mapping or object".into()),
        _ => return Err(four.into()),
    };
    let mut v = Vec::with_capacity(items.len());
    for it in &items {
        // Python float(); any TypeError or ValueError becomes the four-numbers error
        let x = match it {
            PyVal::Float(f) | PyVal::NpFloat64(f) => Some(*f),
            PyVal::Int(i) | PyVal::NpInt64(i) => Some(*i as f64),
            PyVal::Bool(b) | PyVal::NpBool(b) => Some(*b as i64 as f64),
            PyVal::Str(s) => crate::dap_models::py_float(s),
            PyVal::Other(_) => return Err("Unsupported: float() of an arbitrary object".into()),
            _ => None,
        };
        match x { Some(x) => v.push(x), None => return Err(four.into()) }
    }
    if v.len() != 4 || !v.iter().all(|x| x.is_finite()) || v[1] < 0.0 || !(0.0 <= v[2] && v[2] <= v[0] && v[0] <= v[3]) {
        return Err("ValueError: stellar_sigma needs start, step, min, max with 0 <= min <= start <= max".into());
    }
    Ok(Some([v[0], v[1], v[2], v[3]]))
}

/// Rust only (owner 2026-12-30): sets `stellar_sigma` from `stellar_sigma_<kind>` (kind `cloud`; the function also
/// accepts other kinds for tests) when
/// `stellar_sigma` is null or absent and `stellar_sigma_<kind>` is set, and opens a null
/// `stellar_grid_self_sigma_range` to its upper limit. Returns whether the YAML changed.
pub fn stellar_sigma_by_pointing(d: &mut Vec<(crate::pyyaml_dump::PyVal, crate::pyyaml_dump::PyVal)>, kind: &str) -> Result<bool, String> {
    use crate::pyyaml_dump::PyVal as P;
    let unset = |d: &[(P, P)], k: &str| matches!(dict_get(d, k), None | Some(P::None));
    let key = format!("stellar_sigma_{kind}");
    if !unset(d, "stellar_sigma") || unset(d, &key) { return Ok(false); }
    let v = dict_get(d, &key).unwrap().clone();
    let high = stellar_sigma_values(Some(&v)).map_err(|e| format!("{key}: {e}"))?.map_or(f64::NAN, |s| s[3]);
    dict_set(d, "stellar_sigma", v.clone());
    if unset(d, "stellar_grid_self_sigma_range") { dict_set(d, "stellar_grid_self_sigma_range", P::Float(high)); }
    println!("# Stellar sigma* by pointing ({kind}): stellar_sigma = {}, grid sigma* half width {}",
             crate::pyyaml_dump::py_str(&v)?, crate::pyyaml_dump::py_str(dict_get(d, "stellar_grid_self_sigma_range").unwrap())?);
    Ok(true)
}

/// `local_runner.run_prepared(...)`. `bin_dir` is `Path(sys.executable).parent` of the Python original (the
/// directory of the DAP commands); `seed_catalog` is `pointing_type.SEED_CATALOG`.
#[allow(clippy::too_many_arguments)]
pub fn run_prepared(lvm_file: &str, label: &str, target_yaml: &Path, output: &Path, catalog: &Path, lv: bool, profile: Option<&str>,
                    workers: i64, env: &[(String, String)], pointing_note: Option<&crate::pyyaml_dump::PyVal>, bin_dir: &Path,
                    seed_catalog: &Path) -> Result<i64, String> {
    use crate::pyyaml_dump::PyVal as P;
    let ps = |p: &Path| p.to_string_lossy().into_owned();
    let mut lv = lv;
    let mut target_yaml = target_yaml.to_path_buf();
    let mut config = crate::pyyaml_load::safe_load_file(&ps(&target_yaml))?;
    let P::Dict(ref mut d) = config else {
        return Err(format!("AttributeError: '{}' object has no attribute 'get'", crate::yaml_edit::py_type_name(&config)?));
    };
    let cloud = matches!(dict_get(d, "gas_prior_source"), Some(P::Str(s)) if CLOUDS.contains(&s.as_str()));
    if cloud { dict_set(d, "gaia_star_cleaning", P::Bool(true)); }
    let note = pointing_note.filter(|v| truthy(v));
    if let Some(n) = note { dict_set(d, "pointing_note", n.clone()); }
    // Rust only (owner 2026-12-30, not in Python local_runner): stellar sigma* limit of the Magellanic Cloud
    // pointings. When the YAML leaves `stellar_sigma` null, they take `stellar_sigma_cloud`; Milky Way pointings
    // keep `sigma` (30 km/s in the survey YAML). The grid half width in sigma* (`stellar_grid_self_sigma_range`,
    // when null) opens to the upper limit. The gas width limit stays sigma[3]. A null or absent
    // `stellar_sigma_cloud` leaves the YAML unchanged.
    // Local Volume galaxies are not set here: their refit (lvm-dap-clean-st-mw) already widens `sigma` to
    // [sigma[0], 10, sigma[2], 300] for stars and gas, and a first-pass `stellar_sigma` would cap the stars there.
    let sigma_by_pointing = if cloud { stellar_sigma_by_pointing(d, "cloud")? } else { false };
    if cloud || note.is_some() || sigma_by_pointing {
        crate::yaml_edit::local_runner_write_yaml(&ps(&target_yaml), &config)?;
    }
    if cloud || note.is_some() {
        lv = false;
    }
    let mut header = None;
    if lv {
        let h = crate::pyfits::read_hdus_raw(Path::new(lvm_file)).map_err(|e| match e {
            crate::pyfits::FitsError::Io(e) => os_err(&e, Path::new(lvm_file)),
            e => format!("Unsupported: fits.getheader: {e:?}"),
        })?.into_iter().next().ok_or("IndexError: list index out of range")?.0;
        let object = match h.get("OBJECT") { None => String::new(), Some(v) => py_str(v)? };
        if strip(&object).is_empty() {
            eprintln!("{label}: Local Volume pointing has no OBJECT, using a single pass");
            lv = false;
        }
        header = Some(h);
    }
    let mut preliminary = None;
    if lv {
        let pre = pjoin(output, &format!("preliminar_tmp_{label}"));
        match std::fs::create_dir(&pre) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && pre.is_dir() => {}
            Err(e) => return Err(os_err(&e, &pre)),
        }
        let pre_yaml = pjoin(&pre, &format!("{label}.yaml"));
        let P::Dict(ref mut d) = config else { unreachable!() };
        dict_set(d, "output_path", P::Str(ps(&pre)));
        crate::yaml_edit::local_runner_write_yaml(&ps(&pre_yaml), &config)?;
        std::fs::remove_file(&target_yaml).map_err(|e| os_err(&e, &target_yaml))?;
        target_yaml = pre_yaml;
        preliminary = Some(pre);
    }
    let mut dap = vec![ps(&pjoin(bin_dir, "lvm-dap-conf")), lvm_file.to_string(), label.to_string(), ps(&target_yaml)];
    if let Some(p) = profile { dap.extend(["--output-profile".to_string(), p.to_string()]); }
    dap.extend(["--fiber-workers".to_string(), workers.to_string()]);
    let status = run_command(&dap, env)?;
    if !lv { return Ok(status); }
    let pre = preliminary.unwrap();
    if status != 0 {
        eprintln!("{label}: first-pass output is in {}", ps(&pre));
        return Ok(status);
    }
    let first_pass = [pjoin(&pre, &format!("{label}.dap.fits.gz")), pjoin(&pre, &format!("{label}.dap.fits"))].into_iter().find(|p| p.is_file());
    let Some(first_pass) = first_pass else {
        eprintln!("{label}: first-pass DAP is missing in {}", ps(&pre));
        return Ok(1);
    };
    let P::Dict(ref mut d) = config else { unreachable!() };
    dict_set(d, "fiber_workers", P::Int(workers));
    if let Some(p) = profile { dict_set(d, "output_profile", P::Str(p.to_string())); }
    crate::yaml_edit::local_runner_write_yaml(&ps(&target_yaml), &config)?;
    let status = {
        let tmp = TempDir::new()?;
        let exposure_catalog = pjoin(&tmp.0, &path_name(catalog));
        write_exposure_catalog(catalog, &exposure_catalog, header.as_ref().unwrap(), seed_catalog)?;
        run_command(&[ps(&pjoin(bin_dir, "lvm-dap-clean-st-mw")), ps(&first_pass), ps(&target_yaml), ps(output),
                      "--catalog-cache".to_string(), ps(&exposure_catalog)], env)?
    };
    if status != 0 || !pjoin(output, &path_name(&first_pass)).is_file() {
        eprintln!("{label}: refit incomplete, first-pass output is in {}", ps(&pre));
        return Ok(if status != 0 { status } else { 1 });
    }
    Ok(0)
}

// ---------------------------------------------------------------- pathlib / posixpath (Python 3.12)

/// `str(PurePosixPath(s))`: empty and `.` parts dropped, exactly two leading slashes kept, `''` → `'.'`.
pub fn py_path_str(s: &str) -> String {
    let (root, rel) = if !s.starts_with('/') { ("", s) }
                      else if !s[1..].starts_with('/') || s[2..].starts_with('/') { ("/", &s[1..]) }
                      else { ("//", &s[2..]) };
    let tail: Vec<&str> = rel.split('/').filter(|x| !x.is_empty() && *x != ".").collect();
    let r = format!("{root}{}", tail.join("/"));
    if r.is_empty() { ".".into() } else { r }
}

/// `path / name` (an absolute `name` replaces `path`).
pub fn pjoin(path: &Path, name: &str) -> std::path::PathBuf {
    let a = py_path_str(&path.to_string_lossy());
    let j = if name.starts_with('/') { name.to_string() }
            else if a == "." { name.to_string() }
            else if a.ends_with('/') { format!("{a}{name}") } else { format!("{a}/{name}") };
    py_path_str(&j).into()
}

/// `PurePath.name`.
pub fn path_name(path: &Path) -> String {
    let s = py_path_str(&path.to_string_lossy());
    if s == "." || s.trim_start_matches('/').is_empty() { return String::new(); }
    s.rsplit('/').next().unwrap_or("").to_string()
}

/// `Path.expanduser()` with the HOME of `environ` (`~user` forms and a missing HOME are refused).
pub fn py_expanduser(s: &str, environ: &[(String, String)]) -> Result<String, String> {
    let p = py_path_str(s);
    if p.starts_with('/') || p == "." { return Ok(p); }
    let (first, rest) = match p.split_once('/') { Some((a, b)) => (a, b), None => (p.as_str(), "") };
    if !first.starts_with('~') { return Ok(p); }
    if first != "~" { return Err("Unsupported: Path.expanduser of ~user".into()); }
    let home = environ.iter().find(|(k, _)| k == "HOME").map(|(_, v)| v.clone())
        .ok_or("Unsupported: Path.expanduser without HOME")?;
    let userhome = home.trim_end_matches('/');
    let homedir = if userhome.is_empty() { "/".to_string() } else { userhome.to_string() };
    if homedir.starts_with('~') { return Err("RuntimeError: Could not determine home directory.".into()); }
    let hp = py_path_str(&homedir);
    Ok(if rest.is_empty() { hp } else if hp.ends_with('/') { format!("{hp}{rest}") } else { format!("{hp}/{rest}") })
}

fn pp_join(a: &str, b: &str) -> String {
    if b.starts_with('/') { b.to_string() } else if a.is_empty() || a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

fn pp_split(p: &str) -> (String, String) {
    let i = p.rfind('/').map_or(0, |i| i + 1);
    let (head, tail) = (&p[..i], &p[i..]);
    let head = if !head.is_empty() && !head.bytes().all(|c| c == b'/') { head.trim_end_matches('/') } else { head };
    (head.to_string(), tail.to_string())
}

/// `posixpath.normpath`.
pub fn py_normpath(path: &str) -> String {
    if path.is_empty() { return ".".into(); }
    let initial = if path.starts_with("//") && !path.starts_with("///") { 2 } else if path.starts_with('/') { 1 } else { 0 };
    let mut comps: Vec<&str> = vec![];
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." { continue; }
        if comp != ".." || (initial == 0 && comps.is_empty()) || comps.last() == Some(&"..") { comps.push(comp); }
        else if !comps.is_empty() { comps.pop(); }
    }
    let r = format!("{}{}", "/".repeat(initial), comps.join("/"));
    if r.is_empty() { ".".into() } else { r }
}

fn join_real_path(mut path: String, rest: &str, seen: &mut std::collections::HashMap<String, Option<String>>)
                  -> Result<(String, bool), String> {
    let mut rest = rest.to_string();
    if rest.starts_with('/') { rest = rest[1..].to_string(); path = "/".into(); }
    while !rest.is_empty() {
        let (name, r) = match rest.split_once('/') { Some((a, b)) => (a.to_string(), b.to_string()), None => (rest.clone(), String::new()) };
        rest = r;
        if name.is_empty() || name == "." { continue; }
        if name == ".." {
            if !path.is_empty() {
                let (h, n) = pp_split(&path);
                path = h;
                if n == ".." { path = pp_join(&pp_join(&path, ".."), ".."); }
            } else {
                path = "..".into();
            }
            continue;
        }
        let newpath = pp_join(&path, &name);
        let is_link = std::fs::symlink_metadata(&newpath).map(|m| m.file_type().is_symlink()).unwrap_or(false);
        if !is_link { path = newpath; continue; }
        if let Some(v) = seen.get(&newpath) {
            match v {
                Some(p) => { path = p.clone(); continue; }
                None => return Ok((pp_join(&newpath, &rest), false)),
            }
        }
        seen.insert(newpath.clone(), None);
        let target = std::fs::read_link(&newpath).map_err(|e| os_err(&e, Path::new(&newpath)))?;
        let target = target.to_str().ok_or("Unsupported: non-UTF-8 symlink target")?.to_string();
        let (p, ok) = join_real_path(path, &target, seen)?;
        path = p;
        if !ok { return Ok((pp_join(&path, &rest), false)); }
        seen.insert(newpath, Some(path.clone()));
    }
    Ok((path, true))
}

/// `Path(s).resolve()` (strict=False): `os.path.realpath`, then a `stat` that turns a symlink loop into RuntimeError.
pub fn py_resolve(s: &str) -> Result<String, String> {
    let s = py_path_str(s);
    let (path, _) = join_real_path(String::new(), &s, &mut Default::default())?;
    let abs = if path.starts_with('/') { path } else {
        let cwd = std::env::current_dir().map_err(|e| format!("OSError: {e}"))?;
        pp_join(cwd.to_str().ok_or("Unsupported: non-UTF-8 cwd")?, &path)
    };
    let p = py_path_str(&py_normpath(&abs));
    if let Err(e) = std::fs::metadata(&p) {
        if e.raw_os_error() == Some(40) {
            return Err(format!("RuntimeError: Symlink loop from {}", crate::pyyaml_dump::py_repr_string(&p).unwrap_or_default()));
        }
    }
    Ok(p)
}

/// `Path(p).mkdir(parents=True, exist_ok=True)`.
pub fn py_mkdir_parents(p: &str) -> Result<(), String> {
    let pp = Path::new(p);
    match std::fs::create_dir(pp) {
        Ok(()) => Ok(()),
        Err(e) if e.raw_os_error() == Some(2) => {
            let parent = match p.rfind('/') { Some(0) => "/".to_string(), Some(i) => p[..i].to_string(), None => ".".to_string() };
            let parent = if p.starts_with("//") && p[2..].find('/').is_none() { "//".to_string() } else { parent };
            if parent == p { return Err(os_err(&e, pp)); }
            py_mkdir_parents(&parent)?;
            match std::fs::create_dir(pp) {
                Ok(()) => Ok(()),
                Err(e) if e.raw_os_error() == Some(2) => Err(os_err(&e, pp)),
                Err(e) => if pp.is_dir() { Ok(()) } else { Err(os_err(&e, pp)) },
            }
        }
        Err(e) => if pp.is_dir() { Ok(()) } else { Err(os_err(&e, pp)) },
    }
}

// ---------------------------------------------------------------- main

/// Outcome of `local_runner.main`: its return value, a `SystemExit` from argparse (code, stdout, stderr), or an
/// uncaught exception `Type: message`.
#[derive(Debug, PartialEq)]
pub enum MainResult { Return(i64), Exit(i32, String, String), Exception(String) }

const MAIN_OPT_PARTS: [&str; 9] = ["[-h]", "--rsp-file RSP_FILE", "--rsp-nl-file RSP_NL_FILE", "--output-path OUTPUT_PATH",
    "[--gaia-cache-dir GAIA_CACHE_DIR]", "[--yaml YAML]", "[--output-profile {compact,full}]",
    "[--fiber-workers FIBER_WORKERS]", "[--catalog-cache CATALOG_CACHE]"];
const MAIN_POS_PARTS: [&str; 2] = ["lvm_file", "label"];
const MAIN_OPTIONS: [&[&str]; 9] = [&["-h", "--help"], &["--rsp-file"], &["--rsp-nl-file"], &["--output-path"],
    &["--gaia-cache-dir"], &["--yaml"], &["--output-profile"], &["--fiber-workers"], &["--catalog-cache"]];
const MAIN_NARGS: [usize; 9] = [0, 1, 1, 1, 1, 1, 1, 1, 1];
/// The pinned parser's help after the usage line (description=`__doc__`, 80 terminal columns).
const MAIN_HELP_BODY: &str = "\nPrepare an exposure YAML with set-z and run LVM-DAP locally. The runner calls
set-z, selects the Cloud or Local Volume workflow, and launches the DAP in the
same environment.

positional arguments:
  lvm_file
  label

options:
  -h, --help            show this help message and exit
  --rsp-file RSP_FILE
  --rsp-nl-file RSP_NL_FILE
  --output-path OUTPUT_PATH
  --gaia-cache-dir GAIA_CACHE_DIR
  --yaml YAML
  --output-profile {compact,full}
  --fiber-workers FIBER_WORKERS
  --catalog-cache CATALOG_CACHE
";
pub const DEFAULT_CATALOG: &str = "~/.cache/lvmdap/lvm_LV_galaxies.csv";

/// `int(s)` as argparse `type=int` applies it; `None`: ValueError.
pub(crate) fn cli_int(s: &str) -> Result<Option<i64>, String> {
    let t = s.trim_matches(crate::py_textio::py_isspace);
    match crate::py_textio::py_int(t) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.starts_with("ValueError") => Ok(None),
        Err(e) => Err(format!("Unsupported: {e}")),
    }
}

/// `subprocess.run(command, env=env, stdout=PIPE, text=True)`: (returncode, stdout with universal newlines).
fn run_capture(command: &[String], env: &[(String, String)]) -> Result<(i64, String), String> {
    use std::os::unix::process::ExitStatusExt;
    let out = std::process::Command::new(&command[0]).args(&command[1..]).env_clear().envs(env.iter().cloned())
        .stdin(std::process::Stdio::inherit()).stderr(std::process::Stdio::inherit()).output()
        .map_err(|e| os_err(&e, Path::new(&command[0])))?;
    let code = match out.status.code() { Some(c) => c as i64, None => -(out.status.signal().unwrap_or(0) as i64) };
    let text = String::from_utf8(out.stdout).map_err(|_| "Unsupported: undecodable pointing-type output".to_string())?;
    Ok((code, text.replace("\r\n", "\n").replace('\r', "\n")))
}

/// `local_runner.main(argv)`, with `sys.argv[0]` basename `prog`. `root` is `Path(__file__).resolve().parents[2]`
/// (the installation holding `_legacy`), `bin_dir` is `Path(sys.executable).parent`, `environ` is `os.environ`
/// and `seed_catalog` is `pointing_type.SEED_CATALOG`. Commands print their shlex line to stdout as they start;
/// argparse exits return their texts instead of printing them.
pub fn local_runner_main(prog: &str, argv: &[String], root: &Path, bin_dir: &Path, environ: &[(String, String)],
                         seed_catalog: &Path) -> MainResult {
    use crate::py_argparse::{CheckErr, ParseErr, Parser};
    use crate::pyyaml_dump::PyVal as P;
    let usage = crate::py_argparse::wrap_usage(prog, &MAIN_OPT_PARTS, &MAIN_POS_PARTS, 78);
    let help = format!("{usage}{MAIN_HELP_BODY}");
    let rsq = |s: &str| crate::pyyaml_dump::py_repr_string(s).unwrap_or_default();
    let check = |k: usize, args: &[String]| -> Result<(), CheckErr> {
        match k {
            6 if args[0] != "compact" && args[0] != "full" =>
                Err(CheckErr::Arg(format!("invalid choice: {} (choose from compact, full)", rsq(&args[0])))),
            7 => match cli_int(&args[0]) {
                Ok(Some(_)) => Ok(()),
                Ok(None) => Err(CheckErr::Arg(format!("invalid int value: {}", rsq(&args[0])))),
                Err(e) => Err(CheckErr::Exc(e)),
            },
            _ => Ok(()),
        }
    };
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &MAIN_POS_PARTS, options: &MAIN_OPTIONS,
                          known: false, nargs: &MAIN_NARGS, check: Some(&check), required: &[1, 2, 3] };
    let a = match parser.parse_ex(argv) {
        Ok(a) => a,
        Err(ParseErr::Exit((c, o, e))) => return MainResult::Exit(c, o, e),
        Err(ParseErr::Exception(e)) => return MainResult::Exception(e),
    };
    let perr = |msg: &str| MainResult::Exit(2, String::new(), format!("{usage}{prog}: error: {msg}\n"));
    let val = |k: usize| a.values[k].as_ref().map(|v| py_path_str(&v[0]));
    let ps = |p: &Path| p.to_string_lossy().into_owned();
    let legacy = pjoin(root, "_legacy");
    let body = || -> Result<Result<i64, MainResult>, String> {
        let catalog = py_resolve(&py_expanduser(&val(8).unwrap_or_else(|| py_path_str(DEFAULT_CATALOG)), environ)?)?;
        if Path::new(&catalog).is_dir() {
            return Ok(Err(perr("--catalog-cache expects a Local Volume CSV. Use --gaia-cache-dir for a directory.")));
        }
        let yaml_path = py_expanduser(&val(5).unwrap_or_else(|| ps(&pjoin(&legacy, "lvm-dap_SN5_general_2.1.6.yaml"))), environ)?;
        let mut config = crate::pyyaml_load::safe_load_file(&yaml_path)?;
        let P::Dict(ref mut d) = config else { return Ok(Err(perr("The generic YAML must contain a mapping"))) };
        let output = py_resolve(&py_expanduser(&val(3).unwrap(), environ)?)?;
        let rsp = py_resolve(&py_expanduser(&val(1).unwrap(), environ)?)?;
        let rsp_nl = py_resolve(&py_expanduser(&val(2).unwrap(), environ)?)?;
        dict_set(d, "lvmdap_dir", P::Str(ps(root)));
        dict_set(d, "rsp-file", P::Str(rsp));
        dict_set(d, "rsp-nl-file", P::Str(rsp_nl));
        dict_set(d, "output_path", P::Str(output.clone()));
        if let Some(g) = val(4) { dict_set(d, "gaia_cache_dir", P::Str(py_resolve(&py_expanduser(&g, environ)?)?)); }
        py_mkdir_parents(&output)?;
        let label = &a.positionals[1];
        let out = Path::new(&output);
        let generic_yaml = pjoin(out, &format!("{label}.generic.yaml"));
        let target_yaml = pjoin(out, &format!("{label}.yaml"));
        crate::yaml_edit::local_runner_write_yaml(&ps(&generic_yaml), &config)?;
        let mut env = environ.to_vec();
        let path_old = env.iter().find(|(k, _)| k == "PATH").map(|(_, v)| v.clone()).unwrap_or_else(|| "/bin:/usr/bin".into());
        let new_path = format!("{}:{path_old}", ps(bin_dir));
        match env.iter_mut().find(|(k, _)| k == "PATH") { Some(e) => e.1 = new_path, None => env.push(("PATH".into(), new_path)) }
        let lvm_file = py_resolve(&py_expanduser(&py_path_str(&a.positionals[0]), environ)?)?;
        let set_z = vec![ps(&pjoin(bin_dir, "lvm-dap-yaml-set-z")), lvm_file.clone(), ps(&pjoin(&legacy, "gaia_rv_map.fits")),
                         ps(&generic_yaml), ps(&target_yaml), "--nsigma".into(), "1".into(), "--sigma-floor".into(), "1000".into(),
                         "--gas-regions".into(), ps(&pjoin(&legacy, "gas_regions.yaml"))];
        let status = run_command(&set_z, &env)?;
        if status != 0 { return Ok(Ok(status)); }
        let target = crate::pyyaml_load::safe_load_file(&ps(&target_yaml))?;
        let P::Dict(ref t) = target else {
            return Err(format!("AttributeError: '{}' object has no attribute 'get'", crate::yaml_edit::py_type_name(&target)?));
        };
        let mut lv = false;
        let mut pointing_note: Option<P> = None;
        let cloud = matches!(dict_get(t, "gas_prior_source"), Some(P::Str(s)) if CLOUDS.contains(&s.as_str()));
        if !cloud {
            let mut pointing = vec![ps(&pjoin(bin_dir, "lvm-dap-pointing-type")), lvm_file.clone(), "--catalog-cache".into(), catalog.clone()];
            if let Some(r) = dict_get(t, "gaia_radius") { pointing.extend(["--radius-deg".to_string(), crate::pyyaml_dump::py_str(r)?]); }
            let (code, stdout) = run_capture(&pointing, &env)?;
            if code != 0 { return Ok(Ok(code)); }
            let classification = crate::py_json::loads(&stdout)?;
            let P::Dict(ref c) = classification else {
                return Err(match &classification {
                    P::List(_) => "TypeError: list indices must be integers or slices, not str".into(),
                    P::Str(_) => "TypeError: string indices must be integers, not 'str'".into(),
                    o => format!("TypeError: '{}' object is not subscriptable", crate::yaml_edit::py_type_name(o)?),
                });
            };
            let ty = dict_get(c, "type").ok_or("KeyError: 'type'")?;
            lv = matches!(ty, P::Str(s) if s == "lv");
            pointing_note = dict_get(c, "note").cloned();
        }
        let workers = a.values[7].as_ref().map_or(1, |v| cli_int(&v[0]).ok().flatten().expect("checked by the parser"));
        let profile = a.values[6].as_ref().map(|v| v[0].as_str());
        run_prepared(&lvm_file, label, &target_yaml, out, Path::new(&catalog), lv, profile, workers, &env,
                     pointing_note.as_ref(), bin_dir, seed_catalog).map(Ok)
    };
    match body() {
        Ok(Ok(code)) => MainResult::Return(code),
        Ok(Err(exit)) => exit,
        Err(e) => MainResult::Exception(e),
    }
}

#[cfg(test)]
mod stellar_sigma_by_pointing_tests {
    use super::*;
    use crate::pyyaml_dump::PyVal as P;

    fn yaml(stellar: P, range: P) -> Vec<(P, P)> {
        let l = |v: &[f64]| P::List(v.iter().map(|&x| P::Float(x)).collect());
        vec![(P::Str("sigma".into()), l(&[1.0, 5.0, 0.1, 30.0])), (P::Str("stellar_sigma".into()), stellar),
             (P::Str("stellar_grid_self_sigma_range".into()), range),
             (P::Str("stellar_sigma_lv".into()), l(&[30.0, 10.0, 0.1, 150.0])),
             (P::Str("stellar_sigma_cloud".into()), l(&[30.0, 10.0, 0.1, 90.0]))]
    }

    #[test]
    fn lv_and_cloud_limits_and_explicit_values_win() {
        let get = |d: &[(P, P)], k: &str| dict_get(d, k).cloned();
        let mut d = yaml(P::None, P::None);
        assert!(stellar_sigma_by_pointing(&mut d, "lv").unwrap());
        assert_eq!(crate::pyyaml_dump::py_str(&get(&d, "stellar_sigma").unwrap()).unwrap(), "[30.0, 10.0, 0.1, 150.0]");
        assert!(matches!(get(&d, "stellar_grid_self_sigma_range"), Some(P::Float(x)) if x == 150.0));
        assert!(matches!(get(&d, "sigma"), Some(P::List(l)) if matches!(l[3], P::Float(x) if x == 30.0)));
        let mut d = yaml(P::None, P::Int(40));
        assert!(stellar_sigma_by_pointing(&mut d, "cloud").unwrap());
        assert!(matches!(get(&d, "stellar_grid_self_sigma_range"), Some(P::Int(40))));
        // an explicit stellar_sigma is kept
        let mut d = yaml(P::List(vec![P::Int(10), P::Int(5), P::Float(0.1), P::Int(60)]), P::None);
        assert!(!stellar_sigma_by_pointing(&mut d, "lv").unwrap());
        assert!(matches!(get(&d, "stellar_grid_self_sigma_range"), Some(P::None)));
        // a null per-type entry leaves the YAML unchanged; an invalid one is an error
        let mut d = yaml(P::None, P::None);
        dict_set(&mut d, "stellar_sigma_lv", P::None);
        assert!(!stellar_sigma_by_pointing(&mut d, "lv").unwrap());
        dict_set(&mut d, "stellar_sigma_lv", P::List(vec![P::Int(30), P::Int(10), P::Int(200), P::Int(150)]));
        assert!(stellar_sigma_by_pointing(&mut d, "lv").unwrap_err().starts_with("stellar_sigma_lv: ValueError"));
    }
}
