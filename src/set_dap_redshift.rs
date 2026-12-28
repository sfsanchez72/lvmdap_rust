//! `lvmdap/_cmdline/set_dap_redshift.py`: `gas_region_prior`.

/// One `rules['regions']` entry (YAML values already converted with `float()` / `str()`).
#[derive(Clone, Debug)]
pub struct GasRegion { pub name: String, pub ra_deg: f64, pub dec_deg: f64, pub radius_deg: f64, pub center_kms: f64, pub half_range_kms: f64 }

/// `rules['default']`.
#[derive(Clone, Debug)]
pub struct GasDefault { pub half_range_nsigma: f64, pub half_range_min_kms: f64, pub half_range_max_kms: f64, pub sigma_gaia_mixed_kms: f64 }

/// `gas_region_prior(rules, ra, dec, gaia_velocity, gaia_sigma, correction)` -> (centre, half-width, source).
/// Haversine distance as in NumPy: deg2rad = x * (pi/180), scalar `**2` through libm pow, clip, arcsin, rad2deg.
/// The haversine distance of `gas_region_prior` (degrees) between a region centre and the pointing.
pub fn region_distance(region_ra_deg: f64, region_dec_deg: f64, ra: f64, dec: f64) -> f64 {
    use crate::recipe_ports::libm_sq;
    const D2R: f64 = 0.017453292519943295;
    const R2D: f64 = 57.29577951308232;
    let (region_ra, region_dec) = (region_ra_deg * D2R, region_dec_deg * D2R);
    let (ra_rad, dec_rad) = (ra * D2R, dec * D2R);
    let hav = libm_sq(((dec_rad - region_dec) / 2.0).sin())
        + dec_rad.cos() * region_dec.cos() * libm_sq(((ra_rad - region_ra) / 2.0).sin());
    // np.clip(hav, 0, 1) = minimum(maximum(hav, 0), 1), NaN propagating
    let clipped = if hav.is_nan() { hav } else { hav.max(0.0).min(1.0) };
    (2.0 * clipped.sqrt().asin()) * R2D
}

pub fn gas_region_prior(regions: &[GasRegion], default: &GasDefault, ra: f64, dec: f64, gaia_velocity: f64, gaia_sigma: f64,
                        correction: f64) -> Result<(f64, f64, String), String> {
    for region in regions {
        let distance = region_distance(region.ra_deg, region.dec_deg, ra, dec);
        if distance <= region.radius_deg {
            let center = region.center_kms + correction;
            let halfwidth = region.half_range_kms;
            if !center.is_finite() || !halfwidth.is_finite() || halfwidth <= 0.0 {
                return Err(format!("ValueError: Invalid gas prior in region {}", region.name));
            }
            return Ok((center, halfwidth, region.name.clone()));
        }
    }
    if !gaia_sigma.is_finite() || gaia_sigma < 0.0 {
        return Err("ValueError: The raw Gaia dispersion is required outside configured gas regions".into());
    }
    let (factor, lo, hi, mixed) = (default.half_range_nsigma, default.half_range_min_kms, default.half_range_max_kms, default.sigma_gaia_mixed_kms);
    if ![factor, lo, hi, mixed].iter().all(|x| x.is_finite()) || !(factor > 0.0 && 0.0 < lo && lo <= hi && mixed > 0.0) {
        return Err("ValueError: Invalid default gas window settings".into());
    }
    let source = if gaia_sigma > mixed { "gaia-mixed" } else { "gaia" };
    let w = factor * gaia_sigma;
    Ok((gaia_velocity + correction, w.max(lo).min(hi), source.into()))
}


// ---------------------------------------------------------------------------------------------------------------
// `_main(cmd_args)` (`lvm-dap-yaml-set-z`)
// ---------------------------------------------------------------------------------------------------------------
use crate::pyyaml_dump::{py_repr_string, py_str, PyVal};

const C_KMS: f64 = 299792.00;
/// `HIERARCH WAVE HELIORV_SCI` as astropy's `Header.get` resolves it.
const HVCOR_CARD: &str = "WAVE HELIORV_SCI";
const HVCOR_KEY: &str = "HIERARCH WAVE HELIORV_SCI";

/// The help text after the usage (`format_help()` at an 80-column terminal, i.e. text width 78).
const HELP_BODY: &str = r#"lvm-dap-set-z LVM_FILE GAIA_RV_MAP.fits CONFIG_IN.YAML CONFIG_OUT.YAML

positional arguments:
  lvm_file              input LVM spectrum, used for the pointing and the
                        heliocentric correction
  gaia_rv_file          Gaia velocity map (FITS or ECSV) built by
                        gaia_velocity_map.py
  config_yaml           config_yaml with the fitting parameters (input)
  output_yaml           config_yaml with the updated redshift prior (output)

options:
  -h, --help            show this help message and exit
  -d, --debug           debugging mode. Defaults to false.
  --ra RA               RA in degrees, overriding the mean of the good fibres
  --dec DEC             DEC in degrees, overriding the mean of the good fibres
  --hvcor HVCOR         heliocentric velocity correction in km/s, overriding
                        'HIERARCH WAVE HELIORV_SCI'. Pass 0 to disable the
                        correction.
  --hvcor-sign {1.0,-1.0}
                        sign applied to HVCOR when converting Gaia
                        heliocentric velocity to the observed spectral frame.
                        Use -1 for standard LVM SFrames without heliocentric
                        wavelength correction. Defaults to -1.
  --ny-range NY_RANGE NY_RANGE
                        fibre range passed to read_PT, as in gen_output_model
  --nsigma NSIGMA       half-width of the search range, in units of the
                        velocity dispersion of the cell. Defaults to 3.
  --sigma-floor SIGMA_FLOOR
                        minimum velocity dispersion in km/s, applied when the
                        cell value is NaN or unusably small. Defaults to 20.
  --sigma-max SIGMA_MAX
                        cap on the velocity dispersion in km/s, to stop
                        contaminated cells opening an enormous search range.
                        Defaults to no cap.
  --z-del Z_DEL         step of the redshift grid. Defaults to the range
                        divided by --n-steps.
  --auto-z-del AUTO_Z_DEL
                        step of the auto_z grid. Defaults to --z-del.
  --n-steps N_STEPS     number of steps across the full range, used when
                        --z-del is not given. Defaults to 40.
  --weighted            use avg_vel_w / std_vel_intr (inverse-variance
                        weighted mean and error-corrected dispersion) instead
                        of avg_vel / std_vel
  --min-stars MIN_STARS
                        cells with fewer stars are treated as empty. Defaults
                        to 1.
  --max-sep MAX_SEP     fail if the nearest populated cell is farther than
                        this, in degrees. Defaults to no limit.
  --create-missing      create the YAML keys if they are absent, instead of
                        failing
  --dry-run             report the values but do not write the output YAML
  --gas-velocity-scale GAS_VELOCITY_SCALE
  --gas-half-range-kms GAS_HALF_RANGE_KMS
  --gas-regions FILE    YAML rules for observed-frame gas discovery windows
"#;
const OPT_PARTS: [&str; 21] = ["[-h]", "[-d]", "[--ra RA]", "[--dec DEC]", "[--hvcor HVCOR]", "[--hvcor-sign {1.0,-1.0}]",
    "[--ny-range NY_RANGE NY_RANGE]", "[--nsigma NSIGMA]", "[--sigma-floor SIGMA_FLOOR]", "[--sigma-max SIGMA_MAX]",
    "[--z-del Z_DEL]", "[--auto-z-del AUTO_Z_DEL]", "[--n-steps N_STEPS]", "[--weighted]", "[--min-stars MIN_STARS]",
    "[--max-sep MAX_SEP]", "[--create-missing]", "[--dry-run]", "[--gas-velocity-scale GAS_VELOCITY_SCALE]",
    "[--gas-half-range-kms GAS_HALF_RANGE_KMS]", "[--gas-regions FILE]"];
const POS_PARTS: [&str; 4] = ["lvm_file", "gaia_rv_file", "config_yaml", "output_yaml"];
const OPTIONS: [&[&str]; 21] = [&["-h", "--help"], &["-d", "--debug"], &["--ra"], &["--dec"], &["--hvcor"], &["--hvcor-sign"],
    &["--ny-range"], &["--nsigma"], &["--sigma-floor"], &["--sigma-max"], &["--z-del"], &["--auto-z-del"], &["--n-steps"],
    &["--weighted"], &["--min-stars"], &["--max-sep"], &["--create-missing"], &["--dry-run"], &["--gas-velocity-scale"],
    &["--gas-half-range-kms"], &["--gas-regions"]];
const NARGS: [usize; 21] = [0, 0, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1];

#[derive(Clone, Copy, PartialEq)]
enum Kind { Flag, F64, I64, PyF, Text }
fn kind(k: usize) -> Kind {
    match k { 0 | 1 | 13 | 16 | 17 => Kind::Flag, 6 | 12 | 14 => Kind::I64, 18 | 19 => Kind::PyF, 20 => Kind::Text, _ => Kind::F64 }
}

/// Python `float(s)` / `np.float64(s)` of a command-line string; `None` = ValueError.
pub(crate) fn str_float(s: &str) -> Result<Option<f64>, String> {
    if !s.is_ascii() { return Err("Unsupported: float() of non-ASCII text".into()); }
    let t = s.trim_matches(|c: char| crate::py_textio::py_isspace(c));
    let lower = t.to_ascii_lowercase();
    let body = lower.trim_start_matches(['+', '-']);
    if lower.len() - body.len() > 1 { return Ok(None); }
    if matches!(body, "inf" | "infinity" | "nan") {
        let v = if body == "nan" { f64::NAN } else { f64::INFINITY };
        return Ok(Some(if lower.starts_with('-') { -v } else { v }));
    }
    if body.starts_with(|c: char| c.is_ascii_alphabetic()) { return Ok(None); }
    Ok(crate::dap_models::py_float(t))
}

/// `np.int64(s)`: `int(s)` then the C long conversion.
pub(crate) fn str_int64(s: &str) -> Result<Option<i64>, String> {
    if !s.is_ascii() { return Err("Unsupported: int() of non-ASCII text".into()); }
    let t = s.trim_matches(|c: char| crate::py_textio::py_isspace(c));
    match crate::py_textio::py_int(t) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.starts_with("ValueError") => Ok(None),
        Err(e) if e.contains("beyond int64") => Err("OverflowError: Python int too large to convert to C long".into()),
        Err(e) => Err(e),
    }
}

/// argparse `_get_values` of option `k` (type conversion, then `choices` for `--hvcor-sign`).
fn check_option(k: usize, args: &[String]) -> Result<(), crate::py_argparse::CheckErr> {
    use crate::py_argparse::CheckErr;
    let exc = |e: String| if e.starts_with("Unsupported") || e.starts_with("OverflowError") { CheckErr::Exc(e) } else { CheckErr::Arg(e) };
    let rs = |s: &str| py_repr_string(s).unwrap_or_default();
    for a in args {
        match kind(k) {
            Kind::F64 | Kind::PyF => {
                let name = if kind(k) == Kind::F64 { "float64" } else { "float" };
                let v = str_float(a).map_err(exc)?.ok_or_else(|| CheckErr::Arg(format!("invalid {name} value: {}", rs(a))))?;
                if k == 5 && !(v == 1.0 || v == -1.0) {
                    return Err(CheckErr::Arg(format!("invalid choice: {} (choose from 1.0, -1.0)", rs(&crate::npcompat::py_repr_f64(v)))));
                }
            }
            Kind::I64 => { str_int64(a).map_err(exc)?.ok_or_else(|| CheckErr::Arg(format!("invalid int64 value: {}", rs(a))))?; }
            _ => {}
        }
    }
    Ok(())
}

/// Result of `_main`: the outcome (`Exit(code)` or an exception `Type: message`), stdout, stderr, and whether the
/// exception would go through `_no_traceback` (`sys.excepthook` installed: parsing done and not `--debug`), which
/// prints `str(value)` to stdout.
pub struct SetZResult { pub outcome: crate::info_yaml::Outcome, pub stdout: String, pub stderr: String, pub hooked: bool }

/// `pprint.pprint(s)` for a `str` at width 80 (`PrettyPrinter._pprint_str` at level 1), with the trailing newline.
pub fn pprint_str(s: &str) -> Result<String, String> {
    let rep = py_repr_string(s)?;
    let clen = |x: &str| x.chars().count();
    if clen(&rep) <= 80 { return Ok(format!("{rep}\n")); }
    // str.splitlines(True)
    let mut lines: Vec<String> = vec![];
    let mut cur = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        cur.push(c);
        let brk = match c {
            '\r' => { if it.peek() == Some(&'\n') { cur.push(it.next().unwrap()); } true }
            '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}' => true,
            _ => false,
        };
        if brk { lines.push(std::mem::take(&mut cur)); }
    }
    if !cur.is_empty() { lines.push(cur); }
    let (indent, allowance) = (1usize, 1usize);
    let max_width = 80 - indent;
    let mut max_width1 = max_width;
    let mut chunks: Vec<String> = vec![];
    let mut last_rep = String::new();
    for (i, line) in lines.iter().enumerate() {
        last_rep = py_repr_string(line)?;
        if i == lines.len() - 1 { max_width1 -= allowance; }
        if clen(&last_rep) <= max_width1 { chunks.push(last_rep.clone()); continue; }
        // re.findall(r'\S*\s*', line) without the final empty match
        let sp = crate::py_textio::py_isspace;
        let cs: Vec<char> = line.chars().collect();
        let mut parts: Vec<String> = vec![];
        let mut k = 0;
        while k < cs.len() {
            let st = k;
            while k < cs.len() && !sp(cs[k]) { k += 1; }
            while k < cs.len() && sp(cs[k]) { k += 1; }
            parts.push(cs[st..k].iter().collect());
        }
        let mut max_width2 = max_width;
        let mut current = String::new();
        for (j, part) in parts.iter().enumerate() {
            let candidate = format!("{current}{part}");
            if j == parts.len() - 1 && i == lines.len() - 1 { max_width2 -= allowance; }
            if clen(&py_repr_string(&candidate)?) > max_width2 {
                if !current.is_empty() { chunks.push(py_repr_string(&current)?); }
                current = part.clone();
            } else { current = candidate; }
        }
        if !current.is_empty() { chunks.push(py_repr_string(&current)?); }
    }
    if chunks.len() == 1 { return Ok(format!("{last_rep}\n")); }
    let mut out = String::from("(");
    for (i, c) in chunks.iter().enumerate() {
        if i > 0 { out.push('\n'); out.push_str(&" ".repeat(indent)); }
        out.push_str(c);
    }
    out.push_str(")\n");
    Ok(out)
}

/// Python `format(x, '[+][width].{prec}f')`.
fn ff(x: f64, prec: usize, plus: bool, width: usize) -> String {
    let body = if x.is_nan() { "nan".to_string() } else if x.is_infinite() { "inf".to_string() } else { format!("{:.*}", prec, x.abs()) };
    let sign = if !x.is_nan() && x.is_sign_negative() { "-" } else if plus { "+" } else { "" };
    format!("{:>width$}", format!("{sign}{body}"))
}
fn fr(x: f64) -> String { crate::npcompat::py_repr_f64(x) }

/// Python `float(v)` of a YAML value.
fn pyval_float(v: &PyVal) -> Result<f64, String> {
    match v {
        PyVal::Float(f) | PyVal::NpFloat64(f) => Ok(*f),
        PyVal::Int(i) | PyVal::NpInt64(i) => Ok(*i as f64),
        PyVal::Bool(b) | PyVal::NpBool(b) => Ok(*b as i64 as f64),
        PyVal::Str(s) => str_float(s)?.ok_or_else(|| format!("ValueError: could not convert string to float: {}", py_repr_string(s).unwrap_or_default())),
        PyVal::None => Err("TypeError: float() argument must be a string or a real number, not 'NoneType'".into()),
        PyVal::List(_) => Err("TypeError: float() argument must be a string or a real number, not 'list'".into()),
        PyVal::Dict(_) => Err("TypeError: float() argument must be a string or a real number, not 'dict'".into()),
        _ => Err("Unsupported: float() of this YAML value".into()),
    }
}
fn type_name(v: &PyVal) -> &'static str {
    match v { PyVal::None => "NoneType", PyVal::Bool(_) => "bool", PyVal::Int(_) => "int", PyVal::Float(_) => "float", PyVal::Str(_) => "str",
              PyVal::List(_) => "list", PyVal::Tuple(_) => "tuple", PyVal::Dict(_) => "dict", _ => "object" }
}
/// `v[key]` for a string key.
fn getitem<'v>(v: &'v PyVal, key: &str) -> Result<&'v PyVal, String> {
    match v {
        PyVal::Dict(items) => items.iter().find(|(k, _)| matches!(k, PyVal::Str(s) if s == key)).map(|(_, x)| x)
            .ok_or_else(|| format!("KeyError: {}", py_repr_string(key).unwrap_or_default())),
        PyVal::List(_) | PyVal::Tuple(_) => Err(format!("TypeError: {} indices must be integers or slices, not str", type_name(v))),
        PyVal::Str(_) => Err("TypeError: string indices must be integers, not 'str'".into()),
        PyVal::None | PyVal::Bool(_) | PyVal::Int(_) | PyVal::Float(_) => Err(format!("TypeError: '{}' object is not subscriptable", type_name(v))),
        _ => Err("Unsupported: subscript of this value".into()),
    }
}
/// `for x in v`.
fn iterate(v: &PyVal) -> Result<Vec<PyVal>, String> {
    match v {
        PyVal::List(x) | PyVal::Tuple(x) => Ok(x.clone()),
        PyVal::Dict(items) => Ok(items.iter().map(|(k, _)| k.clone()).collect()),
        PyVal::Str(s) => Ok(s.chars().map(|c| PyVal::Str(c.to_string())).collect()),
        PyVal::None | PyVal::Bool(_) | PyVal::Int(_) | PyVal::Float(_) => Err(format!("TypeError: '{}' object is not iterable", type_name(v))),
        _ => Err("Unsupported: iteration of this value".into()),
    }
}

/// `gas_region_prior(rules, ra, dec, gaia_velocity, gaia_sigma, correction)` on the loaded YAML rules, with Python's
/// evaluation order (lazy lookups and conversions: `rules['regions']`, `region['ra_deg']`, `region['dec_deg']`, the
/// distance, `float(region['radius_deg'])`, ...). `np.deg2rad([ra_deg, dec_deg])` takes int/float values (two bools
/// make a float16 array: refused).
pub fn gas_region_prior_rules(rules: &PyVal, ra: f64, dec: f64, gaia_velocity: f64, gaia_sigma: f64, correction: f64)
                              -> Result<(f64, f64, String), String> {
    let num = |v: &PyVal| -> Result<f64, String> {
        match v { PyVal::Float(f) => Ok(*f), PyVal::Int(i) => Ok(*i as f64), PyVal::Bool(b) => Ok(*b as i64 as f64),
                  _ => Err("Unsupported: np.deg2rad of a non-numeric YAML value".into()) }
    };
    for region in iterate(getitem(rules, "regions")?)? {
        let (a, b) = (getitem(&region, "ra_deg")?, getitem(&region, "dec_deg")?);
        if matches!((a, b), (PyVal::Bool(_), PyVal::Bool(_))) { return Err("Unsupported: np.deg2rad of a bool array (float16)".into()); }
        let distance = region_distance(num(a)?, num(b)?, ra, dec);
        if distance <= pyval_float(getitem(&region, "radius_deg")?)? {
            let center = pyval_float(getitem(&region, "center_kms")?)? + correction;
            let halfwidth = pyval_float(getitem(&region, "half_range_kms")?)?;
            if !center.is_finite() || !halfwidth.is_finite() || halfwidth <= 0.0 {
                return Err(format!("ValueError: Invalid gas prior in region {}", py_str(getitem(&region, "name")?)?));
            }
            return Ok((center, halfwidth, py_str(getitem(&region, "name")?)?));
        }
    }
    let default = getitem(rules, "default")?;
    if !gaia_sigma.is_finite() || gaia_sigma < 0.0 {
        return Err("ValueError: The raw Gaia dispersion is required outside configured gas regions".into());
    }
    let factor = pyval_float(getitem(default, "half_range_nsigma")?)?;
    let lo = pyval_float(getitem(default, "half_range_min_kms")?)?;
    let hi = pyval_float(getitem(default, "half_range_max_kms")?)?;
    let mixed = pyval_float(getitem(default, "sigma_gaia_mixed_kms")?)?;
    let d = GasDefault { half_range_nsigma: factor, half_range_min_kms: lo, half_range_max_kms: hi, sigma_gaia_mixed_kms: mixed };
    gas_region_prior(&[], &d, ra, dec, gaia_velocity, gaia_sigma, correction)
}

/// A Namespace attribute value (repr as Python shows it).
enum Ns { None, Bool(bool), Str(String), PyF(f64), NpF(f64), PyI(i64), NpIList(Vec<i64>) }
fn ns_repr(v: &Ns) -> Result<String, String> {
    Ok(match v {
        Ns::None => "None".into(), Ns::Bool(b) => if *b { "True".into() } else { "False".into() },
        Ns::Str(s) => py_repr_string(s)?, Ns::PyF(f) => fr(*f), Ns::NpF(f) => format!("np.float64({})", fr(*f)),
        Ns::PyI(i) => i.to_string(), Ns::NpIList(v) => format!("[{}]", v.iter().map(|i| format!("np.int64({i})")).collect::<Vec<_>>().join(", ")),
    })
}

/// `set_dap_redshift._main(cmd_args)` with `sys.argv[0]` basename `prog`; `seed_now` is `time.strftime("%y%m%d%H%M")`.
///
/// Replicated: the argparse parser (3.12.16 algorithm, `np.float64`/`np.int64`/`float` conversions, `choices`, the
/// uncaught `OverflowError` of `np.int64`), the two `parser.error` checks, `print(cmd_args)`, `print(args)` (Namespace
/// repr), the `--debug` pprints, the HVCOR header lookup (`fits.getheader(lvm_file).get(...)`), `read_PT` and the
/// NumPy mean of the good fibres, `load_velocity_map` / `velocity_at(full=True)`, every printed line, the dispersion
/// floor/cap, the redshift prior, the Cloud / gas-region / gas-scale branches, the YAML entry table (`str(old)`),
/// `--dry-run`, `edit_yaml(..., create_missing=...)`, the random seed (config, previous output, or the clock) and
/// `yaml.safe_dump(sort_keys=False, default_flow_style=False, allow_unicode=True)` of the output.
/// Not replicated: NumPy `RuntimeWarning`s (stderr lines naming the source file) and traceback frames.
pub fn set_z_main(prog: &str, argv: &[String], seed_now: &dyn Fn() -> String) -> SetZResult {
    use crate::info_yaml::Outcome;
    let mut out = String::new();
    let usage = crate::py_argparse::wrap_usage(prog, &OPT_PARTS, &POS_PARTS, 78);
    let help = format!("{usage}\n{HELP_BODY}");
    let check: &dyn Fn(usize, &[String]) -> Result<(), crate::py_argparse::CheckErr> = &check_option;
    let parser = crate::py_argparse::Parser { prog, usage: &usage, help: &help, positionals: &POS_PARTS, options: &OPTIONS,
        known: false, nargs: &NARGS, check: Some(check), required: &[] };
    let p = match parser.parse_ex(argv) {
        Ok(p) => p,
        Err(crate::py_argparse::ParseErr::Exit((c, o, e))) => return SetZResult { outcome: Outcome::Exit(c), stdout: o, stderr: e, hooked: false },
        Err(crate::py_argparse::ParseErr::Exception(e)) => return SetZResult { outcome: Outcome::Exception(e), stdout: String::new(), stderr: String::new(), hooked: false },
    };
    let f64v = |k: usize| p.values[k].as_ref().map(|v| str_float(&v[0]).unwrap().unwrap());
    let i64v = |k: usize| p.values[k].as_ref().map(|v| v.iter().map(|x| str_int64(x).unwrap().unwrap()).collect::<Vec<i64>>());
    let (ra_o, dec_o, hvcor_o) = (f64v(2), f64v(3), f64v(4));
    let hvcor_sign = f64v(5).unwrap_or(-1.0);
    let ny_range = i64v(6);
    let nsigma = f64v(7).unwrap_or(3.0);
    let sigma_floor = f64v(8).unwrap_or(20.0);
    let (sigma_max, z_del_o, auto_z_del_o) = (f64v(9), f64v(10), f64v(11));
    let n_steps = i64v(12).map_or(40, |v| v[0]);
    let min_stars = i64v(14).map_or(1, |v| v[0]);
    let max_sep = f64v(15);
    let (gas_scale, gas_half_o) = (f64v(18), f64v(19));
    let gas_regions = p.values[20].as_ref().map(|v| v[0].clone());
    let (debug, weighted, create_missing, dry_run) = (p.given[1], p.given[13], p.given[16], p.given[17]);
    let (lvm_file, gaia_rv_file, config_yaml, output_yaml) = (p.positionals[0].clone(), p.positionals[1].clone(), p.positionals[2].clone(), p.positionals[3].clone());

    let perr = |msg: &str| SetZResult { outcome: Outcome::Exit(2), stdout: String::new(), stderr: format!("{usage}{prog}: error: {msg}\n"), hooked: false };
    if gas_regions.is_some() && (gas_scale.is_some() || gas_half_o.is_some()) {
        return perr("--gas-regions is mutually exclusive with the explicit gas scale and half-range");
    }
    if let Some(sc) = gas_scale {
        if !sc.is_finite() || sc <= 0.0 || gas_half_o.is_none_or(|h| !h.is_finite() || h <= 0.0) {
            return perr("a gas scale and half-range must be finite and positive");
        }
    }
    let r = (|| -> Result<String, String> {
        let a: Vec<String> = argv.iter().map(|x| py_repr_string(x)).collect::<Result<_, _>>()?;
        Ok(format!("[{}]\n", a.join(", ")))
    })();
    match r { Ok(t) => out.push_str(&t), Err(e) => return SetZResult { outcome: Outcome::Exception(e), stdout: out, stderr: String::new(), hooked: false } }
    let np_or = |v: Option<f64>, d: Option<f64>| match (v, d) { (Some(x), _) => Ns::NpF(x), (None, Some(x)) => Ns::PyF(x), _ => Ns::None };
    let ns: Vec<(&str, Ns)> = vec![
        ("lvm_file", Ns::Str(lvm_file.clone())), ("gaia_rv_file", Ns::Str(gaia_rv_file.clone())), ("config_yaml", Ns::Str(config_yaml.clone())),
        ("output_yaml", Ns::Str(output_yaml.clone())), ("debug", Ns::Bool(debug)), ("ra", np_or(ra_o, None)), ("dec", np_or(dec_o, None)),
        ("hvcor", np_or(hvcor_o, None)), ("hvcor_sign", np_or(f64v(5), Some(-1.0))),
        ("ny_range", ny_range.clone().map_or(Ns::None, Ns::NpIList)), ("nsigma", np_or(f64v(7), Some(3.0))),
        ("sigma_floor", np_or(f64v(8), Some(20.0))), ("sigma_max", np_or(sigma_max, None)), ("z_del", np_or(z_del_o, None)),
        ("auto_z_del", np_or(auto_z_del_o, None)),
        ("n_steps", match i64v(12) { Some(v) => Ns::Str(format!("np.int64({})", v[0])), None => Ns::PyI(40) }),
        ("weighted", Ns::Bool(weighted)),
        ("min_stars", match i64v(14) { Some(v) => Ns::Str(format!("np.int64({})", v[0])), None => Ns::PyI(1) }),
        ("max_sep", np_or(max_sep, None)), ("create_missing", Ns::Bool(create_missing)), ("dry_run", Ns::Bool(dry_run)),
        ("gas_velocity_scale", gas_scale.map_or(Ns::None, Ns::PyF)), ("gas_half_range_kms", gas_half_o.map_or(Ns::None, Ns::PyF)),
        ("gas_regions", gas_regions.clone().map_or(Ns::None, Ns::Str)),
    ];
    let mut items = vec![];
    for (name, v) in &ns {
        // np.int64 scalars are carried as their repr text (Ns::Str would quote them)
        let r = match (name, v) { (&"n_steps" | &"min_stars", Ns::Str(t)) => t.clone(),
                                  _ => match ns_repr(v) { Ok(r) => r, Err(e) => return SetZResult { outcome: Outcome::Exception(e), stdout: out, stderr: String::new(), hooked: false } } };
        items.push(format!("{name}={r}"));
    }
    let args_repr = format!("Namespace({})", items.join(", "));
    out.push_str(&args_repr); out.push('\n');
    let hooked = !debug;
    if debug {
        out.push_str("'COMMAND LINE ARGUMENTS'\n");
        match pprint_str(&format!("{args_repr}\n")) { Ok(t) => out.push_str(&t), Err(e) => return SetZResult { outcome: Outcome::Exception(e), stdout: out, stderr: String::new(), hooked } }
    }
    let mut err = String::new();
    let res = set_z_body(&mut out, &mut err, &SetZArgs { lvm_file, gaia_rv_file, config_yaml, output_yaml, ra: ra_o, dec: dec_o, hvcor: hvcor_o,
        hvcor_sign, ny_range, nsigma, sigma_floor, sigma_max, z_del: z_del_o, auto_z_del: auto_z_del_o, n_steps, weighted, min_stars, max_sep,
        create_missing, dry_run, gas_scale, gas_half: gas_half_o, gas_regions, sign_np: f64v(5).is_some() }, seed_now);
    match res {
        Ok(code) => SetZResult { outcome: Outcome::Exit(code), stdout: out, stderr: err, hooked },
        Err(e) => match e.strip_prefix("SystemExit: ") {
            Some(msg) => { err.push_str(msg); err.push('\n'); SetZResult { outcome: Outcome::Exit(1), stdout: out, stderr: err, hooked } }
            None => SetZResult { outcome: Outcome::Exception(e), stdout: out, stderr: err, hooked },
        },
    }
}

struct SetZArgs {
    lvm_file: String, gaia_rv_file: String, config_yaml: String, output_yaml: String, ra: Option<f64>, dec: Option<f64>,
    hvcor: Option<f64>, hvcor_sign: f64, ny_range: Option<Vec<i64>>, nsigma: f64, sigma_floor: f64, sigma_max: Option<f64>,
    z_del: Option<f64>, auto_z_del: Option<f64>, n_steps: i64, weighted: bool, min_stars: i64, max_sep: Option<f64>,
    create_missing: bool, dry_run: bool, gas_scale: Option<f64>, gas_half: Option<f64>, gas_regions: Option<String>,
    /// `--hvcor-sign` given: `args.hvcor_sign * HVCOR` is then an `np.float64`.
    sign_np: bool,
}

/// `float(header_value)` of the HVCOR card.
fn header_float(v: &crate::pyfits::Value) -> Result<f64, String> {
    use crate::pyfits::Value;
    match v {
        Value::Float(f) | Value::NpFloat(f) => Ok(*f), Value::Int(i) | Value::NpInt(i) => Ok(*i as f64), Value::Bool(b) => Ok(*b as i64 as f64),
        Value::Str(s) => str_float(s)?.ok_or_else(|| format!("ValueError: could not convert string to float: {}", py_repr_string(s).unwrap_or_default())),
        Value::Undefined => Err("Unsupported: float() of an undefined header value".into()),
    }
}

fn set_z_body(out: &mut String, _err: &mut String, a: &SetZArgs, seed_now: &dyn Fn() -> String) -> Result<i32, String> {
    use std::fmt::Write;
    let rs = |s: &str| py_repr_string(s).unwrap_or_default();
    out.push_str("##############################################\n# Reading input files...\n");
    let lvm_path = std::path::Path::new(&a.lvm_file);
    let mut header_hvcor: Option<crate::pyfits::Value> = None;
    if a.hvcor.is_none() || lvm_path.is_file() {
        if !lvm_path.exists() { return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: {}", rs(&a.lvm_file))); }
        if lvm_path.is_dir() { return Err(format!("IsADirectoryError: [Errno 21] Is a directory: {}", rs(&a.lvm_file))); }
        let hdus = crate::pyfits::read_hdus_raw(lvm_path).map_err(|e| format!("Unsupported: FITS read: {e:?}"))?;
        header_hvcor = hdus[0].0.get(HVCOR_CARD).cloned();
    }
    let hvcor = match a.hvcor {
        Some(h) => { writeln!(out, "# Heliocentric velocity correction (command line): {} km/s", ff(h, 2, false, 0)).unwrap(); h }
        None => {
            let Some(v) = &header_hvcor else {
                return Err(format!("SystemExit: '{HVCOR_KEY}' not found in the primary header of '{}'.\n  Pass --hvcor VALUE, or --hvcor 0 to skip the correction.", a.lvm_file));
            };
            let h = header_float(v)?;
            writeln!(out, "Heliocentric velocity correction: {} km/s", ff(h, 2, false, 0)).unwrap();
            h
        }
    };
    let hvcor_zero = match &header_hvcor { Some(v) => header_float(v)? == 0.0, None => false };
    if hvcor_zero { writeln!(out, "# WARNING: {HVCOR_KEY} is zero in the input header; recording hvcor_zero.").unwrap(); }

    let (ra_sci, dec_sci) = if let (Some(r), Some(d)) = (a.ra, a.dec) {
        out.push_str("# RA/DEC given on the command line\n");
        (r, d)
    } else {
        let ny = a.ny_range.as_ref().map(|v| (v[0], v[1]));
        if !lvm_path.exists() { return Err(format!("FileNotFoundError: [Errno 2] No such file or directory: {}", rs(&a.lvm_file))); }
        let pt = crate::readers::read_pt(lvm_path, "none", false, ny).map_err(|e| e.to_string())?;
        let good: Vec<usize> = (0..pt.mask.len()).filter(|&i| pt.mask[i]).collect();
        writeln!(out, "{} spectra in the PT table", pt.ra.len()).unwrap();
        writeln!(out, "{} good spectra in the PT table", good.len()).unwrap();
        if good.is_empty() {
            return Err(format!("SystemExit: No good fibres in the PT table of '{}'. Pass --ra/--dec explicitly.", a.lvm_file));
        }
        let rg: Vec<f64> = good.iter().map(|&i| pt.ra[i]).collect();
        let dg: Vec<f64> = good.iter().map(|&i| pt.dec[i]).collect();
        let n = good.len() as f64;
        (crate::npcompat::np_sum(&rg) / n, crate::npcompat::np_sum(&dg) / n)
    };
    writeln!(out, "Mean RA: {}, Mean DEC: {}", ff(ra_sci, 6, false, 0), ff(dec_sci, 6, false, 0)).unwrap();
    out.push_str("# Done...\n##############################################\n");

    let (value_col, sigma_col) = if a.weighted { ("avg_vel_w", "std_vel_intr") } else { ("avg_vel", "std_vel") };
    let vel = crate::gaia_velocity_lookup::load_velocity_map(&a.gaia_rv_file, a.min_stars, value_col, sigma_col)?;
    writeln!(out, "# Map: {}  nside={}  {}/{} valid cells", a.gaia_rv_file, vel.nside, vel.n_valid, vel.npix).unwrap();
    let cell = vel.velocity_at_full(&[ra_sci], &[dec_sci], a.max_sep)?.remove(0);
    let col = |n: &str| cell.columns.iter().find(|c| c.0 == n).map(|c| c.1);
    let a_vel_pos = (col(value_col).unwrap(), col(sigma_col).unwrap());
    let n_stars = cell.n_stars;
    let sep = col("sep_deg").unwrap_or(cell.sep_deg);
    writeln!(out, "Mean Gaia RV at position (RA: {}, DEC: {}): ({}, {}) km/s", ff(ra_sci, 6, false, 0), ff(dec_sci, 6, false, 0), fr(a_vel_pos.0), fr(a_vel_pos.1)).unwrap();
    if !a_vel_pos.0.is_finite() {
        return Err(format!("SystemExit: No velocity available at RA={}, DEC={} (nearest valid cell is {} deg away, beyond --max-sep). Relax --max-sep or lower --min-stars.",
                           ff(ra_sci, 6, false, 0), ff(dec_sci, 6, true, 0), ff(sep, 3, false, 0)));
    }
    let mut v_std = a_vel_pos.1;
    let mut note = String::new();
    if !v_std.is_finite() {
        v_std = a.sigma_floor;
        note = format!(" (was NaN, n_stars={n_stars}; floored)");
    } else if v_std < a.sigma_floor {
        v_std = a.sigma_floor;
        note = " (raised to --sigma-floor)".into();
    }
    if let Some(m) = a.sigma_max { if v_std > m { v_std = m; note = " (capped at --sigma-max)".into(); } }
    if !note.is_empty() { writeln!(out, "# Dispersion {} -> using {} km/s{note}", ff(a_vel_pos.1, 3, false, 0), ff(v_std, 3, false, 0)).unwrap(); }
    writeln!(out, "# Cell hpx={}  n_stars={n_stars}  sep={} deg", cell.hpx, ff(sep, 4, false, 0)).unwrap();
    out.push_str("##############################################\n");

    let corr = a.hvcor_sign * hvcor;
    let v_tot = a_vel_pos.0 + corr;
    let z_guess = v_tot / C_KMS;
    let d_z_guess = v_std / C_KMS;
    writeln!(out, "Redshift guess: {}, Redshift uncertainty: {}", ff(z_guess, 6, false, 0), ff(d_z_guess, 6, false, 0)).unwrap();
    let dz = a.nsigma * d_z_guess;
    let (z_min, z_max) = (z_guess - dz, z_guess + dz);
    let z_del = a.z_del.unwrap_or((2.0 * dz) / a.n_steps as f64);
    let auto_z_del = a.auto_z_del.unwrap_or(z_del);
    let sgn = if a.hvcor_sign > 0.0 { "+" } else { "-" };
    out.push_str("##############################################\n# Redshift prior\n");
    writeln!(out, "#   v_gaia {sgn} HVCOR = {} {sgn} {} = {} km/s", ff(a_vel_pos.0, 3, true, 9), ff(hvcor.abs(), 3, false, 0), ff(v_tot, 3, true, 9)).unwrap();
    writeln!(out, "#   z              = {}", ff(z_guess, 7, true, 0)).unwrap();
    writeln!(out, "#   sigma          = {} km/s  ->  d_z = {}", ff(v_std, 3, false, 9), ff(d_z_guess, 7, false, 0)).unwrap();
    writeln!(out, "#   {} sigma range  = [{}, {}]  = [{}, {}] km/s", crate::npcompat::py_format_g(a.nsigma, 6), ff(z_min, 7, true, 0), ff(z_max, 7, true, 0),
             ff(v_tot - a.nsigma * v_std, 1, true, 0), ff(v_tot + a.nsigma * v_std, 1, true, 0)).unwrap();
    writeln!(out, "#   step           = {} ({} km/s), auto step = {}", ff(z_del, 7, false, 0), ff(z_del * C_KMS, 2, false, 0), ff(auto_z_del, 7, false, 0)).unwrap();
    out.push_str("##############################################\n");

    // overrides: an insertion-ordered dict
    let mut ov: Vec<(String, PyVal)> = vec![];
    let set = |ov: &mut Vec<(String, PyVal)>, k: &str, v: PyVal| match ov.iter_mut().find(|e| e.0 == k) { Some(e) => e.1 = v, None => ov.push((k.to_string(), v)) };
    for (k, v) in [("redshift[0]", PyVal::Float(z_guess)), ("redshift[1]", PyVal::Float(z_del)), ("redshift[2]", PyVal::Float(z_min)),
                   ("redshift[3]", PyVal::Float(z_max)), ("auto-redshift", PyVal::Bool(true)), ("auto_z_min", PyVal::Float(z_min)),
                   ("auto_z_max", PyVal::Float(z_max)), ("auto_z_del", PyVal::Float(auto_z_del))] { set(&mut ov, k, v); }
    let has_prior = col("prior_source").is_some();
    let cloud: Option<&str> = if has_prior {
        match crate::local_candidates::cloud_map_region::cloud_map_region(ra_sci, dec_sci) { 1 => Some("LMC"), 2 => Some("SMC"), 5 => Some("MagBridge"), _ => None }
    } else { None };
    if has_prior {
        let ps = col("prior_source").unwrap();
        if ps.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
        if ps.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
        if ps.trunc().abs() >= 9.2e18 { return Err("Unsupported: integer beyond int64".into()); }
        set(&mut ov, "gaia_prior_source", PyVal::Int(ps.trunc() as i64));
        writeln!(out, "# Gaia cell prior source: {}", ps.trunc() as i64).unwrap();
    }
    let sigma_gaia = if a_vel_pos.1.is_finite() { PyVal::Float(a_vel_pos.1) } else { PyVal::None };
    let mut gas: Option<(f64, f64)> = None;
    if let Some(cl) = cloud {
        let (gas_v, gas_half, mw_min, mw_max) = crate::local_candidates::cloud_map_windows::cloud_map_windows(a_vel_pos.0, v_std, corr)
            .ok_or("ValueError: A finite Gaia velocity and nonnegative dispersion are required for Cloud windows")?;
        set(&mut ov, "gas_prior_source", PyVal::Str(cl.into()));
        set(&mut ov, "gas_prior_sigma_gaia_kms", sigma_gaia.clone());
        // `-60.0 + correction` / `80.0 + correction` keep NumPy's scalar type when the sign came from the command line
        // (`np.float64`), which `yaml.safe_dump` later refuses (RepresenterError, existing behaviour)
        let mw = |x: f64| if a.sign_np { PyVal::NpFloat64(x) } else { PyVal::Float(x) };
        set(&mut ov, "gas_prior_secondary_min_kms", mw(mw_min));
        set(&mut ov, "gas_prior_secondary_max_kms", mw(mw_max));
        writeln!(out, "# Gas priors: {cl} {} \u{b1} {} km/s; MW [{}, {}] km/s", ff(gas_v, 2, true, 0), ff(gas_half, 2, false, 0), ff(mw_min, 2, true, 0), ff(mw_max, 2, true, 0)).unwrap();
        gas = Some((gas_v, gas_half));
    } else if let Some(gr) = &a.gas_regions {
        let rules = crate::pyyaml_load::safe_load_file(gr)?;
        let (gas_v, gas_half, source) = gas_region_prior_rules(&rules, ra_sci, dec_sci, a_vel_pos.0, a_vel_pos.1, corr)?;
        let region_center = source != "gaia" && source != "gaia-mixed";
        set(&mut ov, "gas_prior_source", PyVal::Str(source.clone()));
        set(&mut ov, "gas_prior_sigma_gaia_kms", sigma_gaia.clone());
        if region_center {
            let shift = gas_v / C_KMS - z_guess;
            set(&mut ov, "redshift[0]", PyVal::Float(gas_v / C_KMS));
            set(&mut ov, "redshift[2]", PyVal::Float(z_min + shift));
            set(&mut ov, "redshift[3]", PyVal::Float(z_max + shift));
        }
        writeln!(out, "# Gas prior: {source}, {} \u{b1} {} km/s (raw Gaia sigma {} km/s)", ff(gas_v, 2, true, 0), ff(gas_half, 2, false, 0), ff(a_vel_pos.1, 2, false, 0)).unwrap();
        gas = Some((gas_v, gas_half));
    } else if let Some(sc) = a.gas_scale {
        gas = Some((sc * a_vel_pos.0 + corr, a.gas_half.unwrap()));
    }
    if let Some((gas_v, gas_half)) = gas {
        set(&mut ov, "gas_prior_redshift", PyVal::Float(gas_v / C_KMS));
        set(&mut ov, "gas_map_velocity_half_range_kms", PyVal::Float(gas_half));
        set(&mut ov, "auto_z_min", PyVal::Float((gas_v - gas_half) / C_KMS));
        set(&mut ov, "auto_z_max", PyVal::Float((gas_v + gas_half) / C_KMS));
    }
    let before = crate::pyyaml_load::safe_load_file(&a.config_yaml)?;
    let dict_get = |d: &PyVal, key: &str| -> Option<PyVal> {
        if let PyVal::Dict(items) = d { items.iter().find(|(k, _)| matches!(k, PyVal::Str(s) if s == key)).map(|(_, v)| v.clone()) } else { None }
    };
    if hvcor_zero || (matches!(before, PyVal::Dict(_)) && dict_get(&before, "hvcor_zero").is_some()) {
        set(&mut ov, "hvcor_zero", PyVal::Bool(hvcor_zero));
    }
    out.push_str("##############################################\n# YAML entries\n");
    for (k, v_new) in &ov {
        let key = k.split('[').next().unwrap();
        let mut old = if matches!(before, PyVal::Dict(_)) { dict_get(&before, key).unwrap_or(PyVal::Str("<absent>".into())) } else { PyVal::Str("<absent>".into()) };
        if k.contains('[') {
            if let PyVal::List(l) = &old {
                let idx: usize = k.split('[').nth(1).unwrap().trim_end_matches(']').parse().unwrap();
                old = if idx < l.len() { l[idx].clone() } else { PyVal::Str("<absent>".into()) };
            }
        }
        writeln!(out, "#   {:<16} {:>14}  ->  {}", k, py_str(&old)?, py_str(v_new)?).unwrap();
    }
    if a.dry_run {
        out.push_str("# --dry-run: nothing written\n##############################################\n");
        return Ok(0);
    }
    let create = a.create_missing || a.gas_regions.is_some() || hvcor_zero || ov.iter().any(|e| e.0 == "gaia_prior_source");
    let overrides: Vec<(PyVal, PyVal)> = ov.iter().map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
    let mut config = crate::yaml_edit::edit_yaml(&a.config_yaml, None, &overrides, create, false)?;
    if dict_get(&config, "random_seed").is_none() {
        let previous = match crate::pyyaml_load::safe_load_file(&a.output_yaml) {
            Ok(v) => Some(v),
            Err(e) if e.starts_with("FileNotFoundError") => None,
            Err(e) => return Err(e),
        };
        let seed = match previous.as_ref().and_then(|p| dict_get(p, "random_seed")) {
            Some(v) => v,
            None => {
                let t = seed_now();
                PyVal::Int(t.parse::<i64>().map_err(|_| format!("Unsupported: strftime seed {t:?}"))?)
            }
        };
        if let PyVal::Dict(items) = &mut config { items.push((PyVal::Str("random_seed".into()), seed)); }
    }
    std::fs::File::create(&a.output_yaml).map_err(|e| crate::yaml_edit::os_err(e, &a.output_yaml))?;
    let text = crate::pyyaml_dump::safe_dump_opts(&config, true)?;
    std::fs::write(&a.output_yaml, text.as_bytes()).map_err(|e| crate::yaml_edit::os_err(e, &a.output_yaml))?;
    writeln!(out, "#   random_seed              {}", py_str(&dict_get(&config, "random_seed").unwrap())?).unwrap();
    writeln!(out, "# Written: {}", a.output_yaml).unwrap();
    out.push_str("##############################################\n#############################\n# ALL DONE !!! \n#############################\n");
    Ok(0)
}

/// `time.strftime("%y%m%d%H%M")` in the local time zone.
pub fn strftime_seed_now() -> String {
    #[repr(C)]
    struct Tm { sec: i32, min: i32, hour: i32, mday: i32, mon: i32, year: i32, wday: i32, yday: i32, isdst: i32, gmtoff: i64, zone: *const i8 }
    extern "C" { fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm; }
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let mut tm = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, gmtoff: 0, zone: std::ptr::null() };
    unsafe { localtime_r(&t, &mut tm); }
    format!("{:02}{:02}{:02}{:02}{:02}", (tm.year + 1900) % 100, tm.mon + 1, tm.mday, tm.hour, tm.min)
}
