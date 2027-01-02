//! `lvmdap/_cmdline/dap_clean_st_mw.py::main` (pinned 8d55494), the command `lvm-dap-clean-st-mw`: select the Milky
//! Way component of a first-pass Local Volume DAP product, subtract it from the observed frame, clean the Gaia stars,
//! remeasure the MW plane ([`crate::mw_foreground`]), write the cleaned frame and its YAML, run `lvm-dap-conf` on it
//! and archive the MW component in the refit products.
//!
//! Every step calls the validated port of its routine. Arrays keep their NumPy dtypes where the reference stores
//! into them: the MODEL planes are float32, so `mw_model[i] = model` (subtract_line_groups) and the donor
//! interpolation round to float32 once per element; the LSF is float32 (`LSF / 2.354` in float32).
//!
//! Refused (Unsupported): a target missing from the Local Volume catalogue (the SIMBAD `query_object` and NED
//! lookups of `galaxy_redshift` are not ported), `random_seed` None. `do_plots: 1` draws the MW maps (dap_conf::mw_foreground_maps).

use crate::dap_models::{Tab, TabCol};
use crate::pt_tables::{read_bintable, GCol, GTable};
use crate::py_argparse::{ParseErr, Parser};
use crate::py_help::{HAct, Nargs};
use crate::py_ns::{py_float, py_int, str_to_bool, Ns};
use crate::pyfits::{read_hdus, read_hdus_raw, Header, Pixels, Value};
use crate::pyyaml_dump::PyVal;
use std::path::{Path, PathBuf};

const C_KMS: f64 = 299792.458;
const DESCRIPTION: &str = "Post-process an LV DAP observation and refit the cleaned RSS.\n\nThe refit archives the subtracted component and maintains its provenance in the\nofficial FITS products.\n";

pub enum Outcome { Return(i64), Exit(i64, String, String), Exception(String) }

enum Fail { Exit(i64, String, String), Exc(String) }
impl From<String> for Fail { fn from(e: String) -> Self { Fail::Exc(e) } }
impl From<&str> for Fail { fn from(e: &str) -> Self { Fail::Exc(e.to_string()) } }

fn fe(e: crate::pyfits::FitsError) -> String {
    match e {
        crate::pyfits::FitsError::Io(e) if e.kind() == std::io::ErrorKind::NotFound => format!("FileNotFoundError: [Errno 2] No such file or directory: {e}"),
        o => format!("Unsupported: FITS: {o:?}"),
    }
}

fn acts() -> Vec<HAct> {
    vec![
        HAct::help_action(),
        HAct::opt(&[], "dap_file", Nargs::One, Some("dap_file"), None, None),
        HAct::opt(&[], "config_yaml", Nargs::One, Some("config_yaml"), None, None),
        HAct::opt(&[], "output_dir", Nargs::One, Some("output_dir"), None, None),
        HAct::opt(&["--catalog-cache"], "catalog_cache", Nargs::One, Some("CATALOG_CACHE"), None, None),
    ]
}

/// `dict` with insertion order (`d[k] = v` keeps the position of an existing key).
fn dict_set(d: &mut Vec<(PyVal, PyVal)>, k: &str, v: PyVal) {
    match d.iter_mut().find(|(a, _)| matches!(a, PyVal::Str(s) if s == k)) { Some(e) => e.1 = v, None => d.push((PyVal::Str(k.into()), v)) }
}
fn dict_get<'a>(d: &'a [(PyVal, PyVal)], k: &str) -> Option<&'a PyVal> {
    d.iter().find(|(a, _)| matches!(a, PyVal::Str(s) if s == k)).map(|(_, v)| v)
}
fn ns_set(ns: &mut Ns, k: &str, v: PyVal) {
    match ns.0.iter_mut().find(|(a, _)| a == k) { Some(e) => e.1 = v, None => ns.0.push((k.to_string(), v)) }
}
/// Python truthiness of a YAML value.
fn truthy(v: &PyVal) -> bool {
    match v {
        PyVal::None => false, PyVal::Bool(b) | PyVal::NpBool(b) => *b, PyVal::Int(i) | PyVal::NpInt64(i) => *i != 0,
        PyVal::Float(f) | PyVal::NpFloat64(f) => *f != 0.0, PyVal::Str(s) => !s.is_empty(),
        PyVal::List(l) | PyVal::Tuple(l) => !l.is_empty(), PyVal::Dict(d) => !d.is_empty(), PyVal::Other(_) => true,
    }
}
fn pystr(v: &PyVal) -> Result<String, String> { crate::pyyaml_dump::py_str(v) }

fn gcol<'a>(t: &'a GTable, name: &str) -> Option<&'a GCol> { t.iter().find(|(n, _)| n == name).map(|(_, c)| c) }
fn gcol_f(c: &GCol) -> Vec<f64> {
    match c {
        GCol::Int(v, _) => v.iter().map(|&x| x as f64).collect(), GCol::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        GCol::F32(v, _) => v.iter().map(|&x| x as f64).collect(), GCol::F64(v, _) => v.clone(), GCol::Str(v, _) => vec![f64::NAN; v.len()],
    }
}
fn gcol_str(c: &GCol) -> Vec<String> { (0..c.len()).map(|i| match c { GCol::Str(v, _) => v[i].clone(), o => o.elem_str(i) }).collect() }

/// The `read_DAP_file` table as the `Tab` the line-group routines take (masked numbers keep their masks).
fn atable_to_tab(t: &crate::read_dap::ATable) -> Tab {
    use crate::pt_tables::GCol as AG;
    let len = t.first().map_or(0, |c| c.1.len());
    let names = t.iter().map(|c| c.0.clone()).collect();
    let cols = t.iter().map(|(_, c)| match &c.data {
        AG::Int(v, _) => TabCol::Int(v.clone(), c.mask.clone()),
        AG::Bool(v) => TabCol::Int(v.iter().map(|&b| b as i64).collect(), c.mask.clone()),
        AG::F32(v, _) => TabCol::Num(v.iter().map(|&x| x as f64).collect(), c.mask.clone()),
        AG::F64(v, _) => TabCol::Num(v.clone(), c.mask.clone()),
        AG::Str(v, _) => TabCol::Text(v.clone()),
    }).collect();
    Tab { names, cols, len }
}

/// `re.sub(r'.dap.fits(?:.gz)?$', '', name)` (`.` is any character).
fn strip_label(name: &str) -> String {
    let b: Vec<char> = name.chars().collect();
    let n = b.len();
    let m = |p: usize, s: &str| -> bool { s.chars().enumerate().all(|(j, c)| b.get(p + j) == Some(&c)) };
    for p in 0..n {
        let core = p + 9 <= n && m(p + 1, "dap") && m(p + 5, "fits");
        if !core { continue; }
        if p + 9 == n || (p + 12 == n && m(p + 10, "gz")) { return b[..p].iter().collect(); }
    }
    name.to_string()
}

/// `slice(*(r or (None, None)))` of a YAML range value.
fn py_slice(v: &PyVal) -> Result<Option<crate::clean_frame_write::PySlice>, String> {
    if !truthy(v) { return Ok(None); }
    let (PyVal::List(l) | PyVal::Tuple(l)) = v else { return Err("Unsupported: non-list range".into()) };
    let item = |k: usize| -> Result<Option<i64>, String> { match l.get(k) { None | Some(PyVal::None) => Ok(None), Some(x) => py_int(x).map(Some) } };
    if l.len() > 3 { return Err(format!("TypeError: slice expected at most 3 arguments, got {}", l.len())); }
    let (start, stop, step) = match l.len() { 1 => (None, item(0)?, None), 2 => (item(0)?, item(1)?, None), _ => (item(0)?, item(1)?, item(2)?) };
    Ok(Some(crate::clean_frame_write::PySlice { start, stop, step }))
}
fn slice_indices(s: &Option<crate::clean_frame_write::PySlice>, n: usize) -> Result<Vec<usize>, String> {
    let Some(s) = s else { return Ok((0..n).collect()) };
    let step = s.step.unwrap_or(1);
    if step != 1 { return Err("Unsupported: range step".into()); }
    let clamp = |v: Option<i64>, d: i64| -> usize { let n = n as i64; let x = v.unwrap_or(d); let x = if x < 0 { (x + n).max(0) } else { x.min(n) }; x as usize };
    let (a, b) = (clamp(s.start, 0), clamp(s.stop, n as i64));
    Ok(if a < b { (a..b).collect() } else { vec![] })
}

fn plane_rows_f64(px: &Pixels, plane: usize, nrow: usize, nw: usize) -> Result<Vec<Vec<f64>>, String> {
    let off = plane * nrow * nw;
    Ok(match px {
        Pixels::F32(v) => (0..nrow).map(|i| v[off + i * nw..off + (i + 1) * nw].iter().map(|&x| x as f64).collect()).collect(),
        Pixels::F64(v) => (0..nrow).map(|i| v[off + i * nw..off + (i + 1) * nw].to_vec()).collect(),
        _ => return Err("Unsupported: integer MODEL planes".into()),
    })
}

fn image<'a>(hdus: &'a [crate::pyfits::Hdu], name: &str) -> Result<&'a crate::pyfits::Image, String> {
    let k = hdus.iter().enumerate().position(|(k, h)| k > 0 && matches!(h.header.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(name)))
        .ok_or_else(|| format!("KeyError: \"Extension '{name}' not found.\""))?;
    hdus[k].data.as_ref().ok_or_else(|| format!("Unsupported: extension {name} without data"))
}

pub struct Env<'a> { pub root: &'a Path, pub environ: &'a [(String, String)], pub now: f64, pub columns: usize }

pub fn clean_st_mw_main(prog: &str, argv: &[String], env: &Env) -> Outcome {
    match run(prog, argv, env) {
        Ok(c) => Outcome::Return(c),
        Err(Fail::Exit(c, o, e)) => Outcome::Exit(c, o, e),
        Err(Fail::Exc(e)) => Outcome::Exception(e),
    }
}

#[allow(clippy::too_many_lines)]
fn run(prog: &str, argv: &[String], env: &Env) -> Result<i64, Fail> {
    let acts = acts();
    let help = crate::py_help::format_help(prog, Some(DESCRIPTION), &acts, env.columns)?;
    let usage = crate::py_help::usage(prog, &acts, env.columns - 2);
    let opts: Vec<&[&str]> = vec![&["-h", "--help"], &["--catalog-cache"]];
    let nargs = [0usize, 1];
    let parser = Parser { prog, usage: &usage, help: &help, positionals: &["dap_file", "config_yaml", "output_dir"], options: &opts, known: false,
                          nargs: &nargs, check: None, required: &[1] };
    let p = match parser.parse_ex(argv) {
        Ok(p) => p,
        Err(ParseErr::Exit((c, o, e))) => return Err(Fail::Exit(c as i64, o, e)),
        Err(ParseErr::Exception(e)) => return Err(Fail::Exc(e)),
    };
    let perror = |msg: &str| Fail::Exit(2, String::new(), format!("{usage}{prog}: error: {msg}\n"));
    let pathify = |s: &str| PathBuf::from(crate::local_runner::py_path_str(s));
    let dap_file = pathify(&p.positionals[0]);
    let config_yaml = pathify(&p.positionals[1]);
    let output_dir = pathify(&p.positionals[2]);
    let catalog_cache = pathify(&p.values[1].as_ref().unwrap()[0]);
    let text = std::fs::read_to_string(&config_yaml).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let mut yaml_config = match crate::pyyaml_load::safe_load_str(&text)? { PyVal::Dict(d) => d, _ => return Err("Unsupported: config YAML is not a mapping".into()) };
    crate::plot_backend::select_from(dict_get(&yaml_config, "plot_backend"))?;
    crate::plot_backend::select_map_percentiles(dict_get(&yaml_config, "map_percentiles"))?;
    crate::plot_backend::select_map_fontsize(dict_get(&yaml_config, "map_fontsize"))?;
    crate::stellar_level::select_from(dict_get(&yaml_config, "adopted_model_renorm"))?;
    crate::stellar_level::select_negative_from(dict_get(&yaml_config, "negative_continuum_trend"))?;

    // with fits.open(args.dap_file) as hdus
    let raw = read_hdus_raw(&dap_file).map_err(fe)?;
    let header0 = raw[0].0.clone();
    let target = match header0.get("OBJECT") { None => String::new(), Some(Value::Str(s)) => s.trim().to_string(), Some(o) => format!("{o:?}").trim().to_string() };
    if target.is_empty() { return Err(perror("Input DAP has no OBJECT name")); }
    let mut seed_catalog = env.root.join("_legacy").join("lvm_LV_galaxies.csv");
    if !seed_catalog.is_file() {
        if let Some(d) = dict_get(&yaml_config, "lvmdap_dir").filter(|v| truthy(v)) { seed_catalog = PathBuf::from(pystr(d)?).join("_legacy").join("lvm_LV_galaxies.csv"); }
    }
    let mut simbad = |_: &str, _: Option<&str>| -> Result<crate::clean_st_mw_redshift::SimbadRows, String> {
        Err("Unsupported: SIMBAD query_object for a target missing from the Local Volume catalogue".into())
    };
    let mut ned = |_: &str| -> Result<Vec<Option<f64>>, String> { Err("Unsupported: NED query_object for a target missing from the Local Volume catalogue".into()) };
    let z = match crate::clean_st_mw_redshift::galaxy_redshift(&target, &catalog_cache, &seed_catalog, &mut simbad, &mut ned)? {
        None => { println!("{target}: outside the Local Volume target selection"); return Ok(0); }
        Some(z) => z,
    };
    let ext = |name: &str| -> Result<usize, String> {
        raw.iter().enumerate().position(|(k, h)| k > 0 && matches!(h.0.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end().eq_ignore_ascii_case(name)))
            .ok_or_else(|| format!("KeyError: \"Extension '{name}' not found.\""))
    };
    let k_pt = ext("PT")?;
    let mut pt = read_bintable(&raw[k_pt].0, &raw[k_pt].1, "PT")?;
    let k_info = ext("INFO")?;
    let info_t = read_bintable(&raw[k_info].0, &raw[k_info].1, "INFO")?;
    let mut info = Ns(vec![]);
    {
        let params = gcol_str(gcol(&info_t, "param").ok_or("KeyError: 'param'")?);
        let values: Vec<PyVal> = match gcol(&info_t, "value_yaml") {
            Some(c) => gcol_str(c).iter().map(|s| crate::pyyaml_load::safe_load_str(s)).collect::<Result<_, _>>()?,
            None => gcol_str(gcol(&info_t, "value").ok_or("KeyError: 'value'")?).into_iter().map(PyVal::Str).collect(),
        };
        for (k, v) in params.into_iter().zip(values) { ns_set(&mut info, &k, v); }
    }
    let dap = crate::read_dap::read_dap_file(&dap_file, false)?;
    print!("{}", dap.stdout);
    for w in &dap.warnings { eprintln!("UserWarning: {w}"); }
    let mtab = dap.table;
    let ids_m: Vec<String> = { let c = &mtab.iter().find(|c| c.0 == "id").ok_or("KeyError: 'id'")?.1; gcol_str(&c.data) };
    let pt_id = gcol_str(gcol(&pt, "id").ok_or("KeyError: 'id'")?);
    let mut index = std::collections::HashMap::new();
    for (i, k) in ids_m.iter().enumerate() { index.insert(k.clone(), i); }
    let order: Vec<isize> = pt_id.iter().map(|k| index.get(k).map(|&i| i as isize).ok_or_else(|| format!("KeyError: '{k}'"))).collect::<Result<_, _>>()?;
    let mtab: crate::read_dap::ATable = mtab.iter().map(|(n, c)| (n.clone(), c.take(&order))).collect();
    let measurements = atable_to_tab(&mtab);
    let hdr_list: Vec<(String, Header)> = raw.iter().enumerate().map(|(k, h)| {
        let name = match h.0.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_string(), _ => if k == 0 { "PRIMARY".into() } else { String::new() } };
        (name, h.0.clone())
    }).collect();
    let pt_second = gcol(&pt, "second").map(gcol_f);
    let component = crate::mw_line_groups::mw_component(&header0, &hdr_list[1..], pt_second.as_deref(), &measurements)?;

    let original = match info.get("lvm_file") { Some(v) if truthy(v) => pystr(v)?, _ => return Err(perror("Input DAP does not record its original lvmSFrame path")) };
    for key in ["nx_range", "ny_range"] {
        let mut v = info.get(key).cloned().unwrap_or(PyVal::None);
        if let PyVal::Str(s) = &v { v = if s == "None" { PyVal::None } else { crate::pyyaml_load::safe_load_str(s)? }; }
        dict_set(&mut yaml_config, key, v);
    }
    let ny = py_slice(dict_get(&yaml_config, "ny_range").unwrap())?;
    let nx = py_slice(dict_get(&yaml_config, "nx_range").unwrap())?;
    let orig_hdus = read_hdus(Path::new(&original)).map_err(fe)?;
    let input_header = orig_hdus[0].header.clone();
    let orig_raw = read_hdus_raw(Path::new(&original)).map_err(fe)?;
    let k_slit = orig_raw.iter().enumerate().position(|(k, h)| k > 0 && matches!(h.0.get("EXTNAME"), Some(Value::Str(s)) if s.trim_end() == "SLITMAP"))
        .ok_or("KeyError: \"Extension 'SLITMAP' not found.\"")?;
    let slit = read_bintable(&orig_raw[k_slit].0, &orig_raw[k_slit].1, "SLITMAP")?;
    let nslit = slit.first().map_or(0, |c| c.1.len());
    let ttype = gcol_str(gcol(&slit, "targettype").ok_or("KeyError: 'targettype'")?);
    let fstat = gcol_f(gcol(&slit, "fibstatus").ok_or("KeyError: 'fibstatus'")?);
    let sfib = gcol_f(gcol(&slit, "fiberid").ok_or("KeyError: 'fiberid'")?);
    let rows: Vec<usize> = slice_indices(&ny, nslit)?.into_iter().filter(|&r| ttype[r] == "science" && fstat[r] == 0.0).collect();
    let pt_fib = gcol_f(gcol(&pt, "fiberid").ok_or("KeyError: 'fiberid'")?);
    if rows.len() != pt_fib.len() || rows.iter().zip(&pt_fib).any(|(&r, &f)| sfib[r] != f) {
        return Err(perror("Original lvmSFrame fiber order does not match the DAP pointing table"));
    }
    let lsf_img = image(&orig_hdus, "LSF")?;
    let lsf_nw = *lsf_img.shape.last().unwrap_or(&0);
    let cols = slice_indices(&nx, lsf_nw)?;
    let lsf32: Vec<Vec<f32>> = match &lsf_img.pixels {
        Pixels::F32(v) => rows.iter().map(|&r| cols.iter().map(|&c| v[r * lsf_nw + c] / 2.354f32).collect()).collect(),
        _ => return Err("Unsupported: non-float32 LSF".into()),
    };
    let seeing = match input_header.get("GDRCOADD FWHMMED") {
        Some(Value::Bool(b)) => Some(*b as i64 as f64), Some(Value::Int(v)) => Some(*v as f64), Some(Value::Float(v) | Value::NpFloat(v)) => Some(*v), _ => None,
    };
    let seeing = match seeing { Some(s) if s.is_finite() && s > 0.0 => s, _ => match info.get("gaia_star_seeing_arcsec") { None => 2.0, Some(v) => py_float(v)? } };

    let name = crate::local_runner::path_name(&dap_file);
    let label = strip_label(&name);
    let suffix = if name.ends_with(".gz") { ".fits.gz" } else { ".fits" };
    let model_path = dap_file.with_file_name(format!("{label}.model{suffix}"));
    let model_hdus = read_hdus(&model_path).map_err(fe)?;
    let model_header = model_hdus[0].header.clone();
    let img = model_hdus[0].data.as_ref().ok_or("Unsupported: MODEL without data")?;
    let (nplanes, nrow, nw) = match img.shape.as_slice() { [a, b, c] => (*a, *b, *c), _ => return Err("Unsupported: MODEL is not 3D".into()) };
    let mut planes: Vec<(String, usize)> = vec![];
    for i in 0..nplanes {
        let v = model_header.get(&format!("NAME{i}")).ok_or_else(|| format!("KeyError: \"Keyword 'NAME{i}' not found.\""))?;
        let s = match v { Value::Str(s) => s.trim_end().to_string(), o => format!("{o:?}") };
        match planes.iter_mut().find(|(n, _)| *n == s) { Some(e) => e.1 = i, None => planes.push((s, i)) }
    }
    let plane = |n: &str| planes.iter().find(|(a, _)| a == n).map(|(_, i)| *i);
    let mw_plane = format!("gas_model_best_C{component:02}");
    let Some(k_mw) = plane(&mw_plane) else { return Err(perror(&format!("Missing {mw_plane} in {}", model_path.display()))) };
    let k_org = plane("org_spec").ok_or("KeyError: 'org_spec'")?;
    let observed = plane_rows_f64(&img.pixels, k_org, nrow, nw)?;
    if nrow != pt_id.len() { return Err(perror("DAP pointing table and MODEL have different row counts")); }
    let mw_f32 = matches!(img.pixels, Pixels::F32(_));
    let mut mw_model = plane_rows_f64(&img.pixels, k_mw, nrow, nw)?;
    let mask_img = image(&model_hdus, "MASK")?;
    let mut bad: Vec<Vec<bool>> = match &mask_img.pixels {
        Pixels::U8(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x != 0).collect()).collect(),
        Pixels::I16(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x != 0).collect()).collect(),
        Pixels::I32(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x != 0).collect()).collect(),
        Pixels::I64(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x != 0).collect()).collect(),
        Pixels::F32(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x != 0.0).collect()).collect(),
        Pixels::F64(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x != 0.0).collect()).collect(),
    };
    let err_img = image(&model_hdus, "ERROR")?;
    let mut variance: Vec<Vec<f64>> = plane_rows_f64(&err_img.pixels, 0, nrow, nw)?.into_iter().map(|r| r.iter().map(|&e| e * e).collect()).collect();
    let hnum = |k: &str| -> Result<f64, String> { match model_header.get(k) { Some(Value::Int(i)) => Ok(*i as f64), Some(Value::Float(f) | Value::NpFloat(f)) => Ok(*f), _ => Err(format!("KeyError: \"Keyword '{k}' not found.\"")) } };
    let (crval, crpix, cdelt) = (hnum("CRVAL1")?, hnum("CRPIX1")?, hnum("CDELT1")?);
    let wave: Vec<f64> = (0..nw).map(|k| crval + (((k as i64 + 1) as f64) - crpix) * cdelt).collect();
    let k_st = plane("model_spec").ok_or("KeyError: 'model_spec'")?;
    let stellar = plane_rows_f64(&img.pixels, k_st, nrow, nw)?;
    let argmin = |t: f64| -> usize { let mut b = 0; for k in 0..nw { if (wave[k] - t).abs() < (wave[b] - t).abs() { b = k; } } b };
    let (a1, a2) = (argmin(6300.0), argmin(6800.0));
    let (lo, hi) = if a1 <= a2 { (a1, a2) } else { (a2, a1) };
    let band: Vec<bool> = (0..nw).map(|k| k >= lo && k < hi).collect();
    let residual: Vec<f64> = if let Some(k) = plane("res_joint_spec") {
        let r = plane_rows_f64(&img.pixels, k, nrow, nw)?;
        r.iter().flat_map(|row| row[lo..hi].to_vec()).collect()
    } else {
        let mut r: Vec<Vec<f64>> = (0..nrow).map(|i| (lo..hi).map(|k| observed[i][k] - stellar[i][k]).collect()).collect();
        for n in ["gas_model_best_C01", "gas_model_best_C02"] {
            if let Some(kp) = plane(n) { let g = plane_rows_f64(&img.pixels, kp, nrow, nw)?; for i in 0..nrow { for (j, k) in (lo..hi).enumerate() { r[i][j] -= g[i][k]; } } }
        }
        r.into_iter().flatten().collect()
    };
    if lsf32.len() != nrow || lsf32.iter().any(|r| r.len() != nw) { return Err(perror("Original lvmSFrame LSF shape does not match the DAP MODEL")); }
    let lsf64: Vec<Vec<f64>> = lsf32.iter().map(|r| r.iter().map(|&x| x as f64).collect()).collect();
    let mut model_rows: Vec<bool> = match (&pt_second, component == 2) { (Some(s), true) => s.iter().map(|&x| x == 1.0).collect(), _ => vec![true; nrow] };
    for i in 0..nrow { model_rows[i] &= bad[i].iter().any(|&b| !b); }
    let mut mw_variance = vec![vec![0.0f64; nw]; nrow];
    let mut mw_bad = bad.clone();
    let yaml_ns = |k: &str| dict_get(&yaml_config, k).cloned();
    let first_sigma = info.get("sigma").cloned().or_else(|| yaml_ns("sigma")).ok_or("KeyError: 'sigma'")?;
    let first_sigma_gas = info.get("sigma_gas").cloned().or_else(|| yaml_ns("sigma-gas")).unwrap_or(PyVal::Float(f64::NAN));
    let s3 = match &first_sigma { PyVal::List(l) | PyVal::Tuple(l) => py_float(l.get(3).ok_or("IndexError: list index out of range")?)?, _ => return Err("TypeError: 'sigma' is not subscriptable".into()) };
    let sg = py_float(&first_sigma_gas)?;
    let yf = |k: &str, d: f64| -> Result<f64, String> { match dict_get(&yaml_config, k) { None => Ok(d), Some(v) => py_float(v) } };
    let scale = match info.get("flux_scaling") { None => 1e16, Some(v) => py_float(v)? };
    let base_error: Vec<Vec<f64>> = variance.iter().map(|r| r.iter().map(|v| v.sqrt()).collect()).collect();
    let mut out = String::new();
    let r = crate::mw_line_groups::subtract_line_groups(&wave, &mut mw_model, &base_error, &mut mw_variance, &mut mw_bad, &measurements, component, scale,
                                                        &model_rows, &lsf64, (s3, Some(sg)), yf("line_group_n_resolution", 3.0)?,
                                                        yf("line_group_window_n_sigma", 3.0)?, yf("lv_clean_subtract_n_sigma", 2.0)?, &mut out);
    print!("{out}");
    let (kept, dropped) = r?;
    if mw_f32 { for row in mw_model.iter_mut() { for x in row.iter_mut() { *x = *x as f32 as f64; } } }
    println!("# LV foreground line groups: {kept} subtracted, {dropped} below threshold");
    let flat = |v: &[Vec<f64>]| -> Vec<f64> { v.iter().flatten().copied().collect() };
    let err_tot: Vec<f64> = variance.iter().zip(&mw_variance).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x + y).sqrt()).collect::<Vec<_>>()).collect();
    let vt = match info.get("velocity_tolerance") { None => 100.0, Some(v) => py_float(v)? };
    let (galaxy, halpha_velocity) = crate::clean_st_mw::galaxy_mask(&wave, &flat(&observed), &flat(&stellar), &residual, &flat(&mw_model), &err_tot,
                                                                    &mw_bad.iter().flatten().copied().collect::<Vec<_>>(), &flat(&lsf64), &band, z, vt)?;
    let background: Vec<bool> = (0..nrow).map(|i| model_rows[i] && !galaxy[i]).collect();
    let interpolated: Vec<u8>;
    if galaxy.iter().any(|&g| g) && !background.iter().any(|&b| b) {
        // Owner decision of 31 Dec 2026 (3.2.4): with `mw_donor_table` the MW model comes from the BEST line means of
        // the nearest Milky Way pointing (src/mw_donor.rs) instead of the Python error; without it, the error.
        let table = match dict_get(&yaml_config, "mw_donor_table") { Some(v) if truthy(v) && !matches!(v, PyVal::Str(s) if s == "None") => pystr(v)?, _ => return Err(perror("No MW background fibers outside the detected galaxy region")) };
        let rules: Vec<String> = match dict_get(&yaml_config, "mw_donor_rules") {
            None | Some(PyVal::None) => vec!["gaia".into(), "gaia-mixed".into()],
            Some(PyVal::List(l)) => l.iter().map(pystr).collect::<Result<_, _>>()?,
            Some(o) => vec![pystr(o)?],
        };
        let (cra, cdec) = crate::mw_donor::header_centre(&header0);
        let (cra, cdec) = if cra.is_finite() && cdec.is_finite() { (cra, cdec) } else {
            let fin = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 } };
            (fin(&gcol_f(gcol(&pt, "ra").ok_or("KeyError: 'ra'")?)), fin(&gcol_f(gcol(&pt, "dec").ok_or("KeyError: 'dec'")?)))
        };
        let expnum = match header0.get("EXPOSURE") { Some(Value::Int(i)) => Some(*i), _ => None };
        let droot = match dict_get(&yaml_config, "mw_donor_root") { Some(v) if truthy(v) => Some(pystr(v)?), _ => None };
        let donor = crate::mw_donor::nearest(Path::new(&crate::local_runner::py_expanduser(&table, env.environ)?), droot.as_deref(), cra, cdec, expnum, &rules)?;
        let dtab = crate::mw_donor::donor_tab(&donor, component, nrow);
        let rows_all: Vec<bool> = (0..nrow).map(|i| bad[i].iter().any(|&b| !b)).collect();
        mw_model = vec![vec![0.0f64; nw]; nrow];
        mw_variance = vec![vec![0.0f64; nw]; nrow];
        mw_bad = bad.clone();
        let mut dout = String::new();
        let (dk, dd) = crate::mw_line_groups::subtract_line_groups(&wave, &mut mw_model, &base_error, &mut mw_variance, &mut mw_bad, &dtab, component, scale,
                                                                   &rows_all, &lsf64, (s3, Some(sg)), yf("line_group_n_resolution", 3.0)?,
                                                                   yf("line_group_window_n_sigma", 3.0)?, yf("lv_clean_subtract_n_sigma", 2.0)?, &mut dout)?;
        print!("{dout}");
        if mw_f32 { for row in mw_model.iter_mut() { for x in row.iter_mut() { *x = *x as f32 as f64; } } }
        println!("# LV foreground: {} galaxy fibers, no MW background fibers; MW model from the nearest MW pointing {:08} \
({:.3} deg, rule {}, {} lines from {}; line groups {dk} subtracted, {dd} below threshold)",
                 galaxy.iter().filter(|&&g| g).count(), donor.expnum, donor.distance_deg, donor.mwrule, donor.lines.len(), donor.file.display());
        interpolated = rows_all.iter().map(|&r| r as u8).collect();
    } else {
        let (m2, v2, b2, interp, missing) = crate::local_candidates::interpolate_mw_background::interpolate_mw_background(
            &flat(&mw_model), &flat(&mw_variance), &mw_bad.iter().flatten().copied().collect::<Vec<_>>(), &background, &galaxy, nw);
        mw_model = m2.chunks(nw).map(|c| c.iter().map(|&x| if mw_f32 { x as f32 as f64 } else { x }).collect()).collect();
        mw_variance = v2.chunks(nw).map(|c| c.to_vec()).collect();
        mw_bad = b2.chunks(nw).map(|c| c.iter().map(|&x| x != 0).collect()).collect();
        println!("# LV foreground: {} galaxy fibers, {} MW donor fibers, {missing} wavelength samples without donors",
                 galaxy.iter().filter(|&&g| g).count(), background.iter().filter(|&&b| b).count());
        interpolated = interp.iter().map(|&x| (x != 0) as u8).collect();
    }
    for i in 0..nrow { for k in 0..nw { bad[i][k] |= mw_bad[i][k]; } model_rows[i] |= interpolated[i] != 0; }
    let mut flux: Vec<Vec<f64>> = (0..nrow).map(|i| (0..nw).map(|k| observed[i][k] - mw_model[i][k]).collect()).collect();
    for i in 0..nrow { for k in 0..nw { variance[i][k] += mw_variance[i][k]; } }
    let mut error: Vec<Vec<f64>> = variance.iter().map(|r| r.iter().map(|v| v.sqrt()).collect()).collect();
    let cache_name = info.get("gaia_catalog_cache").filter(|v| truthy(v)).cloned();
    let cache_query = info.get("gaia_query").filter(|v| truthy(v)).cloned();
    let (Some(cache_name), Some(cache_query)) = (cache_name, cache_query) else { return Err(perror("Input DAP has no recorded Gaia catalog")) };
    let cache_dir = match info.get("gaia_cache_dir") { None | Some(PyVal::None) => "~/.cache/lvmdap/gaia/gaiadr4".to_string(), Some(PyVal::Str(s)) if s.is_empty() || s == "None" => "~/.cache/lvmdap/gaia/gaiadr4".to_string(), Some(v) => pystr(v)? };
    let cache_dir = crate::local_runner::py_expanduser(&cache_dir, env.environ)?;
    let cat_path = format!("{}/{}", crate::local_runner::py_path_str(&cache_dir), pystr(&cache_name)?);
    let Some(stars) = crate::gaia_live::cached(&cat_path, &pystr(&cache_query)?, 0.0)? else { return Err(perror(&format!("No matching Gaia catalog in {cat_path}"))) };
    // Rust option (owner 2026-12-30): `lv_star_cleaning_method` chooses the star cleaning of the LV refit:
    // `guess` (default, Python fac00ed: first-pass stellar models) or `template` (Rust 3.2.0 and Python before
    // fac00ed: RSP template fit with the Gaia parameters, star error added).
    let lv_method = match dict_get(&yaml_config, "lv_star_cleaning_method") {
        None | Some(PyVal::None) => "guess".to_string(),
        Some(PyVal::Str(m)) if m == "guess" || m == "template" => m.clone(),
        Some(o) => return Err(format!("ValueError: lv_star_cleaning_method must be guess or template, not {}", pystr(o)?).into()),
    };
    let pt_ra = gcol_f(gcol(&pt, "ra").ok_or("KeyError: 'ra'")?);
    let pt_dec = gcol_f(gcol(&pt, "dec").ok_or("KeyError: 'dec'")?);
    let fib_col = gcol(&pt, "fiberid").ok_or("KeyError: 'fiberid'")?;
    let fib_dtype = fib_col.dtype();
    let fiberid: Vec<i64> = match fib_col { GCol::Int(v, _) => v.clone(), _ => return Err("Unsupported: non-integer fiberid".into()) };
    let catalog = crate::gaia_star_clean::GaiaCatalog {
        ra: crate::gaia_star_clean::rows_values(&stars, "ra")?, dec: crate::gaia_star_clean::rows_values(&stars, "dec")?,
        parallax: crate::gaia_star_clean::rows_values(&stars, "parallax")?, parallax_error: crate::gaia_star_clean::rows_values(&stars, "parallax_error")?,
        teff: crate::gaia_star_clean::rows_values(&stars, "teff_gspphot")?, logg: crate::gaia_star_clean::rows_values(&stars, "logg_gspphot")?,
        azero: crate::gaia_star_clean::rows_values(&stars, "azero_gspphot")?,
    };
    // The template fit of Rust 3.2.0 / Python before fac00ed (`clean_gaia_star_fibers(method='subtract')`), on the
    // fibres in `only` (None: all).
    let template = |flux: &mut [Vec<f64>], error: &mut [Vec<f64>], only: Option<&[bool]>| -> Result<crate::gaia_star_clean::CleanColumns, String> {
        let rest: Vec<f32> = crate::lines::read_tab_el(&pystr(info.get("emission_lines_file_long").ok_or("KeyError: 'emission_lines_file_long'")?)?)
            .map_err(|e| e.to_string())?.iter().map(|r| r.wl).collect();
        let mw_col = format!("vel_Halpha_6562.85_best_C{component:02}");
        let mw_redshift: Vec<f64> = match measurements.names.iter().position(|n| *n == mw_col) {
            Some(k) => measurements.cols[k].as_float().ok_or("Unsupported: non-numeric MW velocity")?.iter().map(|v| v / C_KMS).collect(),
            None => vec![f64::NAN; nrow],
        };
        let mw_prior = match info.get("gas_prior_redshift") {
            None | Some(PyVal::None) => match info.get("redshift") { Some(PyVal::List(l)) => py_float(&l[0])?, _ => return Err("KeyError: 'redshift'".into()) },
            Some(v) => py_float(v)?,
        };
        let emission_mask = |i: usize| -> Vec<bool> {
            let gz = if halpha_velocity[i].is_finite() { halpha_velocity[i] / C_KMS } else { z };
            let mut m = crate::multicomp::catalogue_prior_mask(&wave, &lsf64[i], &rest, gz);
            let m2 = crate::multicomp::catalogue_prior_mask(&wave, &lsf64[i], &rest, z);
            let mz = if mw_redshift[i].is_finite() { mw_redshift[i] } else { mw_prior };
            let m3 = crate::multicomp::catalogue_prior_mask(&wave, &lsf64[i], &rest, mz);
            for k in 0..m.len() { m[k] = m[k] || m2[k] || m3[k]; }
            m
        };
        let rsp_file = pystr(info.get("rsp_file").ok_or("KeyError: 'rsp_file'")?)?;
        let verbose = info.get("verbose").map(truthy).unwrap_or(false);
        let etc = env.root.join("lvmdap/etc");
        let mut cout = String::new();
        let cr = crate::gaia_star_clean::clean_gaia_star_fibers_only(&original, &catalog, &fiberid, &fib_dtype, &pt_ra, &pt_dec, flux, error, &bad, seeing,
                                                                    "subtract", &wave, &rsp_file, &emission_mask, verbose, &etc, &mut cout, only);
        print!("{cout}");
        Ok(cr?.1)
    };
    let (clean_cols, star_model, gaia_frac, clean_method) = if lv_method == "template" {
        let clean_cols = template(&mut flux, &mut error, None)?;
        pt.push(("gaia_mw_star".into(), GCol::Bool(clean_cols.gaia_mw_star.clone())));
        pt.push(("cleaned".into(), GCol::Bool(clean_cols.cleaned.clone())));
        pt.push(("gaia_clean_warning".into(), GCol::Int(clean_cols.gaia_clean_warning.iter().map(|&x| x as i64).collect(), "int16")));
        (clean_cols, None, None, None)
    } else {
        // Owner 2026-12-20 (sdss/lvmdap fac00ed): the star guess comes from the first-pass stellar models.
        let catalogue_frac = gcol_f(gcol(&pt, "gaia_frac").ok_or("KeyError: 'gaia_frac'")?);
        let min_frac = match dict_get(&yaml_config, "lv_star_min_gaia_frac") { None => 0.1, Some(v) => crate::py_ns::py_float(v)? };
        // Optional (owner 2026-12-30, off by default as in Python 7bb40c3): a fibre whose star-free neighbours have a bad
        // first-pass fit (median MIN_CHISQ of the RSP table above lv_star_guess_chi2_factor x the frame median) takes the
        // template fit instead.
        let factor = match dict_get(&yaml_config, "lv_star_guess_chi2_factor") { None | Some(PyVal::None) => None,
                                                                                 Some(v) => Some(crate::py_ns::py_float(v)?) };
        let chi2: Option<Vec<f64>> = match factor {
            None => None,
            Some(_) => {
                let k_rsp = ext("RSP")?;
                let rsp = read_bintable(&raw[k_rsp].0, &raw[k_rsp].1, "RSP")?;
                let rid = gcol_str(gcol(&rsp, "id").ok_or("KeyError: 'id'")?);
                let rc = gcol_f(gcol(&rsp, "MIN_CHISQ").ok_or("KeyError: 'MIN_CHISQ'")?);
                let at: std::collections::HashMap<&str, f64> = rid.iter().map(|s| s.as_str()).zip(rc.iter().copied()).collect();
                Some(pt_id.iter().map(|k| at.get(k.as_str()).copied().unwrap_or(f64::NAN)).collect())
            }
        };
        let threshold = match (&chi2, factor) {
            (Some(c), Some(f)) => {
                let finite: Vec<f64> = c.iter().copied().filter(|x| x.is_finite()).collect();
                f * if finite.is_empty() { f64::NAN } else { crate::npcompat::np_median(&finite) }
            }
            _ => f64::NAN,
        };
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let (mut star_model, mut clean_cols, mut gaia_frac, fallback) = crate::gaia_star_clean::subtract_star_guess(
            &original, &catalog, &fiberid, &pt_ra, &pt_dec, &catalogue_frac, &mut flux, &stellar, seeing, 3, min_frac,
            chi2.as_deref().map(|c| (c, threshold)))?;
        let mut method: Vec<i16> = (0..nrow).map(|i| if clean_cols.cleaned[i] { 1 } else { 0 }).collect();
        if fallback.iter().any(|&f| f) {
            let before: Vec<Vec<f64>> = flux.clone();
            let t = template(&mut flux, &mut error, Some(&fallback))?;
            for i in (0..nrow).filter(|&i| fallback[i]) {
                clean_cols.cleaned[i] = t.cleaned[i];
                clean_cols.gaia_clean_warning[i] = t.gaia_clean_warning[i];
                if t.cleaned[i] {
                    method[i] = 2;
                    for k in 0..nw { star_model[i][k] = before[i][k] - flux[i][k]; }
                    let total = crate::npcompat::np_sum(&(0..nw).map(|k| if stellar[i][k].is_finite() { stellar[i][k] } else { 0.0 }).collect::<Vec<_>>());
                    let g = crate::npcompat::np_sum(&(0..nw).map(|k| if star_model[i][k].is_finite() { star_model[i][k] } else { 0.0 }).collect::<Vec<_>>());
                    gaia_frac[i] = if total > 0.0 { g / total } else { f64::NAN };
                }
            }
        }
        let pt_set = |pt: &mut Vec<(String, GCol)>, name: &str, col: GCol| match pt.iter_mut().find(|c| c.0 == name) {
            Some(c) => c.1 = col, None => pt.push((name.into(), col)) };
        pt_set(&mut pt, "gaia_mw_star", GCol::Bool(clean_cols.gaia_mw_star.clone()));
        pt_set(&mut pt, "cleaned", GCol::Bool(clean_cols.cleaned.clone()));
        pt_set(&mut pt, "gaia_clean_warning", GCol::Int(clean_cols.gaia_clean_warning.iter().map(|&x| x as i64).collect(), "int16"));
        pt_set(&mut pt, "gaia_frac", GCol::F64(gaia_frac.clone(), "float64"));
        pt_set(&mut pt, "gaia_clean_method", GCol::Int(method.iter().map(|&x| x as i64).collect(), "int16"));
        (clean_cols, Some(star_model), Some(gaia_frac), Some(method))
    };
    for i in 0..nrow { for k in 0..nw { if bad[i][k] { flux[i][k] = f64::NAN; error[i][k] = f64::NAN; } } }

    let mut minfo = info.clone();
    ns_set(&mut minfo, "sigma", first_sigma.clone());
    ns_set(&mut minfo, "sigma_gas", first_sigma_gas.clone());
    let fw = yaml_ns("fiber_workers").or_else(|| info.get("fiber_workers").cloned()).unwrap_or(PyVal::Int(1));
    ns_set(&mut minfo, "fiber_workers", fw);
    let var2: Vec<Vec<f64>> = error.iter().map(|r| r.iter().map(|e| e * e).collect()).collect();
    let pt_ids = crate::mw_foreground::PtIds::Str(pt_id.clone());
    let lsf_arg = crate::mw_foreground::Lsf::F32(lsf32.clone());
    let tables = crate::mw_foreground::measure_mw_foreground(&crate::mw_foreground::MwInputs {
        wave: &wave, model: &mw_model, variance: &var2, bad: &bad, lsf: &lsf_arg, stellar: &stellar, pt_id: &pt_ids, pt_ra: &pt_ra, pt_dec: &pt_dec, info: &minfo })?;

    let out_dir = PathBuf::from(crate::local_runner::py_path_str(&std::path::absolute(&output_dir).map_err(|e| e.to_string())?.to_string_lossy()));
    let out_dir = std::fs::canonicalize(&out_dir).unwrap_or(out_dir);
    let dap_parent = std::fs::canonicalize(&dap_file).map_err(|e| e.to_string())?.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    if out_dir == dap_parent { return Err(perror("Output directory must differ from the first-pass DAP directory")); }
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("OSError: {e}"))?;
    let clean_rss = out_dir.join(format!("{label}.clean{suffix}"));
    let run_yaml = out_dir.join(format!("{label}.yaml"));
    let hw = 500.0 / C_KMS;
    dict_set(&mut yaml_config, "output_path", PyVal::Str(out_dir.to_string_lossy().into()));
    dict_set(&mut yaml_config, "in_rss", PyVal::Bool(false));
    for k in ["secondary", "multicomp_refine", "multicomp_forced"] { dict_set(&mut yaml_config, k, PyVal::Bool(false)); }
    dict_set(&mut yaml_config, "gas_prior_source", PyVal::Str("LV".into()));
    dict_set(&mut yaml_config, "gas_prior_redshift", PyVal::Float(z));
    dict_set(&mut yaml_config, "gas_map_velocity_half_range_kms", PyVal::Float(500.0));
    // Rust addition (owner 2027-01-01, 3.2.5): the stellar velocity window of the LV refit follows the +-500 km/s of
    // this pass (Python 2.1.6 keeps velocity_tolerance, 150 km/s in the survey YAML; note for Python in
    // docs/NOTE_PYTHON_stellar_velocity_tolerance_LV.md). A value already in the YAML is kept.
    if matches!(dict_get(&yaml_config, "stellar_velocity_tolerance"), None | Some(PyVal::None)) {
        dict_set(&mut yaml_config, "stellar_velocity_tolerance", PyVal::Float(500.0));
    }
    dict_set(&mut yaml_config, "auto_z_min", PyVal::Float(z - hw));
    dict_set(&mut yaml_config, "auto_z_max", PyVal::Float(z + hw));
    let red1 = match dict_get(&yaml_config, "redshift") { Some(PyVal::List(l)) => l.get(1).cloned().ok_or("IndexError: list index out of range")?, _ => return Err("KeyError: 'redshift'".into()) };
    dict_set(&mut yaml_config, "redshift", PyVal::List(vec![PyVal::Float(z), red1, PyVal::Float(z - hw), PyVal::Float(z + hw)]));
    let sig = match dict_get(&yaml_config, "sigma") { Some(PyVal::List(l)) if l.len() >= 3 => l.clone(), _ => return Err("KeyError: 'sigma'".into()) };
    dict_set(&mut yaml_config, "sigma", PyVal::List(vec![sig[0].clone(), PyVal::Float(10.0), sig[2].clone(), PyVal::Float(300.0)]));
    let sn = py_float(dict_get(&yaml_config, "SN_CUT").ok_or("KeyError: 'SN_CUT'")?)?;
    dict_set(&mut yaml_config, "SN_CUT_ST", PyVal::Float(0.5 * sn));
    if galaxy.iter().any(|&g| g) {
        dict_set(&mut yaml_config, "integrated_fiberids", PyVal::List(fiberid.iter().zip(&galaxy).filter(|x| *x.1).map(|(&f, _)| PyVal::Int(f)).collect()));
    }
    // 'gaia_clean_warning' in pt.colnames: always true after clean_gaia_star_fibers
    dict_set(&mut yaml_config, "gaia_uncleaned_fiberids",
             PyVal::List(fiberid.iter().zip(&clean_cols.gaia_clean_warning).filter(|x| *x.1 != 0).map(|(&f, _)| PyVal::Int(f)).collect()));
    let footprint = info.get("gaia_footprint").cloned().unwrap_or(PyVal::None);
    let fp_none = matches!(&footprint, PyVal::None) || matches!(&footprint, PyVal::Str(s) if s.is_empty() || s == "None");
    dict_set(&mut yaml_config, "gaia_footprint", if fp_none { PyVal::Str(original.clone()) } else { footprint });
    let exposure = gcol_f(gcol(&pt, "exposure").ok_or("KeyError: 'exposure'")?);
    crate::clean_frame_write::write_clean_frame(&original, &clean_rss.to_string_lossy(), &exposure, &fiberid, &flux, &error, &wave,
                                                py_slice(dict_get(&yaml_config, "nx_range").unwrap())?, py_slice(dict_get(&yaml_config, "ny_range").unwrap())?)?;
    std::fs::write(&run_yaml, crate::pyyaml_dump::safe_dump(&PyVal::Dict(yaml_config.clone()))?).map_err(|e| format!("OSError: {e}"))?;
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let status = std::process::Command::new("lvm-dap-conf").arg(&clean_rss).arg(&label).arg(&run_yaml).status()
        .map_err(|e| format!("FileNotFoundError: [Errno 2] No such file or directory: 'lvm-dap-conf' ({e})"))?;
    let code = status.code().map(|c| c as i64).unwrap_or_else(|| -(std::os::unix::process::ExitStatusExt::signal(&status).unwrap_or(1) as i64));
    if code != 0 { return Ok(code); }
    let gz = match dict_get(&yaml_config, "gzip") { None => false, Some(v) => str_to_bool(v)? };
    let rsuf = if gz { ".fits.gz" } else { ".fits" };
    let prec = match dict_get(&yaml_config, "output_float_precision") {
        None => crate::recipe_ports::PrecisionArg::Int(64), Some(PyVal::Int(i)) => crate::recipe_ports::PrecisionArg::Int(*i),
        Some(PyVal::Float(f)) => crate::recipe_ports::PrecisionArg::Float(*f), Some(PyVal::Str(s)) => crate::recipe_ports::PrecisionArg::Str(s),
        Some(_) => crate::recipe_ports::PrecisionArg::Other,
    };
    let precision = crate::recipe_ports::resolve_output_precision(prec)?;
    let pt_in = crate::mw_archive::PtInput { id: pt_id.clone(), gaia_mw_star: Some(clean_cols.gaia_mw_star.clone()), cleaned: Some(clean_cols.cleaned.clone()),
                                             gaia_clean_warning: Some(clean_cols.gaia_clean_warning.clone()),
                                             fiberid: Some(fiberid.clone()), gaia_frac: gaia_frac.clone(), clean_method: clean_method.clone() };
    let star_flat: Option<Vec<f64>> = star_model.as_ref().map(|m| m.iter().flatten().copied().collect());
    let plane_out = if mw_f32 { crate::mw_archive::Plane::F32(flat(&mw_model).iter().map(|&x| x as f32).collect()) } else { crate::mw_archive::Plane::F64(flat(&mw_model)) };
    let fg: Vec<(String, Vec<(String, crate::fits_table::OutCol)>)> = vec![
        ("NP".into(), crate::dap_conf::out_cols(&tables.np)), ("PM".into(), crate::dap_conf::out_cols(&tables.pm)),
        ("PEK".into(), crate::dap_conf::out_cols(&tables.pek)), ("BEST".into(), crate::dap_conf::out_cols(&tables.best)),
    ];
    crate::mw_archive::archive_mw_component(&dap_file, &out_dir.join(format!("{label}.dap{rsuf}")), &out_dir.join(format!("{label}.model{rsuf}")), component,
                                            &pt_in, &flat(&observed), &plane_out, nw, &model_rows, &model_header, &fg, precision, scale, env.now, star_flat.as_deref())?;
    let do_plots = match dict_get(&yaml_config, "do_plots") { None => 0, Some(v) => py_int(v)? };
    if do_plots == 1 {
        let fig_type = match dict_get(&yaml_config, "out_plot_format") { None => "png".to_string(), Some(PyVal::Str(s)) => s.clone(),
                                                                          Some(o) => return Err(format!("Unsupported: out_plot_format {o:?}").into()) };
        crate::plot_backend::select_format(&fig_type);
        crate::dap_conf::mw_foreground_maps(&out_dir.join(format!("{label}.dap{rsuf}")), &input_header, &out_dir.to_string_lossy(), &label, &fig_type)?;
    }
    Ok(0)
}
