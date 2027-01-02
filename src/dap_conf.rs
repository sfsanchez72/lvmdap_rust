//! `lvmdap/_cmdline/dap.py::_dap_yaml(cmd_args)` / `_run_dap_yaml(cmd_args)` (LVM-DAP 2.1.6): the `lvm-dap-conf`
//! entry point, the core of LVM-DAP. Ported stage by stage in the reference order; each stage is checked against the
//! locals of the Python function captured at the same line (`runs/dapconf-*/trace_entry.py`), and the whole run
//! against the reference products.
//!
//! Stage A (dap.py 230-650): the configuration (`parse_dap_arguments`, `initialize_dap_parameters`, the pops and
//! re-insertions of the multicomp/secondary/Gaia settings in namespace order, the validity checks, the run seed),
//! the INFO HDU and replay header, the input frame, the line lists, the multicomponent scan masks, the integrated
//! spectra and their repaired fit inputs, and the integrated gas redshift.
//!
//! The memory diagnostics (`memory_diagnostics.report`) are a no-op unless `LVMDAP_MEM_PROFILE` is set; with it set
//! every checkpoint prints the report lines in Python's formats over the Rust buffers (owner decision of 25 Dec 2026,
//! OPEN_DECISIONS option (a); see port/discrepancies.md).

use std::path::PathBuf;

use crate::py_ns::{py_float, str_to_bool, Ns};
use crate::pyyaml_dump::PyVal;

/// `lvmdap.__version__` in the Python reference; the Rust port writes its own version (see `crate::version`).
pub const DAP_VERSION: &str = crate::version::VERSION;
/// `dap_date` of the Python reference (2026-12-16); the Rust port writes its release date (see `crate::version`).
pub const DAP_DATE: &str = crate::version::RELEASE_DATE;

/// Process environment of one run.
#[derive(Clone, Debug, Default)]
pub struct Env {
    /// `sys.argv[0]` basename for argparse.
    pub prog: String,
    /// `time.time()` at start (the time seed when `random_seed` is absent).
    pub now: f64,
    /// `SLURM_CPUS_PER_TASK`.
    pub slurm_cpus: Option<String>,
    /// The DAP source tree whose git SHA is recorded (`_provenance.dap_git_sha`), and the build-info fallback.
    pub source_root: PathBuf,
    pub build_info: Option<String>,
    /// `lvmdap.__file__` for `--version`.
    pub package_file: String,
    /// Write stage checkpoints here (comparison harness only).
    pub checkpoint_dir: Option<PathBuf>,
}

/// A checkpoint value.
pub enum Cp<'a> {
    F(&'a [f64]),
    F32(&'a [f32]),
    B(&'a [bool]),
    I(&'a [i64]),
    S(&'a [String]),
    Scalar(f64),
    Text(String),
    Ns(&'a Ns),
}

/// Write `label.txt` in the checkpoint directory: one `name<TAB>payload` line per value.
pub fn checkpoint(env: &Env, label: &str, vals: &[(&str, Cp)]) -> Result<(), String> {
    let Some(dir) = &env.checkpoint_dir else { return Ok(()) };
    let hx = |x: f64| format!("{:016x}", x.to_bits());
    let mut out = String::new();
    for (name, v) in vals {
        let payload = match v {
            Cp::F(a) => format!("f\t{}", a.iter().map(|&x| hx(x)).collect::<Vec<_>>().join(",")),
            Cp::F32(a) => format!("f\t{}", a.iter().map(|&x| hx(x as f64)).collect::<Vec<_>>().join(",")),
            Cp::B(a) => format!("b\t{}", a.iter().map(|&x| if x { "1" } else { "0" }).collect::<String>()),
            Cp::I(a) => format!("i\t{}", a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
            Cp::S(a) => format!("s\t{}", a.join("\x1f")),
            Cp::Scalar(x) => format!("f\t{}", hx(*x)),
            Cp::Text(t) => format!("t\t{}", t.replace('\n', "\\n")),
            Cp::Ns(ns) => {
                let items: Result<Vec<String>, String> =
                    ns.0.iter().map(|(k, v)| Ok(format!("{k}={}", crate::pyyaml_dump::py_repr_value(v)?))).collect();
                format!("n\t{}", items?.join("\x1f"))
            }
        };
        out.push_str(&format!("{name}\t{payload}\n"));
    }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{label}.txt")), out).map_err(|e| e.to_string())
}

fn mem_enabled() -> bool {
    let v = std::env::var("LVMDAP_MEM_PROFILE").unwrap_or_default().trim().to_lowercase();
    ["1", "true", "yes", "on"].contains(&v.as_str())
}

/// `vars(args).pop(key, default)`.
fn pop(ns: &mut Ns, key: &str, default: PyVal) -> PyVal {
    match ns.0.iter().position(|(k, _)| k == key) { Some(i) => ns.0.remove(i).1, None => default }
}

/// `args.redshift[i]` as float.
#[allow(dead_code)]
fn redshift_at(ns: &Ns, i: usize) -> Result<f64, String> {
    match ns.attr("redshift")? {
        PyVal::List(l) | PyVal::Tuple(l) => py_float(l.get(i).ok_or("IndexError: list index out of range")?),
        _ => Err("Unsupported: args.redshift of a non-list value".into()),
    }
}

/// `_dap_yaml(cmd_args)`: the run inside a fresh `run_random_seed` context; returns the exit status.
pub fn dap_yaml(cmd_args: &[String], env: &Env) -> Result<i32, String> {
    let mut run_seed = crate::rng::RunSeed(None);
    run_dap_yaml(cmd_args, env, &mut run_seed)
}

/// The state carried from stage A to the next stages.
pub struct StageA {
    pub args: Ns,
    pub replay_header: String,
    pub info_hdu: (crate::pyfits::Header, Vec<u8>),
    /// INFO rows as `Table(hdu_info.data)` reads them back (trailing blanks stripped).
    pub info_rows: Vec<(String, String, String)>,
    pub fiber_workers: i64,
    pub stellar_workers: i64,
    pub multicomp_enabled: bool,
    pub secondary: bool,
    pub strong_priority: bool,
    pub stage1: bool,
    pub weighted_halpha: bool,
    pub spatial_seeds: bool,
    pub gaia_enabled: bool,
    pub gaia_options: Vec<(String, PyVal)>,
    pub smooth_metadata: Vec<(String, PyVal)>,
    pub cloud_windows: Option<((f64, f64), (f64, f64))>,
    pub mask_settings: Option<crate::multicomp::MaskSettings>,
    pub original_width: f64,
    pub fraction: f64,
    pub flux_scaling: f64,
    pub dap_sha: String,
    pub rng: crate::rng::LegacyRandomState,
}

/// `_run_dap_yaml(cmd_args)`.
pub fn run_dap_yaml(cmd_args: &[String], env: &Env, run_seed: &mut crate::rng::RunSeed) -> Result<i32, String> {
    if cmd_args.len() == 1 && cmd_args[0] == "--version" {
        println!("lvm-dap {DAP_VERSION} ({})", env.package_file);
        return Ok(0);
    }
    let t_start = std::time::Instant::now();
    println!("##############################################################");
    println!("# LVM-DAP Started ...");
    println!("##############################################################");
    let a = match stage_a(cmd_args, env, run_seed)? {
        Ok(a) => a,
        Err(code) => return Ok(code),
    };
    let mut a = a;
    let mut a2 = stage_a2(&mut a, env)?;
    let mut b = stage_b(&mut a, &a2, env, run_seed)?;
    let mut c = stage_c(&mut a, &a2, &mut b, run_seed)?;
    let dd = stage_d(&a, &a2, &mut b, &mut c)?;
    if !a.gaia_enabled {
        write_dap_tables(&crate::production_products::dap_product_hdus(&dd.hdu_m_dap, &crate::pyyaml_dump::py_str(a.args.attr("output_profile")?)?)?,
                         &dd.out_file_m_dap, crate::py_ns::py_int(a.args.attr("output_float_precision")?)?, env.now)?;
    }
    if crate::py_ns::truthy(a.args.attr("dump_model")?)? { write_m_model(&a, &a2, &b, &c, &dd, env)?; }
    // dap.py 1033 `tab_m_best = changed[0]`: later readers (the gas prepass, dap.py 1587) see the Stage 1 table
    b.tab_m_best = dd.tab_m_best.clone();
    let mut e = stage_e(&mut a, &mut a2, &mut b, env, run_seed, (dd.m_planes.len(), dd.m_planes_f32))?;
    let mut f = stage_f(&mut a, &mut a2, &mut b, &mut e, env, run_seed)?;
    let mut dd = dd;
    let mut hdr_0 = dd.hdr_0.clone();
    let gaia = if a.gaia_enabled {
        let st = f.output_model[1].clone();
        let gx = append_gaia(&mut a, &a2, &mut dd, Some(&st), &mut hdr_0, env)?;
        let rows: Vec<(String, String, String)> = gx.metadata.clone();
        let strip = |s: &str| s.trim_end_matches([' ', '\0']).to_string();
        let mut all: Vec<(String, String, String)> = a.info_rows.iter().map(|(p, v, y)| (strip(p), strip(v), strip(y))).collect();
        all.extend(rows);
        a.info_hdu = crate::dap_core_params::info_hdu_from_rows(&all)?;
        a.info_rows = all;
        Some(gx)
    } else { None };
    if let Some(lines) = f.mem_before_stack.take() {
        let head = crate::memory_diagnostics::report_lines("after_rss_fits_before_stack", &crate::memory_diagnostics::Proc::now()?, &[], &[], None);
        println!("{}", head[0]);
        for l in lines { println!("{l}"); }
    }
    crate::stage_timing::add_since("preliminary_RSS_stellar_NP_PM", "rss_start");
    let mut g = stage_g(&a, &a2, &b, &mut f, env)?;
    let mut h = stage_h(&mut a, &mut a2, &b, &mut f, &mut g, env, run_seed)?;
    for (k, v) in &h.step3_info {
        let val = match v {
            PyVal::Float(x) | PyVal::NpFloat64(x) if !x.is_finite() => crate::pyfits::Value::Str(crate::pyyaml_dump::py_str(v)?),
            PyVal::Tuple(t) if t.len() == 2 => {
                hdr_0.set_hierarch(k, header_value(&t[0])?, Some(&crate::pyyaml_dump::py_str(&t[1])?)).map_err(fe)?;
                continue;
            }
            v => header_value(v)?,
        };
        hdr_0.set_hierarch(k, val, None).map_err(fe)?;
    }
    let i = stage_i(&mut a, &a2, &dd, &f, &mut g, &mut h, gaia.as_ref(), hdr_0, env, ())?;
    stage_j(&a, &a2, &dd, &mut f, &mut g, &h, &i, env, t_start)?;
    return Ok(0);
    checkpoint(env, "L1101", &[("args", Cp::Ns(&a.args)), ("hdu_m_sps[0].data[1]", Cp::F(&b.m_planes[1])),
                               ("m_second_model[0]", Cp::F32(c.m_second_model.as_deref().unwrap_or(&[])))])?;
    Err("Unsupported: lvm-dap-conf after the interpolated stellar tables is not yet ported".into())
}

/// Stage A, dap.py 230-419 (configuration). `Err(code)` is an argparse exit.
pub fn stage_a(cmd_args: &[String], env: &Env, run_seed: &mut crate::rng::RunSeed) -> Result<Result<StageA, i32>, String> {
    let dap_sha = crate::provenance::dap_git_sha(&env.source_root, env.build_info.as_deref());
    crate::memory_diagnostics::report("after_imports", &[], &[], None)?;
    let parsed = crate::dap_args::parse_dap_arguments(&env.prog, cmd_args, env.slurm_cpus.as_deref());
    print!("{}", parsed.stdout);
    eprint!("{}", parsed.stderr);
    let mut ns = match parsed.outcome {
        crate::dap_args::DapArgsOutcome::Args(v) => Ns(v),
        crate::dap_args::DapArgsOutcome::Exit(c) => return Ok(Err(c)),
        crate::dap_args::DapArgsOutcome::Exception(e) => return Err(e),
    };
    crate::plot_backend::select_from(ns.get("plot_backend"))?;
    crate::plot_backend::select_map_percentiles(ns.get("map_percentiles"))?;
    crate::plot_backend::select_map_fontsize(ns.get("map_fontsize"))?;
    // 3.2.5: Rizzma figures in the requested format (PNG by default, as Python's `out_plot_format`).
    if let Some(crate::pyyaml_dump::PyVal::Str(f)) = ns.get("out_plot_format") { crate::plot_backend::select_format(f); } else if ns.get("out_plot_format").is_none() { crate::plot_backend::select_format("png"); }
    crate::stellar_level::select_from(ns.get("adopted_model_renorm"))?;
    crate::stellar_level::select_negative_from(ns.get("negative_continuum_trend"))?;
    let mut replay_config: Vec<(String, PyVal)> =
        ns.0.iter().filter(|(k, _)| !["lvm_file", "label", "config_yaml"].contains(&k.as_str())).cloned().collect();
    // initialize_dap_parameters prints '# Input parameters initialized ...' only at the end of the function body
    let init_out = crate::dap_core_params::initialize_dap_parameters(&mut ns.0)?;
    print!("{init_out}");
    let fiber_workers = match pop(&mut ns, "fiber_workers", PyVal::None) {
        PyVal::Int(i) | PyVal::NpInt64(i) => i,
        v => return Err(format!("Unsupported: fiber_workers {v:?}")),
    };
    let stellar_workers = if ns.truthy_or("plot", false)? { 1 } else { fiber_workers };
    let debug = ns.truthy_or("debug", false)?;
    let profile = {
        let v = ns.attr("output_profile")?.clone();
        let arg = match &v { PyVal::None => crate::recipe_ports::ProfileArg::None, PyVal::Str(s) => crate::recipe_ports::ProfileArg::Str(s), _ => crate::recipe_ports::ProfileArg::Other };
        crate::recipe_ports::resolve_output_profile(arg, debug)?
    };
    ns.set("output_profile", PyVal::Str(profile));
    let prec = {
        let v = ns.get_or("output_float_precision", PyVal::Int(64));
        let arg = match &v {
            PyVal::Int(i) | PyVal::NpInt64(i) => crate::recipe_ports::PrecisionArg::Int(*i),
            PyVal::Float(f) | PyVal::NpFloat64(f) => crate::recipe_ports::PrecisionArg::Float(*f),
            PyVal::Str(s) => crate::recipe_ports::PrecisionArg::Str(s),
            _ => crate::recipe_ports::PrecisionArg::Other,
        };
        crate::recipe_ports::resolve_output_precision(arg)?
    };
    ns.set("output_float_precision", PyVal::Int(prec));
    let rp = ns.bool_or("retain_partial", true)?;
    ns.set("retain_partial", PyVal::Bool(rp));
    let mut smooth_metadata: Vec<(String, PyVal)> = crate::residual_cont::metadata(&residual_args(&ns)?)?
        .into_iter()
        .map(|(k, m)| (k, match m { crate::residual_cont::Meta::F(x) => PyVal::Float(x), crate::residual_cont::Meta::I(i) => PyVal::Int(i) }))
        .collect();
    smooth_metadata.push(("dap_git_sha".into(), PyVal::Str(dap_sha.clone())));
    let multicomp_enabled = str_to_bool(&pop(&mut ns, "multicomp_continuum_mask", PyVal::Bool(false)))?;
    let mut two: Vec<(String, PyVal)> = vec![];
    for (key, default) in [("secondary", PyVal::Bool(false)), ("strong_priority", PyVal::Bool(false)),
                           ("multicomp_fit_mode", PyVal::Str("sequential".into())), ("heii6560_max_ratio", PyVal::Float(0.1))] {
        let v = pop(&mut ns, key, default);
        two.push((key.to_string(), v));
    }
    for k in 0..2 { two[k].1 = PyVal::Bool(str_to_bool(&two[k].1)?); }
    let secondary = matches!(two[0].1, PyVal::Bool(true));
    let mf = match ns.get("multicomp_forced") { Some(v) => str_to_bool(v)?, None => secondary };
    ns.set("multicomp_forced", PyVal::Bool(mf));
    let cloud_windows = if secondary { cloud_scan_windows_args(&ns)? } else { None };
    let strong_priority = matches!(two[1].1, PyVal::Bool(true));
    let stage1 = secondary || strong_priority;
    if stage1 { crate::stage_timing::start(); }
    if secondary && !multicomp_enabled { return Err("ValueError: secondary requires multicomp_continuum_mask: true".into()); }
    if stage1 {
        let mode = crate::pyyaml_dump::py_str(&two[2].1)?;
        if !matches!(two[2].1, PyVal::Str(_)) || !(mode == "sequential" || mode == "joint") {
            return Err("ValueError: multicomp_fit_mode must be sequential or joint".into());
        }
        let r = py_float(&two[3].1)?;
        two[3].1 = PyVal::Float(r);
        if !r.is_finite() || r < 0.0 { return Err("ValueError: heii6560_max_ratio must be finite and nonnegative".into()); }
        if !ns.truthy_or("fit_PEK", true)? { return Err("ValueError: Stage 1 measurements require fit_PEK: true".into()); }
        for (k, v) in &two { ns.set(k, v.clone()); }
        if strong_priority {
            ns.set("strong_priority_blend_active", PyVal::Bool(multicomp_enabled));
            if !multicomp_enabled { println!("# strong_priority: blend protection inactive without multicomp_continuum_mask: true"); }
        }
    }
    let mut mask_vals: Vec<(String, f64)> = vec![];
    for (key, default) in [("multicomp_scan_half_range_kms", 400.0), ("multicomp_scan_sn_cut", 5.0), ("multicomp_peak_nsigma", 3.0),
                           ("multicomp_mask_nsigma", 3.0), ("multicomp_sigma_int_kms", 30.0)] {
        let v = pop(&mut ns, key, PyVal::Float(default));
        if multicomp_enabled {
            let f = py_float(&v)?;
            if !f.is_finite() || f <= 0.0 { return Err(format!("ValueError: {key} must be positive and finite")); }
            mask_vals.push((key.to_string(), f));
        }
    }
    let mut mask_settings = None;
    if multicomp_enabled {
        ns.set("multicomp_continuum_mask", PyVal::Bool(true));
        for (k, v) in &mask_vals { ns.set(k, PyVal::Float(*v)); }
        mask_settings = Some(crate::multicomp::MaskSettings { scan_half_range_kms: mask_vals[0].1, scan_sn_cut: mask_vals[1].1,
            peak_nsigma: mask_vals[2].1, mask_nsigma: mask_vals[3].1, sigma_int_kms: mask_vals[4].1 });
    }
    let spatial_seeds = str_to_bool(ns.attr("gas_map_spatial_peak_seed")?)? && str_to_bool(ns.attr("gas_map_enabled")?)?;
    let weighted_halpha = str_to_bool(ns.attr("gas_map_halpha_weighted_seed")?)?;
    if weighted_halpha && !spatial_seeds { return Err("ValueError: Halpha-weighted seeds require the spatial gas prepass".into()); }
    let (mut original_width, mut fraction) = (f64::NAN, f64::NAN);
    if spatial_seeds {
        let joint = crate::gas_velocity_map::joint_spatial_settings(&ns)?;
        let mut settings = vec!["gas_map_spatial_peak_sn_cut", "gas_map_spatial_fit_fraction"];
        if weighted_halpha && joint.is_none() { return Err("ValueError: Halpha-weighted seeds require joint spatial settings".into()); }
        if joint.is_none() { settings.push("gas_map_spatial_difference_kms"); }
        for key in settings {
            let v = ns.attr(key)?;
            let bad = matches!(v, PyVal::None) || { let f = py_float(v)?; !f.is_finite() || f <= 0.0 };
            if bad { return Err(format!("ValueError: {key} must be positive when spatial gas seeds are enabled")); }
        }
        fraction = py_float(ns.attr("gas_map_spatial_fit_fraction")?)?;
        if fraction > 1.0 { return Err("ValueError: gas_map_spatial_fit_fraction cannot exceed 1".into()); }
        original_width = ns.float_or("velocity_tolerance", 30.0)?;
        if !original_width.is_finite() || original_width <= 0.0 {
            return Err("ValueError: velocity_tolerance must be positive when spatial gas seeds are enabled".into());
        }
    }
    if let Some(v) = ns.get("pek_flux_lower_nsigma").cloned() {
        if !matches!(v, PyVal::None) {
            let f = py_float(&v)?;
            if !f.is_finite() || f <= 0.0 { return Err("ValueError: pek_flux_lower_nsigma must be finite and positive or null".into()); }
            ns.set("pek_flux_lower_nsigma", PyVal::Float(f));
            ns.set("pek_flux_sigma_definition", PyVal::Str("median(error within 2 sigma_obs)*sqrt(2 sqrt(pi) sigma_obs dlambda)".into()));
        }
    }
    let gaia_defaults: Vec<(&str, PyVal)> = vec![
        ("gaia_foreground", PyVal::Bool(true)), ("gaia_star_gmax", PyVal::Float(16.0)), ("gaia_star_nmax", PyVal::Int(20000)),
        ("gaia_tap_url", PyVal::Str(crate::gaia_live::ARCHIVE.into())), ("gaia_timeout", PyVal::Float(300.0)),
        ("gaia_cache_dir", PyVal::None), ("gaia_refresh", PyVal::Bool(false)), ("gaia_offline", PyVal::Bool(false)),
        ("gaia_star_seeing_arcsec", PyVal::Float(2.0)), ("gaia_frac_dominated", PyVal::Float(0.5)), ("gaia_footprint", PyVal::None),
        ("gaia_radius", PyVal::Float(crate::gaia_live::RADIUS_DEG)),
    ];
    let mut gaia_options: Vec<(String, PyVal)> = gaia_defaults.into_iter().map(|(k, d)| (k.to_string(), pop(&mut ns, k, d))).collect();
    let gf = gaia_options.remove(0).1;
    let gaia_enabled = str_to_bool(&gf)?;
    let seed = match ns.get("random_seed") {
        Some(v) => v.clone(),
        None => PyVal::Int(crate::pyio::print_time(false, None, true, env.now)),
    };
    let seed = match seed {
        PyVal::Int(i) if (0..1i64 << 32).contains(&i) => i,
        _ => return Err("ValueError: random_seed must be an integer from 0 to 4294967295".into()),
    };
    ns.set("random_seed", PyVal::Int(seed));
    run_seed.0 = Some((seed as u64, 0));
    let mut rng = crate::rng::LegacyRandomState::new(0);
    let s = run_seed.resolve(None).unwrap();
    rng.seed(s as u32);
    if !gaia_enabled {
        let mut upd = vec![("gaia_foreground".to_string(), PyVal::Bool(false))];
        upd.extend(gaia_options.iter().cloned());
        for (k, v) in upd {
            match smooth_metadata.iter_mut().find(|(x, _)| *x == k) { Some(e) => e.1 = v, None => smooth_metadata.push((k, v)) }
        }
    }
    let extra: Vec<(PyVal, PyVal)> = smooth_metadata.iter().map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
    let info_rows = crate::dap_core_params::dap_info_rows(&ns.0, Some(&extra))?;
    let info_hdu = crate::dap_core_params::info_hdu_from_rows(&info_rows)?;
    let mut upd = vec![("random_seed".to_string(), PyVal::Int(seed)), ("gaia_foreground".to_string(), PyVal::Bool(gaia_enabled))];
    upd.extend(gaia_options.iter().cloned());
    for (k, v) in upd {
        match replay_config.iter_mut().find(|(x, _)| *x == k) { Some(e) => e.1 = v, None => replay_config.push((k, v)) }
    }
    let rc = PyVal::Dict(replay_config.into_iter().map(|(k, v)| (PyVal::Str(k), v)).collect());
    let replay_yaml = crate::pyyaml_dump::safe_dump(&crate::pyyaml_dump::info_yaml_value(&rc)?)?;
    let replay_header = b64encode(replay_yaml.as_bytes());
    let flux_scaling = ns.float_or("flux_scaling", 1e16)?;
    println!("# Flux scaling factor: {}", crate::npcompat::py_repr_f64(flux_scaling));
    println!("# Input parameters initialized ...");
    checkpoint(env, "L419", &[("args", Cp::Ns(&ns)), ("replay_header", Cp::Text(replay_header.clone())),
                              ("seed", Cp::Scalar(seed as f64))])?;
    Ok(Ok(StageA { args: ns, replay_header, info_hdu, info_rows, fiber_workers, stellar_workers, multicomp_enabled, secondary, strong_priority,
                   stage1, weighted_halpha, spatial_seeds, gaia_enabled, gaia_options, smooth_metadata, cloud_windows, mask_settings,
                   original_width, fraction, flux_scaling, dap_sha, rng }))
}

/// The residual-continuum `Args` view of the namespace (`metadata(args)`).
fn residual_args(ns: &Ns) -> Result<crate::residual_cont::Args, String> {
    use crate::dap_models::Setting;
    let to_setting = |v: &PyVal| -> Setting {
        match v {
            PyVal::None => Setting::None,
            PyVal::Bool(b) | PyVal::NpBool(b) => Setting::Bool(*b),
            PyVal::Int(i) | PyVal::NpInt64(i) => Setting::Num(*i as f64),
            PyVal::Float(f) | PyVal::NpFloat64(f) => Setting::Num(*f),
            PyVal::Str(s) => Setting::Text(s.clone()),
            other => Setting::Text(crate::pyyaml_dump::py_str(other).unwrap_or_default()),
        }
    };
    let w_range = match ns.get("w_range") {
        Some(PyVal::List(l)) | Some(PyVal::Tuple(l)) if l.len() >= 2 => Some((py_float(&l[0])?, py_float(&l[1])?)),
        _ => None,
    };
    Ok(crate::residual_cont::Args { attrs: ns.0.iter().map(|(k, v)| (k.clone(), to_setting(v))).collect(), w_range })
}

/// `_cloud_scan_windows(args)`.
fn cloud_scan_windows_args(ns: &Ns) -> Result<Option<((f64, f64), (f64, f64))>, String> {
    let src = ns.get("gas_prior_source").cloned().unwrap_or(PyVal::None);
    if !matches!(&src, PyVal::Str(s) if ["LMC", "SMC", "MagBridge"].contains(&s.as_str())) { return Ok(None); }
    let lo = ns.get("gas_prior_secondary_min_kms").cloned().unwrap_or(PyVal::None);
    let hi = ns.get("gas_prior_secondary_max_kms").cloned().unwrap_or(PyVal::None);
    if matches!(lo, PyVal::None) && matches!(hi, PyVal::None) { return Ok(None); }
    let mw = (py_float(&lo)?, py_float(&hi)?);
    if !mw.0.is_finite() || !mw.1.is_finite() || mw.0 >= mw.1 {
        return Err("ValueError: Cloud secondary bounds must be finite and increasing".into());
    }
    let center = py_float(ns.attr("gas_prior_redshift")?)? * 299792.458;
    let width = py_float(ns.attr("gas_map_velocity_half_range_kms")?)?;
    Ok(Some(((center - width, center + width), mw)))
}

/// `base64.b64encode(data).decode('ascii')`.
pub fn b64encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}



/// The state after stage A2 (dap.py 370-650).
pub struct StageA2 {
    pub wl: Vec<f64>,
    pub nrow: usize,
    pub ncol: usize,
    pub flux: Vec<f64>,
    pub eflux: Vec<f64>,
    pub lsf32: Vec<f32>,
    pub lsf_mean32: Vec<f32>,
    pub lsf_mean_frame: crate::readers::Arr,
    pub input_mask: crate::readers::Arr,
    pub bad_pixels: Vec<bool>,
    pub general_wave_mask: Vec<bool>,
    pub hdr: crate::readers::HeaderSubset,
    /// The primary header of the input frame (`hdr_0`) and the FLUX header as `load_LVM_rss` returns it, after
    /// `hdr_flux['NAXIS2'] = len(tab_PT)`.
    pub hdr_0: crate::pyfits::Header,
    pub hdr_flux: crate::pyfits::Header,
    pub tab_pt: crate::strong_priority::MTable,
    /// (unit, description) of the PT columns that have them.
    pub pt_meta: Vec<(String, String, String)>,
    pub configured_strong_lines: Vec<crate::lines::ElRow>,
    pub tab_el: Vec<crate::lines::ElRow>,
    pub el_cluster_id: Vec<i64>,
    pub el_clusters: Vec<Vec<crate::lines::ElRow>>,
    pub pm_strong_clusters: Vec<Vec<crate::lines::ElRow>>,
    pub multicomp: Option<crate::multicomp::Masks>,
    pub integrated: crate::integrated::Integrated,
    pub int_bad_pixels: Vec<bool>,
    pub int_nrow: usize,
    pub bad_integrated: Vec<bool>,
    pub int_fit_flux: Vec<f64>,
    pub int_fit_eflux: Vec<f64>,
    pub prepared: crate::integrated::PreparedIntegrated,
    pub z_gas: f64,
    pub gas_redshift: crate::redshift::RedshiftResult,
    /// `cleaned` of dap.py 1324-1372 (`gaia_star_cleaning`): the fibres whose MW star was cleaned, or None.
    pub cleaned: Option<Vec<bool>>,
}

fn opt_str(ns: &Ns, k: &str) -> Result<Option<String>, String> {
    match ns.get(k) { None | Some(PyVal::None) => Ok(None), Some(v) => Ok(Some(crate::pyyaml_dump::py_str(v)?)) }
}

fn range_arg(ns: &Ns, k: &str) -> Result<Option<(i64, i64)>, String> {
    match ns.get(k) {
        None | Some(PyVal::None) => Ok(None),
        Some(PyVal::List(l)) | Some(PyVal::Tuple(l)) if l.len() == 2 => Ok(Some((crate::py_ns::py_int(&l[0])?, crate::py_ns::py_int(&l[1])?))),
        Some(v) => Err(format!("Unsupported: {k} = {v:?}")),
    }
}

fn arr_f64(a: &crate::readers::Arr, what: &str) -> Result<Vec<f64>, String> {
    match a { crate::readers::Arr::F64(v) => Ok(v.clone()), _ => Err(format!("Unsupported: {what} dtype {}", a.dtype())) }
}

/// Stage A2: dap.py 370-650.
pub fn stage_a2(a: &mut StageA, env: &Env) -> Result<StageA2, String> {
    use crate::readers::Arr;
    use crate::strong_priority::{MCol, MData, MTable};
    let ns = &mut a.args;
    let ny_range = range_arg(ns, "ny_range")?;
    let nx_range = range_arg(ns, "nx_range")?;
    let sky_hack = str_to_bool(ns.attr("sky_hack")?)?;
    let mask_to_val = crate::py_ns::truthy(ns.attr("mask_to_val")?)?;
    let _sn_cut_st = ns.float_or("SN_CUT_ST", py_float(ns.attr("SN_CUT")?)?)?;
    println!("# Reading input data ...");
    let lvm_file = crate::pyyaml_dump::py_str(ns.attr("lvm_file")?)?;
    let sigma_gas = py_float(ns.attr("sigma_gas")?)?;
    let in_args = crate::input::InputArgs {
        lvm_file: lvm_file.clone(), in_cube: ns.truthy_or("in_cube", false)?, lvmsim: crate::py_ns::truthy(ns.attr("lvmsim")?)?,
        in_rss: crate::py_ns::truthy(ns.attr("in_rss")?)?, remask: ns.truthy_or("remask", false)?, sigma_gas,
    };
    let mut d = crate::input::load_input_data(&in_args, ny_range, nx_range, sky_hack, mask_to_val, a.flux_scaling).map_err(|e| e.to_string())?;
    // dap.py 419 `after_load_input`; the original (`_org`) buffers are still alive at 463 (Rust: their shapes and dtypes)
    d.log.push(format!("{}after_load_input", crate::input::MEM_MARK));
    let org_mem = (d.nrow, d.ncol, d.flux.dtype(), d.eflux.dtype(), d.lsf.dtype(), d.input_mask.dtype());
    if in_args.in_cube || in_args.lvmsim || in_args.in_rss {
        return Err("Unsupported: lvm-dap-conf product headers for cube, simulator or generic RSS input".into());
    }
    let (hdr_0, mut hdr_flux) = {
        let raw = crate::pyfits::read_hdus_raw(std::path::Path::new(&lvm_file)).map_err(|e| format!("{e:?}"))?;
        let h0 = raw[0].0.clone();
        let hf = raw.iter().find(|(h, _)| matches!(h.get("EXTNAME"), Some(crate::pyfits::Value::Str(s)) if s.trim_end() == "FLUX"))
            .ok_or("KeyError: \"Extension ('FLUX', 1) not found.\"")?.0.clone();
        (h0, hf)
    };
    {
        use crate::pyfits::Value;
        let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
        // rss_f_hdr["CRVAL1"] = rss_f_hdr["CRVAL1"]*m2a (m2a=1), the same for CDELT1, then NAXIS1/NAXIS2
        for k in ["CRVAL1", "CDELT1"] {
            let v = match hdr_flux.get(k) {
                Some(Value::Int(i)) | Some(Value::NpInt(i)) => Value::Int(*i),
                Some(Value::Float(x)) | Some(Value::NpFloat(x)) => Value::Float(*x),
                other => return Err(format!("Unsupported: {k} = {other:?}")),
            };
            hdr_flux.setitem(k, v).map_err(fe)?;
        }
        // load_LVM_rss: NAXIS1 = shape[1]; with nx_range, NAXIS1 = nx_range[1]-nx_range[0]+1 (Python's +1 kept) and
        // CRVAL1 = CRVAL1 + nx_range[0]*CDELT1 (Python int/float arithmetic); the ny_range NAXIS2 value is
        // overwritten below by dap.py's `hdr_flux['NAXIS2']=len(tab_PT)`.
        let naxis1 = match nx_range {
            None => d.ncol as i64,
            Some((lo, hi)) => {
                let crval = match (hdr_flux.get("CRVAL1"), hdr_flux.get("CDELT1")) {
                    (Some(Value::Int(c)), Some(Value::Int(s))) => Value::Int(c + lo * s),
                    (Some(Value::Int(c)), Some(Value::Float(s))) => Value::Float(*c as f64 + lo as f64 * s),
                    (Some(Value::Float(c)), Some(Value::Int(s))) => Value::Float(c + (lo * s) as f64),
                    (Some(Value::Float(c)), Some(Value::Float(s))) => Value::Float(c + lo as f64 * s),
                    other => return Err(format!("Unsupported: CRVAL1/CDELT1 = {other:?}")),
                };
                hdr_flux.setitem("CRVAL1", crval).map_err(fe)?;
                hi - lo + 1
            }
        };
        let _ = ny_range;
        hdr_flux.setitem("NAXIS1", Value::Int(naxis1)).map_err(fe)?;
        hdr_flux.setitem("NAXIS2", Value::Int(d.tab_pt.id.len() as i64)).map_err(fe)?;
    }
    let pt_full = d.tab_pt.clone();
    let cfg = crate::input::PrepConfig {
        emission_lines_file: crate::pyyaml_dump::py_str(ns.attr("emission_lines_file")?)?,
        emission_lines_file_long: crate::pyyaml_dump::py_str(ns.attr("emission_lines_file_long")?)?,
        mask_file: opt_str(ns, "mask_file")?, sky_lines_file: opt_str(ns, "emission_lines_file_sky")?,
        sky_half_width: match ns.get("sky_mask_half_width") { None | Some(PyVal::None) => None, Some(v) => Some(py_float(v)?) },
        sky_lsf_factor: ns.float_or("sky_mask_lsf_factor", 1.0)?, sigma_gas,
        max_cluster_span: ns.float_or("max_cluster_span", 300.0)?, max_adjacent_distance: ns.float_or("max_adjacent_distance", 100.0)?,
    };
    let p = crate::input::prepare_fit_inputs(d, &cfg, mask_to_val).map_err(|e| e.to_string())?;
    for l in &p.data.log {
        match l.strip_prefix(crate::input::MEM_MARK) {
            None => println!("{l}"),
            Some(stage) => {
                use crate::memory_diagnostics::{report, Obj};
                let (n0, nc, fd, ed, ld, md) = org_mem;
                let (n1, sd) = (p.data.nrow, p.data.flux.dtype());
                let org = |name: &'static str, dt: &'static str| (name, Obj::array(&[n0, nc], dt));
                let sel = |name: &'static str, dt: &'static str| (name, Obj::array(&[n1, nc], dt));
                match stage {
                    "after_load_input" => report(stage, &[org("rss_flux_org", fd), org("rss_eflux_org", ed), org("LSF_rss_org", ld),
                                                         org("input_mask_org", md), org("bad_pixels_org", "bool")], &[], None)?,
                    "after_fiber_selection" => report(stage, &[org("rss_flux_org", fd), sel("rss_flux", sd), org("rss_eflux_org", ed),
                                                               sel("rss_eflux", p.data.eflux.dtype()), org("LSF_rss_org", ld), sel("LSF_rss", p.data.lsf.dtype()),
                                                               sel("input_mask", p.data.input_mask.dtype()), sel("bad_pixels", "bool")], &[], None)?,
                    _ => report(stage, &[sel("rss_flux", sd), sel("rss_eflux", p.data.eflux.dtype()), sel("LSF_rss", p.data.lsf.dtype())], &[], None)?,
                }
            }
        }
    }
    let _ = pt_full;
    let dd = p.data;
    let (nrow, ncol) = (dd.nrow, dd.ncol);
    let lsf32 = match &dd.lsf { Arr::F32(v) => v.clone(), o => return Err(format!("Unsupported: LSF_rss dtype {}", o.dtype())) };
    let mut flux = arr_f64(&dd.flux, "rss_flux")?;
    let eflux = arr_f64(&dd.eflux, "rss_eflux")?;
    let bad_pixels = dd.bad_pixels.clone();
    let t = &dd.tab_pt;
    let mut tab_pt = MTable { len: t.id.len(), cols: vec![
        MCol { name: "id".into(), data: MData::Str(t.id.clone()), mask: None },
        MCol { name: "ra".into(), data: MData::F64(t.ra.clone()), mask: None },
        MCol { name: "dec".into(), data: MData::F64(t.dec.clone()), mask: None },
        MCol { name: "mask".into(), data: MData::Bool(t.mask.clone()), mask: None },
        MCol { name: "fiberid".into(), data: MData::I64(t.fiberid.clone()), mask: None },
        MCol { name: "exposure".into(), data: MData::I64(t.exposure.clone()), mask: None },
    ] };
    let mut pt_meta: Vec<(String, String, String)> = vec![];
    // lsf_mean = LSF_mean if hdr_0.get('LVMCUBE', False) else np.mean(LSF_rss, axis=0)
    if crate::readers::primary_flag(&lvm_file, "LVMCUBE").map_err(|e| e.to_string())? {
        return Err("Unsupported: LVMCUBE input (cube LSF_mean branch)".into());
    }
    let lsf_mean32 = crate::multicomp::lsf_mean_f32(&lsf32, ncol);
    hdr_flux.setitem("NAXIS2", crate::pyfits::Value::Int(nrow as i64)).map_err(|e| format!("{e:?}"))?;
    let mut multicomp = None;
    if a.multicomp_enabled {
        let gas_prior_z = match ns.get("gas_prior_redshift") { None | Some(PyVal::None) => None, Some(v) => Some(py_float(v)?) };
        let stellar_prior_z = redshift_at(ns, 0)?;
        let mask_lsf: Vec<f64> = crate::multicomp::mask_lsf_f32(&lsf32, &lsf_mean32).iter().map(|&x| x as f64).collect();
        let strong: Vec<f32> = p.tab_el_strong.iter().map(|x| x.wl).collect();
        let mut out = crate::multicomp::Stdout::default();
        let scan_start = std::time::Instant::now();
        let m = crate::multicomp::make_masks(&dd.wl, &flux, &eflux, &bad_pixels, &mask_lsf, &strong, &strong, stellar_prior_z, gas_prior_z,
                                             a.mask_settings.as_ref().unwrap(), a.cloud_windows, &mut out)?;
        crate::stage_timing::add("V1_fiber_scan_and_mask", scan_start);
        print!("{}", out.0);
        let ncomp = m.components.len() / nrow.max(1);
        let count: Vec<i64> = (0..nrow).map(|i| m.components[i * ncomp..(i + 1) * ncomp].iter().filter(|x| x.is_finite()).count() as i64).collect();
        tab_pt.set_column("ncomp_scan", MData::I64(count.clone()));
        for j in 0..ncomp {
            let name = format!("vcomp_scan_{}", j + 1);
            tab_pt.set_column(&name, MData::F64((0..nrow).map(|i| m.components[i * ncomp + j]).collect()));
            pt_meta.push((name, "km/s".into(), "Observed frame, positive redshift c*z, same convention as BEST".into()));
        }
        let ge1 = count.iter().filter(|&&c| c >= 1).count() as i64;
        let ge2 = count.iter().filter(|&&c| c >= 2).count() as i64;
        ns.set("multicomp_n_fibers_ge1", PyVal::Int(ge1));
        ns.set("multicomp_n_fibers_ge2", PyVal::Int(ge2));
        println!("# Component scan: {ge2} of {} fibers have multiple velocity candidates", count.len());
        multicomp = Some(m);
    }
    let auto_z_min = py_float(ns.attr("auto_z_min")?)?;
    let auto_z_max = py_float(ns.attr("auto_z_max")?)?;
    let sn_cut = match ns.attr("SN_CUT")? {
        PyVal::Int(i) | PyVal::NpInt64(i) => crate::integrated::PyNum::Int(*i),
        v => crate::integrated::PyNum::Float(py_float(v)?),
    };
    let z0 = redshift_at(ns, 0)?;
    let mut log = Vec::new();
    let mut integ = crate::integrated::create_integrated_spectra(&dd.wl, &flux, &eflux, &lsf32, auto_z_min, auto_z_max, sn_cut,
                                                                 (6400.0, 6500.0), &bad_pixels, z0, 100.0, &mut log)?;
    for l in log.drain(..) { println!("{l}"); }
    let mut int_bad_pixels = bad_pixels.clone();
    let mut int_nrow = nrow;
    if let Some(ids) = ns.get("integrated_fiberids").cloned() {
        if crate::py_ns::truthy(&ids)? {
            let list: Vec<i64> = match &ids { PyVal::List(l) | PyVal::Tuple(l) => l.iter().map(crate::py_ns::py_int).collect::<Result<_, _>>()?,
                                              _ => return Err("Unsupported: integrated_fiberids of a non-list value".into()) };
            let fib = t.fiberid.clone();
            let rows: Vec<usize> = (0..nrow).filter(|&r| list.contains(&fib[r])).collect();
            if !rows.is_empty() {
                let take = |v: &[f64]| -> Vec<f64> { rows.iter().flat_map(|&r| v[r * ncol..(r + 1) * ncol].iter().copied()).collect() };
                let l2: Vec<f32> = rows.iter().flat_map(|&r| lsf32[r * ncol..(r + 1) * ncol].iter().copied()).collect();
                let b2: Vec<bool> = rows.iter().flat_map(|&r| bad_pixels[r * ncol..(r + 1) * ncol].iter().copied()).collect();
                let g = crate::integrated::create_integrated_spectra(&dd.wl, &take(&flux), &take(&eflux), &l2, auto_z_min, auto_z_max, sn_cut,
                                                                     (6400.0, 6500.0), &b2, z0, 100.0, &mut log)?;
                for l in log.drain(..) { println!("{l}"); }
                integ = crate::integrated::Integrated { sn_map: integ.sn_map, high_sn_mask: integ.high_sn_mask, we: integ.we, cw: integ.cw, ..g };
                int_bad_pixels = b2;
                int_nrow = rows.len();
                println!("# Integrated spectrum from {} galaxy fibers (LV foreground classification)", rows.len());
            } else {
                println!("# Integrated spectrum: no listed galaxy fiber found; using all fibers");
            }
        }
    }
    let ie = &integ.int_eflux_mean;
    let bad_integrated: Vec<bool> = (0..ncol)
        .map(|c| (0..int_nrow).all(|r| int_bad_pixels[r * ncol + c]) || !integ.int_flux_mean[c].is_finite() || !ie[c].is_finite() || ie[c] <= 0.0)
        .collect();
    let (int_fit_flux, int_fit_eflux) = crate::input::repair_masked_rss_spectra(&Arr::F64(integ.int_flux_mean.clone()), &Arr::F64(ie.clone()),
                                                                               &bad_integrated, ncol, 1e6).map_err(|e| e.to_string())?;
    println!("# Integrated fit: {} wavelength samples repaired with inflated errors", bad_integrated.iter().filter(|&&b| b).count());
    let prepared = crate::integrated::prepare_integrated_spectrum(&integ.int_flux_mean, ie, 51, &mut log);
    for l in log.drain(..) { println!("{l}"); }
    {
        use crate::memory_diagnostics::{report, Obj};
        report("after_integrated", &[("rss_flux", Obj::array(&[nrow, ncol], "float64")), ("rss_eflux", Obj::array(&[nrow, ncol], "float64")),
                                     ("LSF_rss", Obj::array(&[nrow, ncol], "float32")), ("bad_pixels", Obj::array(&[nrow, ncol], "bool")),
                                     ("int_flux", Obj::array(&[integ.int_flux.len()], "float64")), ("int_eflux", Obj::array(&[ie.len()], "float64"))],
               &[], None)?;
    }
    // args.flux_scale defaults from the integrated spectrum
    if let Some(PyVal::List(fs)) = ns.get("flux_scale").cloned() {
        let eqn = |v: &PyVal, x: f64| -> Result<bool, String> { Ok(py_float(v).map(|f| f == x).unwrap_or(false)) };
        if fs.len() >= 2 && eqn(&fs[0], -1.0)? && eqn(&fs[1], 1.0)? {
            let med = crate::npcompat::np_median(&prepared.m_flux);
            let mut nfs = fs.clone();
            nfs[0] = PyVal::NpFloat64(-0.1 * med.abs());
            nfs[1] = PyVal::NpFloat64(3.0 * med.abs() + 10.0 * crate::integrated::np_std(&prepared.m_flux));
            ns.set("flux_scale", PyVal::List(nfs));
        }
    } else {
        return Err("Unsupported: args.flux_scale of a non-list value".into());
    }
    // gas_args = copy(args); gas_args.redshift[0] = args.gas_prior_redshift
    let mut redshift: Vec<f64> = match ns.attr("redshift")? {
        PyVal::List(l) => l.iter().map(py_float).collect::<Result<_, _>>()?,
        _ => return Err("Unsupported: args.redshift of a non-list value".into()),
    };
    let mut redshift_is_np: Vec<bool> = match ns.attr("redshift")? { PyVal::List(l) => l.iter().map(|v| matches!(v, PyVal::NpFloat64(_))).collect(), _ => vec![] };
    if let Some(gp) = ns.get("gas_prior_redshift").filter(|v| !matches!(v, PyVal::None)) {
        redshift[0] = py_float(gp)?;
        redshift_is_np[0] = matches!(gp, PyVal::NpFloat64(_));
    }
    let mut ra = crate::redshift::RedshiftArgs {
        n_narrow: crate::py_ns::py_int(ns.attr("n_narrow")?)?, n_medium: crate::py_ns::py_int(ns.attr("n_medium")?)?,
        n_broad: crate::py_ns::py_int(ns.attr("n_broad")?)?, n_iter: crate::py_ns::py_int(ns.attr("n_iter")?)?,
        peak_threshold: py_float(ns.attr("peak_threshold")?)?, n_cut_peaks: py_float(ns.attr("n_cut_peaks")?)?,
        velocity_tolerance: py_float(ns.attr("velocity_tolerance")?)?, min_matches: crate::py_ns::py_int(ns.attr("min_matches")?)?,
        auto_redshift: crate::py_ns::truthy(ns.attr("auto_redshift")?)?, z_min: auto_z_min, z_max: auto_z_max,
        verbose: crate::py_ns::truthy(ns.attr("verbose")?)?, redshift, redshift_is_np,
        w_range_nl_str: crate::pyyaml_dump::py_str(ns.attr("w_range_nl")?)?,
    };
    let rz = crate::redshift::estimate_integrated_redshift(&dd.wl, &integ.int_flux_we, &integ.int_eflux_we, &mut ra, true,
                                                           Some(&p.general_wave_mask), &mut log)?;
    for l in log.drain(..) { println!("{l}"); }
    let z_gas = rz.z_guess;
    println!("# Integrated gas redshift: {}", crate::npcompat::py_fixed(z_gas, 8));
    let _ = &mut flux;
    let m = multicomp.as_ref();
    let empty: Vec<f64> = vec![];
    checkpoint(env, "L651", &[
        ("wl__w", Cp::F(&dd.wl)), ("rss_flux", Cp::F(&flux)), ("rss_eflux", Cp::F(&eflux)), ("LSF_rss", Cp::F32(&lsf32)),
        ("bad_pixels", Cp::B(&bad_pixels)), ("general_wave_mask", Cp::B(&p.general_wave_mask)), ("lsf_mean", Cp::F32(&lsf_mean32)),
        ("multicomp_velocities", Cp::F(m.map(|m| &m.components[..]).unwrap_or(&empty))),
        ("int_flux", Cp::F(&integ.int_flux)), ("int_eflux", Cp::F(&integ.int_eflux_mean)), ("int_flux_we", Cp::F(&integ.int_flux_we)),
        ("int_eflux_we", Cp::F(&integ.int_eflux_we)), ("int_flux_mean", Cp::F(&integ.int_flux_mean)), ("int_nvalid", Cp::I(&integ.int_nvalid)),
        ("bad_integrated", Cp::B(&bad_integrated)), ("int_fit_flux", Cp::F(&int_fit_flux)), ("int_fit_eflux", Cp::F(&int_fit_eflux)),
        ("SN_map", Cp::F(&integ.sn_map)), ("high_SN_mask", Cp::B(&integ.high_sn_mask)), ("m_flux", Cp::F(&prepared.m_flux)),
        ("e_flux", Cp::F(&prepared.e_flux)), ("s_flux", Cp::F(&prepared.s_flux)), ("m_flux_SN", Cp::Scalar(prepared.m_flux_sn)),
        ("z_gas", Cp::Scalar(z_gas)), ("args", Cp::Ns(ns)),
    ])?;
    Ok(StageA2 { cleaned: None,
        wl: dd.wl.clone(), nrow, ncol, flux, eflux, lsf32, lsf_mean32, lsf_mean_frame: dd.lsf_mean.clone(), input_mask: dd.input_mask.clone(),
        bad_pixels, general_wave_mask: p.general_wave_mask, hdr: dd.hdr.clone(), hdr_0, hdr_flux, tab_pt, pt_meta, configured_strong_lines: p.tab_el_strong,
        tab_el: p.tab_el, el_cluster_id: p.el_cluster_id, el_clusters: p.el_clusters, pm_strong_clusters: p.pm_strong_clusters, multicomp,
        integrated: integ, int_bad_pixels, int_nrow, bad_integrated, int_fit_flux, int_fit_eflux, prepared, z_gas, gas_redshift: rz,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Adapters between the namespace / driver tables and the argument structs of the ported fit functions
// ---------------------------------------------------------------------------------------------------------------

pub const C_KMS: f64 = 299792.458;

fn pynum(v: &PyVal) -> Result<crate::gas_output::PyNum, String> {
    use crate::gas_output::PyNum;
    Ok(match v {
        PyVal::Int(i) | PyVal::NpInt64(i) => PyNum::Int(*i),
        PyVal::Bool(b) | PyVal::NpBool(b) => PyNum::Int(*b as i64),
        other => PyNum::Float(py_float(other)?),
    })
}

fn list4(ns: &Ns, k: &str) -> Result<[Option<crate::gas_output::PyNum>; 4], String> {
    match ns.attr(k)? {
        PyVal::List(l) | PyVal::Tuple(l) => {
            let mut out: [Option<crate::gas_output::PyNum>; 4] = [None, None, None, None];
            for (i, o) in out.iter_mut().enumerate() { if let Some(v) = l.get(i) { *o = Some(pynum(v)?); } }
            Ok(out)
        }
        v => Err(format!("Unsupported: args.{k} = {v:?}")),
    }
}

fn pair_f(ns: &Ns, k: &str) -> Result<(Option<f64>, Option<f64>), String> {
    match ns.attr(k)? {
        PyVal::List(l) | PyVal::Tuple(l) => {
            let g = |i: usize| -> Result<Option<f64>, String> { match l.get(i) { None | Some(PyVal::None) => Ok(None), Some(v) => Ok(Some(py_float(v)?)) } };
            Ok((g(0)?, g(1)?))
        }
        v => Err(format!("Unsupported: args.{k} = {v:?}")),
    }
}

fn opt_f(ns: &Ns, k: &str) -> Result<Option<f64>, String> {
    match ns.get(k) { None | Some(PyVal::None) => Ok(None), Some(v) => Ok(Some(py_float(v)?)) }
}
/// Optional list of floats (null or missing: None).
fn opt_f_list(ns: &Ns, k: &str) -> Result<Option<Vec<f64>>, String> {
    match ns.get(k) {
        None | Some(PyVal::None) => Ok(None),
        Some(PyVal::List(l)) | Some(PyVal::Tuple(l)) => Ok(Some(l.iter().map(py_float).collect::<Result<_, _>>()?)),
        Some(v) => Ok(Some(vec![py_float(v)?])),
    }
}
fn opt_i(ns: &Ns, k: &str) -> Result<Option<i64>, String> {
    match ns.get(k) { None | Some(PyVal::None) => Ok(None), Some(v) => Ok(Some(crate::py_ns::py_int(v)?)) }
}
fn opt_b(ns: &Ns, k: &str) -> Result<Option<bool>, String> {
    match ns.get(k) { None => Ok(None), Some(v) => Ok(Some(crate::py_ns::truthy(v)?)) }
}

/// The `args` view read by `fit_individual_rss_spectrum(_or_adopt_result)` and `fit_rss_pm_clusters`.
pub fn adopt_args(ns: &Ns, argv0: &str) -> Result<crate::rss_adopt_fit::AdoptArgs, String> {
    use crate::rss_fiber_fit::RssFitArgs;
    let path = |k: &str| -> Result<PathBuf, String> { Ok(PathBuf::from(crate::pyyaml_dump::py_str(ns.attr(k)?)?)) };
    let opt_path = |k: &str| -> Result<Option<PathBuf>, String> { Ok(opt_str(ns, k)?.map(PathBuf::from)) };
    let redshift: Vec<crate::gas_output::PyNum> = match ns.attr("redshift")? {
        PyVal::List(l) | PyVal::Tuple(l) => l.iter().map(pynum).collect::<Result<_, _>>()?,
        v => return Err(format!("Unsupported: args.redshift = {v:?}")),
    };
    let fs = pair_f(ns, "flux_scale")?;
    let fit = RssFitArgs {
        redshift, sigma: list4(ns, "sigma")?,
        stellar_sigma: ns.get("stellar_sigma").filter(|v| !matches!(v, PyVal::None)).cloned(), av: list4(ns, "AV")?, rsp_file: path("rsp_file")?, rsp_nl_file: opt_path("rsp_nl_file")?,
        config_file: path("config_file")?, lvmdap_dir: opt_str(ns, "lvmdap_dir")?, w_range: pair_f(ns, "w_range")?,
        w_range_nl: pair_f(ns, "w_range_nl")?, flux_scale: fs, mask_file: opt_path("mask_file")?,
        emission_lines_file: opt_path("emission_lines_file")?, ignore_gas: crate::py_ns::truthy(ns.attr("ignore_gas")?)?,
        sigma_inst: opt_f(ns, "sigma_inst")?, sigma_gas: opt_f(ns, "sigma_gas")?, plot: crate::py_ns::py_int(ns.attr("plot")?)?,
        verbose: opt_b(ns, "verbose")?, full_verbose: opt_b(ns, "full_verbose")?, n_narrow: opt_i(ns, "n_narrow")?,
        n_medium: opt_i(ns, "n_medium")?, n_broad: opt_i(ns, "n_broad")?, n_iter: opt_i(ns, "n_iter")?,
        peak_threshold: opt_f(ns, "peak_threshold")?, n_cut_peaks: opt_f(ns, "n_cut_peaks")?,
        velocity_tolerance: opt_f(ns, "velocity_tolerance")?, sn_cut: opt_f(ns, "SN_CUT")?,
        line_group_window_n_sigma: opt_f(ns, "line_group_window_n_sigma")?, best_degenerate_n_sigma: opt_f(ns, "best_degenerate_n_sigma")?,
        resid: residual_args(ns)?, argv0: argv0.to_string(),
    };
    // `refine_gas=not args.single_gas_fit` is evaluated (attribute must exist) but unused by auto_rsp_elines_rnd
    let _ = crate::py_ns::truthy(ns.attr("single_gas_fit")?)?;
    let pm = pm_cluster_args(ns)?;
    Ok(crate::rss_adopt_fit::AdoptArgs {
        fit, pm_fit_engine: ns.get("pm_fit_engine").map(crate::pyyaml_dump::py_str).transpose()?,
        bin_av: crate::py_ns::py_int(ns.attr("bin_AV")?)? as usize, n_mc: opt_i(ns, "N_MC")?, min_matches: opt_f(ns, "min_matches")?,
        stellar_kinematics_method: Some(kinematics_method(ns)?),
        stellar_ratio_smooth_dw: opt_f(ns, "stellar_ratio_smooth_dw")?, stellar_grid_two_pass: opt_b(ns, "stellar_grid_two_pass")?,
        stellar_grid_detect_nsigma: opt_f(ns, "stellar_grid_detect_nsigma")?,
        stellar_grid_self_vel_range: ns.get("stellar_grid_self_vel_range").cloned(),
        stellar_grid_self_sigma_range: ns.get("stellar_grid_self_sigma_range").cloned(), stellar_fourier_mdegree: opt_i(ns, "stellar_fourier_mdegree")?, stellar_hybrid_vel_range: opt_f(ns, "stellar_hybrid_vel_range")?, stellar_velocity_tolerance: opt_f(ns, "stellar_velocity_tolerance")?, stellar_kinematics_mask_lines: opt_f_list(ns, "stellar_kinematics_mask_lines")?, n_leg: opt_i(ns, "n_leg")?,
        smooth_method: ns.get("smooth_method").map(crate::pyyaml_dump::py_str).transpose()?, pm,
        label: ns.get("label").map(crate::pyyaml_dump::py_str).transpose()?,
        output_path: ns.get("output_path").map(crate::pyyaml_dump::py_str).transpose()?,
    })
}

/// The attributes `fit_rss_pm_clusters` reads from `args` (with its getattr defaults).
pub fn pm_cluster_args(ns: &Ns) -> Result<crate::pm_clusters::PmClusterArgs, String> {
    use crate::pm_clusters::{PmClusterArgs, RecoveryArg};
    let engine = match ns.get("pm_fit_engine") { None => "fit3d".to_string(), Some(v) => crate::pyyaml_dump::py_str(v)? };
    let recovery = match ns.get("pm_fit3d_recovery") {
        None => RecoveryArg::Bool(false),
        Some(PyVal::Bool(b)) | Some(PyVal::NpBool(b)) => RecoveryArg::Bool(*b),
        Some(v) => RecoveryArg::Text(crate::pyyaml_dump::py_str(v)?),
    };
    let vt = ns.float_or("velocity_tolerance", 30.0)?;
    let bounds = |k: &str| -> Result<Option<(f64, f64)>, String> {
        match ns.get(k) { None | Some(PyVal::None) => Ok(None), Some(_) => { let p = pair_f(ns, k)?; Ok(Some((p.0.unwrap_or(f64::NAN), p.1.unwrap_or(f64::NAN)))) } }
    };
    Ok(PmClusterArgs {
        sigma3: match list4(ns, "sigma")?[3] { Some(x) => x.f(), None => return Err("IndexError: list index out of range".into()) },
        sigma_gas: ns.float_or("sigma_gas", f64::NAN)?, engine: engine.clone(), recovery, velocity_tolerance: vt,
        line_group_window_n_sigma: ns.float_or("line_group_window_n_sigma", 3.0)?, best_degenerate_n_sigma: ns.float_or("best_degenerate_n_sigma", 2.0)?,
        scipy: crate::pm_reconstruct::PmScipyArgs {
            initial_sigma_kms: ns.float_or("pm_scipy_initial_sigma_kms", 30.0)?, velocity_bounds: bounds("pm_scipy_velocity_bounds")?,
            velocity_tolerance: vt, sigma_kms_bounds: bounds("pm_scipy_sigma_kms_bounds")?, max_nfev: ns.int_or("pm_scipy_max_nfev", 150)?,
        },
    })
}

/// A line list (`ElRow`s) as the `LineList` of the fit functions (float32 rest wavelengths widened).
pub fn line_list(rows: &[crate::lines::ElRow]) -> crate::rss_fiber_fit::LineList {
    crate::rss_fiber_fit::LineList { ids: rows.iter().map(|r| r.id.clone()).collect(), wl: rows.iter().map(|r| r.wl as f64).collect(),
                                     blended: Some(rows.iter().map(|r| r.blended != 0).collect()) }
}

/// `tab_el` rows as an astropy-like table (id str, wl float32, blended int64, lsf float32).
pub fn line_mtable(rows: &[crate::lines::ElRow], with_tags: bool) -> crate::strong_priority::MTable {
    use crate::strong_priority::{MCol, MData, MTable};
    let mut cols = vec![MCol { name: "id".into(), data: MData::Str(rows.iter().map(|r| r.id.clone()).collect()), mask: None },
                        MCol { name: "wl".into(), data: MData::F32(rows.iter().map(|r| r.wl).collect()), mask: None }];
    if with_tags {
        cols.push(MCol { name: "blended".into(), data: MData::I64(rows.iter().map(|r| r.blended).collect()), mask: None });
        cols.push(MCol { name: "lsf".into(), data: MData::F32(rows.iter().map(|r| r.lsf).collect()), mask: None });
    }
    MTable { len: rows.len(), cols }
}

/// `Tab` (fit-function output) as an `MTable` (numbers as float64, integers as int64).
pub fn tab_to_mtable(t: &crate::dap_models::Tab) -> crate::strong_priority::MTable {
    use crate::dap_models::TabCol;
    use crate::strong_priority::{MCol, MData, MTable};
    let cols = t.names.iter().zip(&t.cols).map(|(n, c)| {
        let (data, mask) = match c {
            // add_gas_sigma_kms: np.full(n_fib, np.nan, dtype=np.float32) (exact: the values came from float32).
            // Draft by node C Qwen2.5-Coder-7B (local-coding evidence 9002c0d5), reviewed.
            TabCol::Num(v, m) if n.starts_with("sigma_kms_") => (MData::F32(v.iter().map(|&x| x as f32).collect()), m.clone()),
            TabCol::Num(v, m) => (MData::F64(v.clone()), m.clone()),
            TabCol::Int(v, m) => (MData::I64(v.clone()), m.clone()),
            TabCol::Text(v) => (MData::Str(v.clone()), None),
            TabCol::Other => (MData::Str(vec![String::new(); t.len]), None),
        };
        MCol { name: n.clone(), data, mask }
    }).collect();
    MTable { len: t.len, cols }
}

fn rss_err(e: crate::rss_fiber_fit::RssFitError) -> String {
    match e { crate::rss_fiber_fit::RssFitError::Py(m) => m, crate::rss_fiber_fit::RssFitError::Unsupported(m) => format!("Unsupported: {m}") }
}
pub(crate) fn model_err(e: crate::dap_models::ModelError) -> String {
    match e { crate::dap_models::ModelError::Value(m) => format!("ValueError: {m}"), crate::dap_models::ModelError::Key(m) => format!("KeyError: {m}") }
}
pub(crate) fn pek_err(e: crate::pek_tools::PekError) -> String {
    match e { crate::pek_tools::PekError::Value(m) => format!("ValueError: {m}"), crate::pek_tools::PekError::LinAlg(m) => format!("LinAlgError: {m}"),
              crate::pek_tools::PekError::Unsupported(m) => format!("Unsupported: {m}") }
}

/// Float view of an MTable column (`np.asarray(col, float)`), masked entries as their data.
pub(crate) fn mcol_f(t: &crate::strong_priority::MTable, name: &str) -> Result<Vec<f64>, String> {
    use crate::strong_priority::MData;
    let c = t.get(name).ok_or_else(|| format!("KeyError: '{name}'"))?;
    Ok(match &c.data {
        MData::F64(v) => v.clone(), MData::F32(v) => v.iter().map(|&x| x as f64).collect(),
        MData::I64(v) => v.iter().map(|&x| x as f64).collect(), MData::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        MData::Str(_) => return Err(format!("Unsupported: text column {name} read as float")),
    })
}

fn tab_f(t: &crate::dap_models::Tab, name: &str) -> Option<Vec<f64>> {
    t.names.iter().position(|n| n == name).and_then(|k| t.cols[k].as_float())
}

/// The integrated products after stage B (dap.py 650-993).
/// `lv_tracer` of `_dap_yaml`: `{}` or `ccf_template_out` of the brightest-spectrum fit plus `'z'`.
#[derive(Clone, Debug, Default)]
pub struct LvTracer { pub z: Option<f64>, pub ccf: crate::rss_adopt_fit::CcfTemplateOut }

pub struct StageB {
    pub out_m: Vec<String>,
    pub integrated_continuum_mask: Option<Vec<bool>>,
    pub m_velocities: Vec<f64>,
    pub m_kinds: Vec<bool>,
    pub m_scores: Vec<f64>,
    pub z_stars: f64,
    pub cw_fallback: bool,
    pub integrated_lines: Vec<crate::lines::ElRow>,
    pub integrated_line_clusters: Vec<Vec<crate::lines::ElRow>>,
    pub tab_el_strong: Vec<crate::lines::ElRow>,
    pub pm_strong_clusters: Vec<Vec<crate::lines::ElRow>>,
    pub label_strongest_line: String,
    pub tab_m_rsp: crate::dap_models::Tab,
    pub tab_m_coeffs: crate::dap_models::Tab,
    pub tab_m_elines: crate::dap_models::Tab,
    pub tab_m_pm: crate::dap_models::Tab,
    pub tab_m_fe: crate::dap_models::Tab,
    pub tab_m_pek: Option<crate::strong_priority::MTable>,
    pub m_pek_model: Option<Vec<f64>>,
    /// The integrated MODEL HDU (header, planes as float64 rows).
    pub hdu_m_sps_header: crate::pyfits::Header,
    pub m_planes: Vec<Vec<f64>>,
    pub m_planes_f32: bool,
    pub sps: Box<crate::synthesis::StellarSynthesis>,
    pub bad_m_best: Vec<bool>,
    pub m_best_input_gas: Vec<f64>,
    pub tab_m_best: crate::strong_priority::MTable,
    pub lsf_mean: Vec<f64>,
    /// `lv_tracer` (LV analysis): the brightest-spectrum redshift and its `ccf_template_out`; empty otherwise.
    pub lv_tracer: LvTracer,
}

/// Prints text captured by `fit_pek_rss` / `run_two_component`: each entry already carries its line end (progress
/// bars end in `\r`-joined text and a final `\n`, as Python's `print(..., end=...)`).
pub(crate) fn print_lines(v: &[String]) { for l in v { print!("{l}"); } }

/// Stage B: dap.py 650-993 (integrated stellar redshift, integrated fit, strong lines, integrated PEK, BEST).
pub fn stage_b(a: &mut StageA, d: &StageA2, env: &Env, run_seed: &mut crate::rng::RunSeed) -> Result<StageB, String> {
    use crate::rss_adopt_fit::{fit_individual_rss_spectrum_or_adopt_result, AdoptOpts, AdoptOutput, AdoptState, CcfTemplateOut, PtId};
    let ns = &mut a.args;
    let output_path = crate::pyyaml_dump::py_str(ns.attr("output_path")?)?;
    let label = crate::pyyaml_dump::py_str(ns.attr("label")?)?;
    // try: os.makedirs(output_path) (FileExistsError when it exists) / bare except
    if !std::path::Path::new(&output_path).exists() && std::fs::create_dir_all(&output_path).is_ok() {
        println!("# dir {output_path} created");
    } else {
        println!("# dir {output_path} alrady exists");
    }
    let ojoin = |name: &str| -> String { os_path_join(&output_path, &format!("m_{label}.{name}")) };
    let out_m: Vec<String> = ["PT.ecsv", "fe.ecsv", "elines.txt", "single.txt", "coeffs.txt", "output.fits", "rsp.txt"].iter().map(|n| ojoin(n)).collect();
    if crate::py_ns::truthy(ns.attr("clear_outputs")?)? {
        use std::path::Path;
        let p = |i: usize| Path::new(&out_m[i]);
        crate::pyio::clean_preview_results_files([p(6), p(2), p(3), p(4), p(5)]).map_err(|e| format!("{e:?}"))?;
        crate::pyio::clean_preview_results_files([p(1), p(2), p(3), p(4), p(5)]).map_err(|e| format!("{e:?}"))?;
    }
    let (nw, wl) = (d.ncol, &d.wl);
    let lsf_mean: Vec<f64> = d.lsf_mean32.iter().map(|&x| x as f64).collect();
    let strong32: Vec<f32> = d.configured_strong_lines.iter().map(|x| x.wl).collect();
    let mut integrated_continuum_mask = None;
    let (mut m_velocities, mut m_kinds, mut m_scores) = (vec![], vec![], vec![]);
    if a.multicomp_enabled {
        let gas_prior_z = opt_f(ns, "gas_prior_redshift")?;
        let mut out = crate::multicomp::Stdout::default();
        let scan_start = std::time::Instant::now();
        let m = crate::multicomp::make_masks(wl, &d.int_fit_flux, &d.int_fit_eflux, &d.bad_integrated, &lsf_mean, &strong32, &strong32,
                                             redshift_at(ns, 0)?, gas_prior_z, a.mask_settings.as_ref().unwrap(), a.cloud_windows, &mut out)?;
        crate::stage_timing::add("V1_integrated_scan_and_mask", scan_start);
        print!("{}", out.0);
        integrated_continuum_mask = Some(m.masks[..nw].to_vec());
        m_velocities = m.components.clone();
        m_kinds = m.kinds.clone();
        m_scores = m.ranks.clone();
    }
    // LV analysis only (owner 2026-12-19): fit the brightest continuum spectrum first (galaxy fibres, excluding
    // fibres with an uncleaned Gaia MW star); any failure keeps the previous chain (lv_tracer = {}).
    let mut lv_tracer = LvTracer::default();
    let lv_source = match ns.get("gas_prior_source") { None => String::new(), Some(v) => crate::pyyaml_dump::py_str(v)? };
    if lv_source == "LV" {
        let method = kinematics_method(ns)?;
        if method.to_lowercase() == "grid_self" {
            ns.set("stellar_kinematics_method", PyVal::Str("grid".into()));
            println!("# Stellar kinematics: LV analysis, grid_self -> grid (brightest-spectrum template)");
        }
        let saved_redshift = ns.attr("redshift")?.clone();
        let nf = d.nrow;
        let integrated_line_clusters = d.pm_strong_clusters.clone();
        let integrated_lines: Vec<crate::lines::ElRow> = integrated_line_clusters.iter().flatten().cloned().collect();
        let attempt = (|| -> Result<(LvTracer, usize, i64, f64, f64), String> {
            let z0 = redshift_at(ns, 0)?;
            let wnl = pair_f(ns, "w_range_nl")?;
            let w1 = wnl.0.ok_or("TypeError: 'NoneType' object is not subscriptable")? * (1.0 + z0);
            let w2 = wnl.1.ok_or("TypeError: 'NoneType' object is not subscriptable")? * (1.0 + z0);
            let window: Vec<usize> = (0..nw).filter(|&k| wl[k] >= w1 && wl[k] <= w2).collect();
            // np.nanmean(np.where(~bad, flux, nan), axis=-1): NaN -> 0, pairwise row sum / non-NaN count
            let continuum: Vec<f64> = (0..nf).map(|r| {
                let vals: Vec<f64> = window.iter().map(|&k| if d.bad_pixels[r * nw + k] { f64::NAN } else { d.flux[r * nw + k] }).collect();
                let cnt = vals.iter().filter(|x| !x.is_nan()).count();
                let filled: Vec<f64> = vals.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
                crate::npcompat::np_sum(&filled) / cnt as f64
            }).collect();
            let fiberids = match &d.tab_pt.get("fiberid").ok_or("KeyError: 'fiberid'")?.data {
                crate::strong_priority::MData::I64(v) => v.clone(), _ => return Err("Unsupported: non-integer fiberid".into()) };
            let mut candidates: Vec<bool> = continuum.iter().map(|c| c.is_finite()).collect();
            let id_list = |k: &str| -> Result<Option<Vec<i64>>, String> {
                match ns.get(k) {
                    Some(v) if crate::py_ns::truthy(v)? => match v {
                        PyVal::List(l) | PyVal::Tuple(l) => Ok(Some(l.iter().map(crate::py_ns::py_int).collect::<Result<_, _>>()?)),
                        _ => Err(format!("Unsupported: {k} of a non-list value")),
                    },
                    _ => Ok(None),
                }
            };
            if let Some(ids) = id_list("integrated_fiberids")? { for r in 0..nf { candidates[r] &= ids.contains(&fiberids[r]); } }
            if let Some(ids) = id_list("gaia_uncleaned_fiberids")? { for r in 0..nf { candidates[r] &= !ids.contains(&fiberids[r]); } }
            if !candidates.iter().any(|&c| c) { return Err("ValueError: no candidate spectrum".into()); }
            let mut ib: Option<usize> = None;
            for r in 0..nf { if candidates[r] && ib.is_none_or(|b| continuum[r] > continuum[b]) { ib = Some(r); } }
            let ib = ib.unwrap();
            let lsf_bright: Vec<f64> = (0..nw).map(|k| { let v = d.lsf32[ib * nw + k]; if v.is_finite() && v > 0.0 { v as f64 } else { lsf_mean[k] } }).collect();
            let pt_ids: Vec<PtId> = match &d.tab_pt.get("id").unwrap().data {
                crate::strong_priority::MData::Str(v) => v.iter().map(|s| PtId::Str(s.clone())).collect(),
                _ => return Err("Unsupported: non-text PT ids".into()),
            };
            let aargs = adopt_args(ns, &env.prog)?;
            let o = AdoptOpts { z_guess: Some(z0), z_gas_input: Some(d.z_gas), bad_pixel_mask: Some(d.bad_pixels[ib * nw..(ib + 1) * nw].to_vec()),
                                continuum_lines: Some(line_list(&d.configured_strong_lines)),
                                sn_cut_st_z: ns.float_or("SN_CUT_ST", py_float(ns.attr("SN_CUT")?)?)?,
                                stellar_redshift_only: true, version: crate::gas_maps::VERSION.into(), now: env.now, ..AdoptOpts::default() };
            let mut tr = CcfTemplateOut::default();
            let saved = run_seed.enter_fiber(4, ib as u32, &mut a.rng);
            let res = {
                let st = AdoptState { rng: &mut a.rng, run_seed: &mut run_seed.0, sps_master: None, tab_rsp_adopt: None, tab_coeffs_adopt: None,
                                      ccf_template_out: Some(&mut tr) };
                let ilc: Vec<crate::rss_fiber_fit::LineList> = integrated_line_clusters.iter().map(|c| line_list(c)).collect();
                fit_individual_rss_spectrum_or_adopt_result(wl, &d.flux[ib * nw..(ib + 1) * nw], &d.eflux[ib * nw..(ib + 1) * nw], &lsf_bright,
                                                            pt_ids.len(), Some(&pt_ids), ib as i64, &line_list(&integrated_lines), &ilc,
                                                            Some(d.hdr.crval1), Some(d.hdr.cdelt1), &aargs, &o, st)
            };
            run_seed.exit_fiber(saved, &mut a.rng);
            let z_bright = match res.map_err(rss_err)? {
                AdoptOutput::Redshift(z) => z,
                AdoptOutput::Full(_) => return Err("RuntimeError: stellar_redshift_only returned the full fit".into()),
            };
            ns.set("redshift", saved_redshift.clone());
            if !z_bright.is_finite() { return Err("ValueError: non-finite redshift".into()); }
            // stellar_velocity_tolerance (Rust, owner 2027-01-01) replaces velocity_tolerance when set
            let half = match opt_f(ns, "stellar_velocity_tolerance")? { Some(v) => v, None => ns.float_or("velocity_tolerance", 100.0)? } / C_KMS;
            let (r2, r3) = (redshift_at(ns, 2)?, redshift_at(ns, 3)?);
            // Python max(a, b) = b if b > a else a; min(a, b) = b if b < a else a
            let mut low = if z_bright - half > r2 { z_bright - half } else { r2 };
            let mut high = if z_bright + half < r3 { z_bright + half } else { r3 };
            if !(low < high) { low = z_bright - half; high = z_bright + half; }
            Ok((LvTracer { z: Some(z_bright), ccf: tr }, ib, fiberids[ib], low, high))
        })();
        match attempt {
            Ok((tracer, _ib, fiberid, low, high)) => {
                let mut rz: Vec<PyVal> = match ns.attr("redshift")? { PyVal::List(l) => l.clone(), _ => unreachable!() };
                rz[2] = PyVal::Float(low);
                rz[3] = PyVal::Float(high);
                ns.set("redshift", PyVal::List(rz));
                let z_bright = tracer.z.unwrap();
                println!("# LV brightest continuum spectrum: fiberid {fiberid}, v*={} km/s, sigma*={} km/s; integrated stellar range {}..{} km/s",
                         crate::npcompat::py_fixed(z_bright * C_KMS, 1), crate::npcompat::py_fixed(tracer.ccf.sigma.unwrap_or(f64::NAN), 1),
                         crate::npcompat::py_fixed(low * C_KMS, 1), crate::npcompat::py_fixed(high * C_KMS, 1));
                lv_tracer = tracer;
            }
            Err(e) if e.starts_with("Unsupported") => return Err(e),
            Err(e) => {
                ns.set("redshift", saved_redshift);
                let message = e.lines().collect::<Vec<_>>().join(" ");
                println!("# LV brightest continuum spectrum: failed ({message}); previous chain kept");
            }
        }
    }
    let integ = &d.integrated;
    let z_bad: Vec<bool> = (0..nw).map(|i| !integ.int_flux_cw[i].is_finite() || !integ.int_eflux_cw[i].is_finite() || integ.int_eflux_cw[i] <= 0.0).collect();
    let mut z_stars = match lv_tracer.z { Some(z) => z, None => redshift_at(ns, 0)? };
    // integrated_line_clusters = pm_strong_clusters (stage A2); integrated_lines = tab_vstack(clusters)
    let integrated_line_clusters = d.pm_strong_clusters.clone();
    let integrated_lines: Vec<crate::lines::ElRow> = integrated_line_clusters.iter().flatten().cloned().collect();
    let il = line_list(&integrated_lines);
    let ilc: Vec<crate::rss_fiber_fit::LineList> = integrated_line_clusters.iter().map(|c| line_list(c)).collect();
    let cl = line_list(&d.configured_strong_lines);
    let pt_ids: Vec<PtId> = match &d.tab_pt.get("id").unwrap().data {
        crate::strong_priority::MData::Str(v) => v.iter().map(|s| PtId::Str(s.clone())).collect(),
        _ => return Err("Unsupported: non-text PT ids".into()),
    };
    let crval = Some(d.hdr.crval1);
    let cdelt = Some(d.hdr.cdelt1);
    let aargs = adopt_args(ns, &env.prog)?;
    let mut integrated_ccf = CcfTemplateOut::default();
    let sn_cut_int = py_float(ns.attr("SN_CUT_INT")?)?;
    if !z_bad.iter().all(|&b| b) {
        let (rep, rep_e) = crate::input::repair_masked_rss_spectra(&crate::readers::Arr::F64(integ.int_flux_cw.clone()),
                                                                   &crate::readers::Arr::F64(integ.int_eflux_cw.clone()), &z_bad, nw, 1e6)
            .map_err(|e| e.to_string())?;
        let o = AdoptOpts { z_guess: Some(z_stars), z_gas_input: Some(d.z_gas), bad_pixel_mask: Some(z_bad.clone()),
                            continuum_mask: integrated_continuum_mask.clone(), continuum_lines: Some(cl.clone()), sn_cut_st_z: sn_cut_int,
                            stellar_redshift_only: true, version: crate::gas_maps::VERSION.into(), now: env.now, ..AdoptOpts::default() };
        let st = AdoptState { rng: &mut a.rng, run_seed: &mut run_seed.0, sps_master: None, tab_rsp_adopt: None, tab_coeffs_adopt: None,
                              ccf_template_out: Some(&mut integrated_ccf) };
        match fit_individual_rss_spectrum_or_adopt_result(wl, &rep, &rep_e, &lsf_mean, pt_ids.len(), Some(&pt_ids), 0, &il, &ilc, crval, cdelt,
                                                         &aargs, &o, st).map_err(rss_err)? {
            AdoptOutput::Redshift(z) => z_stars = z,
            AdoptOutput::Full(_) => return Err("RuntimeError: stellar_redshift_only returned the full fit".into()),
        }
    }
    let cw_fallback = integ.int_cw_fallback;
    println!("# Integrated stellar redshift: {} (unweighted redshift fallback: {})", crate::npcompat::py_fixed(z_stars, 8),
             if cw_fallback { "True" } else { "False" });
    println!("### START RSP fitting the integrated spectrum ###");
    let cmask: Vec<bool> = match &integrated_continuum_mask {
        None => d.bad_integrated.clone(),
        Some(m) => m.iter().zip(&d.bad_integrated).map(|(&x, &y)| x | y).collect(),
    };
    let o = AdoptOpts {
        z_guess: Some(z_stars), z_gas_input: Some(d.z_gas), gas_velocity_fixed: false, plot: crate::py_ns::truthy(ns.attr("plot")?)?,
        adopt_st_z: true, sn_cut_st_z: sn_cut_int, fit_pm: true, fit_np: true, bad_pixel_mask: Some(d.bad_integrated.clone()),
        continuum_mask: Some(cmask), empirical_errors: true, pm_strong_clusters: Some(ilc.clone()), continuum_lines: Some(cl.clone()),
        fixed_stellar_redshift: true, stellar_kinematics: Some(if lv_tracer.ccf.template.is_some() { lv_tracer.ccf.template.clone() } else { integrated_ccf.template.clone() }),
        stellar_template_av: if lv_tracer.ccf.template.is_some() { lv_tracer.ccf.av } else { integrated_ccf.av },
        version: crate::gas_maps::VERSION.into(), now: env.now, ..AdoptOpts::default()
    };
    if crate::py_ns::truthy(ns.attr("verbose")?)? { return Err("Unsupported: verbose integrated fit".into()); }
    let st = AdoptState { rng: &mut a.rng, run_seed: &mut run_seed.0, sps_master: None, tab_rsp_adopt: None, tab_coeffs_adopt: None, ccf_template_out: None };
    let full = match fit_individual_rss_spectrum_or_adopt_result(wl, &d.int_fit_flux, &d.int_fit_eflux, &lsf_mean, pt_ids.len(), Some(&pt_ids), 0, &il,
                                                                 &ilc, crval, cdelt, &aargs, &o, st).map_err(rss_err)? {
        AdoptOutput::Full(r) => r,
        AdoptOutput::Redshift(_) => return Err("RuntimeError: the integrated fit returned a redshift only".into()),
    };
    let crate::rss_adopt_fit::AdoptResult { tab_rsp: tab_m_rsp, tab_coeffs: tab_m_coeffs, tab_elines: tab_m_elines, tab_pm: tab_m_pm, tab_fe: mut tab_m_fe,
                                            hdu, sps, pm_fit3d_bootstrap, .. } = *full;
    let sps = sps.ok_or("RuntimeError: the integrated fit returned no SPS")?;
    // Rust addition (owner 2027-01-01, 3.2.5): `stellar_velocity_tolerance`, when set, replaces velocity_tolerance for
    // this combined stellar/gas window (the LV refit of lvm-dap-clean-st-mw sets 500 km/s; the Python 2.1.6 refit keeps
    // velocity_tolerance here, see docs/NOTE_PYTHON_stellar_velocity_tolerance_LV.md).
    let stellar_vt = opt_f(ns, "stellar_velocity_tolerance")?;
    let delta_z = match stellar_vt { Some(v) => v, None => ns.float_or("velocity_tolerance", 100.0)? } / C_KMS;
    let z_gas = d.z_gas;
    {
        let mut rz: Vec<PyVal> = match ns.attr("redshift")? { PyVal::List(l) => l.clone(), _ => unreachable!() };
        if crate::py_ns::truthy(ns.attr("auto_redshift")?)? { rz[0] = PyVal::Float(z_stars); }
        rz[2] = PyVal::Float(if z_gas < z_stars { z_gas } else { z_stars } - delta_z);
        rz[3] = PyVal::Float(if z_gas > z_stars { z_gas } else { z_stars } + delta_z);
        ns.set("redshift", PyVal::List(rz));
    }
    println!("# Combined stellar/gas redshift range: {} .. {} (tolerance={} km/s)", crate::npcompat::py_fixed(redshift_at(ns, 2)?, 8),
             crate::npcompat::py_fixed(redshift_at(ns, 3)?, 8), match stellar_vt {
                 Some(v) => format!("{} (stellar_velocity_tolerance)", crate::pyyaml_dump::py_str(&PyVal::Float(v))?),
                 None => crate::pyyaml_dump::py_str(&ns.get_or("velocity_tolerance", PyVal::Float(100.0)))?,
             });
    println!("### END RSP fitting the integrated spectrum ###");
    // strongest PM line
    let mut label_strongest_line = "Halpha_6562.85".to_string();
    let anchor = pm_fit3d_bootstrap.as_ref().unwrap_or(&tab_m_pm);
    let mut f_strongest = vec![];
    let mut name_strongest = vec![];
    for (k, c) in anchor.names.iter().enumerate() {
        if c.starts_with("flux_") && c.ends_with("_pm") && !c.contains("[OI]") {
            f_strongest.push(anchor.cols[k].as_float().ok_or_else(|| format!("Unsupported: column {c}"))?[0]);
            name_strongest.push(c.clone());
        }
    }
    if f_strongest.iter().any(|x| x.is_finite()) {
        let mut best = None;
        for (i, &x) in f_strongest.iter().enumerate() {
            if x.is_nan() { continue; }
            if best.is_none_or(|b: usize| x > f_strongest[b]) { best = Some(i); }
        }
        label_strongest_line = name_strongest[best.unwrap()].replace("flux_", "").replace("_pm", "");
        println!("# Strongest PM line label: {label_strongest_line}");
    } else {
        println!("# No finite integrated PM line flux; using reference line: {label_strongest_line}");
    }
    let ids: Vec<String> = d.tab_el.iter().map(|r| r.id.clone()).collect();
    let waves: Vec<f64> = d.tab_el.iter().map(|r| r.wl as f64).collect();
    let max_lines = ns.float_or("pm_strong_max_lines", 10.0)?;
    let sel = crate::dap_models::select_tab_el_strong(&ids, &waves, anchor, ns.float_or("pm_strong_sn_min", 10.0)?, max_lines as i64,
                                                     ns.float_or("pm_strong_min_separation", 5.0)?).map_err(model_err)?;
    let span = ns.float_or("max_cluster_span", 300.0)?;
    let gap = ns.float_or("max_adjacent_distance", 100.0)?;
    let mut tab_el_strong = d.configured_strong_lines.clone();
    let mut pm_strong_clusters = d.pm_strong_clusters.clone();
    if !sel.is_empty() {
        tab_el_strong = sel.iter().map(|&k| d.tab_el[k].clone()).collect();
        pm_strong_clusters = crate::lines::select_pm_strong_clusters(&d.tab_el, &tab_el_strong, span, gap).map_err(|e| e.to_string())?;
        println!("# RSS PM dynamically selected {} / {} strong lines; FIT3D cluster members: {}", sel.len(), d.tab_el.len(),
                 pm_strong_clusters.iter().map(|c| c.len()).sum::<usize>());
    } else {
        println!("# RSS PM: no dynamic strong lines satisfy selection; using {} predefined FIT3D cluster members",
                 pm_strong_clusters.iter().map(|c| c.len()).sum::<usize>());
    }
    // the integrated MODEL HDU
    let hdus = crate::pyfits::hdus_from_bytes(&hdu).map_err(|e| format!("{e:?}"))?;
    let h0 = hdus.into_iter().next().ok_or("RuntimeError: empty integrated MODEL HDU list")?;
    let img = h0.data.ok_or("RuntimeError: integrated MODEL without data")?;
    let (m_planes_f32, flat): (bool, Vec<f64>) = match img.pixels {
        crate::pyfits::Pixels::F32(v) => (true, v.iter().map(|&x| x as f64).collect()),
        crate::pyfits::Pixels::F64(v) => (false, v),
        _ => return Err("Unsupported: integer integrated MODEL".into()),
    };
    let mut hdu_m_sps_header = h0.header;
    let np_ = img.shape[0];
    let mut m_planes: Vec<Vec<f64>> = (0..np_).map(|p| flat[p * nw..(p + 1) * nw].to_vec()).collect();
    let mut m_planes_f32 = m_planes_f32;
    let int_eflux = &integ.int_eflux_mean;
    let ifm = &integ.int_flux_mean;
    let ib = &d.int_bad_pixels;
    let bad_all = |c: usize| (0..d.int_nrow).all(|r| ib[r * nw + c]);
    let mut tab_m_pek: Option<crate::strong_priority::MTable> = None;
    let mut m_pek_model: Option<Vec<f64>> = None;
    let pm_m = tab_to_mtable(&tab_m_pm);
    let vel_col = format!("vel_{label_strongest_line}_pm");
    if ns.truthy_or("fit_PEK", true)? && pm_m.get(&vel_col).is_some() {
        let ha_vel = mcol_f(&pm_m, &vel_col)?[0];
        let ha_disp = mcol_f(&pm_m, &format!("disp_{label_strongest_line}_pm"))?[0];
        if !(ha_vel.is_finite() && ha_disp.is_finite() && ha_disp > 0.0) {
            println!("# Integrated PEK: invalid Halpha velocity/dispersion; retaining PM model");
        } else {
            let bad_m_pek: Vec<bool> = (0..nw).map(|c| bad_all(c) || !ifm[c].is_finite() || !int_eflux[c].is_finite() || int_eflux[c] <= 0.0).collect();
            let spectra = sps.spectra.as_ref().ok_or("RuntimeError: SPS without spectra")?;
            let gas = vec![spectra.res_ssp.clone()];
            let po = crate::pek_tools::PekOptions {
                lsf_spectrum: Some(vec![lsf_mean.clone()]), bad_pixel_mask: Some(vec![bad_m_pek.clone()]),
                velocity_tolerance: opt_f(ns, "pek_velocity_tolerance")?, dispersion_tolerance: opt_f(ns, "pek_dispersion_tolerance")?,
                sigma_max_kms: Some(list4(ns, "sigma")?[3].ok_or("IndexError: list index out of range")?.f()), sigma_gas: Some(py_float(ns.attr("sigma_gas")?)?),
                line_window_n_sigma: ns.float_or("line_group_window_n_sigma", 3.0)?, fit_validity_n_sigma: ns.float_or("best_degenerate_n_sigma", 2.0)?,
                velocity_start: "pm".into(), flux_lower_nsigma: opt_f(ns, "pek_flux_lower_nsigma")?, fit_padding: ns.float_or("pek_fit_padding", 20.0)?,
                max_cluster_span: ns.float_or("pek_max_cluster_span", 75.0)?, max_adjacent_distance: ns.float_or("pek_max_adjacent_distance", 25.0)?,
                verbose: crate::py_ns::truthy(ns.attr("verbose")?)?, reference_line: label_strongest_line.clone(), ..crate::pek_tools::PekOptions::default()
            };
            let out = crate::pek_tools::fit_pek_rss(&gas, &[int_eflux.clone()], &[ha_vel], &[ha_disp], &line_mtable(&integrated_lines, true), &pm_m,
                                                    &tab_to_mtable(&tab_m_fe), wl, &po).map_err(pek_err)?;
            print_lines(&out.printed);
            let mut pek_tab = crate::rss_adopt_fit::mtable_to_tab(&out.result);
            let model = out.model[0].clone();
            crate::dap_models::add_emission_fit_quality(&mut pek_tab, wl, &gas, &[model.clone()], &[int_eflux.clone()], Some(&[bad_m_pek.clone()]), "_pek")
                .map_err(model_err)?;
            let mut pek_m = out.result.clone();
            merge_tab_into(&mut pek_m, &pek_tab);
            let valid = pek_m.cols.iter().any(|c| c.name.starts_with("flux_") && c.name.ends_with("_pek")
                                                   && mcol_f(&pek_m, &c.name).map(|v| v[0].is_finite()).unwrap_or(false));
            if !valid {
                println!("# Integrated PEK: no fitted lines; retaining PM model");
            } else {
                if m_planes.len() < 8 { return Err(format!("ValueError: Unexpected integrated MODEL shape: ({}, {})", m_planes.len(), nw)); }
                if m_planes.len() == 8 { let p2 = m_planes[2].clone(); m_planes.push(p2); }
                let old = m_planes[7].clone();
                m_planes[7] = model.clone();
                for c in 0..nw { m_planes[2][c] = m_planes[2][c] - old[c] + model[c]; }
                for c in 0..nw { m_planes[4][c] = m_planes[0][c] - m_planes[2][c]; }
                m_planes[8] = m_planes[2].clone();
                for p in [2usize, 4, 7, 8] { for c in 0..nw { if bad_m_pek[c] { m_planes[p][c] = f64::NAN; } } }
                m_planes_f32 = false; // np.asarray(data, dtype=float).copy()
                hdu_m_sps_header.set("NAME7", Some(crate::pyfits::Value::Str("gas_model_PEK".into())), None, None, None).map_err(|e| format!("{e:?}"))?;
                hdu_m_sps_header.set("NAME8", Some(crate::pyfits::Value::Str("mod_joint_spec_PEK".into())), None, None, None).map_err(|e| format!("{e:?}"))?;
                tab_m_pek = Some(pek_m);
                m_pek_model = Some(model);
            }
        }
    }
    // add_gas_sigma_kms on fe / PM / PEK
    let mut tab_m_pm = tab_m_pm;
    add_sigma_tab(&mut tab_m_fe, wl, &lsf_mean, "")?;
    add_sigma_tab(&mut tab_m_pm, wl, &lsf_mean, "_pm")?;
    if let Some(t) = tab_m_pek.as_mut() { add_sigma_mtable(t, wl, &lsf_mean, "_pek")?; }
    let bad_m_best: Vec<bool> = (0..nw).map(|c| bad_all(c) || !ifm[c].is_finite() || !int_eflux[c].is_finite() || int_eflux[c] <= 0.0).collect();
    let m_best_input_gas: Vec<f64> = (0..nw).map(|c| m_planes[0][c] - m_planes[1][c]).collect();
    let tab_m_best = select_best(&integrated_lines, &mut tab_m_fe, &mut tab_m_pm, tab_m_pek.as_mut(), wl, &[m_best_input_gas.clone()], &[int_eflux.clone()],
                                 &[bad_m_best.clone()], &integrated_line_clusters, ns)?;
    checkpoint(env, "L994", &[("z_stars", Cp::Scalar(z_stars)), ("args", Cp::Ns(ns)), ("label_strongest_line", Cp::Text(label_strongest_line.clone())),
                              ("bad_m_best", Cp::B(&bad_m_best)), ("m_best_input_gas", Cp::F(&m_best_input_gas))])?;
    Ok(StageB { out_m, integrated_continuum_mask, m_velocities, m_kinds, m_scores, z_stars, cw_fallback, integrated_lines, integrated_line_clusters,
                tab_el_strong, pm_strong_clusters, label_strongest_line, tab_m_rsp, tab_m_coeffs, tab_m_elines, tab_m_pm, tab_m_fe, tab_m_pek, m_pek_model,
                hdu_m_sps_header, m_planes, m_planes_f32, sps, bad_m_best, m_best_input_gas, tab_m_best, lsf_mean, lv_tracer })
}

/// Copy the columns of `t` that `m` lacks (or replace equal names) into `m`.
pub(crate) fn merge_tab_into(m: &mut crate::strong_priority::MTable, t: &crate::dap_models::Tab) {
    let extra = tab_to_mtable(t);
    for c in extra.cols {
        if m.get(&c.name).is_none() { m.cols.push(c); }
    }
}

fn add_sigma_tab(t: &mut crate::dap_models::Tab, wl: &[f64], lsf: &[f64], suffix: &str) -> Result<(), String> {
    let cols: Vec<Vec<f64>> = t.cols.iter().map(|c| c.as_float().unwrap_or_else(|| vec![f64::NAN; t.len])).collect();
    let new = crate::dap_models::add_gas_sigma_kms(&t.names, &cols, t.len, wl, &[lsf.to_vec()], suffix).map_err(model_err)?;
    for (name, v) in new {
        let col = crate::dap_models::TabCol::Num(v.iter().map(|&x| x as f64).collect(), None);
        match t.names.iter().position(|n| *n == name) { Some(k) => t.cols[k] = col, None => { t.names.push(name); t.cols.push(col); } }
    }
    Ok(())
}

fn add_sigma_mtable(t: &mut crate::strong_priority::MTable, wl: &[f64], lsf: &[f64], suffix: &str) -> Result<(), String> {
    let names: Vec<String> = t.cols.iter().map(|c| c.name.clone()).collect();
    let cols: Vec<Vec<f64>> = names.iter().map(|n| mcol_f(t, n).unwrap_or_else(|_| vec![f64::NAN; t.len])).collect();
    let new = crate::dap_models::add_gas_sigma_kms(&names, &cols, t.len, wl, &[lsf.to_vec()], suffix).map_err(model_err)?;
    for (name, v) in new { t.set_column(&name, crate::strong_priority::MData::F32(v)); }
    Ok(())
}

/// `select_best_emission_lines(tab_el, fe, PM, PEK, wl, gas, error, bad, el_clusters, retain_partial)`.
#[allow(clippy::too_many_arguments)]
fn select_best(lines: &[crate::lines::ElRow], fe: &mut crate::dap_models::Tab, pm: &mut crate::dap_models::Tab, pek: Option<&mut crate::strong_priority::MTable>,
               wl: &[f64], gas: &[Vec<f64>], err: &[Vec<f64>], bad: &[Vec<bool>], clusters: &[Vec<crate::lines::ElRow>], ns: &Ns)
               -> Result<crate::strong_priority::MTable, String> {
    use crate::dap_models::LineRef;
    let refs: Vec<LineRef> = lines.iter().map(|r| LineRef { id: r.id.clone(), wl: r.wl as f64 }).collect();
    let cl: Vec<Vec<LineRef>> = clusters.iter().map(|c| c.iter().map(|r| LineRef { id: r.id.clone(), wl: r.wl as f64 }).collect()).collect();
    let mut tabs: [Option<crate::dap_models::Tab>; 3] = [Some(fe.clone()), Some(pm.clone()), pek.as_deref().map(crate::rss_adopt_fit::mtable_to_tab)];
    let ba = crate::dap_models::BestArgs { wl, gas, err, bad: Some(bad), clusters: Some(&cl), excluded: None, limits: &[],
                                           retain_partial: crate::py_ns::truthy(ns.attr("retain_partial")?)? };
    let b = crate::dap_models::select_best_emission_lines(&refs, &mut tabs, &ba).map_err(model_err)?;
    let [t_fe, t_pm, t_pek] = tabs;
    *fe = t_fe.unwrap();
    *pm = t_pm.unwrap();
    let fe_m = tab_to_mtable(fe);
    let pm_m = tab_to_mtable(pm);
    let out = crate::two_component::best_to_mtable(&b, [Some(&fe_m), Some(&pm_m), pek.as_deref()], gas.len());
    if let (Some(p), Some(t)) = (pek, t_pek) { write_back_floats(p, &t); }
    Ok(out)
}


/// Write the float columns of `t` (updated in place by a Tab-based function) back into `m`, keeping `m`'s dtypes;
/// new columns are appended as float64.
/// Copies the float and integer columns of `t` back into `m` (new columns appended in order), as the in-place
/// Python updates do (e.g. `tab_best[f'degen_{key}_best'] = np.zeros(n, dtype=np.int8)` in
/// `correct_degenerate_best_groups`).
pub(crate) fn write_back_floats(m: &mut crate::strong_priority::MTable, t: &crate::dap_models::Tab) {
    use crate::dap_models::TabCol;
    use crate::strong_priority::{MCol, MData};
    for (name, c) in t.names.iter().zip(&t.cols) {
        if let TabCol::Int(v, mask) = c {
            match m.cols.iter_mut().find(|x| x.name == *name) {
                Some(x) => if let MData::I64(o) = &mut x.data { *o = v.clone(); x.mask = mask.clone(); },
                None => m.cols.push(MCol { name: name.clone(), data: MData::I64(v.clone()), mask: mask.clone() }),
            }
            continue;
        }
        let TabCol::Num(v, mask) = c else { continue };
        match m.cols.iter_mut().find(|x| x.name == *name) {
            Some(x) => match &mut x.data {
                MData::F64(o) => { *o = v.clone(); x.mask = mask.clone(); }
                MData::F32(o) => { *o = v.iter().map(|&y| y as f32).collect(); x.mask = mask.clone(); }
                _ => {}
            },
            None => m.cols.push(MCol { name: name.clone(), data: MData::F64(v.clone()), mask: mask.clone() }),
        }
    }
}

/// `os.path.join(a, b)` for two components.
pub fn os_path_join(a: &str, b: &str) -> String {
    if b.starts_with('/') || a.is_empty() { b.to_string() } else if a.ends_with('/') { format!("{a}{b}") } else { format!("{a}/{b}") }
}

/// The integrated two-component products (dap.py 994-1101).
pub struct StageC {
    pub m_pt: Option<crate::strong_priority::MTable>,
    pub integrated_pilot_count: Option<i64>,
    pub m_second_model: Option<Vec<f32>>,
    pub m_second_tables: Vec<(String, crate::strong_priority::MTable)>,
    /// (name, plane) of the extra MODEL planes, in order.
    pub m_extra_planes: Vec<(String, Vec<f64>)>,
    pub tab_m_fe: crate::strong_priority::MTable,
    pub tab_m_pm: crate::strong_priority::MTable,
    pub tab_m_pek: Option<crate::strong_priority::MTable>,
    pub tab_m_best: crate::strong_priority::MTable,
}

pub fn run_two_args<'a>(ns: &'a Ns) -> Result<crate::two_component::RunTwoArgs<'a>, String> {
    let sigma3 = list4(ns, "sigma")?[3].ok_or("IndexError: list index out of range")?.f();
    let seq = crate::two_component::SequentialArgs {
        pek_flux_lower_nsigma: opt_f(ns, "pek_flux_lower_nsigma")?, sigma3, sigma_gas: py_float(ns.attr("sigma_gas")?)?,
        pek_max_cluster_span: py_float(ns.attr("pek_max_cluster_span")?)?, pek_max_adjacent_distance: py_float(ns.attr("pek_max_adjacent_distance")?)?,
        n_mc: crate::py_ns::py_int(ns.attr("N_MC")?)?, pek_velocity_tolerance: opt_f(ns, "pek_velocity_tolerance")?,
        pek_dispersion_tolerance: opt_f(ns, "pek_dispersion_tolerance")?, pek_velocity_start: crate::pyyaml_dump::py_str(ns.attr("pek_velocity_start")?)?,
        pek_np_weighted_halfwidth: py_float(ns.attr("pek_np_weighted_halfwidth")?)?,
        line_group_window_n_sigma: ns.float_or("line_group_window_n_sigma", 3.0)?, best_degenerate_n_sigma: ns.float_or("best_degenerate_n_sigma", 2.0)?,
    };
    let pm = adopt_args(ns, "")?.pm;
    let do_pilot_fit = match ns.get("do_pilot_fit") {
        None => None,
        Some(PyVal::Bool(b)) | Some(PyVal::NpBool(b)) => Some(crate::dap_models::BoolArg::Bool(*b)),
        Some(PyVal::Str(s)) => Some(crate::dap_models::BoolArg::Text(s.as_str())),
        Some(v) => return Err(format!("Unsupported: do_pilot_fit = {v:?}")),
    };
    Ok(crate::two_component::RunTwoArgs {
        seq, pm, multicomp_fit_mode: crate::pyyaml_dump::py_str(ns.attr("multicomp_fit_mode")?)?,
        secondary: crate::py_ns::truthy(ns.attr("secondary")?)?, strong_priority: crate::py_ns::truthy(ns.attr("strong_priority")?)?,
        do_pilot_fit, retain_partial: crate::pyyaml_dump::py_str(&ns.get_or("retain_partial", PyVal::Bool(true)))?,
        heii6560_max_ratio: py_float(ns.attr("heii6560_max_ratio")?)?,
    })
}

fn cluster_pairs(cl: &[Vec<crate::lines::ElRow>]) -> Vec<(Vec<String>, Vec<f64>)> {
    cl.iter().map(|c| (c.iter().map(|r| r.id.clone()).collect(), c.iter().map(|r| r.wl as f64).collect())).collect()
}

/// Stage C: dap.py 994-1101 (the integrated secondary component, when `secondary`).
pub fn stage_c(a: &mut StageA, d: &StageA2, b: &mut StageB, run_seed: &mut crate::rng::RunSeed) -> Result<StageC, String> {
    use crate::strong_priority::{MCol, MData, MTable};
    let ns = &a.args;
    let nw = d.ncol;
    let mut tab_m_fe = tab_to_mtable(&b.tab_m_fe);
    let mut tab_m_pm = tab_to_mtable(&b.tab_m_pm);
    let mut tab_m_pek = b.tab_m_pek.clone();
    let mut tab_m_best = b.tab_m_best.clone();
    let mut m_pt = None;
    let mut integrated_pilot_count = None;
    let mut m_second_model: Option<Vec<f32>> = None;
    let mut m_second_tables = vec![];
    let mut m_extra_planes: Vec<(String, Vec<f64>)> = vec![];
    if a.secondary {
        let ident = match tab_m_best.get("id") {
            Some(c) => match &c.data { MData::Str(v) => v[0].clone(), _ => return Err("Unsupported: non-text BEST id".into()) },
            None => match &d.tab_pt.get("id").unwrap().data { MData::Str(v) => v[0].clone(), _ => unreachable!() },
        };
        let mut pt = MTable { len: 1, cols: vec![MCol { name: "id".into(), data: MData::Str(vec![ident.clone()]), mask: None },
                                                MCol { name: "ra".into(), data: MData::F64(vec![f64::NAN]), mask: None },
                                                MCol { name: "dec".into(), data: MData::F64(vec![f64::NAN]), mask: None }] };
        for t in [&mut tab_m_fe, &mut tab_m_pm, &mut tab_m_best] {
            if t.get("id").is_none() { t.set_column("id", MData::Str(vec![ident.clone()])); }
        }
        let mut pek = match tab_m_pek.take() {
            Some(p) => p,
            None => MTable { len: 1, cols: vec![MCol { name: "id".into(), data: MData::Str(vec![ident.clone()]), mask: None },
                                                MCol { name: "id_fib".into(), data: MData::I64(vec![0]), mask: None }] },
        };
        let prior = match ns.get("gas_prior_redshift") { None | Some(PyVal::None) => redshift_at(ns, 0)?, Some(v) => py_float(v)? };
        let center = prior * C_KMS;
        let half = py_float(ns.attr("gas_map_velocity_half_range_kms")?)?;
        if !half.is_finite() || half <= 0.0 { return Err("ValueError: Stage 1 requires a positive finite gas-prior half-width".into()); }
        let ra = run_two_args(ns)?;
        let mw_bounds = a.cloud_windows.map(|w| w.1);
        let crpix = d.hdr_flux.get("CRPIX1").and_then(|v| v.as_f64());
        let stellar = vec![b.m_planes[1].clone()];
        let out = crate::pm_clusters::with_stellar_f32(b.m_planes_f32, || crate::two_component::run_two_component(
            &d.wl, &[b.m_best_input_gas.clone()], &[d.integrated.int_eflux_mean.clone()], &[b.lsf_mean.clone()], &stellar, &[b.bad_m_best.clone()],
            &line_mtable(&b.integrated_lines, true), &line_mtable(&d.configured_strong_lines, true), &mut pt, d.hdr.crval1, d.hdr.cdelt1, crpix, true,
            &ra, [&mut tab_m_fe, &mut tab_m_pm, &mut pek], &[b.m_velocities.clone()], &[b.m_kinds.clone()], &[b.m_scores.clone()], &[d.z_gas * C_KMS],
            &cluster_pairs(&b.integrated_line_clusters), (center - half, center + half), None, mw_bounds, false, 1, None, run_seed, &mut a.rng))?;
        print_lines(&out.printed);
        integrated_pilot_count = Some(out.pilot_count);
        if let Some(changed) = &out.primary_best {
            if !changed.is_empty() {
                let row = changed.iter().find(|(k, _)| *k == 0).ok_or("KeyError: 0")?;
                tab_m_best = row.1.clone();
                b.m_planes[6] = crate::strong_priority::rebuild_model(&d.wl, &tab_m_fe, "").map_err(|e| format!("{e:?}"))?.swap_remove(0);
                b.m_planes[7] = crate::strong_priority::rebuild_model(&d.wl, &pek, "_pek").map_err(|e| format!("{e:?}"))?.swap_remove(0);
                if b.m_planes_f32 { for p in [6usize, 7] { for x in b.m_planes[p].iter_mut() { *x = *x as f32 as f64; } } }
            }
        }
        if crate::py_ns::truthy(&ns.get_or("multicomp_refine", PyVal::Bool(false)))?
            && crate::dap_models::str_to_bool(match ns.get("multicomp_refine") { Some(PyVal::Str(s)) => crate::dap_models::BoolArg::Text(s), Some(PyVal::Bool(x)) => crate::dap_models::BoolArg::Bool(*x), _ => crate::dap_models::BoolArg::Bool(false) })? {
            return Err("Unsupported: multicomp_refine (Step 3) of the integrated spectrum not yet wired in lvm-dap-conf".into());
        }
        m_second_tables = out.secondary;
        let model = out.model.ok_or("RuntimeError: run_two_component returned no secondary model")?;
        m_second_model = Some(model[0].clone());
        m_extra_planes.insert(0, ("gas_model_second".into(), model[0].iter().map(|&x| x as f64).collect()));
        let second = match &pt.get("second").ok_or("KeyError: 'second'")?.data { MData::Bool(v) => v[0], MData::I64(v) => v[0] != 0, _ => false };
        let h = &mut b.hdu_m_sps_header;
        h.set("INTSEC", Some(crate::pyfits::Value::Bool(second)), Some("Integrated secondary detected"), None, None).map_err(|e| format!("{e:?}"))?;
        let refined = match pt.get("refined") { Some(c) => match &c.data { MData::I64(v) => v[0], MData::Bool(v) => v[0] as i64, MData::F64(v) => v[0] as i64, _ => 0 }, None => 0 };
        h.set("INTREF", Some(crate::pyfits::Value::Int(refined)), Some("Integrated joint-refit status"), None, None).map_err(|e| format!("{e:?}"))?;
        tab_m_pek = if b.tab_m_pek.is_some() { Some(pek) } else { Some(pek) };
        m_pt = Some(pt);
    }
    let _ = nw;
    Ok(StageC { m_pt, integrated_pilot_count, m_second_model, m_second_tables, m_extra_planes, tab_m_fe, tab_m_pm, tab_m_pek, tab_m_best })
}

// ---------------------------------------------------------------------------------------------------------------
// Stage D: the integrated MODEL planes and the m_ DAP HDU list (dap.py 1079-1229)
// ---------------------------------------------------------------------------------------------------------------

fn fe(e: crate::pyfits::FitsError) -> String { format!("{e:?}") }

/// A Python value as an astropy header value.
pub fn header_value(v: &PyVal) -> Result<crate::pyfits::Value, String> {
    use crate::pyfits::Value;
    Ok(match v {
        PyVal::Bool(b) | PyVal::NpBool(b) => Value::Bool(*b),
        PyVal::Int(i) => Value::Int(*i),
        PyVal::NpInt64(i) => Value::NpInt(*i),
        PyVal::Float(x) => Value::Float(*x),
        PyVal::NpFloat64(x) => Value::NpFloat(*x),
        PyVal::Str(s) => Value::Str(s.clone()),
        PyVal::None => Value::Undefined,
        other => return Err(format!("Unsupported: header value {other:?}")),
    })
}

/// `fits.PrimaryHDU(header=h)` without data (see `dap_v120_yaml::primary_hdu_header`).
pub fn primary_hdu_header(h: &crate::pyfits::Header) -> Result<crate::pyfits::Header, String> {
    use crate::pyfits::{Card, Value as V};
    let mut orig = h.clone();
    let num = |h: &crate::pyfits::Header, k: &str| match h.get(k) { Some(V::Int(i)) => *i, _ => 0 };
    let (naxis, tfields) = (num(&orig, "NAXIS"), num(&orig, "TFIELDS"));
    for i in 1..=naxis { orig.remove(&format!("NAXIS{i}"), true).map_err(fe)?; }
    for name in ["TFORM", "TSCAL", "TZERO", "TNULL", "TTYPE", "TUNIT", "TDISP", "TDIM", "THEAP", "TBCOL"] {
        for i in 1..=tfields { orig.remove(&format!("{name}{i}"), true).map_err(fe)?; }
    }
    for name in ["SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "GROUPS", "BSCALE", "BZERO", "TFIELDS"] {
        orig.remove(name, true).map_err(fe)?;
    }
    let mut cards = vec![Card::new("SIMPLE", V::Bool(true), "conforms to FITS standard"), Card::new("BITPIX", V::Int(8), "array data type"),
                         Card::new("NAXIS", V::Int(0), "number of array dimensions"), Card::new("EXTEND", V::Bool(true), "")];
    cards.extend(orig.cards);
    Ok(crate::pyfits::Header { cards })
}

/// An MTable as FITS output columns.
pub fn out_cols(t: &crate::strong_priority::MTable) -> Vec<(String, crate::fits_table::OutCol)> {
    use crate::fits_table::OutCol;
    use crate::strong_priority::MData;
    t.cols.iter().map(|c| {
        let col = match &c.data {
            MData::F64(v) => OutCol::F64(v.clone(), c.mask.clone()),
            MData::F32(v) => OutCol::F32(v.clone(), c.mask.clone()),
            // dap_core.py 5025/8246: np.full(len(tab_rsp), smooth_nclip, dtype=np.int32)
            MData::I64(v) if c.mask.is_none() && c.name == "res_smooth_nclip" => OutCol::I32(v.iter().map(|&x| x as i32).collect(), None),
            // two_component.py 1162/1430: mw_component = np.zeros(len(pt), dtype=np.int16); pt['MWCOMP'] = mw_component
            MData::I64(v) if c.mask.is_none() && c.name == "MWCOMP" => OutCol::I16(v.iter().map(|&x| x as i16).collect(), None),
            // gas_width.py 218: tab_best[f'degen_{key}_best'] = np.zeros(len(tab_best), dtype=np.int8); astropy writes an
            // int8 Table column as FITS logical 'L' (nonzero -> T), which fits_table reproduces for OutCol::I8; the
            // emission-table splitter converts degen_ to int16 (Python e6ffeb2)
            MData::I64(v) if c.mask.is_none() && c.name.starts_with("degen_") && c.name.ends_with("_best") => OutCol::I8(v.iter().map(|&x| x as i8).collect()),
            MData::I64(v) => OutCol::I64(v.clone(), c.mask.clone()),
            MData::Bool(v) => OutCol::Bool(v.clone(), c.mask.clone()),
            // select_best_emission_lines: np.full(nf, '', dtype='U3')
            MData::Str(v) if c.mask.is_none() && c.name.starts_with("best_method_") && (c.name.ends_with("_best") || c.name.ends_with("_best_sec")) => OutCol::TextW(v.clone(), 3),
            MData::Str(v) => OutCol::Text(v.clone(), c.mask.clone()),
        };
        (c.name.clone(), col)
    }).collect()
}

fn select_cols(t: &crate::strong_priority::MTable, names: &[String]) -> crate::strong_priority::MTable {
    crate::strong_priority::MTable { len: t.len, cols: names.iter().filter_map(|n| t.get(n).cloned()).collect() }
}

/// `split_fe_table(table)` -> the B, R, I tables.
pub fn split_bands(t: &crate::strong_priority::MTable) -> Result<[crate::strong_priority::MTable; 3], String> {
    let names: Vec<String> = t.cols.iter().map(|c| c.name.clone()).collect();
    let [b, r, i] = crate::dap_models::split_fe_table(&names, crate::dap_models::FIT_QUALITY_W_BR, crate::dap_models::FIT_QUALITY_W_RI)
        .map_err(model_err)?;
    Ok([select_cols(t, &b), select_cols(t, &r), select_cols(t, &i)])
}

pub struct StageD {
    pub hdr_0: crate::pyfits::Header,
    pub hdu_m_dap: Vec<(crate::pyfits::Header, Vec<u8>)>,
    pub out_file_m_dap: String,
    pub fits_suffix: String,
    pub m_planes: Vec<Vec<f64>>,
    pub m_planes_f32: bool,
    pub hdu_m_sps_header: crate::pyfits::Header,
    pub tab_m_best: crate::strong_priority::MTable,
    /// The INFO rows of `hdu_m_dap` (a copy of the RSS INFO when it was built).
    pub m_info_rows: Vec<(String, String, String)>,
}

/// Stage D: dap.py 1079-1229.
pub fn stage_d(a: &StageA, d: &StageA2, b: &mut StageB, c: &mut StageC) -> Result<StageD, String> {
    use crate::pyfits::Value;
    use crate::strong_priority::{MData, MTable};
    let ns = &a.args;
    let (wl, nw) = (&d.wl, d.ncol);
    let int_eflux = &d.integrated.int_eflux_mean;
    // m_best_gas = create_best_emission_model(wl__w, tab_m_best)
    let names: Vec<String> = c.tab_m_best.cols.iter().map(|x| x.name.clone()).collect();
    let cols: Vec<Vec<f64>> = names.iter().map(|n| mcol_f(&c.tab_m_best, n).unwrap_or_else(|_| vec![f64::NAN; c.tab_m_best.len])).collect();
    let m_best_gas = crate::dap_models::create_best_emission_model(wl, &names, &cols, c.tab_m_best.len).map_err(model_err)?;
    let methods: Vec<Vec<String>> = c.tab_m_best.cols.iter().filter(|x| x.name.starts_with("best_method_") && x.name.ends_with("_best"))
        .map(|x| match &x.data { MData::Str(v) => v.clone(), _ => vec![String::new(); c.tab_m_best.len] }).collect();
    let (chi, rms) = crate::dap_models::add_best_global_quality(&methods, c.tab_m_best.len, &[b.m_best_input_gas.clone()], &m_best_gas,
                                                                &[int_eflux.clone()], &[b.bad_m_best.clone()]).map_err(model_err)?;
    c.tab_m_best.set_column("X_sq_BEST", MData::F64(chi));
    c.tab_m_best.set_column("RMS_BEST", MData::F64(rms));
    // hdu_m_sps[0].data = adopt_best_model_planes(data, m_best_gas, secondary=m_second_model)
    let sec = c.m_second_model.as_deref();
    let mut planes: Vec<Vec<f64>> = if b.m_planes_f32 {
        let p32: Vec<Vec<f32>> = b.m_planes.iter().map(|r| r.iter().map(|&x| x as f32).collect()).collect();
        crate::dap_models::adopt_best_model_planes(&p32, &m_best_gas[0], sec).map_err(model_err)?
            .into_iter().map(|r| r.into_iter().map(|x| x as f64).collect()).collect()
    } else {
        crate::dap_models::adopt_best_model_planes(&b.m_planes, &m_best_gas[0], sec).map_err(model_err)?
    };
    b.hdu_m_sps_header.set("NAME8", Some(Value::Str("gas_model_best".into())), None, None, None).map_err(fe)?;
    if !c.m_extra_planes.is_empty() {
        for (k, (name, _)) in c.m_extra_planes.iter().enumerate() {
            b.hdu_m_sps_header.set(&format!("NAME{}", k + 9), Some(Value::Str(name.clone())), None, None, None).map_err(fe)?;
        }
        // np.vstack: float32 planes with float32 extras stay float32
        for (_, p) in &c.m_extra_planes { planes.push(p.clone()); }
    }
    for p in planes.iter_mut() { for k in 0..nw { if b.bad_m_best[k] { p[k] = f64::NAN; } } }
    if crate::py_ns::py_int(ns.attr("do_plots")?)? == 1 {
        // dap.py 1124-1146 (not inside a try: an exception stops the run after its prints)
        let output = format!("{}/output_m.{}.{}", crate::pyyaml_dump::py_str(ns.attr("output_path")?)?,
                             crate::pyyaml_dump::py_str(ns.attr("label")?)?, crate::pyyaml_dump::py_str(ns.attr("out_plot_format")?)?);
        let flat: Vec<f64> = planes.iter().flatten().copied().collect();
        let data = if b.m_planes_f32 { crate::plot_spec_art::ArtData::F32(flat.iter().map(|&x| x as f32).collect()) }
                   else { crate::plot_spec_art::ArtData::F64(flat) };
        let o = spec_art_call(data, planes.len(), nw, &b.hdu_m_sps_header, &output, &crate::pyyaml_dump::py_str(ns.attr("label")?)?,
                              d.tab_el.iter().map(|r| r.wl).collect())?;
        for l in &o.printed { println!("{l}"); }
        if let Some(e) = o.error { return Err(e); }
        if let Some(fig) = &o.fig { save_figure(&fig.output, || render_art(fig))?; }
    }
    // add_weighted_np_velocities(tab_m_fe, integrated_lines, ...)
    let ids: Vec<String> = b.integrated_lines.iter().map(|r| r.id.clone()).collect();
    let waves: Vec<f64> = b.integrated_lines.iter().map(|r| r.wl as f64).collect();
    crate::pek_tools::add_weighted_np_velocities(&mut c.tab_m_fe, &ids, &waves, &line_mtable(&b.integrated_lines, true),
                                                 py_float(ns.attr("pek_max_cluster_span")?)?, py_float(ns.attr("pek_max_adjacent_distance")?)?)
        .map_err(pek_err)?;
    let fe_bands = split_bands(&c.tab_m_fe)?;
    let pm_bands = split_bands(&c.tab_m_pm)?;
    // hdr_0 cards
    let mut hdr_0 = d.hdr_0.clone();
    hdr_0.set_hierarch("OUTPUT_FLOAT_PRECISION", header_value(ns.attr("output_float_precision")?)?, None).map_err(fe)?;
    if let Some(v) = ns.get("pek_flux_lower_nsigma").filter(|v| !matches!(v, PyVal::None)) {
        hdr_0.set_hierarch("pek_flux_lower_nsigma", header_value(v)?, None).map_err(fe)?;
        hdr_0.setitem("PEKFSIG", header_value(ns.attr("pek_flux_sigma_definition")?)?).map_err(fe)?;
    }
    for (k, v) in &a.smooth_metadata { hdr_0.set_hierarch(&k.to_uppercase(), header_value(v)?, None).map_err(fe)?; }
    hdr_0.set("SPLITBR", Some(Value::Float(crate::dap_models::FIT_QUALITY_W_BR)), Some("B/R table wavelength boundary [A]"), None, None).map_err(fe)?;
    hdr_0.set("SPLITRI", Some(Value::Float(crate::dap_models::FIT_QUALITY_W_RI)), Some("R/I table wavelength boundary [A]"), None, None).map_err(fe)?;
    hdr_0.set("RETPART", Some(header_value(ns.attr("retain_partial")?)?), Some("BEST allows partial groups"), None, None).map_err(fe)?;
    hdr_0.setitem("DAP_SHA", Value::Str(a.dap_sha.clone())).map_err(fe)?;
    hdr_0.setitem("dap_ver", Value::Str(DAP_VERSION.into())).map_err(fe)?;
    hdr_0.setitem("dap_date", Value::Str(DAP_DATE.into())).map_err(fe)?;
    hdr_0.set("INTWGT", Some(Value::Str("uniform".into())), Some("Integrated science-fiber weighting"), None, None).map_err(fe)?;
    hdr_0.set("ZCWFBACK", Some(Value::Bool(b.cw_fallback)), Some("Unweighted fallback for stellar redshift"), None, None).map_err(fe)?;
    let mut h0 = primary_hdu_header(&hdr_0)?;
    let configured = header_value(&ns.get_or("do_pilot_fit", PyVal::Bool(false)))?;
    crate::dap_cli::stamp_pilot_header(&mut h0, &configured, c.integrated_pilot_count.map(Value::Int).as_ref()).map_err(fe)?;
    let best_bands = split_bands(&c.tab_m_best)?;
    let bin = |t: &MTable, name: &str| crate::fits_table::bintable_hdu(&out_cols(t), Some(name)).map_err(fe);
    let mut hdus: Vec<(crate::pyfits::Header, Vec<u8>)> = vec![];
    hdus.push(bin(&tab_to_mtable(&b.tab_m_rsp), "RSP")?);
    hdus.push(bin(&tab_to_mtable(&b.tab_m_coeffs), "COEFFS")?);
    if let Some(pt) = &c.m_pt {
        for key in ["INTSEC", "INTREF", "INTOPT", "INTFLOOR", "PEKFSIG"] {
            if let Some(i) = b.hdu_m_sps_header.index_of(key) {
                // `hdr[key] = other[key]` copies the value only (a new card has an empty comment)
                let v = b.hdu_m_sps_header.cards[i].value.clone();
                h0.setitem(key, v).map_err(fe)?;
            }
        }
        hdus.insert(0, crate::step3_refine::status_hdu(&out_cols(pt), "PT", &[])?);
    } else {
        let idc = b.tab_m_rsp.names.iter().position(|n| n == "id").ok_or("KeyError: 'id'")?;
        let ids = match &b.tab_m_rsp.cols[idc] { crate::dap_models::TabCol::Text(v) => v.clone(), _ => return Err("Unsupported: non-text RSP ids".into()) };
        let n = ids.len();
        let t = MTable { len: n, cols: vec![
            crate::strong_priority::MCol { name: "id".into(), data: MData::Str(ids), mask: None },
            crate::strong_priority::MCol { name: "ra".into(), data: MData::F64(vec![f64::NAN; n]), mask: None },
            crate::strong_priority::MCol { name: "dec".into(), data: MData::F64(vec![f64::NAN; n]), mask: None }] };
        hdus.insert(0, bin(&t, "PT")?);
    }
    for (method, bands) in [("NP", &fe_bands), ("PM", &pm_bands)] {
        for (band, t) in ["B", "R", "I"].iter().zip(bands.iter()) {
            hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(t), &format!("{method}_ELINES_{band}"), 999)?);
        }
    }
    let (mut ih, idata) = a.info_hdu.clone();
    ih.setitem("REPLAY", Value::Str(a.replay_header.clone())).map_err(fe)?;
    hdus.push((ih, idata));
    // NVALID coverage
    let nvalid: Vec<i32> = d.integrated.int_nvalid.iter().map(|&x| x as i32).collect();
    let cov_img = crate::pyfits::Image { shape: vec![nvalid.len()], pixels: crate::pyfits::Pixels::I32(nvalid) };
    let mut cov = (crate::production_products::new_hdu_header(false, None, &cov_img, Some("NVALID"))?, crate::production_products::image_bytes(&cov_img));
    for key in ["CRPIX1", "CRVAL1", "CDELT1", "CTYPE1", "CUNIT1"] {
        if let Some(v) = d.hdr_flux.get(key) { cov.0.setitem(key, v.clone()).map_err(fe)?; }
    }
    cov.0.set("COMMENT", Some(Value::Str("Science fibers contributing to the unweighted mean".into())), None, None, None).map_err(fe)?;
    hdus.push(cov);
    for (band, t) in ["B", "R", "I"].iter().zip(best_bands.iter()) {
        hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(t), &format!("BEST_ELINES_{band}"), 999)?);
    }
    if let Some(pek) = &c.tab_m_pek {
        for (band, t) in ["B", "R", "I"].iter().zip(split_bands(pek)?.iter()) {
            hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(t), &format!("PEK_ELINES_{band}"), 999)?);
        }
    }
    for (method, table) in &c.m_second_tables {
        for (band, sub) in ["B", "R", "I"].iter().zip(split_bands(table)?.iter()) {
            let mut sub = sub.clone();
            for col in sub.cols.iter_mut() {
                if !["id", "id_fib", "fiberid", "ID"].contains(&col.name.as_str()) { col.name = format!("{}_sec", col.name); }
            }
            hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(&sub), &format!("{method}_ELINES_{band}_SEC"), 999)?);
        }
    }
    let mut all = vec![(h0, vec![])];
    all.extend(hdus);
    let output_path = crate::pyyaml_dump::py_str(ns.attr("output_path")?)?;
    let label = crate::pyyaml_dump::py_str(ns.attr("label")?)?;
    let fits_suffix = if crate::py_ns::truthy(ns.attr("gzip")?)? { ".fits.gz" } else { ".fits" }.to_string();
    let out_file_m_dap = os_path_join(&output_path, &format!("m_{label}.dap{fits_suffix}"));
    Ok(StageD { m_info_rows: a.info_rows.clone(), hdr_0, hdu_m_dap: all, out_file_m_dap, fits_suffix, m_planes: planes, m_planes_f32: b.m_planes_f32,
                hdu_m_sps_header: b.hdu_m_sps_header.clone(), tab_m_best: c.tab_m_best.clone() })
}

fn progress(i: usize, total: usize, label: &str) {
    if let Some((t, end)) = crate::pek_tools::print_progress_bar(i as i64, total as i64, label, 40) {
        print!("{t}{end}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
}

/// Write an HDU list (header, unpadded data) to `path`, gzip-compressed when it ends with `.gz`.
/// Column units the reference sets on its tables before writing (astropy writes 'km/s' as 'km s-1'):
/// dap.py 542 `tab_PT['vcomp_scan_j'].unit = 'km/s'`, two_component.py 1436 `pt['second_vel_det'].unit = 'km/s'`,
/// dap_core.py 5024/8245 `tab_rsp['res_smooth_scale'].unit = 'Angstrom'`. TUNITn goes right after TFORMn.
const TABLE_UNITS: [(&str, &str, &str); 5] = [("PT", "vcomp_scan_1", "km s-1"), ("PT", "vcomp_scan_2", "km s-1"),
    ("PT", "vcomp_scan_3", "km s-1"), ("PT", "second_vel_det", "km s-1"), ("RSP", "res_smooth_scale", "Angstrom")];

fn apply_table_units(h: &mut crate::pyfits::Header) -> Result<(), String> {
    use crate::pyfits::{Pos, Value};
    let ext = match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_string(), _ => return Ok(()) };
    let n = match h.get("TFIELDS") { Some(Value::Int(n)) => *n, _ => return Ok(()) };
    for k in 1..=n {
        let name = match h.get(&format!("TTYPE{k}")) { Some(Value::Str(s)) => s.trim_end().to_string(), _ => continue };
        if let Some((_, _, unit)) = TABLE_UNITS.iter().find(|(e, c, _)| *e == ext && *c == name) {
            if !h.contains(&format!("TUNIT{k}")) {
                h.set(&format!("TUNIT{k}"), Some(Value::Str(unit.to_string())), None, None, Some(Pos::Key(format!("TFORM{k}")))).map_err(fe)?;
            }
        }
    }
    Ok(())
}

pub fn write_hdus(hdus: &[(crate::pyfits::Header, Vec<u8>)], path: &str, now: f64) -> Result<(), String> {
    let mut bytes = Vec::new();
    for (h, d) in hdus {
        let mut h = h.clone();
        apply_table_units(&mut h)?;
        bytes.extend(crate::fits_table::hdu_bytes(&h, d).map_err(fe)?);
    }
    crate::gzip_read::write_fits_file(std::path::Path::new(path), bytes, now).map_err(|e| format!("OSError: {e}"))
}

/// `write_dap_tables(hdus, path, precision)` (casts for 32-bit output), gzip-aware.
pub fn write_dap_tables(hdus: &[(crate::pyfits::Header, Vec<u8>)], path: &str, precision: i64, now: f64) -> Result<(), String> {
    let out: Vec<(crate::pyfits::Header, Vec<u8>)> = if precision == 32 {
        hdus.iter().map(|h| crate::output_precision::cast_output_table(h, precision)).collect::<Result<_, _>>()?
    } else { hdus.to_vec() };
    write_hdus(&out, path, now)
}

/// The integrated MODEL file (dap.py 1281-1306, `dump_model`).
pub fn write_m_model(a: &StageA, d: &StageA2, b: &StageB, c: &StageC, dd: &StageD, env: &Env) -> Result<(), String> {
    use crate::pyfits::Value;
    let ns = &a.args;
    let output_path = crate::pyyaml_dump::py_str(ns.attr("output_path")?)?;
    let label = crate::pyyaml_dump::py_str(ns.attr("label")?)?;
    let out = os_path_join(&output_path, &format!("m_{label}.model{}", dd.fits_suffix));
    let mut h = dd.hdu_m_sps_header.clone();
    let configured = header_value(&ns.get_or("do_pilot_fit", PyVal::Bool(false)))?;
    crate::dap_cli::stamp_pilot_header(&mut h, &configured, c.integrated_pilot_count.map(Value::Int).as_ref()).map_err(fe)?;
    h.setitem("DAP_VER", Value::Str(DAP_VERSION.into())).map_err(fe)?;
    h.setitem("INTWGT", dd.hdr_0.get("INTWGT").cloned().unwrap()).map_err(fe)?;
    h.setitem("ZCWFBACK", Value::Bool(b.cw_fallback)).map_err(fe)?;
    h.setitem("DAP_SHA", Value::Str(a.dap_sha.clone())).map_err(fe)?;
    h.setitem("DAP_DATE", Value::Str(DAP_DATE.into())).map_err(fe)?;
    h.setitem("RETPART", header_value(ns.attr("retain_partial")?)?).map_err(fe)?;
    let profile = crate::pyyaml_dump::py_str(ns.attr("output_profile")?)?;
    let mut planes = dd.m_planes.clone();
    if profile == "full" {
        h.set("COMMENT", Some(Value::Str(crate::dap_models::describe_model_gas_subtraction().into())), None, None, None).map_err(fe)?;
        let (p, (k, v)) = crate::dap_models::append_primary_model(&planes);
        planes = p;
        h.setitem(&k, Value::Str(v)).map_err(fe)?;
    }
    let nw = d.ncol;
    for p in planes.iter_mut() { for k in 0..nw { if b.bad_m_best[k] { p[k] = f64::NAN; } } }
    let flat: Vec<f64> = planes.iter().flatten().copied().collect();
    let pixels = if dd.m_planes_f32 { crate::pyfits::Pixels::F32(flat.iter().map(|&x| x as f32).collect()) } else { crate::pyfits::Pixels::F64(flat) };
    let data = crate::pyfits::Image { shape: vec![planes.len(), nw], pixels };
    let err: Vec<f32> = (0..nw).map(|k| if b.bad_m_best[k] { f32::NAN } else { d.integrated.int_eflux_mean[k] as f32 }).collect();
    let error = crate::pyfits::Image { shape: vec![nw], pixels: crate::pyfits::Pixels::F32(err) };
    let sec = matches!(h.get("INTSEC"), Some(Value::Bool(true)));
    let hdus = crate::production_products::model_product_hdus(&data, &h, &error, &b.bad_m_best, &profile, sec)?;
    write_hdus(&hdus, &out, env.now)
}

/// The interpolated stellar tables after the bright-fibre fits (dap.py 1373-1540).
pub struct StageE {
    pub mask_st: Vec<bool>,
    pub tab_pt_st: crate::strong_priority::MTable,
    pub tab_rsp_st: Option<crate::strong_priority::MTable>,
    pub tab_coeffs_st: Option<crate::strong_priority::MTable>,
    pub tab_elines_st: Option<crate::strong_priority::MTable>,
    pub tab_pm_st: Option<crate::strong_priority::MTable>,
    pub tab_rsp_interp: crate::dap_models::Tab,
    pub tab_coeffs_interp: crate::dap_models::Tab,
    pub sps: Box<crate::synthesis::StellarSynthesis>,
    pub ccf_template: Option<(Vec<f64>, Vec<f64>)>,
}

fn take_rows(t: &crate::strong_priority::MTable, rows: &[usize]) -> crate::strong_priority::MTable {
    use crate::strong_priority::{MCol, MData, MTable};
    let pick = |c: &MCol| -> MCol {
        let data = match &c.data {
            MData::F64(v) => MData::F64(rows.iter().map(|&i| v[i]).collect()), MData::F32(v) => MData::F32(rows.iter().map(|&i| v[i]).collect()),
            MData::I64(v) => MData::I64(rows.iter().map(|&i| v[i]).collect()), MData::Bool(v) => MData::Bool(rows.iter().map(|&i| v[i]).collect()),
            MData::Str(v) => MData::Str(rows.iter().map(|&i| v[i].clone()).collect()),
        };
        MCol { name: c.name.clone(), data, mask: c.mask.as_ref().map(|m| rows.iter().map(|&i| m[i]).collect()) }
    };
    MTable { len: rows.len(), cols: t.cols.iter().map(pick).collect() }
}

/// Stage E: dap.py 1306-1540 (strong stellar component, bright-fibre RSP fits, interpolated RSP/COEFFS tables).
/// `sps_model` is (planes, float32) of `hdu_m_sps[0].data` after Stage D (adopted best plane and extra planes), for
/// the `after_integrated_fit` memory report.
pub fn stage_e(a: &mut StageA, d: &mut StageA2, b: &mut StageB, env: &Env, run_seed: &mut crate::rng::RunSeed, sps_model: (usize, bool))
               -> Result<StageE, String> {
    use crate::rss_adopt_fit::{fit_individual_rss_spectrum_or_adopt_result, AdoptOpts, AdoptOutput, AdoptState, PtId};
    let ns = &a.args;
    if crate::py_ns::truthy(ns.attr("only_integrated")?)? {
        return Err("Unsupported: only_integrated (quit() after the integrated products) not yet wired".into());
    }
    println!("##############################################");
    println!("# End fitting the integrated spectrum ########");
    println!("##############################################");
    println!("\n");
    if mem_enabled() {
        use crate::memory_diagnostics::{report, Obj};
        let (n, w) = (d.nrow, d.ncol);
        report("after_integrated_fit", &[("rss_flux", Obj::array(&[n, w], "float64")), ("rss_eflux", Obj::array(&[n, w], "float64")),
                                         ("SPS_model", Obj::array(&[sps_model.0, w], if sps_model.1 { "float32" } else { "float64" }))],
               &[], b.sps.mem_spectra().as_deref())?;
    }
    if match ns.get("gaia_star_cleaning") { None => false, Some(v) => str_to_bool(v)? } {
        gaia_star_clean(a, d, env)?;
    }
    println!("### START analyzing the RSS for the strong stellar component ###");
    let (wl, nw, nf) = (&d.wl, d.ncol, d.nrow);
    let z0 = redshift_at(ns, 0)?;
    let wnl = pair_f(ns, "w_range_nl")?;
    let w1 = wnl.0.ok_or("TypeError: w_range_nl")? * (1.0 + z0);
    let w2 = wnl.1.ok_or("TypeError: w_range_nl")? * (1.0 + z0);
    let argmin = |w: f64| -> usize {
        let mut best = 0;
        for k in 0..nw { if (wl[k] - w).abs() < (wl[best] - w).abs() { best = k; } }
        best
    };
    let (i1, i2) = (argmin(w1), argmin(w2));
    let sn_cut_st = ns.float_or("SN_CUT_ST", py_float(ns.attr("SN_CUT")?)?)?;
    let nanmean_rows = |v: &[f64]| -> Vec<f64> {
        (0..nf).map(|r| {
            // np.nanmean(np.where(~bad, v, nan), axis=-1): NaN -> 0, pairwise sum of the whole slice / non-NaN count
            let vals: Vec<f64> = (i1..i2.max(i1)).map(|k| if d.bad_pixels[r * nw + k] { f64::NAN } else { v[r * nw + k] }).collect();
            let cnt = vals.iter().filter(|x| !x.is_nan()).count();
            let filled: Vec<f64> = vals.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
            crate::npcompat::np_sum(&filled) / cnt as f64
        }).collect()
    };
    let flux_c = nanmean_rows(&d.flux);
    let flux_e = nanmean_rows(&d.eflux);
    let mask_st: Vec<bool> = (0..nf).map(|r| flux_c[r] > sn_cut_st * flux_e[r] && flux_c[r] > 0.0).collect();
    let len_mask_st = mask_st.iter().filter(|&&m| m).count();
    println!("# Number of spectra with strong stellar component: {len_mask_st} / {nf}");
    println!("### END analyzing the RSS for the strong stellar component ###");
    let bright: Vec<usize> = (0..nf).filter(|&r| mask_st[r]).collect();
    let tab_pt_st = take_rows(&d.tab_pt, &bright);
    if len_mask_st == 0 {
        // dap.py 1392-1408: every fibre adopts the integrated RSP and COEFFS tables, with `id` set to the fibre id
        // (`tab['id'] = np.repeat(id_fib, len(tab))` replaces the column in place, or appends it when absent)
        use crate::strong_priority::{MCol, MData};
        println!("# No spectra with strong stellar component: END ALL");
        let ids: Vec<String> = match &d.tab_pt.get("id").ok_or("KeyError: 'id'")?.data {
            MData::Str(v) => v.clone(), _ => return Err("TypeError: tab_PT['id'] is not a string column".into()),
        };
        let (m_rsp, m_co) = (tab_to_mtable(&b.tab_m_rsp), tab_to_mtable(&b.tab_m_coeffs));
        let mut accs: Vec<crate::table_accumulator::TableAccumulator> = (0..2).map(|_| crate::table_accumulator::TableAccumulator::new(64).unwrap()).collect();
        for id_fib in &ids {
            for (acc, base) in accs.iter_mut().zip([&m_rsp, &m_co]) {
                let mut now = base.clone();
                let col = MCol { name: "id".into(), data: MData::Str(vec![id_fib.clone(); now.len]), mask: None };
                match now.cols.iter().position(|c| c.name == "id") { Some(k) => now.cols[k] = col, None => now.cols.push(col) }
                acc.append(now)?;
            }
        }
        let mut fin = accs.into_iter().map(|mut x| x.finish()).collect::<Result<Vec<_>, _>>()?.into_iter();
        let ri = crate::rss_adopt_fit::mtable_to_tab(&fin.next().unwrap());
        let ci = crate::rss_adopt_fit::mtable_to_tab(&fin.next().unwrap());
        checkpoint(env, "L1566", &[("mask_st", Cp::B(&mask_st)), ("tab_rsp_interp['z']", Cp::F(&tab_f(&ri, "z").unwrap_or_default())),
                                   ("tab_coeffs_interp['COEFF']", Cp::F(&tab_f(&ci, "COEFF").unwrap_or_default()))])?;
        return Ok(StageE { mask_st, tab_pt_st, tab_rsp_st: None, tab_coeffs_st: None, tab_elines_st: None, tab_pm_st: None,
                           tab_rsp_interp: ri, tab_coeffs_interp: ci, sps: b.sps.clone(), ccf_template: None });
    }
    println!("##########################################################################");
    println!("# Start fitting the RSS spectra of bright stellar components with RSPs ##");
    println!("##########################################################################");
    let nspec = bright.len();
    let parallel_stellar = a.stellar_workers > 1 && nspec > 1;
    // LV: the brightest-spectrum template; otherwise the integrated COEFFS mixture
    let mut ccf_template: Option<(Vec<f64>, Vec<f64>)> = b.lv_tracer.ccf.template.clone();
    if ccf_template.is_none() {
        let co = &b.tab_m_coeffs;
        let mixture = tab_f(co, "N.Coeff");
        let rsp = tab_f(co, "rsp");
        match (mixture, rsp) {
            (Some(mix), Some(rsp)) => {
                let pos: Vec<usize> = (0..mix.len()).filter(|&k| mix[k].is_finite() && mix[k] > 0.0).collect();
                if !pos.is_empty() {
                    let m = &b.sps.models;
                    let n = m.n_wave;
                    let fm: Vec<f64> = match &m.flux_models {
                        crate::pyfits::Pixels::F64(v) => v.clone(),
                        crate::pyfits::Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
                        _ => return Err("Unsupported: integer RSP flux models".into()),
                    };
                    let sub: Vec<f64> = pos.iter().flat_map(|&k| { let r = rsp[k] as usize; fm[r * n..(r + 1) * n].iter().copied() }).collect();
                    let c: Vec<f64> = pos.iter().map(|&k| mix[k]).collect();
                    ccf_template = Some((m.wavelength.clone(), crate::stellar_grid::mm_vec_mat(&c, &sub, pos.len(), n)));
                }
            }
            _ => println!("# Stellar CCF integrated template: failed (KeyError: 'N.Coeff'); Ca H+K fallback"),
        }
    }
    let aargs = adopt_args(ns, &env.prog)?;
    let tab_el = line_list(&d.tab_el);
    let el_clusters: Vec<crate::rss_fiber_fit::LineList> = d.el_clusters.iter().map(|c| line_list(c)).collect();
    let cl = line_list(&d.configured_strong_lines);
    let pmc: Vec<crate::rss_fiber_fit::LineList> = b.pm_strong_clusters.iter().map(|c| line_list(c)).collect();
    let pt_ids: Vec<PtId> = match &tab_pt_st.get("id").unwrap().data {
        crate::strong_priority::MData::Str(v) => v.iter().map(|s| PtId::Str(s.clone())).collect(), _ => unreachable!(),
    };
    let crval = Some(d.hdr.crval1);
    let cdelt = Some(d.hdr.cdelt1);
    let plot = crate::py_ns::truthy(ns.attr("plot")?)?;
    let mut accs: Vec<crate::table_accumulator::TableAccumulator> = (0..4).map(|_| crate::table_accumulator::TableAccumulator::new(64).unwrap()).collect();
    let stellar_master = b.sps.clone();
    let mut sps_serial = b.sps.clone();
    // one bright-fibre fit (fit_bright_fiber): `with fiber_random_state(1, bright_fibers[i])`; in parallel mode a
    // copy of the stellar master (copy_stellar_fit) and the parent's random state, as in a forked pool worker
    let fit_one = |i: usize, master: &mut Box<crate::synthesis::StellarSynthesis>, rng: &mut crate::rng::LegacyRandomState,
                   run_seed: &mut crate::rng::RunSeed| -> Result<AdoptOutput, String> {
        let r = bright[i];
        let lsf: Vec<f64> = (0..nw).map(|k| { let v = d.lsf32[r * nw + k]; if v.is_finite() && v > 0.0 { v as f64 } else { b.lsf_mean[k] } }).collect();
        let o = AdoptOpts {
            z_guess: Some(b.lv_tracer.z.unwrap_or(z0)), plot, adopt_st_z: true, sn_cut_st_z: sn_cut_st, stellar_kinematics: Some(ccf_template.clone()),
            max_stellar_sigma: b.lv_tracer.ccf.sigma.map(|s| 1.2 * s),
            stellar_template_av: if b.lv_tracer.ccf.template.is_some() { b.lv_tracer.ccf.av } else { None }, fit_np: false, fit_pm: true,
            bad_pixel_mask: Some(d.bad_pixels[r * nw..(r + 1) * nw].to_vec()),
            continuum_mask: d.multicomp.as_ref().map(|m| m.masks[r * nw..(r + 1) * nw].to_vec()), empirical_errors: true,
            pm_strong_clusters: Some(pmc.clone()), continuum_lines: Some(cl.clone()), gas_velocity_search_lines: Some(cl.clone()),
            version: crate::gas_maps::VERSION.into(), now: env.now, ..AdoptOpts::default()
        };
        let saved = run_seed.enter_fiber(1, r as u32, rng);
        let res = {
            let st = AdoptState { rng, run_seed: &mut run_seed.0, sps_master: Some(master), tab_rsp_adopt: None,
                                  tab_coeffs_adopt: None, ccf_template_out: None };
            fit_individual_rss_spectrum_or_adopt_result(wl, &d.flux[r * nw..(r + 1) * nw], &d.eflux[r * nw..(r + 1) * nw], &lsf, pt_ids.len(),
                                                        Some(&pt_ids), i as i64, &tab_el, &el_clusters, crval, cdelt, &aargs, &o, st)
        };
        run_seed.exit_fiber(saved, rng);
        res.map_err(rss_err)
    };
    let mut collect = |i: usize, full: Box<crate::rss_adopt_fit::AdoptResult>| -> Result<(), String> {
        progress(i, nspec, "St. Fit. progress");
        for (acc, t) in accs.iter_mut().zip([&full.tab_rsp, &full.tab_coeffs, &full.tab_elines, &full.tab_pm]) {
            acc.append(tab_to_mtable(t))?;
        }
        Ok(())
    };
    if parallel_stellar {
        let rng0 = a.rng.clone();
        let seed0 = run_seed.clone();
        let (results, peak_kib) = crate::fiber_parallel::ordered_parallel_profiled(nspec, a.stellar_workers as usize, |i| {
            let mut master = stellar_master.clone();
            let (mut rng, mut rs) = (rng0.clone(), seed0.clone());
            fit_one(i, &mut master, &mut rng, &mut rs).map(|out| match out {
                AdoptOutput::Full(mut f) => { f.sps = None; f }
                AdoptOutput::Redshift(_) => unreachable!(),
            })
        }, mem_enabled());
        for (i, r) in results.into_iter().enumerate() { collect(i, r?)?; }
        if mem_enabled() && nspec >= 2 && a.stellar_workers > 1 {
            println!("# MEM bright_stellar: sampled parent + worker peak PSS={:.1} MiB", peak_kib as f64 / 1024.0);
        }
    } else {
        for i in 0..nspec {
            let mut rng = a.rng.clone();
            let mut master = sps_serial.clone();
            if i == 0 { crate::prof::report("before bright fibres"); }
            let t_fib = (std::time::Instant::now(), crate::prof::scope("bright_fibre_total"));
            let out = fit_one(i, &mut master, &mut rng, run_seed)?;
            drop(t_fib.1);
            if crate::prof::on() {
                eprintln!("# PROF bright fibre {i} (fibre {}): wall {:.2} s", bright[i], t_fib.0.elapsed().as_secs_f64());
                crate::prof::report(&format!("bright {i}"));
                let stop: usize = std::env::var("LVMDAP_PROF_NFIB").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
                if i + 1 >= stop { std::process::exit(0); }
            }
            a.rng = rng;
            let full = match out { AdoptOutput::Full(f) => f, AdoptOutput::Redshift(_) => unreachable!() };
            sps_serial = match full.sps.clone() { Some(s) => s, None => master };
            collect(i, full)?;
        }
    }
    {
        // Rust only (note of 2026-12-30): Python discards the grid_self lines of its parallel workers, so the
        // number of directly fitted spectra whose narrow grid failed (first loop kept) is printed here.
        use std::sync::atomic::Ordering::Relaxed;
        let (done, failed) = (crate::stellar_grid::GRID_SELF_DONE.swap(0, Relaxed), crate::stellar_grid::GRID_SELF_FAILED.swap(0, Relaxed));
        if done + failed > 0 {
            let m = kinematics_method(ns)?;
            if m == "fourier" || m == "fourier_grid" {
                println!("# Stellar {} summary: {done} of {} directly fitted spectra with the Fourier-LOSVD fit{}, {failed} failed (first loop kept)",
                         m.to_uppercase(), done + failed, if m == "fourier_grid" { " and the narrow sigma grid" } else { "" });
            } else {
                println!("# Stellar GRID_SELF summary: {done} of {} directly fitted spectra on the narrow grid, {failed} failed (first loop kept)", done + failed);
            }
        }
    }
    let mut fin = accs.into_iter().map(|mut x| x.finish()).collect::<Result<Vec<_>, _>>()?.into_iter();
    let (rsp_st, co_st, el_st, pm_st) = (fin.next().unwrap(), fin.next().unwrap(), fin.next().unwrap(), fin.next().unwrap());
    let t = crate::rss_adopt_fit::mtable_to_tab;
    let opts = crate::stellar_field::RspInterpOpts { method: "spline".into(), smoothing: 0.0, decimals: 8, verbose: crate::py_ns::truthy(ns.attr("verbose")?)?,
                                                   min_spline_points: 10, k: 4, power: 2.0 };
    let (pt_st_t, pt_t) = (t(&tab_pt_st), t(&d.tab_pt));
    let (ri, ci) = crate::stellar_field::interpolate_rsp_coeffs(&pt_st_t, &t(&rsp_st), &t(&co_st), &pt_t, &opts)?;
    let (ri, ci) = crate::dap_models::preserve_rsp_coeffs_samples(&pt_st_t, &t(&rsp_st), &t(&co_st), &pt_t, &ri, &ci).map_err(model_err)?;
    if crate::py_ns::py_int(ns.attr("do_plots")?)? == 1 {
        // dap.py 1546-1558 (not inside a try: errors propagate)
        let zi = match ri.names.iter().position(|n| n == "z") { Some(k) => ri.cols[k].as_float(), None => None }
            .ok_or_else(|| "KeyError: 'z'".to_string())?;
        let f = crate::plot_vel_map::vel_map_figure(&mcol_nan(&tab_pt_st, "ra")?, &mcol_nan(&tab_pt_st, "dec")?, &mcol_nan(&rsp_st, "z")?,
                                                    &mcol_nan(&d.tab_pt, "ra")?, &mcol_nan(&d.tab_pt, "dec")?, &zi,
                                                    redshift_at(ns, 2)?, redshift_at(ns, 3)?, C_KMS,
                                                    &crate::pyyaml_dump::py_str(ns.attr("output_path")?)?, &crate::pyyaml_dump::py_str(ns.attr("label")?)?);
        if plotdig::on() {
            use plotdig::{n, s, J};
            plotdig::emit("subplots", vec![("args", J::List(vec![n(1.0), n(2.0)])), ("figsize", J::List(vec![n(f.figsize.0), n(f.figsize.1)]))]);
            // call order: ax[0] colour-mapped, ax[1] colour-mapped, ax[0] outline, ax[1] outline
            for (panel, k) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                let sc = &f.panels[panel][k];
                let o = |x: &Option<String>| x.as_ref().map(|v| s(v)).unwrap_or(J::Null);
                let on = |x: Option<f64>| x.map(n).unwrap_or(J::Null);
                plotdig::emit("scatter", vec![("x", plotdig::f8(&sc.x, &[sc.x.len()])), ("y", plotdig::f8(&sc.y, &[sc.y.len()])),
                    ("c", sc.c.as_ref().map(|c| plotdig::f8(c, &[c.len()])).unwrap_or(J::Null)), ("panel", n(panel as f64)),
                    ("s", n(sc.s)), ("cmap", o(&sc.cmap)), ("vmin", on(sc.vmin)), ("vmax", on(sc.vmax)), ("alpha", n(sc.alpha)),
                    ("edgecolor", s(&sc.edgecolor)), ("color", o(&sc.color))]);
            }
            plotdig::emit("savefig", vec![("fname", s(&f.path)), ("dpi", n(f.dpi))]);
        }
        save_figure(&f.path, || render_vel_map(&f))?;
    }
    println!("##########################################################################");
    println!("# End fitting the RSS spectra with bright stellar components with RSPs ##");
    println!("##########################################################################");
    let sps = if parallel_stellar { b.sps.clone() } else { sps_serial };
    checkpoint(env, "L1566", &[("mask_st", Cp::B(&mask_st)), ("tab_rsp_interp['z']", Cp::F(&tab_f(&ri, "z").unwrap_or_default())),
                               ("tab_coeffs_interp['COEFF']", Cp::F(&tab_f(&ci, "COEFF").unwrap_or_default()))])?;
    Ok(StageE { mask_st, tab_pt_st, tab_rsp_st: Some(rsp_st), tab_coeffs_st: Some(co_st), tab_elines_st: Some(el_st), tab_pm_st: Some(pm_st),
                tab_rsp_interp: ri, tab_coeffs_interp: ci, sps, ccf_template })
}

// ---------------------------------------------------------------------------------------------------------------
// Stage F: the gas-velocity prepass and the full RSS fits (dap.py 1566-1920)
// ---------------------------------------------------------------------------------------------------------------

pub struct StageF {
    pub gas_map: Option<crate::gas_velocity_map::GasMap>,
    pub gas_fit_widths: Vec<f64>,
    pub pek_map_bounds: Option<Vec<[f64; 2]>>,
    pub hdu_gas_seeds: Option<(crate::pyfits::Header, Vec<u8>)>,
    pub multicomp_masks: Option<Vec<bool>>,
    pub tab_rsp: crate::strong_priority::MTable,
    pub tab_coeffs: crate::strong_priority::MTable,
    pub tab_elines: crate::strong_priority::MTable,
    pub tab_pm: crate::strong_priority::MTable,
    pub tab_fe: crate::strong_priority::MTable,
    /// `output_model` as (planes, fibres, wavelengths) float32 values, and the last fibre MODEL header.
    pub output_model: Vec<Vec<Vec<f32>>>,
    pub last_fiber_model_header: crate::pyfits::Header,
    pub gas_spectra_for_pek: Option<Vec<Vec<f64>>>,
    pub sps: Box<crate::synthesis::StellarSynthesis>,
    pub extra_capacity: usize,
    /// dap.py 1911 `after_rss_fits_before_stack`: the report lines after the `# MEM` line, taken before the
    /// accumulators are finished (the driver prints them after the Gaia annotation, where the reference reports).
    pub mem_before_stack: Option<Vec<String>>,
}

fn pct(v: &[f64], q: f64) -> Result<f64, String> {
    Ok(crate::dap_misc::np_percentile_linear(v, &[q]).map_err(|e| format!("{e:?}"))?[0])
}

/// Stage F: dap.py 1566-1920.
pub fn stage_f(a: &mut StageA, d: &mut StageA2, b: &mut StageB, e: &mut StageE, env: &Env, run_seed: &mut crate::rng::RunSeed)
               -> Result<StageF, String> {
    use crate::rss_adopt_fit::{fit_individual_rss_spectrum_or_adopt_result, AdoptOpts, AdoptOutput, AdoptState, PtId};
    use crate::strong_priority::{MCol, MData};
    let (nw, nf) = (d.ncol, d.nrow);
    let wl = d.wl.clone();
    let mut gas_map = None;
    let mut gas_fit_widths = vec![f64::NAN; nf];
    let mut pek_map_bounds: Option<Vec<[f64; 2]>> = None;
    let mut hdu_gas_seeds = None;
    let z_rsp = tab_f(&e.tab_rsp_interp, "z").ok_or("KeyError: 'z'")?;
    {
        let ns = &a.args;
        if ns.get("gas_map_enabled").map(str_to_bool).transpose()?.unwrap_or(true) {
            println!("# Gas-velocity prepass: [NII] 6548 to [SII] 6731");
            let cat = crate::gas_velocity_map::LineCat { id: d.tab_el.iter().map(|r| r.id.clone()).collect(), wl: d.tab_el.iter().map(|r| r.wl as f64).collect() };
            let ss = crate::gas_velocity_map::LineCat { id: d.configured_strong_lines.iter().map(|r| r.id.clone()).collect(),
                                                        wl: d.configured_strong_lines.iter().map(|r| r.wl as f64).collect() };
            let ra = mcol_f(&d.tab_pt, "ra")?;
            let dec = mcol_f(&d.tab_pt, "dec")?;
            let lsf: Vec<f64> = d.lsf32.iter().map(|&x| x as f64).collect();
            let best = if a.weighted_halpha { Some(&b.tab_m_best) } else { None };
            let inp = crate::gas_velocity_map::GasMapInput { wl: &wl, flux: &d.flux, eflux: &d.eflux, lsf: &lsf, nf, tab_el: &cat, ra: &ra, dec: &dec,
                                                             z_st: &z_rsp, bad_pixels: Some(&d.bad_pixels), integrated_gas_z: Some(d.z_gas),
                                                             integrated_lines: best, spatial_search_lines: Some(&ss) };
            let g = crate::gas_velocity_map::estimate_rss_gas_velocity_map(&inp, ns)?;
            if let (Some(anchor), Some(supp)) = (&g.spatial_anchor, &g.spatial_supported) {
                let center: Vec<f64> = g.z_gas_interpolated.iter().map(|z| z * C_KMS).collect();
                for i in 0..nf { if (anchor[i] || supp[i]) && center[i].is_finite() { gas_fit_widths[i] = a.original_width * a.fraction; } }
                pek_map_bounds = Some((0..nf).map(|i| [center[i] - gas_fit_widths[i], center[i] + gas_fit_widths[i]]).collect());
                let mut seeds = crate::strong_priority::MTable { len: nf, cols: vec![] };
                for k in ["id", "ra", "dec"] { seeds.cols.push(d.tab_pt.get(k).unwrap().clone()); }
                seeds.set_column("rss_row", MData::I64((0..nf as i64).collect()));
                let mut units: Vec<(String, &str)> = vec![];
                let f = |v: &Vec<f64>| MData::F64(v.clone());
                let bl = |v: &Vec<bool>| MData::Bool(v.clone());
                seeds.set_column("z_gas_measured", f(&g.z_gas_measured));
                seeds.set_column("z_gas_interpolated", f(&g.z_gas_interpolated));
                seeds.set_column("source", MData::Str(g.source.clone()));
                seeds.set_column("sn_gas", f(&g.sn_gas));
                seeds.set_column("peak_wave", f(g.peak_wave.as_ref().ok_or("KeyError: 'peak_wave'")?));
                seeds.set_column("peak_flux", f(g.peak_flux.as_ref().ok_or("KeyError: 'peak_flux'")?));
                seeds.set_column("neighbor_z", f(g.neighbor_z.as_ref().ok_or("KeyError: 'neighbor_z'")?));
                seeds.set_column("spatial_anchor", bl(anchor));
                seeds.set_column("spatial_rejected", bl(g.spatial_rejected.as_ref().unwrap()));
                seeds.set_column("spatial_supported", bl(supp));
                if let Some(v) = &g.neighbor_velocity_std { seeds.set_column("neighbor_velocity_std", f(v)); }
                if let Some(v) = &g.z_before_halpha_guard { seeds.set_column("z_before_halpha_guard", f(v)); }
                if let Some(v) = &g.halpha_identity_replaced { seeds.set_column("halpha_identity_replaced", bl(v)); }
                if let Some(v) = &g.halpha_flux_guess { seeds.set_column("halpha_flux_guess", f(v)); }
                if let Some(v) = &g.halpha_peak_sn { seeds.set_column("halpha_peak_sn", f(v)); }
                if let Some(v) = &g.neighbor_halpha_flux_guess { seeds.set_column("neighbor_halpha_flux_guess", f(v)); }
                if let Some(v) = &g.neighbor_halpha_flux_std { seeds.set_column("neighbor_halpha_flux_std", f(v)); }
                if let Some(v) = &g.spatial_rejected_iteration { seeds.set_column("spatial_rejected_iteration", MData::I64(v.iter().map(|&x| x as i64).collect())); }
                if seeds.get("neighbor_velocity_std").is_some() { units.push(("neighbor_velocity_std".into(), "km/s")); }
                units.push(("peak_wave".into(), "Angstrom"));
                seeds.set_column("raw_velocity", MData::F64(g.z_gas_measured.iter().map(|z| z * C_KMS).collect()));
                seeds.set_column("seed_velocity", MData::F64(g.z_gas_interpolated.iter().map(|z| z * C_KMS).collect()));
                units.push(("raw_velocity".into(), "km/s"));
                units.push(("seed_velocity".into(), "km/s"));
                seeds.set_column("seed_minus_integrated", MData::F64(g.z_gas_interpolated.iter().map(|z| (z - d.z_gas) * C_KMS).collect()));
                units.push(("seed_minus_integrated".into(), "km/s"));
                seeds.set_column("fit_halfwidth", MData::F64(gas_fit_widths.clone()));
                units.push(("fit_halfwidth".into(), "km/s"));
                let mut h = crate::fits_table::bintable_hdu(&out_cols(&seeds), Some("GAS_SPATIAL_SEED")).map_err(fe)?;
                set_units(&mut h.0, &seeds, &units)?;
                if d.z_gas.is_finite() {
                    h.0.set("GASZINT", Some(crate::pyfits::Value::Float(d.z_gas)), Some("Integrated gas redshift"), None, None).map_err(fe)?;
                }
                hdu_gas_seeds = Some(h);
            }
            let cnt = |s: &str| g.source.iter().filter(|x| *x == s).count();
            let (n_measured, n_halpha_only, n_interpolated, n_stellar) = (cnt("measured"), cnt("halpha_only"), cnt("interpolated"), cnt("stellar"));
            let n_direct = n_measured + n_halpha_only;
            println!("# Gas-velocity prepass completed: {nf} fibers");
            let measured_label = if a.weighted_halpha { "Halpha-primary" } else { "multi-line" };
            println!("# Gas redshifts measured ({measured_label}): {n_measured}; Halpha-only: {n_halpha_only}; spatially interpolated: {n_interpolated}; stellar-map fallback: {n_stellar}");
            if n_direct > 0 {
                let direct: Vec<bool> = g.source.iter().map(|s| s == "measured" || s == "halpha_only").collect();
                let dv: Vec<f64> = (0..nf).filter(|&i| direct[i]).map(|i| C_KMS * (g.z_gas_measured[i] - z_rsp[i])).filter(|x| x.is_finite()).collect();
                if !dv.is_empty() {
                    println!("# Direct gas minus stellar velocity (km/s): median={}, 5th/95th percentile={}/{}",
                             crate::npcompat::py_fixed(crate::npcompat::np_median(&dv), 2), crate::npcompat::py_fixed(pct(&dv, 5.0)?, 2),
                             crate::npcompat::py_fixed(pct(&dv, 95.0)?, 2));
                }
                let ds: Vec<f64> = (0..nf).filter(|&i| direct[i]).map(|i| g.sn_gas[i]).filter(|x| x.is_finite()).collect();
                if !ds.is_empty() {
                    let mut label = if g.spatial_anchor.is_some() { "Supporting peak S/N" } else { "Weakest qualifying matched gas-line S/N" };
                    if a.weighted_halpha { label = "Matched Halpha S/N"; }
                    let mn = ds.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = ds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    println!("# {label}: median={}, min={}, max={}", crate::npcompat::py_fixed(crate::npcompat::np_median(&ds), 2),
                             crate::npcompat::py_fixed(mn, 2), crate::npcompat::py_fixed(mx, 2));
                }
            }
            if n_direct == nf { println!("# Gas-map interpolation not needed: all fibers have qualifying direct gas-redshift estimates"); }
            else if n_direct == 0 && g.spatial_anchor.is_some() { println!("# Spatial gas map has no direct estimates; using the existing unseeded fit path"); }
            else if n_direct == 0 { println!("# Gas-map interpolation unavailable: no anchors; using the interpolated stellar-redshift map"); }
            else { println!("# Gas-map spatial interpolation used for {n_interpolated} fibers"); }
            let fixed = match ns.get("gas_map_fixed_velocity") { None => false, Some(v) => str_to_bool(v)? };
            println!("# Full-RSS gas-velocity mode: {}", if fixed { "fixed" } else { "initial guess" });
            gas_map = Some(g);
        }
    }
    if mem_enabled() {
        use crate::memory_diagnostics::{report, tab_obj, Obj};
        report("before_full_rss", &[("rss_flux", Obj::array(&[nf, nw], "float64")), ("rss_eflux", Obj::array(&[nf, nw], "float64")),
                                    ("LSF_rss", Obj::array(&[nf, nw], "float32")), ("bad_pixels", Obj::array(&[nf, nw], "bool")),
                                    ("tab_rsp_interp", tab_obj(&e.tab_rsp_interp)), ("tab_coeffs_interp", tab_obj(&e.tab_coeffs_interp))],
               &[], e.sps.mem_spectra().as_deref())?;
    }
    println!("##############################################");
    println!("# Start fitting full RSS spectra with interpolated RSPs and coefficients ##");
    println!("##############################################");
    let mut multicomp_masks: Option<Vec<bool>> = d.multicomp.as_ref().map(|m| m.masks.clone());
    if let Some(mm) = multicomp_masks.as_mut() {
        let strong32: Vec<f32> = d.configured_strong_lines.iter().map(|x| x.wl).collect();
        let reference = &mut d.multicomp.as_mut().unwrap().reference;
        let z0 = redshift_at(&a.args, 0)?;
        for i in 0..nf {
            let inst: Vec<f64> = (0..nw).map(|k| { let v = d.lsf32[i * nw + k]; (if v.is_finite() && v > 0.0 { v } else { d.lsf_mean32[k] }) as f64 }).collect();
            let m1 = crate::multicomp::catalogue_prior_mask(&wl, &inst, &strong32, z0);
            for k in 0..nw { reference[i * nw + k] |= m1[k]; }
            if let Some(g) = &gas_map {
                let m2 = crate::multicomp::catalogue_prior_mask(&wl, &inst, &strong32, g.z_gas_interpolated[i]);
                for k in 0..nw { reference[i * nw + k] |= m2[k]; }
            }
        }
        for (x, r) in mm.iter_mut().zip(reference.iter()) { *x |= *r; }
        let unmasked = crate::multicomp::assert_mask_superset(reference, mm)?;
        a.args.set("multicomp_v0_pixels_unmasked", PyVal::Int(unmasked));
        let band: Vec<usize> = (0..nw).filter(|&k| wl[k] >= 6500.0 && wl[k] <= 6800.0).collect();
        if !band.is_empty() {
            // np.median(np.mean(mask[:, band], axis=1)): row means of a fancy-indexed (contiguous copy) bool array
            let frac = |m: &[bool]| -> f64 {
                let rows: Vec<f64> = (0..nf).map(|i| {
                    let v: Vec<f64> = band.iter().map(|&k| m[i * nw + k] as u8 as f64).collect();
                    crate::npcompat::np_sum(&v) / band.len() as f64
                }).collect();
                crate::npcompat::np_median(&rows)
            };
            a.args.set("multicomp_mask_fraction_v0", PyVal::Float(frac(reference)));
            a.args.set("multicomp_mask_fraction_v1", PyVal::Float(frac(mm)));
        } else {
            a.args.set("multicomp_mask_fraction_v0", PyVal::NpFloat64(f64::NAN));
            a.args.set("multicomp_mask_fraction_v1", PyVal::NpFloat64(f64::NAN));
        }
        println!("# V0 continuum pixels unmasked in V1: {unmasked}");
        extend_info(a)?;
    }
    let ns = &a.args;
    let dump_model = crate::py_ns::truthy(ns.attr("dump_model")?)?;
    let profile = crate::pyyaml_dump::py_str(ns.attr("output_profile")?)?;
    let reserve_primary = dump_model && profile == "full";
    let refine = match ns.get("multicomp_refine") { None => false, Some(v) => str_to_bool(v)? };
    let extra_capacity = a.secondary as usize + 2 * refine as usize + crate::py_ns::truthy(ns.attr("multicomp_forced")?)? as usize + reserve_primary as usize;
    let fit_pek = ns.truthy_or("fit_PEK", true)?;
    let preliminary_prior = opt_f(ns, "gas_prior_redshift")?;
    let classify = a.secondary && crate::pyyaml_dump::py_str(ns.attr("multicomp_fit_mode")?)? == "sequential" && preliminary_prior.is_some()
        && gas_map.is_some() && multicomp_masks.is_some();
    let (mut pbounds, mut pseeds) = ((0.0, 0.0), vec![]);
    if classify {
        let pk = preliminary_prior.unwrap() * C_KMS;
        let half = py_float(ns.attr("gas_map_velocity_half_range_kms")?)?;
        pbounds = (pk - half, pk + half);
        pseeds = gas_map.as_ref().unwrap().z_gas_interpolated.iter().map(|z| { let v = z * C_KMS; if v.is_finite() { v } else { pk } }).collect();
    }
    crate::stage_timing::mark("rss_start");
    let parallel_stellar = a.stellar_workers > 1 && nf > 1;
    let aargs = adopt_args(ns, &env.prog)?;
    let tab_el = line_list(&d.tab_el);
    let el_clusters: Vec<crate::rss_fiber_fit::LineList> = d.el_clusters.iter().map(|c| line_list(c)).collect();
    let cl = line_list(&d.configured_strong_lines);
    let pmc: Vec<crate::rss_fiber_fit::LineList> = b.pm_strong_clusters.iter().map(|c| line_list(c)).collect();
    let pt_ids: Vec<PtId> = match &d.tab_pt.get("id").unwrap().data { MData::Str(v) => v.iter().map(|s| PtId::Str(s.clone())).collect(), _ => unreachable!() };
    let gas_fixed = match ns.get("gas_map_fixed_velocity") { None => false, Some(v) => str_to_bool(v)? };
    let compare_ha = match ns.get("gas_map_compare_halpha") { None => true, Some(v) => str_to_bool(v)? };
    let sn_cut_st = ns.float_or("SN_CUT_ST", py_float(ns.attr("SN_CUT")?)?)?;
    let plot = crate::py_ns::truthy(ns.attr("plot")?)?;
    let z0 = redshift_at(ns, 0)?;
    let mw_bounds = a.cloud_windows.map(|w| w.1);
    let stellar_master = e.sps.clone();
    let mut sps_serial = e.sps.clone();
    let mut rsp_adopt_serial = e.tab_rsp_interp.clone();
    let mut accs: Vec<crate::table_accumulator::TableAccumulator> = (0..5).map(|_| crate::table_accumulator::TableAccumulator::new(64).unwrap()).collect();
    let mut output_model: Vec<Vec<Vec<f32>>> = vec![];
    let mut last_header = crate::pyfits::Header::default();
    let mut gas_pek: Option<Vec<Vec<f64>>> = if fit_pek { Some(vec![]) } else { None };
    let mut checks: Vec<(f64, crate::halpha_compare::HalphaCompare)> = vec![];
    let ncomp = d.multicomp.as_ref().map_or(0, |m| m.components.len() / nf.max(1));
    // fit_rss_fiber(i): in a pool worker (parallel_stellar) the fit starts from a copy of the stellar master and of
    // the adopted RSP table, with the parent's random state; serially it continues from the previous fibre's SPS
    struct RssFiber { full: Box<crate::rss_adopt_fit::AdoptResult>, planes: Vec<Vec<f32>>, header: crate::pyfits::Header, fitted_stellar: Vec<f64>,
                      sps: Option<Box<crate::synthesis::StellarSynthesis>> }
    let fit_one = |i: usize, master: &mut Box<crate::synthesis::StellarSynthesis>, rsp_adopt: &mut crate::dap_models::Tab, rng: &mut crate::rng::LegacyRandomState,
                   run_seed: &mut crate::rng::RunSeed| -> Result<RssFiber, String> {
        let inst: Vec<f64> = (0..nw).map(|k| { let v = d.lsf32[i * nw + k]; if v.is_finite() && v > 0.0 { v as f64 } else { b.lsf_mean[k] } }).collect();
        let mut np_mc = true;
        if classify {
            let m = d.multicomp.as_ref().unwrap();
            let (primary, second, _, fallback, _, _) = crate::component_pairs::primary_component_choice(
                &m.components[i * ncomp..(i + 1) * ncomp], &m.kinds[i * ncomp..(i + 1) * ncomp], &m.ranks[i * ncomp..(i + 1) * ncomp],
                pseeds[i], &wl, &inst, pbounds, mw_bounds)?;
            np_mc = crate::two_component::keep_preliminary_primary(primary, second.is_finite(), fallback);
        }
        let zg = gas_map.as_ref().map(|g| g.z_gas_interpolated[i]).filter(|z| z.is_finite());
        let o = AdoptOpts {
            z_guess: Some(z0), z_gas_input: zg, gas_velocity_fixed: gas_fixed,
            gas_fit_halfwidth: if gas_fit_widths[i].is_finite() { Some(gas_fit_widths[i]) } else { None }, plot, adopt_st_z: true,
            sn_cut_st_z: sn_cut_st, fit_np: true, np_direct_names: true, np_monte_carlo: np_mc, fit_pm: true,
            bad_pixel_mask: Some(d.bad_pixels[i * nw..(i + 1) * nw].to_vec()),
            continuum_mask: multicomp_masks.as_ref().map(|m| m[i * nw..(i + 1) * nw].to_vec()), empirical_errors: true,
            pm_strong_clusters: Some(pmc.clone()), continuum_lines: Some(cl.clone()), gas_velocity_search_lines: Some(cl.clone()),
            version: crate::gas_maps::VERSION.into(), now: env.now, ..AdoptOpts::default()
        };
        let saved = run_seed.enter_fiber(2, i as u32, rng);
        let res = {
            let st = AdoptState { rng, run_seed: &mut run_seed.0, sps_master: Some(master), tab_rsp_adopt: Some(rsp_adopt),
                                  tab_coeffs_adopt: Some(&e.tab_coeffs_interp), ccf_template_out: None };
            fit_individual_rss_spectrum_or_adopt_result(&wl, &d.flux[i * nw..(i + 1) * nw], &d.eflux[i * nw..(i + 1) * nw], &inst, pt_ids.len(),
                                                        Some(&pt_ids), i as i64, &tab_el, &el_clusters, Some(d.hdr.crval1), Some(d.hdr.cdelt1), &aargs, &o, st)
        };
        run_seed.exit_fiber(saved, rng);
        let mut full = match res.map_err(rss_err)? { AdoptOutput::Full(f) => f, AdoptOutput::Redshift(_) => unreachable!() };
        let fitted: &crate::synthesis::StellarSynthesis = match full.sps.as_deref() { Some(s) => s, None => &**master };
        let fitted_stellar = fitted.spectra.as_ref().ok_or("RuntimeError: SPS without spectra")?.model_ssp_min.clone();
        let hdus = crate::pyfits::hdus_from_bytes(&full.hdu).map_err(fe)?;
        let h0 = hdus.into_iter().next().ok_or("RuntimeError: empty fibre MODEL")?;
        let img = h0.data.ok_or("RuntimeError: fibre MODEL without data")?;
        let planes: Vec<Vec<f32>> = match img.pixels {
            crate::pyfits::Pixels::F32(v) => v.chunks(nw).map(|c| c.to_vec()).collect(),
            crate::pyfits::Pixels::F64(v) => v.chunks(nw).map(|c| c.iter().map(|&x| x as f32).collect()).collect(),
            _ => return Err("Unsupported: integer fibre MODEL".into()),
        };
        let sps = full.sps.take();
        Ok(RssFiber { full, planes, header: h0.header, fitted_stellar, sps })
    };
    let mem_every = crate::memory_diagnostics::every(std::env::var("LVMDAP_MEM_EVERY").ok().as_deref())? as usize;
    // dap.py 1820-1879: the three per-fibre checkpoints (Rust buffers: the MODEL rows are float32 and the lists grow
    // fibre by fibre, where the reference preallocates the cube and the PEK residual array)
    let fibre_report = |stage: &str, i: usize, arrays: &[(&str, crate::memory_diagnostics::Obj)], all_tabs: bool,
                        output_model: &[Vec<Vec<f32>>], gas_pek: Option<&Vec<Vec<f64>>>,
                        accs: &[crate::table_accumulator::TableAccumulator], sps: &crate::synthesis::StellarSynthesis| -> Result<(), String> {
        use crate::memory_diagnostics::{report, Seq};
        let om = if output_model.is_empty() { Seq::None } else {
            Seq::Array { first: output_model.len(), nbytes: output_model.iter().map(|p| p.iter().map(|r| 4 * r.len() as u64).sum::<u64>()).sum() }
        };
        let gp = match gas_pek { None => Seq::None, Some(g) => Seq::Array { first: g.len(), nbytes: g.iter().map(|r| 8 * r.len() as u64).sum() } };
        let mut lists = vec![("output_model", om), ("gas_spectra_for_pek", gp)];
        let names = ["tab_rsp", "tab_coeffs", "tab_elines", "tab_PM", "tab_fe"];
        for (k, acc) in accs.iter().enumerate() {
            if all_tabs || [0, 3, 4].contains(&k) { lists.push((names[k], Seq::Acc(acc))); }
        }
        report(&format!("{stage}_{}_of_{nf}", i + 1), arrays, &lists, sps.mem_spectra().as_deref())
    };
    let mut collect = |i: usize, r: RssFiber, sps_now: &crate::synthesis::StellarSynthesis| -> Result<(), String> {
        let RssFiber { full, planes, header, fitted_stellar, .. } = r;
        last_header = header;
        let mem_now = mem_enabled() && (i % mem_every == 0 || i + 1 == nf);
        if mem_now { fibre_report("before_rss_fiber", i, &[], true, &output_model, gas_pek.as_ref(), &accs, sps_now)?; }
        progress(i, nf, "EL fit progress");
        if mem_now {
            let last = crate::memory_diagnostics::Obj::array(&[planes.len(), planes.first().map_or(0, |p| p.len())], "float32");
            fibre_report("after_fit_before_retain", i, &[("last_model_hdu", last)], false, &output_model, gas_pek.as_ref(), &accs, sps_now)?;
        }
        let f_row = &d.flux[i * nw..(i + 1) * nw];
        if gas_map.is_some() && compare_ha {
            let v_gas = gas_map.as_ref().unwrap().z_gas_interpolated[i] * C_KMS;
            let sigma_ha = tab_f(&full.tab_pm, "disp_Halpha_6562.85_pm").map(|v| v[0]).unwrap_or(f64::NAN);
            let gas: Vec<f64> = (0..nw).map(|k| f_row[k] - fitted_stellar[k]).collect();
            let lsf_row: Vec<f64> = (0..nw).map(|k| d.lsf32[i * nw + k] as f64).collect();
            let diag = crate::halpha_compare::compare_halpha_fixed_refined(&wl, &gas, &d.eflux[i * nw..(i + 1) * nw], &lsf_row, v_gas, 30.0,
                                                                          Some(sigma_ha), Some(&d.bad_pixels[i * nw..(i + 1) * nw]))?;
            checks.push((v_gas, diag));
        }
        for (acc, t) in accs.iter_mut().zip([&full.tab_rsp, &full.tab_coeffs, &full.tab_elines, &full.tab_pm, &full.tab_fe]) {
            acc.append(tab_to_mtable(t))?;
        }
        if output_model.is_empty() { output_model = vec![vec![]; planes.len()]; }
        for (p, row) in planes.into_iter().enumerate() { output_model[p].push(row); }
        if let Some(g) = gas_pek.as_mut() { g.push((0..nw).map(|k| f_row[k] - fitted_stellar[k]).collect()); }
        if mem_now {
            use crate::memory_diagnostics::Obj;
            let np = output_model.len();
            fibre_report("rss_fiber", i, &[("last_model_hdu", Obj::array(&[np, nw], "float32")), ("fitted_flux", Obj::array(&[nw], "float64")),
                                           ("fitted_eflux", Obj::array(&[nw], "float64")), ("lsf_row", Obj::array(&[nw], "float32"))],
                         true, &output_model, gas_pek.as_ref(), &accs, sps_now)?;
        }
        Ok(())
    };
    if parallel_stellar {
        let rng0 = a.rng.clone();
        let seed0 = run_seed.clone();
        let (results, peak_kib) = crate::fiber_parallel::ordered_parallel_profiled(nf, a.stellar_workers as usize, |i| {
            let mut master = stellar_master.clone();
            let mut rsp_adopt = e.tab_rsp_interp.clone();
            let (mut rng, mut rs) = (rng0.clone(), seed0.clone());
            fit_one(i, &mut master, &mut rsp_adopt, &mut rng, &mut rs).map(|mut r| { r.sps = None; r })
        }, mem_enabled());
        for (i, r) in results.into_iter().enumerate() { collect(i, r?, &stellar_master)?; }
        if mem_enabled() && nf >= 2 && a.stellar_workers > 1 {
            println!("# MEM preliminary_RSS_stellar_NP_PM: sampled parent + worker peak PSS={:.1} MiB", peak_kib as f64 / 1024.0);
        }
    } else {
        for i in 0..nf {
            let mut rng = a.rng.clone();
            let mut master = sps_serial.clone();
            let mut rsp_adopt = rsp_adopt_serial.clone();
            let mut r = fit_one(i, &mut master, &mut rsp_adopt, &mut rng, run_seed)?;
            sps_serial = match r.sps.take() { Some(s) => s, None => master };
            rsp_adopt_serial = rsp_adopt;
            collect(i, r, &sps_serial)?;
        }
    }
    if !checks.is_empty() {
        let ok: Vec<&(f64, crate::halpha_compare::HalphaCompare)> = checks.iter().filter(|(_, d)| d.chi2_fixed.is_finite() && d.chi2_refined.is_finite()).collect();
        println!("# Halpha fixed/refined velocity diagnostics (in memory): {}/{} valid fibers", ok.len(), checks.len());
        if !ok.is_empty() {
            let dv: Vec<f64> = ok.iter().map(|(v, d)| d.velocity_refined - v).collect();
            let dc: Vec<f64> = ok.iter().map(|(_, d)| d.chi2_fixed - d.chi2_refined).collect();
            let ff: Vec<f64> = ok.iter().map(|(_, d)| d.flux_ha_fixed).collect();
            let fr: Vec<f64> = ok.iter().map(|(_, d)| d.flux_ha_refined).collect();
            use crate::npcompat::{np_median, py_fixed, py_format_g};
            println!("# Halpha refined minus gas-map velocity [km/s]: median={}, 5th/95th={}/{}", py_fixed(np_median(&dv), 2),
                     py_fixed(pct(&dv, 5.0)?, 2), py_fixed(pct(&dv, 95.0)?, 2));
            println!("# Halpha fixed minus refined chi2: median={}; fixed/refined median flux={}/{}", py_format_g(np_median(&dc), 3),
                     py_format_g(np_median(&ff), 3), py_format_g(np_median(&fr), 3));
            println!("# Halpha comparison is diagnostic only: no second PM pass");
        }
    }
    let sps = if parallel_stellar { e.sps.clone() } else { sps_serial };
    let mem_before_stack = if mem_enabled() {
        use crate::memory_diagnostics::{report_lines, Obj, Proc, Seq};
        let om = if output_model.is_empty() { Seq::None } else {
            Seq::Array { first: output_model.len(), nbytes: output_model.iter().map(|p| p.iter().map(|r| 4 * r.len() as u64).sum::<u64>()).sum() }
        };
        let gp = match &gas_pek { None => Seq::None, Some(g) => Seq::Array { first: g.len(), nbytes: g.iter().map(|r| 8 * r.len() as u64).sum() } };
        let names = ["tab_rsp", "tab_coeffs", "tab_elines", "tab_PM", "tab_fe"];
        let mut lists = vec![("output_model", om), ("gas_spectra_for_pek", gp)];
        for (k, acc) in accs.iter().enumerate() { lists.push((names[k], Seq::Acc(acc))); }
        let p = Proc { t: 0.0, status: vec![], uss: None, figs_open: None, cgroup: (None, None) };
        Some(report_lines("after_rss_fits_before_stack", &p, &[("rss_flux", Obj::array(&[nf, nw], "float64"))], &lists, sps.mem_spectra().as_deref())[1..].to_vec())
    } else { None };
    let mut fin = accs.into_iter().map(|mut x| x.finish()).collect::<Result<Vec<_>, _>>()?.into_iter();
    let (tab_rsp, tab_coeffs, tab_elines, tab_fe_, tab_pm_) = { let r = fin.next().unwrap(); let c = fin.next().unwrap(); let el = fin.next().unwrap();
                                                               let pm = fin.next().unwrap(); let fe_ = fin.next().unwrap(); (r, c, el, fe_, pm) };
    let _ = MCol { name: String::new(), data: MData::I64(vec![]), mask: None };
    checkpoint(env, "L1927", &[("tab_rsp['z']", Cp::F(&mcol_f(&tab_rsp, "z").unwrap_or_default())),
                               ("tab_fe['flux_Halpha_6562.85']", Cp::F(&mcol_f(&tab_fe_, "flux_Halpha_6562.85").unwrap_or_default())),
                               ("tab_PM['flux_Halpha_6562.85_pm']", Cp::F(&mcol_f(&tab_pm_, "flux_Halpha_6562.85_pm").unwrap_or_default()))])?;
    Ok(StageF { gas_map, gas_fit_widths, pek_map_bounds, hdu_gas_seeds, multicomp_masks, tab_rsp, tab_coeffs, tab_elines, tab_pm: tab_pm_, tab_fe: tab_fe_,
                output_model, last_fiber_model_header: last_header, gas_spectra_for_pek: gas_pek, sps, extra_capacity, mem_before_stack })
}

/// `hdu.columns[name].unit = unit` for a table HDU built from `t` (TUNITn cards after TFORMn).
fn set_units(h: &mut crate::pyfits::Header, t: &crate::strong_priority::MTable, units: &[(String, &str)]) -> Result<(), String> {
    for (name, unit) in units {
        let k = t.cols.iter().position(|c| c.name == *name).ok_or_else(|| format!("KeyError: '{name}'"))? + 1;
        h.set(&format!("TUNIT{k}"), Some(crate::pyfits::Value::Str(unit.to_string())), None, None,
              Some(crate::pyfits::Pos::Key(format!("TFORM{k}")))).map_err(fe)?;
    }
    Ok(())
}

/// dap.py 1690-1696: the `multicomp_*` attributes not yet in INFO appended to it
/// (`tab_vstack([Table(hdu_info.data), dap_info_table(rows)])`).
fn extend_info(a: &mut StageA) -> Result<(), String> {
    let strip = |s: &str| s.trim_end_matches([' ', '\0']).to_string();
    let mut all: Vec<(String, String, String)> = a.info_rows.iter().map(|(p, v, y)| (strip(p), strip(v), strip(y))).collect();
    let rows: Vec<(PyVal, PyVal)> = a.args.0.iter().filter(|(k, _)| k.starts_with("multicomp_") && !all.iter().any(|r| r.0 == **k))
        .map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
    all.extend(crate::pyyaml_dump::dap_info_table(&rows)?);
    a.info_hdu = crate::dap_core_params::info_hdu_from_rows(&all)?;
    a.info_rows = all;
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------
// Stage G: Halpha kinematic maps, RSS PEK fit and BEST selection (dap.py 1911-2075)
// ---------------------------------------------------------------------------------------------------------------

pub struct StageG {
    pub vel_map_ha: Vec<f64>,
    pub disp_map_ha: Vec<f64>,
    pub tab_pek: Option<crate::strong_priority::MTable>,
    /// dap.py 2040 `tab_PEK_B, tab_PEK_R, tab_PEK_I = split_fe_table(tab_PEK, ...)`: copies taken here, before
    /// Stage 1 updates `tab_PEK` in place; the DAP file writes these unless Step 3 refinement re-splits (dap.py 2231).
    pub tab_pek_split: Option<crate::strong_priority::MTable>,
    pub pek_model: Option<Vec<Vec<f64>>>,
    pub tab_fe: crate::dap_models::Tab,
    pub tab_pm: crate::dap_models::Tab,
    pub best_input_gas: Vec<Vec<f64>>,
    pub tab_best: crate::strong_priority::MTable,
}

fn refuse_masked(t: &crate::strong_priority::MTable, names: &[&str]) -> Result<(), String> {
    for n in names {
        if let Some(c) = t.get(n) {
            if c.mask.as_ref().is_some_and(|m| m.iter().any(|&x| x)) { return Err(format!("Unsupported: masked values in column {n}")); }
        }
    }
    Ok(())
}

/// `SN_Ha > args.SN_CUT` with the column dtypes (float32 columns divide and compare in float32 under NEP 50).
fn sn_mask(t: &crate::strong_priority::MTable, flux: &str, eflux: &str, cut: f64) -> Result<Vec<bool>, String> {
    use crate::strong_priority::MData;
    let (f, e) = (t.get(flux).ok_or_else(|| format!("KeyError: '{flux}'"))?, t.get(eflux).ok_or_else(|| format!("KeyError: '{eflux}'"))?);
    Ok(match (&f.data, &e.data) {
        (MData::F32(a), MData::F32(b)) => a.iter().zip(b).map(|(x, y)| x / y > cut as f32).collect(),
        _ => { let (a, b) = (mcol_f(t, flux)?, mcol_f(t, eflux)?); a.iter().zip(&b).map(|(x, y)| x / y > cut).collect() }
    })
}

pub fn stage_g(a: &StageA, d: &StageA2, b: &StageB, f: &mut StageF, env: &Env) -> Result<StageG, String> {
    let ns = &a.args;
    let (nw, nf) = (d.ncol, d.nrow);
    let wl = &d.wl;
    let lab = &b.label_strongest_line;
    let pm = &f.tab_pm;
    let (vc, dc, fc, ec) = (format!("vel_{lab}_pm"), format!("disp_{lab}_pm"), format!("flux_{lab}_pm"), format!("e_flux_{lab}_pm"));
    refuse_masked(pm, &[&vc, &dc, &fc, &ec])?;
    let vel_ha = mcol_f(pm, &vc)?;
    let disp_ha = mcol_f(pm, &dc)?;
    let sn_cut = py_float(ns.attr("SN_CUT")?)?;
    let ra = mcol_f(&d.tab_pt, "ra")?;
    let dec = mcol_f(&d.tab_pt, "dec")?;
    let sn = sn_mask(pm, &fc, &ec, sn_cut)?;
    let mask: Vec<bool> = (0..nf).map(|i| sn[i] && vel_ha[i].is_finite() && disp_ha[i].is_finite() && disp_ha[i] > 0.0 && ra[i].is_finite() && dec[i].is_finite()).collect();
    let nmask = mask.iter().filter(|&&m| m).count();
    let pick = |v: &[f64]| -> Vec<f64> { (0..nf).filter(|&i| mask[i]).map(|i| v[i]).collect() };
    let fallback = || crate::gas_velocity_map::interpolate_ha_kinematics(&ra, &dec, pm, sn_cut, lab);
    let (mut vmap, mut smap) = if nmask >= 4 {
        let (rx, ry) = (pick(&ra), pick(&dec));
        let r = crate::stellar_field::interp2d_scattered(&rx, &ry, &pick(&vel_ha), &ra, &dec, "spline", 0.0)
            .and_then(|v| crate::stellar_field::interp2d_scattered(&rx, &ry, &pick(&disp_ha), &ra, &dec, "spline", 0.0).map(|s| (v, s)));
        match r {
            Ok(x) => x,
            Err(e) if e.starts_with("ValueError") || e.starts_with("RuntimeError") => fallback()?,
            Err(e) => return Err(e),
        }
    } else if nmask > 0 { fallback()? } else { (vel_ha.clone(), disp_ha.clone()) };
    if vmap.iter().any(|x| !x.is_finite()) || smap.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        let (vf, sf) = fallback()?;
        for i in 0..nf {
            if !vmap[i].is_finite() { vmap[i] = vf[i]; }
            if !smap[i].is_finite() || smap[i] <= 0.0 { smap[i] = sf[i]; }
        }
    }
    if mem_enabled() {
        use crate::memory_diagnostics::{report, Obj, Seq};
        let om = if f.output_model.is_empty() { Seq::None } else {
            Seq::Array { first: f.output_model.len(), nbytes: f.output_model.iter().map(|p| p.iter().map(|r| 4 * r.len() as u64).sum::<u64>()).sum() }
        };
        let gp = match &f.gas_spectra_for_pek { None => Seq::None, Some(g) => Seq::Array { first: g.len(), nbytes: g.iter().map(|r| 8 * r.len() as u64).sum() } };
        report("after_rss_table_stack", &[("tab_rsp", Obj::Table(&f.tab_rsp)), ("tab_coeffs", Obj::Table(&f.tab_coeffs)), ("tab_elines", Obj::Table(&f.tab_elines)),
                                          ("tab_PM", Obj::Table(&f.tab_pm)), ("tab_fe", Obj::Table(&f.tab_fe))],
               &[("output_model", om), ("gas_spectra_for_pek", gp)], f.sps.mem_spectra().as_deref())?;
    }
    if f.output_model.is_empty() || f.output_model[0].len() != nf || f.output_model[0][0].len() != nw {
        return Err(format!("ValueError: MODEL shape inconsistent with MASK shape ({nf}, {nw})"));
    }
    for p in f.output_model.iter_mut() { for i in 0..nf { for k in 0..nw { if d.bad_pixels[i * nw + k] { p[i][k] = f32::NAN; } } } }
    if mem_enabled() {
        use crate::memory_diagnostics::{report, Obj, Seq};
        let gp = match &f.gas_spectra_for_pek { None => Seq::None, Some(g) => Seq::Array { first: g.len(), nbytes: g.iter().map(|r| 8 * r.len() as u64).sum() } };
        report("after_model_cube", &[("output_model", Obj::array(&[f.output_model.len(), nf, nw], "float32")),
                                     ("rss_flux", Obj::array(&[nf, nw], "float64")), ("rss_eflux", Obj::array(&[nf, nw], "float64"))],
               &[("gas_spectra_for_pek", gp)], None)?;
    }
    let rows = |v: &[f64]| -> Vec<Vec<f64>> { v.chunks(nw).map(|c| c.to_vec()).collect() };
    let eflux_rows = rows(&d.eflux);
    let lsf_rows: Vec<Vec<f64>> = d.lsf32.chunks(nw).map(|c| c.iter().map(|&x| x as f64).collect()).collect();
    let bad_rows: Vec<Vec<bool>> = d.bad_pixels.chunks(nw).map(|c| c.to_vec()).collect();
    let pek_start = std::time::Instant::now();
    let mut tab_pek = None;
    let mut tab_pek_split = None;
    let mut pek_model = None;
    let mut pek_cp: Vec<(&str, Vec<f64>)> = Vec::new();
    let mut tab_fe = crate::rss_adopt_fit::mtable_to_tab(&f.tab_fe);
    let mut tab_pm = crate::rss_adopt_fit::mtable_to_tab(&f.tab_pm);
    if ns.truthy_or("fit_PEK", true)? {
        let gas = f.gas_spectra_for_pek.take().ok_or("RuntimeError: gas spectra for PEK missing")?;
        let fixed = match ns.get("gas_map_fixed_velocity") { None => false, Some(v) => str_to_bool(v)? };
        let restart = match ns.get("pek_halpha_restart") { None => false, Some(v) => str_to_bool(v)? };
        let gm_v = f.gas_map.as_ref().map(|g| g.z_gas_interpolated.iter().map(|z| z * C_KMS).collect::<Vec<f64>>());
        let po = crate::pek_tools::PekOptions {
            lsf_spectrum: Some(lsf_rows.clone()), bad_pixel_mask: Some(bad_rows.clone()),
            fixed_velocity: if fixed { gm_v.clone() } else { None },
            map_velocity_bounds: f.pek_map_bounds.clone(),
            restart_velocity: if f.pek_map_bounds.is_some() && restart { gm_v.clone() } else { None },
            velocity_tolerance: opt_f(ns, "pek_velocity_tolerance")?, dispersion_tolerance: opt_f(ns, "pek_dispersion_tolerance")?,
            velocity_start: crate::pyyaml_dump::py_str(ns.attr("pek_velocity_start")?)?,
            np_weighted_halfwidth: py_float(ns.attr("pek_np_weighted_halfwidth")?)?,
            flux_lower_nsigma: opt_f(ns, "pek_flux_lower_nsigma")?, fit_padding: ns.float_or("pek_fit_padding", 20.0)?,
            max_cluster_span: ns.float_or("pek_max_cluster_span", 75.0)?, max_adjacent_distance: ns.float_or("pek_max_adjacent_distance", 25.0)?,
            verbose: crate::py_ns::truthy(ns.attr("verbose")?)?, fiber_workers: a.fiber_workers,
            sigma_max_kms: Some(list4(ns, "sigma")?[3].ok_or("IndexError: list index out of range")?.f()), sigma_gas: Some(py_float(ns.attr("sigma_gas")?)?),
            line_window_n_sigma: ns.float_or("line_group_window_n_sigma", 3.0)?, fit_validity_n_sigma: ns.float_or("best_degenerate_n_sigma", 2.0)?,
            reference_line: lab.clone(), ..crate::pek_tools::PekOptions::default()
        };
        let out = crate::pek_tools::fit_pek_rss(&gas, &eflux_rows, &vmap, &smap, &line_mtable(&d.tab_el, true), &f.tab_pm, &f.tab_fe, wl, &po)
            .map_err(pek_err)?;
        print_lines(&out.printed);
        let mut pek_tab = crate::rss_adopt_fit::mtable_to_tab(&out.result);
        crate::dap_models::add_emission_fit_quality(&mut pek_tab, wl, &gas, &out.model, &eflux_rows, Some(&bad_rows), "_pek").map_err(model_err)?;
        let mut pek_m = out.result.clone();
        merge_tab_into(&mut pek_m, &pek_tab);
        add_sigma_mtable_rows(&mut pek_m, wl, &lsf_rows, "_pek")?;
        tab_pek_split = Some(pek_m.clone());
        tab_pek = Some(pek_m);
        if env.checkpoint_dir.is_some() {
            let gflat: Vec<f64> = gas.iter().flatten().copied().collect();
            let mflat: Vec<f64> = out.model.iter().flatten().copied().collect();
            let tp = tab_pek.as_ref().unwrap();
            let col = |t: &crate::strong_priority::MTable, c: &str| mcol_f(t, c).unwrap_or_default();
            pek_cp = vec![
                ("np.asarray(gas_spectra_for_pek, dtype=float).ravel()", gflat),
                ("np.asarray(pek_model, dtype=float).ravel()", mflat),
                ("np.asarray(tab_PM['flux_Halpha_6562.85_pm'], dtype=float)", col(&f.tab_pm, "flux_Halpha_6562.85_pm")),
                ("np.asarray(tab_PM['vel_Halpha_6562.85_pm'], dtype=float)", col(&f.tab_pm, "vel_Halpha_6562.85_pm")),
                ("np.asarray(tab_fe['flux_Halpha_6562.85'], dtype=float)", col(&f.tab_fe, "flux_Halpha_6562.85")),
                ("np.asarray(tab_PEK['flux_Halpha_6562.85_pek'], dtype=float)", col(tp, "flux_Halpha_6562.85_pek")),
                ("np.asarray(tab_PEK['flux_HI_3686.83_pek'], dtype=float)", col(tp, "flux_HI_3686.83_pek")),
                ("np.asarray(tab_PEK['vel_HI_3686.83_pek'], dtype=float)", col(tp, "vel_HI_3686.83_pek")),
            ];
        }
        pek_model = Some(out.model);
    }
    crate::stage_timing::add("preliminary_PEK", pek_start);
    if mem_enabled() {
        use crate::memory_diagnostics::{report, Obj};
        let pm = match &pek_model { Some(m) => Obj::array(&[m.len(), nw], "float64"), None => Obj::Opaque };
        report("after_pek_input_release", &[("pek_model", pm)], &[], None)?;
    }
    add_sigma_tab_rows(&mut tab_fe, wl, &lsf_rows, "")?;
    add_sigma_tab_rows(&mut tab_pm, wl, &lsf_rows, "_pm")?;
    let best_start = std::time::Instant::now();
    let best_input_gas: Vec<Vec<f64>> = (0..nf).map(|i| (0..nw).map(|k| d.flux[i * nw + k] - f.output_model[1][i][k] as f64).collect()).collect();
    let tab_best = select_best(&d.tab_el, &mut tab_fe, &mut tab_pm, tab_pek.as_mut(), wl, &best_input_gas, &eflux_rows, &bad_rows, &d.el_clusters, ns)?;
    crate::stage_timing::add("preliminary_BEST", best_start);
    let mut cpv: Vec<(&str, Cp)> = vec![("vel_map_Ha_interp", Cp::F(&vmap)), ("disp_map_Ha_interp", Cp::F(&smap))];
    for (k, v) in &pek_cp { cpv.push((k, Cp::F(v))); }
    checkpoint(env, "L2045", &cpv)?;
    if env.checkpoint_dir.is_some() {
        let mut names: Vec<String> = Vec::new();
        let mut vals: Vec<Vec<f64>> = Vec::new();
        for (tn, t) in [("tab_PEK", tab_pek.as_ref()), ("tab_best", Some(&tab_best))] {
            let Some(t) = t else { continue };
            for c in &t.cols {
                if matches!(c.data, crate::strong_priority::MData::Str(_)) { continue; }
                if let Ok(v) = mcol_f(t, &c.name) { names.push(format!("np.ma.asarray({tn}['{}'], dtype=float).filled(np.nan)", c.name)); vals.push(v); }
            }
        }
        let gflat: Vec<f64> = best_input_gas.iter().flatten().copied().collect();
        let mut cpv: Vec<(&str, Cp)> = vec![("np.asarray(best_input_gas, dtype=float).ravel()", Cp::F(&gflat))];
        for (n, v) in names.iter().zip(&vals) { cpv.push((n.as_str(), Cp::F(v))); }
        checkpoint(env, "L2077", &cpv)?;
    }
    Ok(StageG { vel_map_ha: vmap, disp_map_ha: smap, tab_pek, tab_pek_split, pek_model, tab_fe, tab_pm, best_input_gas, tab_best })
}

fn add_sigma_tab_rows(t: &mut crate::dap_models::Tab, wl: &[f64], lsf: &[Vec<f64>], suffix: &str) -> Result<(), String> {
    let cols: Vec<Vec<f64>> = t.cols.iter().map(|c| c.as_float().unwrap_or_else(|| vec![f64::NAN; t.len])).collect();
    let new = crate::dap_models::add_gas_sigma_kms(&t.names, &cols, t.len, wl, lsf, suffix).map_err(model_err)?;
    for (name, v) in new {
        let col = crate::dap_models::TabCol::Num(v.iter().map(|&x| x as f64).collect(), None);
        match t.names.iter().position(|n| *n == name) { Some(k) => t.cols[k] = col, None => { t.names.push(name); t.cols.push(col); } }
    }
    Ok(())
}

pub(crate) fn add_sigma_mtable_rows(t: &mut crate::strong_priority::MTable, wl: &[f64], lsf: &[Vec<f64>], suffix: &str) -> Result<(), String> {
    let names: Vec<String> = t.cols.iter().map(|c| c.name.clone()).collect();
    let cols: Vec<Vec<f64>> = names.iter().map(|n| mcol_f(t, n).unwrap_or_else(|_| vec![f64::NAN; t.len])).collect();
    let new = crate::dap_models::add_gas_sigma_kms(&names, &cols, t.len, wl, lsf, suffix).map_err(model_err)?;
    for (name, v) in new { t.set_column(&name, crate::strong_priority::MData::F32(v)); }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------
// Stage H: Stage 1 two-component fit of the RSS, negative control and Step 3 (dap.py 2075-2268)
// ---------------------------------------------------------------------------------------------------------------

pub struct StageH {
    pub tab_fe: crate::strong_priority::MTable,
    pub tab_pm: crate::strong_priority::MTable,
    pub tab_pek: Option<crate::strong_priority::MTable>,
    pub tab_best: crate::strong_priority::MTable,
    pub second_tables: Vec<(String, crate::strong_priority::MTable)>,
    pub second_model: Option<Vec<Vec<f32>>>,
    pub rss_pilot_count: Option<i64>,
    pub step3_planes: Vec<(String, Vec<Vec<f32>>)>,
    pub step3_hdus: Vec<(crate::pyfits::Header, Vec<u8>)>,
    /// `step3_info` in insertion order.
    pub step3_info: Vec<(String, PyVal)>,
    pub mw: Option<(i64, String)>,
    pub stage_lsf: Vec<Vec<f64>>,
}

/// `step3.coordinates(pt)`: unit vectors (row-major (n, 3)).
pub fn step3_coordinates(ra: &[f64], dec: &[f64]) -> Vec<f64> {
    let k = std::f64::consts::PI / 180.0;
    ra.iter().zip(dec).flat_map(|(&r, &d)| { let (a, b) = (r * k, d * k); [a.cos() * b.cos(), a.sin() * b.cos(), b.sin()] }).collect()
}

/// `_cap_cloud_refinement(win, capped, primary, secondary, cloud_windows, mw_component)` (win row-major (n, 2)).
pub fn cap_cloud_refinement(win: &mut [f64], capped: &mut [bool], primary_v: &[f64], secondary_v: &[f64],
                            cloud_windows: Option<((f64, f64), (f64, f64))>, mw_component: Option<&[i64]>) -> Result<(), String> {
    let Some((cw, mw)) = cloud_windows else { return Ok(()) };
    let limits = [cw, mw];
    let comp = mw_component.ok_or("TypeError: 'NoneType' object is not iterable")?;
    for i in 0..primary_v.len() {
        let starts = [primary_v[i], secondary_v[i]];
        let mut any = false;
        for j in 0..2 {
            let a = starts[j] - limits[j].0;
            let b = limits[j].1 - starts[j];
            let room = if a.is_nan() || b.is_nan() { f64::NAN } else if a <= b { a } else { b };
            let available = room.is_finite() && room >= 0.0 && comp[i] == 2;
            if available && win[2 * i + j] > room { any = true; }
            if available { win[2 * i + j] = if win[2 * i + j].is_nan() { f64::NAN } else if win[2 * i + j] <= room { win[2 * i + j] } else { room }; }
        }
        capped[i] |= any;
    }
    Ok(())
}

fn ns_has(ns: &Ns, k: &str) -> bool { ns.get(k).is_some() }

fn info_append(a: &mut StageA, rows: &[(String, PyVal)]) -> Result<(), String> {
    let strip = |s: &str| s.trim_end_matches([' ', '\0']).to_string();
    let mut all: Vec<(String, String, String)> = a.info_rows.iter().map(|(p, v, y)| (strip(p), strip(v), strip(y))).collect();
    let vals: Vec<(PyVal, PyVal)> = rows.iter().map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
    all.extend(crate::pyyaml_dump::dap_info_table(&vals)?);
    a.info_hdu = crate::dap_core_params::info_hdu_from_rows(&all)?;
    a.info_rows = all;
    Ok(())
}

fn mcol_bool(t: &crate::strong_priority::MTable, name: &str) -> Result<Vec<bool>, String> {
    use crate::strong_priority::MData;
    Ok(match &t.get(name).ok_or_else(|| format!("KeyError: '{name}'"))?.data {
        MData::Bool(v) => v.clone(), MData::I64(v) => v.iter().map(|&x| x != 0).collect(),
        MData::F64(v) => v.iter().map(|&x| x != 0.0).collect(), MData::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
        MData::Str(_) => return Err(format!("Unsupported: text column {name} as bool")),
    })
}

pub(crate) fn best_model(t: &crate::strong_priority::MTable, wl: &[f64]) -> Result<Vec<Vec<f32>>, String> {
    let names: Vec<String> = t.cols.iter().map(|x| x.name.clone()).collect();
    let cols: Vec<Vec<f64>> = names.iter().map(|n| mcol_f(t, n).unwrap_or_else(|_| vec![f64::NAN; t.len])).collect();
    crate::dap_models::create_best_emission_model(wl, &names, &cols, t.len).map_err(model_err)
}

pub fn stage_h(a: &mut StageA, d: &mut StageA2, b: &StageB, f: &mut StageF, g: &mut StageG, env: &Env, run_seed: &mut crate::rng::RunSeed)
               -> Result<StageH, String> {
    use crate::strong_priority::{MCol, MData, MTable};
    let (nw, nf) = (d.ncol, d.nrow);
    let wl = d.wl.clone();
    let stage1 = a.secondary || a.strong_priority;
    let mut tab_fe = tab_to_mtable(&g.tab_fe);
    let mut tab_pm = tab_to_mtable(&g.tab_pm);
    let mut tab_pek = g.tab_pek.take();
    let mut tab_best = std::mem::replace(&mut g.tab_best, MTable { len: 0, cols: vec![] });
    let mut second_tables: Vec<(String, MTable)> = vec![];
    let mut second_model: Option<Vec<Vec<f32>>> = None;
    let mut rss_pilot_count = None;
    let mut mw = None;
    let stage_lsf: Vec<Vec<f64>> = (0..nf).map(|i| (0..nw).map(|k| { let v = d.lsf32[i * nw + k]; (if v.is_finite() && v > 0.0 { v } else { d.lsf_mean32[k] }) as f64 }).collect()).collect();
    let mut seeds = vec![];
    let mut primary_bounds = (0.0, 0.0);
    let mw_bounds = a.cloud_windows.map(|w| w.1);
    if stage1 {
        let ns = &a.args;
        seeds = match &f.gas_map { Some(gm) => gm.z_gas_interpolated.iter().map(|z| z * C_KMS).collect(), None => vec![redshift_at(ns, 0)? * C_KMS; nf] };
        let gas_prior = match ns.get("gas_prior_redshift") { None | Some(PyVal::None) => redshift_at(ns, 0)?, Some(v) => py_float(v)? };
        let prior_kms = gas_prior * C_KMS;
        let half = py_float(ns.attr("gas_map_velocity_half_range_kms")?)?;
        if !half.is_finite() || half <= 0.0 { return Err("ValueError: Stage 1 requires a positive finite gas-prior half-width".into()); }
        primary_bounds = (prior_kms - half, prior_kms + half);
        for s in seeds.iter_mut() { if !s.is_finite() { *s = prior_kms; } }
        a.args.set("primary_gas_prior_min_kms", PyVal::Float(primary_bounds.0));
        a.args.set("primary_gas_prior_max_kms", PyVal::Float(primary_bounds.1));
        let (vel, kinds, scores): (Vec<Vec<f64>>, Vec<Vec<bool>>, Vec<Vec<f64>>) = match &d.multicomp {
            Some(m) if f.multicomp_masks.is_some() => {
                let nc = m.components.len() / nf.max(1);
                ((0..nf).map(|i| m.components[i * nc..(i + 1) * nc].to_vec()).collect(), (0..nf).map(|i| m.kinds[i * nc..(i + 1) * nc].to_vec()).collect(),
                 (0..nf).map(|i| m.ranks[i * nc..(i + 1) * nc].to_vec()).collect())
            }
            _ => (vec![vec![f64::NAN; 3]; nf], vec![vec![false; 3]; nf], vec![vec![f64::NAN; 3]; nf]),
        };
        let ns = &a.args;
        let ra = run_two_args(ns)?;
        let crpix = d.hdr_flux.get("CRPIX1").and_then(|v| v.as_f64());
        let stellar: Vec<Vec<f64>> = f.output_model[1].iter().map(|r| r.iter().map(|&x| x as f64).collect()).collect();
        let eflux_rows: Vec<Vec<f64>> = d.eflux.chunks(nw).map(|c| c.to_vec()).collect();
        let bad_rows: Vec<Vec<bool>> = d.bad_pixels.chunks(nw).map(|c| c.to_vec()).collect();
        let mut pek = tab_pek.take().ok_or("Unsupported: Stage 1 without a PEK table (fit_PEK false)")?;
        if env.checkpoint_dir.is_some() {
            let lf: Vec<f64> = stage_lsf.iter().flatten().copied().collect();
            let st: Vec<f64> = stellar.iter().flatten().copied().collect();
            checkpoint(env, "L2179", &[("np.asarray(stage_lsf, dtype=float).ravel()", Cp::F(&lf)), ("np.asarray(seeds, dtype=float)", Cp::F(&seeds)),
                ("np.asarray(primary_bounds, dtype=float)", Cp::F(&[primary_bounds.0, primary_bounds.1])),
                ("np.asarray(output_model[1], dtype=float).ravel()", Cp::F(&st))])?;
        }
        if mem_enabled() {
            use crate::memory_diagnostics::{report, Obj};
            let a3 = |dt: &'static str| Obj::array(&[nf, nw], dt);
            let pm_obj = match &g.pek_model { Some(m) => Obj::array(&[m.len(), nw], "float64"), None => Obj::Opaque };
            report("before_component_loop", &[("rss_flux", a3("float64")), ("rss_eflux", a3("float64")), ("LSF_rss", a3("float32")),
                                              ("bad_pixels", a3("bool")), ("output_model", Obj::array(&[f.output_model.len(), nf, nw], "float32")),
                                              ("best_input_gas", Obj::array(&[g.best_input_gas.len(), nw], "float64")), ("pek_model", pm_obj),
                                              ("tab_rsp", Obj::Table(&f.tab_rsp)), ("tab_coeffs", Obj::Table(&f.tab_coeffs)),
                                              ("tab_fe", Obj::Table(&tab_fe)), ("tab_PM", Obj::Table(&tab_pm)), ("tab_PEK", Obj::Table(&pek)),
                                              ("tab_best", Obj::Table(&tab_best))], &[], None)?;
        }
        let mem_every = if mem_enabled() { Some(crate::memory_diagnostics::every(std::env::var("LVMDAP_MEM_EVERY").ok().as_deref())? as usize) } else { None };
        let component_start = std::time::Instant::now();
        crate::stage_timing::two_component_elapsed(true);
        let out = crate::pm_clusters::with_stellar_f32(true, || crate::two_component::run_two_component(
            &wl, &g.best_input_gas, &eflux_rows, &stage_lsf, &stellar, &bad_rows, &line_mtable(&d.tab_el, true), &line_mtable(&d.configured_strong_lines, true),
            &mut d.tab_pt, d.hdr.crval1, d.hdr.cdelt1, crpix, true, &ra, [&mut tab_fe, &mut tab_pm, &mut pek], &vel, &kinds, &scores, &seeds,
            &cluster_pairs(&d.el_clusters), primary_bounds, Some(&mut tab_best), mw_bounds, true, a.fiber_workers, mem_every, run_seed, &mut a.rng))?;
        print_lines(&out.printed);
        if mem_enabled() {
            use crate::memory_diagnostics::{report, Obj};
            let sm = match &out.model { Some(m) => Obj::array(&[m.len(), nw], "float32"), None => Obj::Opaque };
            let sb = match out.secondary.iter().find(|(n, _)| n == "BEST") { Some((_, t)) => Obj::Table(t), None => Obj::Opaque };
            report("after_component_loop", &[("output_model", Obj::array(&[f.output_model.len(), nf, nw], "float32")),
                                             ("best_input_gas", Obj::array(&[g.best_input_gas.len(), nw], "float64")), ("second_model", sm),
                                             ("tab_best", Obj::Table(&tab_best)), ("secondary_BEST", sb)], &[], None)?;
        }
        rss_pilot_count = Some(out.pilot_count);
        let changed = out.n_changed;
        crate::stage_timing::two_component_elapsed(false);
        println!("# Stage 1 BEST rows updated in place: {changed}");
        crate::stage_timing::add("component_loop_total", component_start);
        let fallback_n = mcol_bool(&d.tab_pt, "primary_seed_fallback")?.iter().filter(|&&x| x).count();
        a.args.set("primary_seed_fallback_n", PyVal::Int(fallback_n as i64));
        let output_start = std::time::Instant::now();
        if changed > 0 {
            for (t, suffix) in [(&mut tab_fe, ""), (&mut tab_pm, "_pm"), (&mut pek, "_pek")] {
                add_sigma_mtable_rows(t, &wl, &stage_lsf, suffix)?;
                let fitted = crate::strong_priority::rebuild_model(&wl, t, suffix).map_err(|e| format!("{e:?}"))?;
                match suffix {
                    "" => f.output_model[6] = fitted.iter().map(|r| r.iter().map(|&x| x as f32).collect()).collect(),
                    "_pm" => f.output_model[7] = fitted.iter().map(|r| r.iter().map(|&x| x as f32).collect()).collect(),
                    _ => g.pek_model = Some(fitted),
                }
            }
        }
        tab_pek = Some(pek);
        crate::stage_timing::add("model_and_BEST_assembly", output_start);
        a.args.set("blend_lines_n", PyVal::Int(out.totals.iter().sum()));
        a.args.set("blend_affected_lines", PyVal::Str(out.keys.iter().zip(&out.totals).filter(|(_, &n)| n != 0).map(|(k, _)| k.clone()).collect::<Vec<_>>().join(",")));
        second_tables = out.secondary;
        second_model = out.model;
        if a.secondary {
            println!("# Stage 1 negative control: scanning sign-reversed stellar-subtracted RSS");
            let negative_start = std::time::Instant::now();
            let ns = &a.args;
            let flat_gas: Vec<f64> = g.best_input_gas.iter().flatten().copied().collect();
            let flat_lsf: Vec<f64> = stage_lsf.iter().flatten().copied().collect();
            let strong: Vec<f64> = d.configured_strong_lines.iter().map(|r| r.wl as f64).collect();
            let mut so = crate::multicomp::Stdout(String::new());
            let (_, neg) = crate::multicomp::scan_before_continuum_negate(&wl, &flat_gas, &d.eflux, &d.bad_pixels, &flat_lsf, &strong, gas_prior * C_KMS,
                py_float(ns.attr("multicomp_scan_half_range_kms")?)?, py_float(ns.attr("multicomp_scan_sn_cut")?)?, a.cloud_windows, true, &mut so)?;
            print!("{}", so.0);
            let (mut count, mut ha_count) = (0i64, 0i64);
            for i in 0..nf {
                let cat: Vec<f64> = neg.components[i * 3..i * 3 + 3].iter().chain(&neg.halpha_only[i * 3..i * 3 + 3]).copied().collect();
                let sc: Vec<f64> = neg.scores[i * 3..i * 3 + 3].iter().copied().chain(neg.ha_scores[i * 3..i * 3 + 3].iter().map(|x| x * x)).collect();
                let active: Vec<usize> = (0..6).filter(|&k| cat[k].is_finite()).take(3).collect();
                let v: Vec<f64> = active.iter().map(|&k| cat[k]).collect();
                let kd: Vec<bool> = active.iter().map(|&k| k >= 3).collect();
                let s: Vec<f64> = active.iter().map(|&k| sc[k]).collect();
                let (negative, only) = match mw_bounds {
                    None => { let p = crate::component_pairs::pick_pair(&v, &kd, &s, seeds[i], &wl, &stage_lsf[i], primary_bounds)?; (p.1, p.2) }
                    Some(mb) => { let p = crate::component_pairs::pick_cloud_pair(&v, &kd, &s, seeds[i], &wl, &stage_lsf[i], primary_bounds, mb)?; (p.1, p.2) }
                };
                count += negative.is_finite() as i64;
                ha_count += (negative.is_finite() && only) as i64;
            }
            a.args.set("secondary_negative_input", PyVal::Str("observed_minus_stellar".into()));
            a.args.set("secondary_negative_count", PyVal::Int(count));
            a.args.set("secondary_negative_halpha_only_count", PyVal::Int(ha_count));
            crate::stage_timing::add("negative_control", negative_start);
            let n_det = mcol_bool(&d.tab_pt, "second")?.iter().filter(|&&x| x).count();
            a.args.set("secondary_n_detected", PyVal::Int(n_det as i64));
            let rule = match a.args.get("gas_prior_source") { None => "undetermined".to_string(), Some(v) => crate::pyyaml_dump::py_str(v)? };
            let nature = crate::two_component::mw_result(&rule);
            let col = "vel_Halpha_6562.85_best";
            let mut mw_v = vec![f64::NAN; nf];
            if nature == 1 && tab_best.get(col).is_some() { mw_v = mcol_f(&tab_best, col)?; }
            if nature == 2 {
                if let Some((_, sb)) = second_tables.iter().find(|(k, _)| k == "BEST") {
                    if sb.get(col).is_some() {
                        let ids = mcol_f(sb, "id_fib")?;
                        let v = mcol_f(sb, col)?;
                        for (k, &r) in ids.iter().enumerate() { mw_v[r as usize] = v[k]; }
                    }
                }
            }
            let outside = if nature != 0 {
                let hdr: Vec<(String, f64)> = d.hdr_0.cards.iter().filter_map(|c| c.value.as_f64().map(|x| (c.keyword.clone(), x))).collect();
                match crate::two_component::mw_lsr_outside(&mcol_f(&d.tab_pt, "ra")?, &mcol_f(&d.tab_pt, "dec")?, &hdr, &mw_v)? {
                    crate::two_component::MwLsr::NaN => PyVal::Float(f64::NAN), crate::two_component::MwLsr::Count(n) => PyVal::Int(n),
                }
            } else { PyVal::Float(f64::NAN) };
            a.args.set("mw_vlsr_outside_n", outside);
            mw = Some((nature, rule));
        }
        let keys_new = ["blend_lines_n", "blend_affected_lines", "secondary_negative_count", "secondary_negative_halpha_only_count",
                        "secondary_negative_input", "secondary_n_detected", "mw_vlsr_outside_n", "primary_seed_fallback_n",
                        "primary_gas_prior_min_kms", "primary_gas_prior_max_kms"];
        let rows: Vec<(String, PyVal)> = keys_new.iter().filter(|k| ns_has(&a.args, k)).map(|k| (k.to_string(), a.args.get(k).unwrap().clone())).collect();
        info_append(a, &rows)?;
    }
    // Step 3
    let mut step3_planes: Vec<(String, Vec<Vec<f32>>)> = vec![];
    let mut step3_hdus = vec![];
    let mut step3_info: Vec<(String, PyVal)> = vec![];
    let refine = match a.args.get("multicomp_refine") { None => false, Some(v) => str_to_bool(v)? };
    let forced_on = crate::py_ns::truthy(a.args.attr("multicomp_forced")?)?;
    if refine || forced_on {
        if !a.secondary || crate::pyyaml_dump::py_str(a.args.attr("multicomp_fit_mode")?)? != "sequential" {
            return Err("ValueError: Step 3 requires sequential two-component fitting".into());
        }
        if refine { return Err("Unsupported: multicomp_refine (Step 3 joint refinement) in lvm-dap-conf not yet wired".into()); }
        let step3_start = std::time::Instant::now();
        let defaults: Vec<(&str, PyVal)> = vec![
            ("multicomp_refine", PyVal::Bool(false)), ("multicomp_refine_dv", PyVal::Float(250.0)), ("multicomp_refine_vwin", PyVal::Str("auto".into())),
            ("multicomp_refine_vwin_q", PyVal::Float(99.0)), ("multicomp_refine_vwin_sn", PyVal::Float(10.0)), ("multicomp_forced", PyVal::None),
            ("multicomp_forced_anchor_sn", PyVal::Float(5.0)), ("multicomp_forced_anchor_dv", PyVal::Float(75.0)), ("multicomp_forced_radius", PyVal::Float(120.0)),
            ("multicomp_forced_k", PyVal::Int(6)), ("multicomp_forced_min_anchors", PyVal::Int(3)),
            ("oii_doublet_ratio", PyVal::Tuple(vec![PyVal::Float(0.35), PyVal::Float(1.50)])), ("sii_doublet_ratio", PyVal::Tuple(vec![PyVal::Float(0.44), PyVal::Float(1.45)])),
        ];
        let mut values: Vec<(String, PyVal)> = defaults.into_iter().map(|(k, dv)| (k.to_string(), a.args.get(k).cloned().unwrap_or(dv))).collect();
        for (k, v) in values.iter_mut() { if k == "multicomp_refine" || k == "multicomp_forced" { *v = PyVal::Bool(str_to_bool(v)?); } }
        for (k, v) in &values { a.args.set(k, v.clone()); }
        let ns = &a.args;
        let ra_ = mcol_f(&d.tab_pt, "ra")?;
        let dec_ = mcol_f(&d.tab_pt, "dec")?;
        let xyz = step3_coordinates(&ra_, &dec_);
        let sec = second_tables.iter().find(|(k, _)| k == "BEST").map(|(_, t)| t.clone());
        let rows: Vec<usize> = match &sec { Some(s) => mcol_f(s, "id_fib")?.iter().map(|&x| x as usize).collect(), None => vec![] };
        let prior_best = crate::step3_refine::spectrum_columns(Some(&tab_best), "_best", nf, &crate::step3_refine::Rows::All)?;
        let prior_sec = crate::step3_refine::spectrum_columns(sec.as_ref(), "_best", nf, &crate::step3_refine::Rows::Index(rows.clone()))?;
        let vwin = match ns.attr("multicomp_refine_vwin")? { PyVal::Str(s) if s == "auto" => None, v => Some(py_float(v)?) };
        let wa = crate::step3_refine::WindowArgs { vwin, vwin_sn: py_float(ns.attr("multicomp_refine_vwin_sn")?)?, vwin_q: py_float(ns.attr("multicomp_refine_vwin_q")?)? };
        let (mut win, mut capped, record) = crate::step3_refine::windows(&xyz, &prior_best, &prior_sec, wa)?;
        let mwcomp: Option<Vec<i64>> = if mw_bounds.is_some() { Some(mcol_f(&d.tab_pt, "MWCOMP")?.iter().map(|&x| x as i64).collect()) } else { None };
        cap_cloud_refinement(&mut win, &mut capped, &prior_best[0], &prior_sec[0], a.cloud_windows, mwcomp.as_deref())?;
        step3_info.extend(values.iter().cloned());
        for (j, k) in ["primary", "secondary"].iter().enumerate() {
            step3_info.push((format!("refine_{k}_pairs"), PyVal::Int(record.pairs[j])));
            step3_info.push((format!("refine_{k}_quantile_kms"), PyVal::NpFloat64(record.quantile_kms[j])));
            step3_info.push((format!("refine_{k}_adopted_kms"), if record.source[j] == "10 km/s" { PyVal::Float(record.adopted_kms[j]) } else { PyVal::NpFloat64(record.adopted_kms[j]) }));
            step3_info.push((format!("refine_{k}_window_source"), PyVal::Str(record.source[j].to_string())));
        }
        let _ = (&win, &capped);
        // forced fit
        let latest = best_model(&tab_best, &wl)?;
        let res: Vec<Vec<f64>> = (0..nf).map(|i| (0..nw).map(|k| g.best_input_gas[i][k] - latest[i][k] as f64).collect()).collect();
        let eflux_rows: Vec<Vec<f64>> = d.eflux.chunks(nw).map(|c| c.to_vec()).collect();
        let bad_rows: Vec<Vec<bool>> = d.bad_pixels.chunks(nw).map(|c| c.to_vec()).collect();
        let fa = crate::step3_refine::ForcedArgs {
            anchor_sn: py_float(ns.attr("multicomp_forced_anchor_sn")?)?, anchor_dv: py_float(ns.attr("multicomp_forced_anchor_dv")?)?,
            k: crate::py_ns::py_int(ns.attr("multicomp_forced_k")?)?, radius: py_float(ns.attr("multicomp_forced_radius")?)?,
            min_anchors: py_float(ns.attr("multicomp_forced_min_anchors")?)?,
            sky_file: std::path::PathBuf::from(crate::pyyaml_dump::py_str(ns.attr("emission_lines_file_sky")?)?),
        };
        let second = mcol_bool(&d.tab_pt, "second")?;
        let cat_ids: Vec<String> = d.tab_el.iter().map(|r| r.id.clone()).collect();
        let cat_wl: Vec<f64> = d.tab_el.iter().map(|r| r.wl as f64).collect();
        let (fo, peak_kib) = crate::fiber_parallel::sample_pss_during(mem_enabled(), ||
            crate::step3_refine::forced_fit(&wl, &res, &eflux_rows, &bad_rows, &stage_lsf, &second, &cat_ids, &cat_wl, &prior_best, &prior_sec, &xyz, &fa));
        let fo = fo?;
        if mem_enabled() && fo.loop_ran && a.fiber_workers != 1 && nf >= 2 {
            println!("# MEM forced_secondary: sampled parent + worker peak PSS={:.1} MiB", peak_kib as f64 / 1024.0);
        }
        for w in &fo.warnings { eprintln!("{w}"); }
        step3_info.push(("forced_err_scale".into(), if fo.err_scale.is_nan() { PyVal::Float(f64::NAN) } else { PyVal::NpFloat64(fo.err_scale) }));
        step3_info.push(("forced_null_n".into(), PyVal::Int(fo.null_n as i64)));
        step3_info.push(("forced_anchor_n".into(), PyVal::Int(fo.anchor_n)));
        use crate::fits_table::OutCol;
        let ids: Vec<String> = match &d.tab_pt.get("id").unwrap().data { MData::Str(v) => v.clone(), _ => unreachable!() };
        let mut fcols: Vec<(String, OutCol)> = vec![("id".into(), OutCol::Text(ids.clone(), None)), ("forced_status".into(), OutCol::I8(fo.status.clone())),
            ("forced_vel".into(), OutCol::F64(fo.vel.clone(), None)), ("forced_disp".into(), OutCol::F64(fo.disp.clone(), None)),
            ("forced_n_anchors".into(), OutCol::I64(fo.count.clone(), None))];
        let mut forced_m = MTable { len: nf, cols: vec![MCol { name: "id".into(), data: MData::Str(ids), mask: None },
            MCol { name: "forced_status".into(), data: MData::I64(fo.status.iter().map(|&x| x as i64).collect()), mask: None },
            MCol { name: "forced_vel".into(), data: MData::F64(fo.vel.clone()), mask: None },
            MCol { name: "forced_disp".into(), data: MData::F64(fo.disp.clone()), mask: None },
            MCol { name: "forced_n_anchors".into(), data: MData::I64(fo.count.clone()), mask: None }] };
        for (j, key) in fo.keys.iter().enumerate() {
            let fl: Vec<f64> = fo.flux.iter().map(|r| r[j]).collect();
            let er: Vec<f64> = fo.error.iter().map(|r| r[j]).collect();
            let px: Vec<i64> = fo.pixels.iter().map(|r| r[j]).collect();
            fcols.push((format!("flux_{key}_forced"), OutCol::F64(fl.clone(), None)));
            fcols.push((format!("e_flux_{key}_forced"), OutCol::F64(er.clone(), None)));
            fcols.push((format!("npix_{key}_forced"), OutCol::I64(px.clone(), None)));
            forced_m.cols.push(MCol { name: format!("flux_{key}_forced"), data: MData::F64(fl), mask: None });
            forced_m.cols.push(MCol { name: format!("e_flux_{key}_forced"), data: MData::F64(er), mask: None });
            forced_m.cols.push(MCol { name: format!("npix_{key}_forced"), data: MData::I64(px), mask: None });
        }
        d.tab_pt.set_column("forced_status", MData::I64(fo.status.iter().map(|&x| x as i64).collect()));
        step3_hdus.push(crate::step3_refine::status_hdu(&fcols, "FORCED_SEC", &[])?);
        if let Some(cb) = crate::production_products::combined_secondary_best(sec.as_ref(), &forced_m, &d.tab_pt)? {
            match second_tables.iter_mut().find(|(k, _)| k == "BEST") { Some(e) => e.1 = cb, None => second_tables.push(("BEST".into(), cb)) }
        }
        step3_planes.push(("gas_model_forced".into(), fo.model.clone()));
        // INFO: prior rows not in step3_info, then step3_info rows
        let strip = |s: &str| s.trim_end_matches([' ', '\0']).to_string();
        let mut all: Vec<(String, String, String)> = a.info_rows.iter().map(|(p, v, y)| (strip(p), strip(v), strip(y)))
            .filter(|r| !step3_info.iter().any(|(k, _)| *k == r.0)).collect();
        let vals: Vec<(PyVal, PyVal)> = step3_info.iter().map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
        all.extend(crate::pyyaml_dump::dap_info_table(&vals)?);
        a.info_hdu = crate::dap_core_params::info_hdu_from_rows(&all)?;
        a.info_rows = all;
        if mem_enabled() {
            use crate::memory_diagnostics::{report, Obj};
            let sm = match &second_model { Some(m) => Obj::array(&[m.len(), nw], "float32"), None => Obj::Opaque };
            let sb = match &sec { Some(t) => Obj::Table(t), None => Obj::Opaque };
            report("after_step3", &[("output_model", Obj::array(&[f.output_model.len(), nf, nw], "float32")),
                                    ("best_input_gas", Obj::array(&[g.best_input_gas.len(), nw], "float64")), ("second_model", sm),
                                    ("tab_best", Obj::Table(&tab_best)), ("secondary_BEST", sb)], &[], None)?;
        }
        crate::stage_timing::set("step3_total", step3_start);
    }
    if a.secondary {
        let det = mcol_bool(&d.tab_pt, "second")?;
        let ndet = det.iter().filter(|&&x| x).count();
        let forced_only = match d.tab_pt.get("forced_status") {
            Some(_) => { let fs = mcol_f(&d.tab_pt, "forced_status")?; (0..nf).filter(|&i| !det[i] && (fs[i] == 2.0 || fs[i] == 3.0)).count() }
            None => 0,
        };
        println!("# Secondary fits: {ndet} detected, {forced_only} forced-only, out of {nf} fibers");
    }
    checkpoint(env, "L2268", &[("args", Cp::Ns(&a.args))])?;
    Ok(StageH { tab_fe, tab_pm, tab_pek, tab_best, second_tables, second_model, rss_pilot_count, step3_planes, step3_hdus, step3_info, mw, stage_lsf })
}

// ---------------------------------------------------------------------------------------------------------------
// append_gaia (dap.py 1231-1279), called after the RSS fits with output_model[1]
// ---------------------------------------------------------------------------------------------------------------

pub struct GaiaOut {
    /// `gaia_flags` in order (int8 flags, then gaia_frac).
    pub flags_i8: Vec<(String, Vec<i8>)>,
    pub gaia_frac: Vec<f64>,
    pub hdus: Vec<(crate::pyfits::Header, Vec<u8>)>,
    pub metadata: Vec<(String, String, String)>,
    pub info: Vec<(String, PyVal)>,
}

fn info_pyval(v: &crate::gaia_live::InfoVal) -> PyVal {
    use crate::gaia_live::InfoVal;
    match v { InfoVal::Str(s) => PyVal::Str(s.clone()), InfoVal::Bool(b) => PyVal::Bool(*b), InfoVal::Int(i) => PyVal::Int(*i), InfoVal::Float(f) => PyVal::Float(*f) }
}

/// `BinTableHDU(vstack([Table(old.data), rows]), header=old.header.copy(), name='INFO')`: the structural cards of
/// the rebuilt table replace the old ones in place; the other cards of the old header (REPLAY) are kept.
fn info_with_old_header(rows: &[(String, String, String)], old: &crate::pyfits::Header) -> Result<(crate::pyfits::Header, Vec<u8>), String> {
    let (fresh, data) = crate::dap_core_params::info_hdu_from_rows(rows)?;
    Ok((table_header_from_old(old, &fresh)?, data))
}

/// astropy `BinTableHDU(data, header=old)` (also `hdu.copy()`): the old header keeps its other cards in order, the
/// structural values are updated in place, the old column keywords are removed and the new ones appended at the end.
fn table_header_from_old(old: &crate::pyfits::Header, fresh: &crate::pyfits::Header) -> Result<crate::pyfits::Header, String> {
    const COL: [&str; 15] = ["TTYPE", "TFORM", "TUNIT", "TNULL", "TSCAL", "TZERO", "TDISP", "TBCOL", "TDIM", "TCTYP", "TCUNI", "TCRPX", "TCRVL", "TCDLT", "TRPOS"];
    let is_col = |k: &str| COL.iter().any(|p| k.strip_prefix(p).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())));
    let mut h = old.clone();
    h.cards.retain(|c| !is_col(&c.keyword));
    for key in ["NAXIS1", "NAXIS2", "PCOUNT", "GCOUNT", "TFIELDS"] {
        if let Some(v) = fresh.get(key) { h.setitem(key, v.clone()).map_err(fe)?; }
    }
    for c in fresh.cards.iter().filter(|c| is_col(&c.keyword)) { h.cards.push(c.clone()); }
    Ok(h)
}

#[allow(clippy::too_many_arguments)]
pub fn append_gaia(a: &mut StageA, d: &StageA2, dd: &mut StageD, stellar: Option<&[Vec<f32>]>, hdr_0: &mut crate::pyfits::Header, env: &Env)
                   -> Result<GaiaOut, String> {
    use crate::gaia_stars::MCol as G;
    use crate::strong_priority::MData;
    let ns = &a.args;
    for (k, v) in a.gaia_options.iter_mut() { if k == "gaia_refresh" || k == "gaia_offline" { *v = PyVal::Bool(str_to_bool(v)?); } }
    let opt = |k: &str| a.gaia_options.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).ok_or_else(|| format!("KeyError: '{k}'"));
    let acq = crate::gaia_live::AcquireArgs {
        gaia_star_gmax: py_float(&opt("gaia_star_gmax")?)?, gaia_star_nmax: crate::py_ns::py_int(&opt("gaia_star_nmax")?)?,
        gaia_radius: py_float(&opt("gaia_radius")?)?, gaia_refresh: crate::py_ns::truthy(&opt("gaia_refresh")?)?,
        gaia_offline: crate::py_ns::truthy(&opt("gaia_offline")?)?, gaia_cache_dir: opt("gaia_cache_dir")?,
        gaia_tap_url: crate::pyyaml_dump::py_str(&opt("gaia_tap_url")?)?, gaia_timeout: py_float(&opt("gaia_timeout")?)?,
    };
    let footprint = match opt("gaia_footprint")? { PyVal::None => None, PyVal::Str(s) if s.is_empty() => None, v => Some(crate::pyyaml_dump::py_str(&v)?) };
    let lvm_file = crate::pyyaml_dump::py_str(ns.attr("lvm_file")?)?;
    let aa = crate::gaia_live::AnnotateArgs { gaia: &acq, lvm_file: lvm_file.clone(), gaia_footprint: footprint,
        gaia_star_seeing_arcsec: py_float(&opt("gaia_star_seeing_arcsec")?)?, gaia_frac_dominated: py_float(&opt("gaia_frac_dominated")?)? };
    let pick = |k: &str| -> Result<G, String> {
        Ok(match &d.tab_pt.get(k).ok_or_else(|| format!("KeyError: '{k}'"))?.data {
            MData::Str(v) => { let w = v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1); G::U(v.clone(), w) }
            MData::I64(v) => G::I64(v.clone()), MData::F64(v) => G::F64(v.clone()), MData::F32(v) => G::F64(v.iter().map(|&x| x as f64).collect()),
            MData::Bool(v) => G::Bool(v.clone()),
        })
    };
    let pt: Vec<(String, G)> = d.tab_pt.cols.iter().map(|c| Ok((c.name.clone(), pick(&c.name)?))).collect::<Result<_, String>>()?;
    let st32: Option<Vec<f32>> = stellar.map(|s| s.iter().flatten().copied().collect());
    let rsp_file = crate::pyyaml_dump::py_str(ns.attr("rsp_file")?)?;
    let etc = std::path::Path::new(&env.source_root).join("lvmdap/etc");
    let home = std::env::var("HOME").ok();
    let t0 = std::time::Instant::now();
    let mut pc = || t0.elapsed().as_secs_f64();
    let code_version = format!("{DAP_VERSION}+{}", a.dap_sha);
    let ann = crate::gaia_live::annotate_typed(&aa, &pt, &d.wl, &d.flux, &d.eflux, &d.bad_pixels, a.flux_scaling, &code_version, None, st32.as_deref(),
                                               &rsp_file, &etc, home.as_deref(), None, &mut pc)?;
    for w in &ann.warnings { eprintln!("UserWarning: {w}"); }
    let info: Vec<(String, PyVal)> = ann.info.iter().map(|(k, v)| (k.clone(), info_pyval(v))).collect();
    let mut meta_in: Vec<(PyVal, PyVal)> = a.gaia_options.iter().filter(|(k, _)| k != "gaia_refresh" && k != "gaia_offline")
        .map(|(k, v)| (PyVal::Str(k.clone()), v.clone())).collect();
    for (k, v) in &info {
        match meta_in.iter_mut().find(|(x, _)| matches!(x, PyVal::Str(s) if s == k)) { Some(e) => e.1 = v.clone(), None => meta_in.push((PyVal::Str(k.clone()), v.clone())) }
    }
    for (k, v) in [("gaia_foreground", PyVal::Bool(a.gaia_enabled)), ("gaia_refresh", opt("gaia_refresh")?), ("gaia_offline", opt("gaia_offline")?)] {
        match meta_in.iter_mut().find(|(x, _)| matches!(x, PyVal::Str(s) if s == k)) { Some(e) => e.1 = v, None => meta_in.push((PyVal::Str(k.into()), v)) }
    }
    let metadata = crate::pyyaml_dump::dap_info_table(&meta_in)?;
    crate::gaia_live::write_header(hdr_0, &info)?;
    crate::gaia_live::write_header(&mut dd.hdu_m_dap[0].0, &info)?;
    // hdu_m_dap['INFO'] rebuilt with the metadata rows, header copied
    let k = dd.hdu_m_dap.iter().position(|(h, _)| matches!(h.get("EXTNAME"), Some(crate::pyfits::Value::Str(s)) if s.trim_end() == "INFO"))
        .ok_or("KeyError: \"Extension 'INFO' not found.\"")?;
    let strip = |s: &str| s.trim_end_matches([' ', '\0']).to_string();
    let mut rows: Vec<(String, String, String)> = dd.m_info_rows.iter().map(|(p, v, y)| (strip(p), strip(v), strip(y))).collect();
    rows.extend(metadata.iter().cloned());
    dd.hdu_m_dap[k] = info_with_old_header(&rows, &dd.hdu_m_dap[k].0)?;
    dd.m_info_rows = rows;
    use crate::fits_table::OutCol;
    let ids = match &d.tab_pt.get("id").unwrap().data { MData::Str(v) => v.clone(), _ => unreachable!() };
    let fib = match &d.tab_pt.get("fiberid").ok_or("KeyError: 'fiberid'")?.data { MData::I64(v) => v.clone(), _ => return Err("Unsupported: non-int fiberid".into()) };
    let mut gcols: Vec<(String, OutCol)> = vec![("id".into(), OutCol::Text(ids, None)), ("fiberid".into(), OutCol::I64(fib, None))];
    for (k, v) in &ann.flags_i8 { gcols.push((k.clone(), OutCol::I8(v.clone()))); }
    gcols.push(("gaia_frac".into(), OutCol::F64(ann.gaia_frac.clone(), None)));
    dd.hdu_m_dap.push(crate::gaia_live::status_table(&gcols, "GAIA_PT")?);
    dd.hdu_m_dap.extend(ann.hdus.iter().cloned());
    let profile = crate::pyyaml_dump::py_str(ns.attr("output_profile")?)?;
    write_dap_tables(&crate::production_products::dap_product_hdus(&dd.hdu_m_dap, &profile)?, &dd.out_file_m_dap,
                     crate::py_ns::py_int(ns.attr("output_float_precision")?)?, env.now)?;
    Ok(GaiaOut { flags_i8: ann.flags_i8, gaia_frac: ann.gaia_frac, hdus: ann.hdus, metadata, info })
}

// ---------------------------------------------------------------------------------------------------------------
// Stage I: BEST corrections, header, averages and the DAP file (dap.py 2268-2489)
// ---------------------------------------------------------------------------------------------------------------

pub struct StageI {
    pub hdr_0: crate::pyfits::Header,
    pub hdu_hdr_0: crate::pyfits::Header,
    pub gas_model_best: Vec<Vec<f32>>,
    pub tab_avg_param_stats: (crate::pyfits::Header, Vec<u8>),
    pub n_avg_pt: usize,
    /// `secondary_accepted` of the averaged MODEL: a `second == 1` fibre among the averaged PT rows.
    pub avg_secondary_accepted: bool,
}

fn stat_rows_hdu(rows: &[crate::dap_models::StatRow]) -> Result<(crate::pyfits::Header, Vec<u8>), String> {
    use crate::fits_table::OutCol;
    let cut = |s: &str, n: usize| s.chars().take(n).collect::<String>().trim_end_matches('\0').to_string();
    let cols: Vec<(String, OutCol)> = vec![
        ("source".into(), OutCol::TextW(rows.iter().map(|r| cut(&r.0, 16)).collect(), 16)),
        ("parameter".into(), OutCol::TextW(rows.iter().map(|r| cut(&r.1, 160)).collect(), 160)),
        ("N_fibers".into(), OutCol::I64(rows.iter().map(|r| r.2).collect(), None)),
        ("N_error".into(), OutCol::I64(rows.iter().map(|r| r.3).collect(), None)),
        ("mean".into(), OutCol::F64(rows.iter().map(|r| r.4).collect(), None)),
        ("std".into(), OutCol::F64(rows.iter().map(|r| r.5).collect(), None)),
        ("error".into(), OutCol::F64(rows.iter().map(|r| r.6).collect(), None)),
    ];
    let mut h = crate::fits_table::bintable_hdu(&cols, Some("AVG_PARAM_STATS")).map_err(fe)?;
    h.0.set("COMMENT", Some(crate::pyfits::Value::Str("Fiber mean, sample std and combined mean error per measured parameter".into())), None, None, None).map_err(fe)?;
    Ok(h)
}

/// The PT/flag columns written as int8 (`np.int8` in Python) for `status_table`.
fn pt_out_cols(t: &crate::strong_priority::MTable) -> Vec<(String, crate::fits_table::OutCol)> {
    use crate::fits_table::OutCol;
    out_cols(t).into_iter().map(|(n, c)| match (n.as_str(), c) {
        ("forced_status" | "refined", OutCol::I64(v, None)) => (n, OutCol::I8(v.iter().map(|&x| x as i8).collect())),
        // magellanic_star_cleaning: pt['gaia_clean_warning'] = warning.astype(np.int16)
        ("gaia_clean_warning", OutCol::I64(v, None)) => (n, OutCol::I16(v.iter().map(|&x| x as i16).collect(), None)),
        (_, c) => (n, c),
    }).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn stage_i(a: &mut StageA, d: &StageA2, dd: &StageD, f: &StageF, g: &mut StageG, h: &mut StageH, gaia: Option<&GaiaOut>,
               mut hdr_0: crate::pyfits::Header, env: &Env, run_seed_unused: ()) -> Result<StageI, String> {
    use crate::pyfits::Value;
    use crate::strong_priority::{MCol, MData};
    let _ = run_seed_unused;
    let ns = &a.args;
    let (nw, nf) = (d.ncol, d.nrow);
    let wl = &d.wl;
    let profile = crate::pyyaml_dump::py_str(ns.attr("output_profile")?)?;
    if profile != "compact" { return Err(format!("Unsupported: output_profile '{profile}' for the RSS products of lvm-dap-conf (only compact is wired)")); }
    if ns.truthy_or("in_cube", false)? { return Err("Unsupported: in_cube parameter cubes".into()); }
    // correct_degenerate_best_groups
    let anchor0: Vec<f64> = if h.tab_best.get("vel_Halpha_6562.85_best").is_some() {
        let c = h.tab_best.get("vel_Halpha_6562.85_best").unwrap();
        let v = mcol_f(&h.tab_best, "vel_Halpha_6562.85_best")?;
        match &c.mask { Some(m) => v.iter().zip(m).map(|(&x, &mk)| if mk { f64::NAN } else { x }).collect(), None => v }
    } else { vec![f64::NAN; h.tab_best.len] };
    let prior = match ns.get("gas_prior_redshift") { None | Some(PyVal::None) => redshift_at(ns, 0)?, Some(v) => py_float(v)? } * C_KMS;
    let anchor: Vec<f64> = anchor0.iter().map(|&x| if x.is_finite() { x } else { prior }).collect();
    let ids: Vec<String> = d.tab_el.iter().map(|r| r.id.clone()).collect();
    let el_wl: Vec<f64> = d.tab_el.iter().map(|r| r.wl as f64).collect();
    let keys = crate::strong_priority::line_keys(&ids, &el_wl);
    let eflux_rows: Vec<Vec<f64>> = d.eflux.chunks(nw).map(|c| c.to_vec()).collect();
    let bad_rows: Vec<Vec<bool>> = d.bad_pixels.chunks(nw).map(|c| c.to_vec()).collect();
    let mut best_tab = crate::rss_adopt_fit::mtable_to_tab(&h.tab_best);
    let sig3 = list4(ns, "sigma")?[3].ok_or("IndexError: list index out of range")?.f();
    let n_deg = crate::gas_width_degen::correct_degenerate_best_groups(&mut best_tab, &keys, wl, &g.best_input_gas, &eflux_rows, &bad_rows, &h.stage_lsf, &anchor,
        (sig3, Some(py_float(ns.attr("sigma_gas")?)?)), ns.float_or("line_group_n_resolution", 3.0)?, ns.float_or("line_group_window_n_sigma", 3.0)?,
        ns.float_or("best_degenerate_n_sigma", 2.0)?, ns.float_or("best_degenerate_min_visible", 0.1)?)?;
    write_back_floats(&mut h.tab_best, &best_tab);
    println!("# BEST degenerate blend groups replaced by aperture flux: {n_deg}");
    let gas_model_best = best_model(&h.tab_best, wl)?;
    let methods: Vec<Vec<String>> = h.tab_best.cols.iter().filter(|x| x.name.starts_with("best_method_") && x.name.ends_with("_best"))
        .map(|x| match &x.data { MData::Str(v) => v.clone(), _ => vec![String::new(); nf] }).collect();
    let (chi, rms) = crate::dap_models::add_best_global_quality(&methods, nf, &g.best_input_gas, &gas_model_best, &eflux_rows, &bad_rows).map_err(model_err)?;
    h.tab_best.set_column("X_sq_BEST", MData::F64(chi));
    h.tab_best.set_column("RMS_BEST", MData::F64(rms));
    let best_bands = split_bands(&h.tab_best)?;
    let count = |m: &str| -> usize { h.tab_best.cols.iter().filter(|c| c.name.starts_with("best_method_"))
        .map(|c| match &c.data { MData::Str(v) => v.iter().filter(|s| *s == m).count(), _ => 0 }).sum() };
    println!("# BEST selected lines per method: NP={}, PM={}, PEK={}", count("NP"), count("PM"), count("PEK"));
    crate::pek_tools::add_weighted_np_velocities(&mut h.tab_fe, &ids, &el_wl, &line_mtable(&d.tab_el, true),
        py_float(ns.attr("pek_max_cluster_span")?)?, py_float(ns.attr("pek_max_adjacent_distance")?)?).map_err(pek_err)?;
    let fe_bands = split_bands(&h.tab_fe)?;
    let pm_bands = split_bands(&h.tab_pm)?;
    // the Stage G split (dap.py 2040); Step 3 refinement, which re-splits, is refused in stage H
    let pek_bands = match &g.tab_pek_split { Some(t) => Some(split_bands(t)?), None => None };
    // hdr_0: gaia info (append_gaia) and Step 3 cards were written before this point
    if let Some(v) = ns.get("pek_flux_lower_nsigma").filter(|v| !matches!(v, PyVal::None)) {
        hdr_0.set_hierarch("pek_flux_lower_nsigma", header_value(v)?, None).map_err(fe)?;
        hdr_0.setitem("PEKFSIG", header_value(ns.attr("pek_flux_sigma_definition")?)?).map_err(fe)?;
    }
    hdr_0.set("SPLITBR", Some(Value::Float(crate::dap_models::FIT_QUALITY_W_BR)), Some("B/R table wavelength boundary [A]"), None, None).map_err(fe)?;
    hdr_0.set("SPLITRI", Some(Value::Float(crate::dap_models::FIT_QUALITY_W_RI)), Some("R/I table wavelength boundary [A]"), None, None).map_err(fe)?;
    hdr_0.set("RETPART", Some(header_value(ns.attr("retain_partial")?)?), Some("BEST allows partial groups"), None, None).map_err(fe)?;
    hdr_0.setitem("DAP_SHA", Value::Str(a.dap_sha.clone())).map_err(fe)?;
    if let Some(note) = ns.get("pointing_note").filter(|v| crate::py_ns::truthy(v).unwrap_or(false)) {
        let s: String = crate::pyyaml_dump::py_str(note)?.chars().take(68).collect();
        hdr_0.set("PNTNOTE", Some(Value::Str(s)), Some("Pointing classification note"), None, None).map_err(fe)?;
    }
    hdr_0.setitem("dap_ver", Value::Str(DAP_VERSION.into())).map_err(fe)?;
    hdr_0.setitem("dap_date", Value::Str(DAP_DATE.into())).map_err(fe)?;
    if let Some((mw, rule)) = &h.mw {
        hdr_0.setitem("MWRESULT", Value::Int(*mw)).map_err(fe)?;
        hdr_0.setitem("MWRULE", Value::Str(rule.clone())).map_err(fe)?;
    }
    let configured = header_value(&ns.get_or("do_pilot_fit", PyVal::Bool(false)))?;
    crate::dap_cli::stamp_pilot_header(&mut hdr_0, &configured, h.rss_pilot_count.map(Value::Int).as_ref()).map_err(fe)?;
    let hdu_hdr_0 = primary_hdu_header(&hdr_0)?;
    // averages: with gaia_star_cleaning the cleaned fibres are left out (dap.py 2328-2337,
    // `table[np.isin(table['id'], ids)]` for every table)
    let t = crate::rss_adopt_fit::mtable_to_tab;
    let keep_ids: Option<std::collections::HashSet<String>> = match &d.cleaned {
        Some(c) if c.iter().any(|&x| x) => {
            let ids = match &d.tab_pt.get("id").ok_or("KeyError: 'id'")?.data { MData::Str(v) => v.clone(), _ => return Err("Unsupported: non-text PT id".into()) };
            Some((0..nf).filter(|&i| !c[i]).map(|i| ids[i].clone()).collect())
        }
        _ => None,
    };
    let sel = |m: &crate::strong_priority::MTable| -> Result<crate::strong_priority::MTable, String> {
        let Some(keep) = &keep_ids else { return Ok(m.clone()) };
        let ids = match &m.get("id").ok_or("KeyError: 'id'")?.data { MData::Str(v) => v.clone(), _ => return Err("Unsupported: non-text table id".into()) };
        let rows: Vec<usize> = (0..m.len).filter(|&i| keep.contains(&ids[i])).collect();
        Ok(take_rows(m, &rows))
    };
    let avg_pt = sel(&d.tab_pt)?;
    let tables: Vec<(String, Option<crate::dap_models::Tab>)> = vec![
        ("PT".into(), Some(t(&avg_pt))), ("RSP".into(), Some(t(&sel(&f.tab_rsp)?))), ("COEFFS".into(), Some(t(&sel(&f.tab_coeffs)?))),
        ("NP".into(), Some(t(&sel(&h.tab_fe)?))), ("PM".into(), Some(t(&sel(&h.tab_pm)?))),
        ("PEK".into(), match &h.tab_pek { Some(x) => Some(t(&sel(x)?)), None => None }), ("BEST".into(), Some(t(&sel(&h.tab_best)?)))];
    let (expnum, warn) = crate::dap_models::get_input_expnum([Some(&hdr_0), Some(&d.hdr_flux)], &t(&d.tab_pt)); // hdr_flux_org differs only in NAXIS2
    if let Some(w) = warn { eprintln!("{w}"); }
    let ra = mcol_f(&avg_pt, "ra")?;
    let dec = mcol_f(&avg_pt, "dec")?;
    let mut rows = crate::dap_models::build_average_measurement_statistics_table(&ra, &dec, avg_pt.len, &tables, Some(expnum)).map_err(model_err)?;
    let qual: Vec<(String, Option<crate::dap_models::Tab>)> = tables.iter().filter(|(k, _)| ["NP", "PM", "PEK", "BEST"].contains(&k.as_str())).cloned().collect();
    rows.extend(crate::dap_models::add_average_xsq_statistics(&qual));
    let hdu_avg = stat_rows_hdu(&rows)?;
    // REPLAY on INFO
    let (mut ih, idata) = a.info_hdu.clone();
    ih.setitem("REPLAY", Value::Str(a.replay_header.clone())).map_err(fe)?;
    a.info_hdu = (ih, idata);
    let write_start = std::time::Instant::now();
    // PT
    let mut hdu_pt = if let Some(gx) = gaia {
        let mut cols = pt_out_cols(&d.tab_pt);
        for (k, v) in &gx.flags_i8 {
            let c = crate::fits_table::OutCol::I8(v.clone());
            match cols.iter_mut().find(|(n, _)| n == k) { Some(e) => e.1 = c, None => cols.push((k.clone(), c)) }
        }
        let c = crate::fits_table::OutCol::F64(gx.gaia_frac.clone(), None);
        match cols.iter_mut().find(|(n, _)| n == "gaia_frac") { Some(e) => e.1 = c, None => cols.push(("gaia_frac".into(), c)) }
        crate::gaia_live::status_table(&cols, "PT")?
    } else if !h.step3_info.is_empty() {
        crate::step3_refine::status_hdu(&pt_out_cols(&d.tab_pt), "PT", &[])?
    } else { crate::fits_table::bintable_hdu(&out_cols(&d.tab_pt), Some("PT")).map_err(fe)? };
    if let Some((mw, rule)) = &h.mw {
        hdu_pt.0.setitem("MWRESULT", Value::Int(*mw)).map_err(fe)?;
        hdu_pt.0.setitem("MWRULE", Value::Str(rule.clone())).map_err(fe)?;
    }
    let bin = |t: &crate::strong_priority::MTable, name: &str| crate::fits_table::bintable_hdu(&out_cols(t), Some(name)).map_err(fe);
    let rsp_hdu = bin(&f.tab_rsp, "RSP")?;
    let coeffs_hdu = bin(&f.tab_coeffs, "COEFFS")?;
    let badpix_img = crate::pyfits::Image { shape: vec![nf, nw], pixels: crate::pyfits::Pixels::U8(d.bad_pixels.iter().map(|&b| b as u8).collect()) };
    let mut badpix = (crate::production_products::new_hdu_header(false, None, &badpix_img, Some("BADPIX"))?, crate::production_products::image_bytes(&badpix_img));
    badpix.0.set("COMMENT", Some(Value::Str("Effective bad-pixel mask; 1=excluded/filled".into())), None, None, None).map_err(fe)?;
    let mut hdus: Vec<(crate::pyfits::Header, Vec<u8>)> = vec![(hdu_hdr_0.clone(), vec![]), hdu_pt, rsp_hdu, coeffs_hdu];
    for (method, bands) in [("NP", &fe_bands), ("PM", &pm_bands)] {
        for (band, tb) in ["B", "R", "I"].iter().zip(bands.iter()) {
            hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(tb), &format!("{method}_ELINES_{band}"), 999)?);
        }
    }
    let fits_suffix = &dd.fits_suffix;
    let output_path = crate::pyyaml_dump::py_str(ns.attr("output_path")?)?;
    let label = crate::pyyaml_dump::py_str(ns.attr("label")?)?;
    let out_file_dap = os_path_join(&output_path, &format!("{label}.dap{fits_suffix}"));
    if let Some(pb) = &pek_bands {
        for (band, tb) in ["B", "R", "I"].iter().zip(pb.iter()) { hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(tb), &format!("PEK_ELINES_{band}"), 999)?); }
    }
    for (band, tb) in ["B", "R", "I"].iter().zip(best_bands.iter()) { hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(tb), &format!("BEST_ELINES_{band}"), 999)?); }
    for (j, (method, table)) in h.second_tables.iter().enumerate() {
        for (band, sub) in ["B", "R", "I"].iter().zip(split_bands(table)?.iter()) {
            let mut sub = sub.clone();
            for c in sub.cols.iter_mut() { if !["id", "id_fib", "fiberid", "ID"].contains(&c.name.as_str()) { c.name = format!("{}_sec", c.name); } }
            hdus.extend(crate::fits_table::split_fits_emission_hdus(&out_cols(&sub), &format!("{method}_ELINES_{band}_SEC"), 999)?);
        }
        progress(j, h.second_tables.len(), "Write Stage 1 secondary tables");
    }
    if let Some((mw, _)) = &h.mw {
        for (hh, _) in hdus.iter_mut() {
            let name = match hh.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_string(), _ => continue };
            if name.contains("_ELINES_") { hh.setitem("MW", Value::Bool(*mw == if name.contains("_SEC") { 2 } else { 1 })).map_err(fe)?; }
        }
    }
    hdus.push(hdu_avg.clone());
    hdus.push(badpix);
    hdus.extend(h.step3_hdus.iter().cloned());
    if let Some(gx) = gaia { hdus.extend(gx.hdus.iter().cloned()); }
    if !h.step3_info.is_empty() {
        for key in ["forced_err_scale", "forced_null_n"] {
            if let Some((_, v)) = h.step3_info.iter().find(|(k, _)| k == key) {
                let val = match v { PyVal::Float(x) | PyVal::NpFloat64(x) if !x.is_finite() => Value::Str("NaN".into()), v => header_value(v)? };
                hdus[1].0.set_hierarch(key, val, None).map_err(fe)?;
            }
        }
    }
    hdus.push(a.info_hdu.clone());
    write_dap_tables(&crate::production_products::dap_product_hdus(&hdus, &profile)?, &out_file_dap, crate::py_ns::py_int(ns.attr("output_float_precision")?)?, env.now)?;
    crate::stage_timing::add("DAP_assembly_and_write", write_start);
    // avg_ DAP file
    let out_avg = os_path_join(&output_path, &format!("avg_{label}.dap{fits_suffix}"));
    // dap.py 2484: a new `fits.BinTableHDU(tab_avg_param_stats, name='AVG_PARAM_STATS')`, without the COMMENT card
    // that the DAP file's AVG_PARAM_STATS HDU carries
    let mut avg_stats = hdu_avg.clone();
    avg_stats.0.remove("COMMENT", true).map_err(fe)?;
    // dap.py 2486: hdu_info.copy()
    let avg_info = (table_header_from_old(&a.info_hdu.0, &a.info_hdu.0)?, a.info_hdu.1.clone());
    let avg_hdus = vec![(hdu_hdr_0.clone(), vec![]), avg_stats, avg_info];
    write_dap_tables(&crate::production_products::dap_product_hdus(&avg_hdus, &profile)?, &out_avg, crate::py_ns::py_int(ns.attr("output_float_precision")?)?, env.now)?;
    if crate::py_ns::py_int(ns.attr("do_plots")?)? == 1 {
        let out_plot_format = crate::pyyaml_dump::py_str(ns.attr("out_plot_format")?)?;
        crate::plot_backend::select_format(&out_plot_format);
        // dap.py 2493-2537 (the in_cube case is refused above)
        final_maps(&out_file_dap, &hdr_0, &output_path, &label, &out_plot_format)?;
    }
    if mem_enabled() {
        use crate::memory_diagnostics::{report, Obj};
        let pm = match &g.pek_model { Some(m) => Obj::array(&[m.len(), nw], "float64"), None => Obj::Opaque };
        let tp = match &h.tab_pek { Some(t) => Obj::Table(t), None => Obj::Opaque };
        report("after_pm_pek_best", &[("output_model", Obj::array(&[f.output_model.len(), nf, nw], "float32")), ("pek_model", pm),
                                      ("gas_model_best", Obj::array(&[gas_model_best.len(), nw], "float32")), ("tab_PEK", tp),
                                      ("tab_best", Obj::Table(&h.tab_best))], &[], None)?;
    }
    if crate::py_ns::py_int(ns.attr("do_plots")?)? == 1 {
        let out_plot_format = crate::pyyaml_dump::py_str(ns.attr("out_plot_format")?)?;
        crate::plot_backend::select_format(&out_plot_format);
        // dap.py 2542-2550
        let planes: Vec<f32> = f.output_model.iter().flat_map(|p| p.iter().flatten().copied()).collect();
        let pek: Option<Vec<f64>> = g.pek_model.as_ref().map(|m| m.iter().flatten().copied().collect());
        let best = crate::plot_rss_diagnostics::Arr::F32(gas_model_best.iter().flatten().copied().collect());
        if plotdig::on() {
            use plotdig::{s, J};
            let npl = f.output_model.len();
            let crate::plot_rss_diagnostics::Arr::F32(bv) = &best else { unreachable!() };
            plotdig::emit("plot_first_last_rss_diagnostics", vec![("output_path", s(&output_path)), ("label", s(&label)),
                ("fig_type", s(&out_plot_format)), ("wl", plotdig::f8(wl, &[nw])), ("rss_flux", plotdig::f8(&d.flux, &[nf, nw])),
                ("rss_eflux", plotdig::f8(&d.eflux, &[nf, nw])), ("bad_pixel_mask", plotdig::b1(&d.bad_pixels, &[nf, nw])),
                ("output_model", plotdig::f4(&planes, &[npl, nf, nw])),
                ("pek_model", pek.as_ref().map(|p| plotdig::f8(p, &[nf, nw])).unwrap_or(J::Null)), ("best_model", plotdig::f4(bv, &[nf, nw]))]);
        }
        match crate::plot_rss_diagnostics::figures(wl, &d.flux, &d.eflux, &d.bad_pixels, (nf, nw),
                                                   &crate::plot_rss_diagnostics::Arr::F32(planes.clone()), f.output_model.len(),
                                                   pek.as_deref(), &output_path, &label, &out_plot_format, Some(&best)) {
            Ok(figs) => {
                for x in &figs {
                    save_figure(&x.filename, || render_diag(x))?;
                }
                println!("# Saved {} first/last RSS diagnostic figures", figs.len());
            }
            Err(e) => println!("# Unable to write first/last RSS diagnostic figures: {}", py_exc_str(&e)?),
        }
    }
    let _ = MCol { name: String::new(), data: MData::I64(vec![]), mask: None };
    let sec_acc = avg_pt.get("second").is_some() && mcol_f(&avg_pt, "second")?.iter().any(|&x| x == 1.0);
    Ok(StageI { hdr_0, hdu_hdr_0, gas_model_best, tab_avg_param_stats: hdu_avg, n_avg_pt: avg_pt.len, avg_secondary_accepted: sec_acc })
}

// ---------------------------------------------------------------------------------------------------------------
// Stage J: the RSS and averaged MODEL files and the Stage 1 timing table (dap.py 2489-2720)
// ---------------------------------------------------------------------------------------------------------------


#[allow(clippy::too_many_arguments)]
pub fn stage_j(a: &StageA, d: &StageA2, dd: &StageD, f: &mut StageF, g: &mut StageG, h: &StageH, i: &StageI, env: &Env, t_start: std::time::Instant)
               -> Result<(), String> {
    use crate::pyfits::{Image, Pixels, Value};
    let ns = &a.args;
    let (nw, nf) = (d.ncol, d.nrow);
    let n = nf * nw;
    let mut header = f.last_fiber_model_header.clone();
    let mut planes: Vec<Vec<f32>> = f.output_model.iter().map(|p| p.iter().flatten().copied().collect()).collect();
    if let Some(pm) = &g.pek_model {
        planes[7] = pm.iter().flatten().map(|&x| x as f32).collect();
        header.setitem("NAME7", Value::Str("gas_model_PEK".into())).map_err(fe)?;
    }
    let gas: Vec<f32> = i.gas_model_best.iter().flatten().copied().collect();
    let sec: Option<Vec<f32>> = h.second_model.as_ref().map(|s| s.iter().flatten().copied().collect());
    planes = crate::dap_models::adopt_best_model_planes(&planes, &gas, sec.as_deref()).map_err(model_err)?;
    header.setitem("NAME8", Value::Str("gas_model_best".into())).map_err(fe)?;
    if mem_enabled() {
        crate::memory_diagnostics::report("after_final_gas_model_release",
            &[("output_model", crate::memory_diagnostics::Obj::array(&[planes.len(), nf, nw], "float32"))], &[], None)?;
    }
    for p in planes.iter_mut() { for k in 0..n { if d.bad_pixels[k] { p[k] = f32::NAN; } } }
    if mem_enabled() {
        use crate::memory_diagnostics::{report, Obj};
        report("before_average_model", &[("output_model", Obj::array(&[planes.len(), nf, nw], "float32")), ("bad_pixels", Obj::array(&[nf, nw], "bool"))], &[], None)?;
    }
    let model_write_start = std::time::Instant::now();
    let mut extra: Vec<(String, Vec<f32>)> = h.step3_planes.iter().map(|(k, p)| (k.clone(), p.iter().flatten().copied().collect())).collect();
    if let Some(s) = &sec { extra.insert(0, ("gas_model_second".into(), s.clone())); }
    let configured = header_value(&ns.get_or("do_pilot_fit", PyVal::Bool(false)))?;
    crate::dap_cli::stamp_pilot_header(&mut header, &configured, h.rss_pilot_count.map(Value::Int).as_ref()).map_err(fe)?;
    let n_base = planes.len();
    let n_mean = n_base + extra.len();
    for (k, (name, mut p)) in extra.into_iter().enumerate() {
        for x in 0..n { if d.bad_pixels[x] { p[x] = f32::NAN; } }
        planes.push(p);
        header.setitem(&format!("NAME{}", n_base + k), Value::Str(name)).map_err(fe)?;
    }
    let cube: Vec<f64> = planes[..n_mean].iter().flatten().map(|&x| x as f64).collect();
    let include: Option<Vec<bool>> = match &d.cleaned { Some(c) if c.iter().any(|&x| x) => Some(c.iter().map(|&x| !x).collect()), _ => None };
    let mut avg = crate::dap_models::average_model_channels(&cube, n_mean, nf, nw, include.as_deref())?;
    let mut avg_header = header.clone();
    avg_header.setitem("DAP_VER", Value::Str(DAP_VERSION.into())).map_err(fe)?;
    avg_header.setitem("DAP_SHA", Value::Str(a.dap_sha.clone())).map_err(fe)?;
    avg_header.setitem("DAP_DATE", Value::Str(DAP_DATE.into())).map_err(fe)?;
    avg_header.setitem("RETPART", header_value(ns.attr("retain_partial")?)?).map_err(fe)?;
    avg_header.set("NFIBERS", Some(Value::Int(i.n_avg_pt as i64)), Some("Number of averaged RSS fibers"), None, None).map_err(fe)?;
    if crate::py_ns::py_int(ns.attr("do_plots")?)? == 1 {
        // dap.py 2610-2641: fits.PrimaryHDU(data=avg_output_model, header=avg_model_header.copy())
        let output = format!("{}/output_avg.{}.{}", crate::pyyaml_dump::py_str(ns.attr("output_path")?)?,
                             crate::pyyaml_dump::py_str(ns.attr("label")?)?, crate::pyyaml_dump::py_str(ns.attr("out_plot_format")?)?);
        let r = spec_art_call(crate::plot_spec_art::ArtData::F32(avg.clone()), n_mean, nw, &avg_header, &output,
                              &crate::pyyaml_dump::py_str(ns.attr("label")?)?, d.tab_el.iter().map(|r| r.wl).collect());
        match r {
            Ok(o) => {
                for l in &o.printed { println!("{l}"); }
                match (&o.error, &o.fig) {
                    (Some(e), _) => println!("# Unable to plot averaged RSS spectrum: {}", py_exc_str(e)?),
                    (None, Some(fig)) => save_figure(&fig.output, || render_art(fig))?,
                    (None, None) => {}
                }
            }
            Err(e) => println!("# Unable to plot averaged RSS spectrum: {}", py_exc_str(&e)?),
        }
    }
    let fs32 = a.flux_scaling as f32;
    for p in planes[..n_mean].iter_mut() { for x in p.iter_mut() { *x /= fs32; } }
    for x in avg.iter_mut() { *x /= fs32; }
    let sp = (0..n_mean).find(|&k| matches!(header.get(&format!("NAME{k}")), Some(Value::Str(s)) if s.trim_end() == "gas_model_second"));
    if let Some(sp) = sp {
        let s = planes[sp].clone();
        crate::dap_models::include_secondary_model(&mut planes, &s);
        let mut ap: Vec<Vec<f32>> = avg.chunks(nw).map(|c| c.to_vec()).collect();
        let s2 = ap[sp].clone();
        crate::dap_models::include_secondary_model(&mut ap, &s2);
        avg = ap.into_iter().flatten().collect();
    }
    let output_path = crate::pyyaml_dump::py_str(ns.attr("output_path")?)?;
    let label = crate::pyyaml_dump::py_str(ns.attr("label")?)?;
    let profile = crate::pyyaml_dump::py_str(ns.attr("output_profile")?)?;
    let model_error: Vec<f32> = (0..n).map(|k| if d.bad_pixels[k] { f32::NAN } else { (d.eflux[k] / a.flux_scaling) as f32 }).collect();
    let mut counts = vec![0i32; nw];
    let mut var = vec![0.0f64; nw];
    for r in 0..nf {
        if include.as_ref().is_some_and(|inc| !inc[r]) { continue; }
        for k in 0..nw {
            if planes[0][r * nw + k].is_finite() { counts[k] += 1; let e = model_error[r * nw + k] as f64; var[k] += e * e; }
        }
    }
    let avg_error: Vec<f32> = (0..nw).map(|k| if counts[k] > 0 { (var[k].sqrt() / counts[k] as f64) as f32 } else { f32::NAN }).collect();
    let avg_mask: Vec<bool> = counts.iter().map(|&c| c == 0).collect();
    // dap.py 2671 (RSS MODEL: tab_PT) and 2677 (averaged MODEL: avg_pt)
    let sec_acc = d.tab_pt.get("second").is_some() && mcol_f(&d.tab_pt, "second")?.iter().any(|&x| x == 1.0);
    let avg_sec_acc = i.avg_secondary_accepted;
    if profile == "full" { return Err("Unsupported: full output profile for the RSS MODEL".into()); }
    let avg_img = Image { shape: vec![n_mean, nw], pixels: Pixels::F32(avg) };
    let err_img = Image { shape: vec![nw], pixels: Pixels::F32(avg_error) };
    let hd = crate::production_products::model_product_hdus(&avg_img, &avg_header, &err_img, &avg_mask, &profile, avg_sec_acc)?;
    write_hdus(&hd, &os_path_join(&output_path, &format!("avg_{label}.model{}", dd.fits_suffix)), env.now)?;
    if crate::py_ns::truthy(ns.attr("dump_model")?)? {
        let mut mh = header.clone();
        mh.setitem("DAP_VER", Value::Str(DAP_VERSION.into())).map_err(fe)?;
        mh.setitem("DAP_SHA", Value::Str(a.dap_sha.clone())).map_err(fe)?;
        mh.setitem("DAP_DATE", Value::Str(DAP_DATE.into())).map_err(fe)?;
        mh.setitem("RETPART", header_value(ns.attr("retain_partial")?)?).map_err(fe)?;
        let np_ = planes.len();
        let img = Image { shape: vec![np_, nf, nw], pixels: Pixels::F32(planes.into_iter().flatten().collect()) };
        let eimg = Image { shape: vec![nf, nw], pixels: Pixels::F32(model_error) };
        let hd = crate::production_products::model_product_hdus(&img, &mh, &eimg, &d.bad_pixels, &profile, sec_acc)?;
        write_hdus(&hd, &os_path_join(&output_path, &format!("{label}.model{}", dd.fits_suffix)), env.now)?;
    }
    if a.secondary || a.strong_priority {
        crate::stage_timing::add("MODEL_assembly_and_write", model_write_start);
        crate::stage_timing::set_since("pipeline_total", "pipeline_start");
        let mut s = String::from("step\telapsed_s\n");
        for (k, v) in crate::stage_timing::snapshot().unwrap_or_default() {
            s.push_str(&format!("{k}\t{}\n", crate::npcompat::py_fixed(v, 6)));
        }
        std::fs::write(os_path_join(&output_path, &format!("{label}.stage1-timing.tsv")), s).map_err(|e| format!("OSError: {e}"))?;
    }
    println!("#******   ALL DONE ******#");
    Ok(())
}

/// `do_plots: 1` in a build without the `plots` feature: warn on stderr and continue (owner decision 2026-12-25).
#[cfg(not(feature = "plots"))]
fn plot_skipped(what: &str) {
    eprintln!("WARNING: lvm-dap-conf (Rust): do_plots=1 requested, {what} not produced (built without the plots feature)");
}

/// A masked float column with NaN in the masked rows (`np.ma` values handed to matplotlib, which drops them).
fn mcol_nan(t: &crate::strong_priority::MTable, name: &str) -> Result<Vec<f64>, String> {
    let mut v = mcol_f(t, name)?;
    if let Some(m) = t.get(name).and_then(|c| c.mask.as_ref()) {
        for (x, &b) in v.iter_mut().zip(m) { if b { *x = f64::NAN; } }
    }
    Ok(v)
}

/// Driver-level figure capture (`LVMDAP_RS_PLOT_TRACE=FILE`): one JSON line per figure call with its inputs, the
/// same lines tests/extra/plot_capture_driver.py writes for Python (arrays as digests of their bits).
mod plotdig {
    use crate::npcompat::py_repr_f64;
    pub enum J { Null, Bool(bool), Num(f64), Str(String), List(Vec<J>), Dig(String) }
    fn esc(s: &str) -> String {
        let mut o = String::from("\"");
        for c in s.chars() {
            match c { '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), c if (c as u32) < 0x20 || (c as u32) > 0x7e => o.push_str(&format!("\\u{:04x}", c as u32)), c => o.push(c) }
        }
        o.push('"');
        o
    }
    fn js(v: &J) -> String {
        match v {
            J::Null => "null".into(), J::Bool(b) => b.to_string(), J::Num(x) => format!("{{\"num\": {}}}", esc(&py_repr_f64(*x))),
            J::Str(s) => esc(s), J::List(l) => format!("[{}]", l.iter().map(js).collect::<Vec<_>>().join(", ")), J::Dig(d) => d.clone(),
        }
    }
    fn sums(b: &[u64]) -> String {
        let (mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64);
        for (i, &x) in b.iter().enumerate() {
            let i = i as u64;
            s1 = s1.wrapping_add(x);
            s2 = s2.wrapping_add(x.wrapping_mul(i.wrapping_mul(2).wrapping_add(1)));
            s3 ^= x ^ i.wrapping_mul(0x9E3779B97F4A7C15);
        }
        format!("\"s1\": \"{s1:016x}\", \"s2\": \"{s2:016x}\", \"s3\": \"{s3:016x}\"")
    }
    fn shape(sh: &[usize]) -> String { sh.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ") }
    pub fn f8(v: &[f64], sh: &[usize]) -> J {
        let b: Vec<u64> = v.iter().map(|x| if x.is_nan() { 0x7FF8000000000000 } else { x.to_bits() }).collect();
        J::Dig(format!("{{\"dtype\": \"f8\", \"shape\": [{}], {}}}", shape(sh), sums(&b)))
    }
    pub fn f4(v: &[f32], sh: &[usize]) -> J {
        let b: Vec<u64> = v.iter().map(|x| if x.is_nan() { 0x7FC00000 } else { x.to_bits() as u64 }).collect();
        J::Dig(format!("{{\"dtype\": \"f4\", \"shape\": [{}], {}}}", shape(sh), sums(&b)))
    }
    pub fn b1(v: &[bool], sh: &[usize]) -> J {
        let b: Vec<u64> = v.iter().map(|&x| x as u64).collect();
        J::Dig(format!("{{\"dtype\": \"b1\", \"shape\": [{}], {}}}", shape(sh), sums(&b)))
    }
    pub fn s(x: &str) -> J { J::Str(x.to_string()) }
    pub fn n(x: f64) -> J { J::Num(x) }
    pub fn emit(call: &str, mut args: Vec<(&str, J)>) {
        let Some(p) = std::env::var_os("LVMDAP_RS_PLOT_TRACE") else { return };
        args.sort_by(|a, b| a.0.cmp(b.0));
        let body = args.iter().map(|(k, v)| format!("{}: {}", esc(k), js(v))).collect::<Vec<_>>().join(", ");
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "{{\"args\": {{{body}}}, \"call\": {}}}", esc(call));
        }
    }
    pub fn on() -> bool { std::env::var_os("LVMDAP_RS_PLOT_TRACE").is_some() }
}

/// Write a figure as kuva SVG at the reference path with the extension replaced by `.svg`; without the `plots`
/// feature only a warning is printed.
/// dap_clean_st_mw.py 947-966 (`do_plots: 1`): the H-alpha C02 map and the C02 RGB map of the remeasured MW
/// foreground, read back from the written refit DAP file. Any Python exception inside the block is caught and
/// printed as `# Unable to plot the remeasured MW foreground: {exc}`; refusals still stop the run.
pub(crate) fn mw_foreground_maps(dap_file: &std::path::Path, input_header: &crate::pyfits::Header, out_dir: &str,
                                 label: &str, fig_type: &str) -> Result<(), String> {
    use crate::pt_tables::GCol;
    use crate::pyfits::Value;
    let r = (|| -> Result<(), String> {
        let read = crate::read_dap::read_dap_file(dap_file, false)?;
        print!("{}", read.stdout);
        for w in &read.warnings { eprintln!("UserWarning: {w}"); }
        let tab = read.table;
        let keys: Vec<String> = ["[NII]_6583.45", "Halpha_6562.85", "[OIII]_5006.84"].iter().map(|l| format!("flux_{l}_best_C02")).collect();
        // input_header.get('BINNED', 1) or 1
        let bin_size = match input_header.get("BINNED") {
            None => 1.0,
            Some(Value::Int(0)) => 1.0,
            Some(Value::Int(v)) => *v as f64,
            Some(Value::Float(v)) | Some(Value::NpFloat(v)) => if *v == 0.0 { 1.0 } else { *v },
            Some(Value::Bool(b)) => 1.0f64.max(*b as i64 as f64),
            Some(o) => return Err(format!("Unsupported: BINNED header value {o:?}")),
        };
        let fcol = |n: &str| -> Result<Vec<f64>, String> {
            if !tab.iter().any(|c| c.0 == n) { return Err(format!("KeyError: '{n}'")); }
            let c = crate::read_dap::col(&tab, n)?;
            let mut v: Vec<f64> = match &c.data {
                GCol::F64(v, _) => v.clone(), GCol::F32(v, _) => v.iter().map(|&x| x as f64).collect(),
                GCol::Int(v, _) => v.iter().map(|&x| x as f64).collect(), GCol::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
                GCol::Str(..) => return Err(format!("Unsupported: text column {n} as float")),
            };
            if let Some(m) = &c.mask { for (x, &b) in v.iter_mut().zip(m) { if b { *x = f64::NAN; } } }
            Ok(v)
        };
        let (ra, dec) = (fcol("ra")?, fcol("dec")?);
        let o = crate::plot_map_dap::map_figure(&ra, &dec, &fcol(&keys[1])?, &keys[1], 0.0, 0.0, Some("Subtracted MW Hα flux (C02)"),
                                                &format!("{label}_{}", keys[1]), "plasma", 8.0, out_dir, fig_type, 0.3, 1.0, bin_size, true)?;
        for l in &o.printed { println!("{l}"); }
        if let Some(fig) = &o.fig { save_figure(&fig.filename, || render_map(fig))?; }
        let cols = [fcol(&keys[0])?, fcol(&keys[1])?, fcol(&keys[2])?];
        let rgb: Vec<[f64; 3]> = (0..ra.len()).map(|i| [cols[0][i], cols[1][i], cols[2][i]]).collect();
        let titles = ["[NII] MW", "H$\\alpha$ MW", "[OIII] MW"].map(String::from);
        let o = crate::plot_map_dap::rgb_figure(&ra, &dec, &rgb, [1.0, 1.0, 6.0], 0.0, 0.0, &titles, &format!("{label}_C02"), 6.0,
                                                out_dir, "png", 0.35, 1.0, 15.0, true, bin_size, true)?;
        for l in &o.printed { println!("{l}"); }
        if let Some(fig) = &o.fig { save_figure(&fig.filename, || render_rgb(fig))?; }
        Ok(())
    })();
    match r {
        Ok(()) => Ok(()),
        Err(e) => { println!("# Unable to plot the remeasured MW foreground: {}", py_exc_str(&e)?); Ok(()) }
    }
}

fn save_figure(path: &str, svg: impl FnOnce() -> Option<String>) -> Result<(), String> {
    match svg() {
        Some(s) => crate::plot_backend::write_figure(path, &s).map_err(|e| format!("OSError: {e}")),
        None => {
            #[cfg(not(feature = "plots"))]
            plot_skipped(path);
            Ok(())
        }
    }
}

/// `str(exc)` of a Python exception carried as `"{Type}: {message}"`; refusals (`Unsupported: ...`) are not
/// Python exceptions and stop the run.
fn py_exc_str(e: &str) -> Result<String, String> {
    if e.starts_with("Unsupported") { return Err(e.to_string()); }
    match e.split_once(": ") {
        Some((t, m)) if !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') => Ok(m.to_string()),
        _ => Ok(e.to_string()),
    }
}

/// dap.py 2493-2537: the final BEST H-alpha / `med_flux_st` maps and the BEST RGB maps from the written DAP file.
fn final_maps(out_file_dap: &str, hdr_0: &crate::pyfits::Header, output_path: &str, label: &str, fig_type: &str) -> Result<(), String> {
    use crate::pyfits::Value;
    use crate::pt_tables::GCol;
    let tab = match crate::read_dap::read_dap_file(std::path::Path::new(out_file_dap), false) {
        Ok(r) => {
            print!("{}", r.stdout);
            for w in &r.warnings { eprintln!("UserWarning: {w}"); }
            r.table
        }
        Err(e) => { println!("# Unable to read DAP output for final maps: {}", py_exc_str(&e)?); return Ok(()); }
    };
    let names: Vec<&str> = tab.iter().map(|c| c.0.as_str()).collect();
    // sorted({m[1] for f in colnames if (m := re.fullmatch(r'flux_.*_best_(C[0-9]{2})', f))})
    let mut comps: Vec<String> = names.iter().filter_map(|n| {
        let b = n.strip_prefix("flux_")?.as_bytes();
        let k = b.len().checked_sub(9)?;
        (&b[k..k + 7] == b"_best_C" && b[k + 7].is_ascii_digit() && b[k + 8].is_ascii_digit())
            .then(|| String::from_utf8_lossy(&b[k + 6..]).into_owned())
    }).collect();
    comps.sort();
    comps.dedup();
    // hdr_0.get('BINNED', 1) or 1
    let bin_size = match hdr_0.get("BINNED") {
        None => 1.0,
        Some(Value::Int(0)) => 1.0,
        Some(Value::Int(v)) => *v as f64,
        Some(Value::Float(v)) | Some(Value::NpFloat(v)) => if *v == 0.0 { 1.0 } else { *v },
        Some(Value::Bool(b)) => 1.0f64.max(*b as i64 as f64),
        Some(o) => return Err(format!("Unsupported: BINNED header value {o:?}")),
    };
    // np.ma.asarray(tab_DAP[key], dtype=float).filled(np.nan)
    let fcol = |n: &str| -> Result<Vec<f64>, String> {
        let c = crate::read_dap::col(&tab, n)?;
        let mut v: Vec<f64> = match &c.data {
            GCol::F64(v, _) => v.clone(), GCol::F32(v, _) => v.iter().map(|&x| x as f64).collect(),
            GCol::Int(v, _) => v.iter().map(|&x| x as f64).collect(), GCol::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
            GCol::Str(..) => return Err(format!("Unsupported: text column {n} as float")),
        };
        if let Some(m) = &c.mask { for (x, &b) in v.iter_mut().zip(m) { if b { *x = f64::NAN; } } }
        Ok(v)
    };
    let (ra, dec) = (fcol("ra")?, fcol("dec")?);
    let mut fields: Vec<String> = comps.iter().map(|c| format!("flux_Halpha_6562.85_best_{c}")).collect();
    fields.push("med_flux_st".into());
    for field in &fields {
        if !names.contains(&field.as_str()) { println!("# Final map skipped: missing {field}"); continue; }
        if plotdig::on() {
            use plotdig::{n, s, J};
            let c = fcol(field)?;
            plotdig::emit("map_plot_DAP", vec![("line", s(field)), ("vmin", n(0.0)), ("vmax", n(0.0)), ("title", J::Null),
                ("filename", s(&format!("{label}_{field}"))), ("cmap", s("plasma")), ("fsize", n(8.0)), ("figs_dir", s(output_path)),
                ("fig_type", s(fig_type)), ("gamma", n(0.3)), ("sf", n(1.0)), ("bin_size", n(bin_size)), ("include_nonpositive", J::Bool(false)),
                ("ra", plotdig::f8(&ra, &[ra.len()])), ("dec", plotdig::f8(&dec, &[dec.len()])), ("c", plotdig::f8(&c, &[c.len()])),
                ("tab_pt", J::Bool(true))]);
        }
        let r = fcol(field).and_then(|c| crate::plot_map_dap::map_figure(&ra, &dec, &c, field, 0.0, 0.0, None, &format!("{label}_{field}"),
                                                                         "plasma", 8.0, output_path, fig_type, 0.3, 1.0, bin_size, false));
        match r {
            Ok(o) => {
                for l in &o.printed { println!("{l}"); }
                if let Some(fig) = &o.fig { save_figure(&fig.filename, || render_map(fig))?; }
            }
            Err(e) => println!("# Unable to plot {field}: {}", py_exc_str(&e)?),
        }
    }
    for comp in &comps {
        let keys: Vec<String> = ["[NII]_6583.45", "Halpha_6562.85", "[OIII]_5006.84"].iter().map(|l| format!("flux_{l}_best_{comp}")).collect();
        let missing: Vec<&String> = keys.iter().filter(|k| !names.contains(&k.as_str())).collect();
        if !missing.is_empty() {
            let m: Vec<String> = missing.iter().map(|k| format!("'{k}'")).collect();
            println!("# RGB BEST map skipped: missing [{}]", m.join(", "));
            continue;
        }
        let r = (|| {
            let cols = [fcol(&keys[0])?, fcol(&keys[1])?, fcol(&keys[2])?];
            let rgb: Vec<[f64; 3]> = (0..ra.len()).map(|i| [cols[0][i], cols[1][i], cols[2][i]]).collect();
            let normalized = crate::plot_map_dap::normalize_final_rgb(&ra, &dec, &rgb)?;
            if plotdig::on() {
                use plotdig::{n, s, J};
                let mut v = vec![("rgb_key", J::List(keys.iter().map(|k| s(k)).collect())),
                    ("rgb_scale", J::List(vec![n(1.0), n(1.0), n(1.0)])),
                    ("vmin", n(0.0)), ("vmax", n(1.0)),
                    ("titles", J::List(vec![s("[NII]"), s("H$\\alpha$"), s("[OIII]")])),
                    ("filename", s(&format!("{label}_{comp}"))), ("fsize", n(6.0)),
                    ("figs_dir", s(output_path)), ("fig_type", s("png")),
                    ("gamma", n(0.5)), ("sf", n(1.0)), ("fs", n(15.0)),
                    ("equal", J::Bool(true)), ("bin_size", n(bin_size)),
                    ("include_nonpositive", J::Bool(false)), ("ra", plotdig::f8(&ra, &[ra.len()])),
                    ("dec", plotdig::f8(&dec, &[dec.len()])), ("tab_pt", J::Bool(true))];
                for (j, name) in ["ch0", "ch1", "ch2"].into_iter().enumerate() {
                    let channel: Vec<f64> = normalized.iter().map(|row| row[j]).collect();
                    v.push((name, plotdig::f8(&channel, &[channel.len()])));
                }
                plotdig::emit("map_plot_DAP_rgb", v);
            }
            let titles = ["[NII]", "H$\\alpha$", "[OIII]"].map(String::from);
            crate::plot_map_dap::rgb_figure(&ra, &dec, &normalized, [1.0; 3], 0.0, 1.0,
                                            &titles, &format!("{label}_{comp}"), 6.0, output_path,
                                            "png", 0.5, 1.0, 15.0, true, bin_size, false)
        })();
        match r {
            Ok(o) => {
                for l in &o.printed { println!("{l}"); }
                if let Some(fig) = &o.fig { save_figure(&fig.filename, || render_rgb(fig))?; }
            }
            Err(e) => println!("# Unable to plot BEST RGB map for {comp}: {}", py_exc_str(&e)?),
        }
    }
    Ok(())
}

/// The `plot_spec_art_hdu` call of the integrated (dap.py 1124-1146) and averaged (dap.py 2610-2641) spectrum
/// figures: `hdu` is the MODEL primary data `(ny, nx)` with its header; the insets and options are the driver's.
fn spec_art_call(data: crate::plot_spec_art::ArtData, ny: usize, nx: usize, header: &crate::pyfits::Header, output: &str,
                 label: &str, tab_el_wl: Vec<f32>) -> Result<crate::plot_spec_art::ArtOutcome, String> {
    use crate::plot_spec::InsetArg;
    use crate::plot_spec_art::{ArtArgs, ArtSource};
    use crate::pyfits::Value;
    let num = |k: &str| -> Result<f64, String> {
        match header.get(k) {
            Some(Value::Int(v)) => Ok(*v as f64),
            Some(Value::Float(v)) | Some(Value::NpFloat(v)) => Ok(*v),
            None => Err(format!("KeyError: '{k}'")),
            Some(o) => Err(format!("Unsupported: {k} header value {o:?}")),
        }
    };
    let (y_off, y_off2) = (-1.09, -2.18);
    let ins: [(f64, f64, f64, f64, f64, f64, f64, f64, &str); 16] = [
        (0.00, y_off, 0.09, 0.9, 3715.0, 3739.0, -1.0, 35.0, "[OII]"),
        (0.107, y_off, 0.09, 0.9, 4088.0, 4118.0, -0.5, 10.0, "H$\\delta$"),
        (0.213, y_off, 0.09, 0.9, 4324.0, 4357.0, -0.5, 18.0, "H$\\gamma$"),
        (0.320, y_off, 0.09, 0.9, 4851.0, 4872.0, -1.0, 38.0, "H$\\beta$"),
        (0.425, y_off, 0.09, 0.9, 4998.0, 5015.0, -1.0, 50.0, "[OIII]"),
        (0.530, y_off, 0.155, 0.9, 6543.0, 6590.0, -2.0, 220.0, "H$\\alpha$+[NII]"),
        (0.700, y_off, 0.09, 0.9, 6709.0, 6737.0, -0.5, 20.0, "[SII]"),
        (0.807, y_off, 0.09, 0.9, 9062.0, 9076.0, -1.0, 28.0, "[SIII]"),
        (0.910, y_off, 0.09, 0.9, 9526.0, 9537.0, -1.5, 82.0, "[SIII]"),
        (0.00, y_off2, 0.22, 0.9, 3801.0, 4099.0, -0.5, 3.2, "3800-4100"),
        (0.23, y_off2, 0.22, 0.9, 4801.0, 5099.0, -0.2, 2.8, "4800-5100"),
        (0.46, y_off2, 0.10, 0.9, 4363.0 - 8.1, 4363.0 + 7.9, -0.25, 0.8, "[OIII]"),
        (0.57, y_off2, 0.10, 0.9, 4472.0 - 8.1, 4472.0 + 7.9, -0.25, 0.8, "HeI"),
        (0.68, y_off2, 0.10, 0.9, 7320.0 - 8.0, 7320.0 + 8.0, -0.2, 1.7, "[OII]"),
        (0.79, y_off2, 0.10, 0.9, 5755.0 - 6.0, 5755.0 + 6.0, -0.25, 2.5, "[NII]"),
        (0.90, y_off2, 0.10, 0.9, 6312.0 - 6.0, 6312.0 + 6.0, -0.25, 2.5, "[SIII]"),
    ];
    let (crval1, cdelt1, crpix1) = (num("CRVAL1")?, num("CDELT1")?, num("CRPIX1")?);
    if plotdig::on() {
        use plotdig::{n, s, J};
        let dg = match &data { crate::plot_spec_art::ArtData::F32(v) => plotdig::f4(v, &[ny, nx]), crate::plot_spec_art::ArtData::F64(v) => plotdig::f8(v, &[ny, nx]) };
        let insets = J::List(ins.iter().map(|t| J::List(vec![n(t.0), n(t.1), n(t.2), n(t.3), n(t.4), n(t.5), n(t.6), n(t.7), s(t.8)])).collect());
        plotdig::emit("plot_spec_art_hdu", vec![("dir", s("")), ("name", s(label)), ("x_min", n(3600.0)), ("x_max", n(9600.0)),
            ("y_min", n(-0.5)), ("y_max", n(30.0)), ("text", s(label)), ("no_st", J::Bool(false)), ("no_model", J::Bool(false)),
            ("log", J::Bool(false)), ("output", s(output)), ("c_map", s("CMRmap")), ("do_legend", J::Bool(true)), ("insets", insets),
            ("y0_d", n(0.3)), ("y1_d", n(2.9)), ("plot_el", J::Bool(true)), ("plot_res", J::Bool(true)), ("show_scale", J::Bool(false)),
            ("n_ord", n(2.0)), ("gamma", n(0.5)), ("data", dg), ("crval1", n(crval1)), ("cdelt1", n(cdelt1)), ("crpix1", n(crpix1)),
            ("tab_el_wl", plotdig::f4(&tab_el_wl, &[tab_el_wl.len()]))]);
    }
    let src = ArtSource::Hdu(Some((data, ny, nx, crval1, cdelt1, crpix1)));
    let mut a = ArtArgs::new(src);
    a.text = label.to_string();
    a.output = output.to_string();
    a.insets = Some(ins.iter().map(|t| InsetArg { rect: [t.0, t.1, t.2, t.3], xlim: (t.4, t.5), ylim: (t.6, t.7), label: t.8.to_string() }).collect());
    (a.y_min, a.y_max, a.y0_d, a.y1_d, a.x_min, a.x_max) = (-0.5, 30.0, 0.3, 2.9, 3600.0, 9600.0);
    a.plot_el = true;
    a.tab_el_wl = Some(tab_el_wl);
    a.plot_res = true;
    a.show_scale = false;
    a.n_ord = 2;
    a.gamma = 0.5;
    crate::plot_spec_art::art_figure(&a)
}

fn render_art(_f: &crate::plot_spec_art::ArtFigure) -> Option<String> {
    #[cfg(feature = "plots")]
    { Some(crate::plot_spec_art::render(_f)) }
    #[cfg(not(feature = "plots"))]
    { None }
}

fn render_map(_f: &crate::plot_map_dap::MapFigure) -> Option<String> {
    #[cfg(feature = "plots")]
    { Some(crate::plot_map_dap::render(_f)) }
    #[cfg(not(feature = "plots"))]
    { None }
}

fn render_rgb(_f: &crate::plot_map_dap::RgbFigure) -> Option<String> {
    #[cfg(feature = "plots")]
    { Some(crate::plot_map_dap::render_rgb(_f)) }
    #[cfg(not(feature = "plots"))]
    { None }
}

fn render_diag(_f: &crate::plot_rss_diagnostics::DiagFigure) -> Option<String> {
    #[cfg(feature = "plots")]
    { Some(crate::plot_rss_diagnostics::render(_f)) }
    #[cfg(not(feature = "plots"))]
    { None }
}

fn render_vel_map(_f: &crate::plot_vel_map::VelMapFigure) -> Option<String> {
    #[cfg(feature = "plots")]
    { Some(crate::plot_vel_map::render(_f)) }
    #[cfg(not(feature = "plots"))]
    { None }
}

/// dap.py 1324-1372: `clean_magellanic_star_fibers` (`gaia_star_cleaning`), then the invalid cleaned samples are
/// masked (repaired with `mask_to_val`, NaN otherwise). Sets the PT columns and `d.cleaned`.
fn gaia_star_clean(a: &StageA, d: &mut StageA2, env: &Env) -> Result<(), String> {
    use crate::strong_priority::MData;
    let ns = &a.args;
    let (nw, nf) = (d.ncol, d.nrow);
    let opt = |k: &str| a.gaia_options.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()).ok_or_else(|| format!("KeyError: '{k}'"));
    let acq = crate::gaia_live::AcquireArgs {
        gaia_star_gmax: py_float(&opt("gaia_star_gmax")?)?, gaia_star_nmax: crate::py_ns::py_int(&opt("gaia_star_nmax")?)?,
        gaia_radius: py_float(&opt("gaia_radius")?)?, gaia_refresh: str_to_bool(&opt("gaia_refresh")?)?,
        gaia_offline: str_to_bool(&opt("gaia_offline")?)?, gaia_cache_dir: opt("gaia_cache_dir")?,
        gaia_tap_url: crate::pyyaml_dump::py_str(&opt("gaia_tap_url")?)?, gaia_timeout: py_float(&opt("gaia_timeout")?)?,
    };
    let footprint = match opt("gaia_footprint")? { PyVal::None => None, PyVal::Str(s) if s.is_empty() => None, v => Some(crate::pyyaml_dump::py_str(&v)?) };
    let verbose = match ns.get("verbose") { None => false, Some(v) => str_to_bool(v)? };
    let method = crate::pyyaml_dump::py_str(ns.attr("gaia_star_cleaning_method")?)?;
    let lvm_file = crate::pyyaml_dump::py_str(ns.attr("lvm_file")?)?;
    let rsp_file = crate::pyyaml_dump::py_str(ns.attr("rsp_file")?)?;
    let fiberid: Vec<i64> = match &d.tab_pt.get("fiberid").ok_or("KeyError: 'fiberid'")?.data {
        MData::I64(v) => v.clone(), _ => return Err("Unsupported: non-integer fiberid".into()),
    };
    let ra = mcol_f(&d.tab_pt, "ra")?;
    let dec = mcol_f(&d.tab_pt, "dec")?;
    let mut flux: Vec<Vec<f64>> = d.flux.chunks(nw).map(|c| c.to_vec()).collect();
    let mut eflux: Vec<Vec<f64>> = d.eflux.chunks(nw).map(|c| c.to_vec()).collect();
    let bad: Vec<Vec<bool>> = d.bad_pixels.chunks(nw).map(|c| c.to_vec()).collect();
    let code_version = format!("{DAP_VERSION}+{}", a.dap_sha);
    let el_wl: Vec<f32> = d.tab_el.iter().map(|r| r.wl).collect();
    let z0 = redshift_at(ns, 0)?;
    let z_gas = d.z_gas;
    let (lsf32, lsf_mean32, wl) = (&d.lsf32, &d.lsf_mean32, &d.wl);
    let mc = d.multicomp.as_ref().map(|m| &m.masks);
    // star_emission_mask(i): stellar and gas prior windows of tab_el plus the multi-component mask
    let star_emission_mask = |i: usize| -> Vec<bool> {
        let inst: Vec<f64> = (0..nw).map(|k| { let v = lsf32[i * nw + k]; (if v.is_finite() && v > 0.0 { v } else { lsf_mean32[k] }) as f64 }).collect();
        let mut m = crate::multicomp::catalogue_prior_mask(wl, &inst, &el_wl, z0);
        let m2 = crate::multicomp::catalogue_prior_mask(wl, &inst, &el_wl, z_gas);
        for k in 0..nw { m[k] |= m2[k]; }
        if let Some(mm) = mc { for k in 0..nw { m[k] |= mm[i * nw + k]; } }
        m
    };
    let etc = std::path::Path::new(&env.source_root).join("lvmdap/etc");
    let home = std::env::var("HOME").ok();
    let mut out = String::new();
    let res = crate::gaia_star_clean::clean_magellanic_star_fibers(&lvm_file, footprint.as_deref(), &acq, home.as_deref(),
        py_float(&opt("gaia_star_seeing_arcsec")?)?, verbose, &fiberid, "int64", &ra, &dec, &mut flux, &mut eflux, &bad, &code_version,
        &method, wl, &rsp_file, &star_emission_mask, &etc, &mut out);
    print!("{out}");
    let Some((cleaned, cols)) = res? else { return Ok(()) };
    for i in 0..nf { for k in 0..nw { d.flux[i * nw + k] = flux[i][k]; d.eflux[i * nw + k] = eflux[i][k]; } }
    d.tab_pt.set_column("gaia_mw_star", MData::Bool(cols.gaia_mw_star.clone()));
    d.tab_pt.set_column("cleaned", MData::Bool(cols.cleaned.clone()));
    d.tab_pt.set_column("gaia_clean_warning", MData::I64(cols.gaia_clean_warning.iter().map(|&x| x as i64).collect()));
    if cleaned.iter().any(|&c| c) {
        let invalid: Vec<bool> = (0..nf * nw).map(|x| cleaned[x / nw] && !d.bad_pixels[x] && d.eflux[x] <= 0.0).collect();
        if invalid.iter().any(|&b| b) {
            for x in 0..nf * nw { d.bad_pixels[x] |= invalid[x]; }
            if crate::py_ns::truthy(ns.attr("mask_to_val")?)? {
                let (f2, e2) = crate::input::repair_masked_rss_spectra(&crate::readers::Arr::F64(d.flux.clone()), &crate::readers::Arr::F64(d.eflux.clone()),
                                                                        &d.bad_pixels, nw, 1e6).map_err(|e| e.to_string())?;
                d.flux = f2;
                d.eflux = e2;
            } else {
                for x in 0..nf * nw { if invalid[x] { d.flux[x] = f64::NAN; d.eflux[x] = f64::NAN; } }
            }
        }
    }
    d.cleaned = Some(cleaned);
    Ok(())
}

/// `stellar_kinematics_method` as Python 2.1.7 (tag 2.1.7.270101) reads it:
/// `str(getattr(args, 'stellar_kinematics_method', None) or 'fourier').lower()`. A missing, null or empty entry is
/// `fourier` (owner decision 2027-01-01; `grid_self` up to 3.2.4).
fn kinematics_method(ns: &Ns) -> Result<String, String> {
    Ok(match ns.get("stellar_kinematics_method") {
        None | Some(PyVal::None) => "fourier".to_string(),
        Some(v) => { let m = crate::pyyaml_dump::py_str(v)?; if m.is_empty() { "fourier".to_string() } else { m.to_lowercase() } }
    })
}
