//! `gas_tools.create_ConfigEmissionModel` and `detect_create_ConfigEmissionModel`.
use crate::emission_model::EmissionModels;
use std::path::{Component, Path, PathBuf};

/// `os.path.abspath(p)` (POSIX): join with the current directory, then `normpath` lexically.
pub fn py_abspath(p: &Path) -> PathBuf {
    let joined = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap().join(p) };
    let mut out: Vec<std::ffi::OsString> = Vec::new();
    for c in joined.components() {
        match c {
            Component::ParentDir => { out.pop(); }
            Component::Normal(s) => out.push(s.to_owned()),
            _ => {}
        }
    }
    let mut r = PathBuf::from("/");
    for s in out { r.push(s); }
    r
}

/// `int(x)` of an integral-valued float, formatted as Python prints it.
fn py_int_str(x: f64) -> Result<String, String> {
    if x.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if x.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    Ok(format!("{:.0}", x + 0.0))
}

/// `np.asarray(b) + np.zeros((n, 2))` for a list of rows: n rows, or one row broadcast.
fn bounds(b: Option<&[[f64; 2]]>, n: usize) -> Result<Vec<[f64; 2]>, String> {
    match b {
        None => Ok(vec![[0.0; 2]; n]),
        Some(r) if r.len() == n => Ok(r.iter().map(|x| [x[0] + 0.0, x[1] + 0.0]).collect()),
        Some(r) if r.len() == 1 => Ok(vec![[r[0][0] + 0.0, r[0][1] + 0.0]; n]),
        Some(r) => Err(format!("ValueError: operands could not be broadcast together with shapes ({},2) ({},2) ", r.len(), n)),
    }
}

/// `np.argsort(x, kind='stable')[::-1]`: NaN sorts last; equal keys (incl. ±0) keep index order before reversal.
pub fn argsort_stable_desc(x: &[f64]) -> Vec<usize> {
    let mut i: Vec<usize> = (0..x.len()).collect();
    i.sort_by(|&a, &b| match (x[a].is_nan(), x[b].is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => x[a].partial_cmp(&x[b]).unwrap(),
    });
    i.reverse();
    i
}

#[derive(Clone, Debug, Default)]
pub struct CreateConfigOpts<'a> {
    pub flux_boundaries: Option<&'a [[f64; 2]]>,
    pub sigma_boundaries: Option<&'a [[f64; 2]]>,
    pub v0_boundaries: Option<&'a [[f64; 2]]>,
    pub sort_by_flux: bool,
    pub config_filename: Option<String>,
    pub polynomial_order: Option<i64>,
    /// For order 0 the reference broadcasts `np.zeros(1) + guess`; `None` there and for higher
    /// orders is a TypeError.
    pub polynomial_coeff_guess: Option<&'a [f64]>,
    pub polynomial_coeff_boundaries: Option<&'a [[f64; 2]]>,
    pub output_path: Option<&'a Path>,
    pub verbose: i64,
}

/// `create_ConfigEmissionModel(...)` -> (config_filename, "wmin wmax"). Writes the config file through
/// `ConfigEmissionModel.print` (stdout when `config_filename` would be None is impossible: a default is built).
pub fn create_config_emission_model(wave: &[f64], flux: &[f64], sigma: &[f64], v0: &[f64], o: &CreateConfigOpts)
                                    -> Result<(String, String), String> {
    use crate::dap_misc::{print_verbose, Verbose};
    let output_path = match o.output_path { None => std::env::current_dir().unwrap(), Some(p) => py_abspath(p) };
    let n = wave.len();
    let fb = bounds(o.flux_boundaries, n)?;
    let sb = bounds(o.sigma_boundaries, n)?;
    let vb = bounds(o.v0_boundaries, n)?;
    if n == 0 { return Err("ValueError: zero-size array to reduction operation minimum which has no identity".into()); }
    // ndarray.min/max propagate NaN
    let fold = |f: fn(f64, f64) -> f64| wave.iter().copied().reduce(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { f(a, b) }).unwrap();
    let wl_chunk = format!("{}_{}", py_int_str(fold(f64::min).floor())?, py_int_str(fold(f64::max).ceil())?);
    let config_filename = o.config_filename.clone()
        .unwrap_or_else(|| output_path.join(format!("{wl_chunk}.conf")).to_string_lossy().into_owned());
    print_verbose(&format!("Creating config {config_filename} ..."), Verbose::Int(o.verbose), 1, "\n").map_err(String::from)?;
    if flux.len() != n || sigma.len() != n || v0.len() != n { return Err("IndexError: index out of bounds".into()); }
    let mut cf = EmissionModels::new(None, 0.5, 0.1, false).map_err(|e| format!("{e:?}"))?;
    let i_s: Vec<usize> = if o.sort_by_flux { argsort_stable_desc(flux) } else { (0..flux.len()).collect() };
    let all_eq = |b: &[[f64; 2]], v: f64| b.iter().all(|r| r[0] == v && r[1] == v);
    for &i in &i_s {
        let mut guess = vec![0.0; 9];
        let (mut p0, mut p1, mut fit) = (vec![0.0; 9], vec![0.0; 9], vec![false; 9]);
        guess[0] = wave[i]; guess[1] = flux[i]; guess[2] = sigma[i]; guess[3] = v0[i];
        p0[1] = fb[i][0]; p1[1] = fb[i][1];
        fit[1] = !(fb[i][0] == fb[i][0] && fb[i][1] == fb[i][0]);
        p0[2] = sb[i][0]; p1[2] = sb[i][1];
        fit[2] = !all_eq(&sb, sb[i][0]); // whole array, as in the reference
        p0[3] = vb[i][0]; p1[3] = vb[i][1];
        fit[3] = !all_eq(&vb, vb[i][0]); // whole array, as in the reference
        cf.add_model("eline", &mut guess, fit, p0, p1, vec![-1; 9], 9).map_err(|e| format!("{e:?}"))?;
    }
    if let Some(order) = o.polynomial_order {
        let n = order + 1;
        let mut guess = vec![0.0; 9];
        let (mut p0, mut p1, mut fit) = (vec![0.0; 9], vec![0.0; 9], vec![false; 9]);
        let cg: Vec<f64> = match (n, o.polynomial_coeff_guess) {
            (_, None) => return Err("TypeError: polynomial_coeff_guess is None".into()),
            (1, Some(g)) => g.iter().map(|x| x + 0.0).collect(),
            (_, Some(g)) => g.to_vec(),
        };
        if n < 0 { return Err(format!("ValueError: negative dimensions are not allowed ({n})")); }
        let cb = bounds(o.polynomial_coeff_boundaries, n as usize)?;
        for (i, (g, b)) in cg.iter().zip(&cb).enumerate() {
            if i >= 9 { return Err("IndexError: index 9 is out of bounds for axis 0 with size 9".into()); }
            guess[i] = *g; p0[i] = b[0]; p1[i] = b[1];
            fit[i] = !(b[0] == b[0] && b[1] == b[0]);
        }
        cf.add_model("poly1d", &mut guess, fit, p0, p1, vec![-1; 9], 9).map_err(|e| format!("{e:?}"))?;
    }
    crate::gas_output::config_print(&cf, None, Some(Path::new(&config_filename)), o.verbose).map_err(|e| format!("{e:?}"))?;
    Ok((config_filename, wl_chunk.replace('_', " ")))
}

/// `chunks` argument of `detect_create_ConfigEmissionModel`.
#[derive(Clone, Debug)]
pub enum Chunks { N(i64), List(Vec<(f64, f64)>), Other }

#[derive(Clone, Debug)]
pub struct DetectOpts<'a> {
    pub sigma_guess: f64,
    pub redshift: f64,
    pub chunks: Chunks,
    pub flux_boundaries_fact: [f64; 2],
    pub sigma_boundaries_fact: [f64; 2],
    pub v0_boundaries_add: [f64; 2],
    pub polynomial_order: Option<i64>,
    pub polynomial_coeff_guess: Option<&'a [f64]>,
    pub polynomial_coeff_boundaries: Option<&'a [[f64; 2]]>,
    pub peak_find_nsearch: i64,
    pub peak_find_threshold: f64,
    pub peak_find_dmin: i64,
    pub output_path: Option<&'a Path>,
    pub label: Option<&'a str>,
    pub crossmatch_list_filename: Option<&'a Path>,
    pub crossmatch_absdmax_aa: f64,
    pub crossmatch_redshift_search_boundaries: Option<(f64, f64)>,
    pub crossmatch_redshift_search_step: f64,
    pub sort_by_flux: bool,
    pub verbose: i64,
}

impl Default for DetectOpts<'_> {
    fn default() -> Self {
        Self { sigma_guess: 2.5, redshift: 0.0, chunks: Chunks::N(5), flux_boundaries_fact: [0.001, 1000.0],
               sigma_boundaries_fact: [0.1, 2.0], v0_boundaries_add: [-50.0, 50.0], polynomial_order: None,
               polynomial_coeff_guess: None, polynomial_coeff_boundaries: None, peak_find_nsearch: 1,
               peak_find_threshold: 2.0, peak_find_dmin: 1, output_path: None, label: None,
               crossmatch_list_filename: None, crossmatch_absdmax_aa: 4.0, crossmatch_redshift_search_boundaries: None,
               crossmatch_redshift_search_step: 0.001, sort_by_flux: false, verbose: 0 }
    }
}

/// (config_filenames, wl_eff_chunks, wave_peaks_tot, wave_peaks_tot_corr)
pub type Detected = (Vec<String>, Vec<String>, Vec<f64>, Vec<f64>);

/// `detect_create_ConfigEmissionModel(wave, flux, ..., plot=0)`. `Ok(None)` is the reference's
/// "unable to identify chunks" return. Plotting is not ported.
pub fn detect_create_config_emission_model(wave: &[f64], flux: &[f64], o: &DetectOpts) -> Result<Option<Detected>, String> {
    use crate::dap_misc::{print_verbose, Verbose};
    use crate::npcompat::py_repr_f64;
    let pv = |t: &str| print_verbose(t, Verbose::Int(o.verbose), 1, "\n").map_err(String::from);
    let output_path = match o.output_path { None => std::env::current_dir().unwrap(), Some(p) => py_abspath(p) };
    let n = wave.len();
    let ranges: Vec<(usize, usize)> = match &o.chunks {
        Chunks::N(c) => {
            if *c == 0 { return Err("ZeroDivisionError: division by zero".into()); }
            let step = (n as f64 / *c as f64).trunc() as i64;
            if step == 0 { return Err("ValueError: range() arg 3 must not be zero".into()); }
            let mut v = Vec::new();
            if step > 0 {
                let mut i = 0usize;
                while i < n {
                    let mut e = i + step as usize;
                    if e >= n { e = n - 1; }
                    if e > i { v.push((i, e)); }
                    i += step as usize;
                }
            }
            v
        }
        Chunks::List(_) => vec![],
        Chunks::Other => { println!("[detect_create_ConfigEmissionModel()]: unable to identify chunks"); return Ok(None); }
    };
    let chunk_data: Vec<(Vec<f64>, Vec<f64>)> = match &o.chunks {
        Chunks::List(l) => l.iter().filter_map(|&(lo, hi)| {
            let idx: Vec<usize> = (0..n).filter(|&i| wave[i] > lo && wave[i] < hi).collect();
            (!idx.is_empty()).then(|| (idx.iter().map(|&i| wave[i]).collect(), idx.iter().map(|&i| flux[i]).collect()))
        }).collect(),
        _ => ranges.iter().map(|&(a, b)| (wave[a..b].to_vec(), flux[a..b].to_vec())).collect(),
    };
    let mut redshift = o.redshift;
    let (mut config_filenames, mut wl_eff_chunks, mut tot, mut tot_corr) = (vec![], vec![], vec![], vec![]);
    let sqrt2pi = crate::redshift::np_scalar_pow(2.0 * std::f64::consts::PI, 0.5);
    for (wl, fl) in &chunk_data {
        let wl_chunk = format!("{}_{}", py_int_str(wl[0].floor())?, py_int_str(wl[wl.len() - 1].ceil())?);
        let name = match o.label { None => format!("autodetect.{wl_chunk}.conf"), Some(l) => format!("{l}.autodetect.{wl_chunk}.conf") };
        let config_filename = output_path.join(name).to_string_lossy().into_owned();
        pv(&format!("Analyzing chunk {} ...", wl_chunk.replace('_', " ")))?;
        let mut log = Vec::new();
        if o.peak_find_nsearch < 0 { return Err("peak_finder: negative nsearch not supported".into()); }
        let p = crate::redshift::peak_finder(wl, fl, o.peak_find_nsearch as usize, o.peak_find_threshold, o.peak_find_dmin,
                                             o.verbose >= 1, &mut log);
        for l in &log { println!("{l}"); }
        let mut final_eml: Vec<f64> = p.wave_hyperb.clone();
        let mut final_corr: Vec<f64> = p.wave_hyperb.iter().map(|w| w / (1.0 + redshift)).collect();
        let mut final_flux: Vec<f64> = p.flux.clone();
        let mut v0_cross: Option<Vec<f64>> = None;
        if let (Some(list), true) = (o.crossmatch_list_filename, !final_corr.is_empty()) {
            pv("-- List crossmatch currently under develpment.")?;
            if let Some((zmin, zmax)) = o.crossmatch_redshift_search_boundaries {
                pv("-- List crossmatch: looking for best redshift...")?;
                let zs = crate::decompose::np_arange(zmin, zmax, o.crossmatch_redshift_search_step);
                let mut nm = Vec::with_capacity(zs.len());
                for &z in &zs {
                    let r = crate::redshift::list_eml_compare(&p.wave_hyperb, list, z, o.crossmatch_absdmax_aa, 0)?;
                    nm.push(r.final_assoc_peaks.len());
                }
                if nm.is_empty() { return Err("ValueError: attempt to get argmax of an empty sequence".into()); }
                let mx = *nm.iter().max().unwrap();
                let best = zs[nm.iter().position(|&v| v == mx).unwrap()];
                pv(&format!("-- List crossmatch: best redshift for the emission lines: {}", py_repr_f64(best)))?;
                redshift = best;
            }
            let r = crate::redshift::list_eml_compare(&p.wave_hyperb, list, redshift, o.crossmatch_absdmax_aa, o.verbose)?;
            if r.names.is_none() {
                return Err("ValueError: not enough values to unpack (expected 4, got 3)".into());
            }
            final_corr = r.final_wave.clone();
            final_eml = r.ifinal_assoc_peaks.iter().map(|&i| p.wave_hyperb[i as usize]).collect();
            final_flux = r.ifinal_assoc_peaks.iter().map(|&i| p.flux[i as usize]).collect();
            v0_cross = Some(final_eml.iter().zip(&final_corr).map(|(a, b)| crate::C * (a / b - 1.0)).collect());
        }
        if !final_corr.is_empty() {
            config_filenames.push(config_filename.clone());
            let left = (final_corr[0] - 10.0).trunc();
            let right = (final_corr[final_corr.len() - 1] + 10.0).trunc();
            wl_eff_chunks.push(format!("{} {}", py_int_str(left)?, py_int_str(right)?));
            tot.extend_from_slice(&final_eml);
            tot_corr.extend_from_slice(&final_corr);
            let mut pars: [Vec<f64>; 4] = Default::default();
            let (mut sb, mut fb, mut vb) = (vec![], vec![], vec![]);
            for (i, (&wp, &fp)) in final_corr.iter().zip(&final_flux).enumerate() {
                let fg = fp * o.sigma_guess * sqrt2pi;
                let v0 = match &v0_cross { None => redshift * crate::C, Some(v) => v[i] };
                pars[0].push(wp); pars[1].push(o.sigma_guess); pars[2].push(fg); pars[3].push(v0);
                sb.push([o.sigma_guess * o.sigma_boundaries_fact[0], o.sigma_guess * o.sigma_boundaries_fact[1]]);
                fb.push([fg * o.flux_boundaries_fact[0], fg * o.flux_boundaries_fact[1]]);
                vb.push([v0 + o.v0_boundaries_add[0], v0 + o.v0_boundaries_add[1]]);
            }
            let co = CreateConfigOpts {
                flux_boundaries: Some(&fb), sigma_boundaries: Some(&sb), v0_boundaries: Some(&vb), sort_by_flux: o.sort_by_flux,
                config_filename: Some(config_filename), polynomial_order: o.polynomial_order,
                polynomial_coeff_guess: o.polynomial_coeff_guess, polynomial_coeff_boundaries: o.polynomial_coeff_boundaries,
                output_path: Some(&output_path), verbose: o.verbose,
            };
            create_config_emission_model(&pars[0], &pars[2], &pars[1], &pars[3], &co)?;
        }
    }
    Ok(Some((config_filenames, wl_eff_chunks, tot, tot_corr)))
}

/// `ConfigEmissionModel._new_load()` (unused by `__init__`, inventoried). The pinned method builds its
/// loadtxt dtype with the bare name `float64`, which `gas_tools` never imports: on reaching the first
/// model block it raises `NameError: name 'float64' is not defined`. Before that it sets chi_goal,
/// chi_step and n_free_param = 0. With no model block it prints the verbose lines and returns.
pub fn new_load(cf: &mut EmissionModels, filename: &Path, verbose: crate::dap_misc::Verbose) -> Result<(), String> {
    use crate::dap_misc::print_verbose;
    let raw = std::fs::read(filename).map_err(|e| format!("OSError: {e}"))?;
    let text = String::from_utf8(raw).map_err(|_| "UnicodeDecodeError".to_string())?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines = text.split_inclusive('\n');
    let first = lines.next().unwrap_or("");
    let t: Vec<&str> = first.split_whitespace().collect();
    if t.len() < 4 { return Err(format!("ValueError: not enough values to unpack (expected 4, got {})", t.len())); }
    if t.len() > 4 { return Err("ValueError: too many values to unpack (expected 4)".into()); }
    cf.chi_goal = crate::redshift::py_float_token(t[2])?;
    cf.chi_step = crate::redshift::py_float_token(t[3])?;
    cf.free = 0;
    for l in lines {
        if matches!(l.trim(), "eline" | "poly1d") {
            return Err("NameError: name 'float64' is not defined".into());
        }
    }
    let falsy = matches!(verbose, crate::dap_misc::Verbose::None | crate::dap_misc::Verbose::Bool(false))
        || matches!(verbose, crate::dap_misc::Verbose::Int(0)) || matches!(verbose, crate::dap_misc::Verbose::Float(v) if v == 0.0);
    if !falsy {
        print_verbose(&format!("{} models to fit", t[1]), verbose, 1, "\n").map_err(String::from)?;
        print_verbose(&format!("{} free parameters", cf.free), verbose, 1, "\n").map_err(String::from)?;
    }
    Ok(())
}
