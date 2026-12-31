//! `lvmdap/_cmdline/dap_clean_st_mw.py::measure_mw_foreground` (pinned 8d55494): remeasure the subtracted Milky
//! Way plane of the Local Volume refit with the PM, NP, PEK and BEST stages of `lvm-dap-conf`.
//!
//! Inputs are given as the NumPy arrays of the reference:
//! - `model` (the MW model plane), `stellar` (the `model_spec` plane): rows of the MODEL image, widened to float64
//!   (`np.asarray(..., dtype=float)` in the reference);
//! - `variance` float64 (`error**2`); `bad` the MASK after star cleaning;
//! - `lsf` the SFrame LSF / 2.354 in its NumPy dtype ([`Lsf`]: float32 for SFrames), whose masked median keeps it;
//! - `info` the INFO dict of the first pass with the overrides of `main` (`sigma`, `sigma_gas`, `fiber_workers`).
//!
//! `random_seed` None (OS entropy in the reference) is refused: comparisons use a fixed seed.

use crate::dap_conf::{add_sigma_mtable_rows, best_model, line_mtable, mcol_f, merge_tab_into, model_err, pek_err, pm_cluster_args,
                      tab_to_mtable, write_back_floats};
use crate::lines::ElRow;
use crate::py_ns::{py_float, py_int, str_to_bool, Ns};
use crate::pyyaml_dump::PyVal;
use crate::strong_priority::{MCol, MData, MTable};

const C_KMS: f64 = 299792.458;

/// The LSF array in its NumPy dtype (rows of `nw`).
pub enum Lsf { F32(Vec<Vec<f32>>), F64(Vec<Vec<f64>>) }

/// A PT `id` column: text (SFrames) or integers.
#[derive(Clone)]
pub enum PtIds { Str(Vec<String>), Int(Vec<i64>) }

impl PtIds {
    fn len(&self) -> usize { match self { PtIds::Str(v) => v.len(), PtIds::Int(v) => v.len() } }
    fn data(&self, rows: std::ops::Range<usize>) -> MData {
        match self { PtIds::Str(v) => MData::Str(v[rows].to_vec()), PtIds::Int(v) => MData::I64(v[rows].to_vec()) }
    }
}

pub struct MwInputs<'a> {
    pub wave: &'a [f64],
    pub model: &'a [Vec<f64>],
    pub variance: &'a [Vec<f64>],
    pub bad: &'a [Vec<bool>],
    pub lsf: &'a Lsf,
    pub stellar: &'a [Vec<f64>],
    pub pt_id: &'a PtIds,
    pub pt_ra: &'a [f64],
    pub pt_dec: &'a [f64],
    pub info: &'a Ns,
}

/// The returned dict in order: NP, PM, PEK, BEST.
pub struct MwTables { pub np: MTable, pub pm: MTable, pub pek: MTable, pub best: MTable }

fn get<'a>(info: &'a Ns, k: &str) -> Option<&'a PyVal> { info.get(k) }

/// `float(info.get(k, default))`.
fn float_get(info: &Ns, k: &str, default: f64) -> Result<f64, String> {
    match get(info, k) { None => Ok(default), Some(v) => py_float(v) }
}

/// `info.get(k)` as an optional float (None stays None).
fn opt_float(info: &Ns, k: &str) -> Result<Option<f64>, String> {
    match get(info, k) { None | Some(PyVal::None) => Ok(None), Some(v) => py_float(v).map(Some) }
}

/// `settings.<k>[i]` of a list attribute.
fn list_item(info: &Ns, k: &str, i: usize) -> Result<f64, String> {
    match get(info, k) {
        None => Err(format!("AttributeError: 'types.SimpleNamespace' object has no attribute '{k}'")),
        Some(PyVal::List(v)) | Some(PyVal::Tuple(v)) => py_float(v.get(i).ok_or("IndexError: list index out of range")?),
        Some(_) => Err(format!("Unsupported: settings.{k} is not a list")),
    }
}

fn attr_str(info: &Ns, k: &str) -> Result<String, String> {
    match get(info, k) {
        None => Err(format!("AttributeError: 'types.SimpleNamespace' object has no attribute '{k}'")),
        Some(v) => crate::pyyaml_dump::py_str(v),
    }
}

/// `np.ma.median(np.ma.array(lsf, mask=~valid), axis=0).filled(np.nan)` in float32: per column the median of the
/// valid values, the mean of the two middle ones for an even count computed in float32 (`(lo + hi) / 2`); NaN where
/// no value is valid.
fn masked_median_f32(rows: &[Vec<f32>], valid: &[Vec<bool>], nw: usize) -> Vec<f32> {
    (0..nw).map(|k| {
        let mut v: Vec<f32> = rows.iter().zip(valid).filter(|(_, m)| m[k]).map(|(r, _)| r[k]).collect();
        if v.is_empty() { return f32::NAN; }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0f32 }
    }).collect()
}

fn masked_median_f64(rows: &[Vec<f64>], valid: &[Vec<bool>], nw: usize) -> Vec<f64> {
    (0..nw).map(|k| {
        let mut v: Vec<f64> = rows.iter().zip(valid).filter(|(_, m)| m[k]).map(|(r, _)| r[k]).collect();
        if v.is_empty() { return f64::NAN; }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
    }).collect()
}

/// `catalog['blended'] = np.min(separated, axis=1) < 4 * sigma_gas` with `separated = |rest[:, None] - rest|`
/// (float64 of the float32 rest wavelengths) and zeros replaced by inf (duplicate wavelengths are not neighbours).
fn blended_flags(rows: &[ElRow], sigma_gas: f64) -> Vec<bool> {
    let rest: Vec<f64> = rows.iter().map(|r| r.wl as f64).collect();
    rest.iter().map(|&a| {
        let m = rest.iter().map(|&b| { let d = (a - b).abs(); if d == 0.0 { f64::INFINITY } else { d } }).fold(f64::INFINITY, f64::min);
        m < 4.0 * sigma_gas
    }).collect()
}

fn catalog_mtable(rows: &[ElRow], blended: &[bool]) -> MTable {
    let mut t = line_mtable(rows, false);
    t.cols.push(MCol { name: "blended".into(), data: MData::Bool(blended.to_vec()), mask: None });
    t
}

fn nan_columns(t: &mut MTable, prefix: &str) -> Result<(), String> {
    for c in t.cols.iter_mut().filter(|c| c.name.starts_with(prefix)) {
        match &mut c.data {
            MData::F64(v) => v.iter_mut().for_each(|x| *x = f64::NAN),
            MData::F32(v) => v.iter_mut().for_each(|x| *x = f32::NAN),
            _ => return Err("ValueError: cannot convert float NaN to integer".into()),
        }
    }
    Ok(())
}

fn rows_f64(t: &MTable, names: &[String]) -> Vec<Vec<f64>> {
    names.iter().map(|n| mcol_f(t, n).unwrap_or_else(|_| vec![f64::NAN; t.len])).collect()
}

/// `measure_mw_foreground(wave, model, variance, bad, lsf, stellar, pt, info)`.
pub fn measure_mw_foreground(x: &MwInputs) -> Result<MwTables, String> {
    let info = x.info;
    let wave = x.wave;
    let nw = wave.len();
    let nf = x.pt_id.len();
    let scale = float_get(info, "flux_scaling", 1e16)?;
    let gas0: Vec<Vec<f64>> = x.model.iter().map(|r| r.iter().map(|&v| v * scale).collect()).collect();
    let err0: Vec<Vec<f64>> = x.variance.iter().map(|r| r.iter().map(|&v| v.sqrt() * scale).collect()).collect();
    let (lsf_rows, valid_lsf): (Vec<Vec<f64>>, Vec<Vec<bool>>) = match x.lsf {
        Lsf::F32(r) => (r.iter().map(|row| row.iter().map(|&v| v as f64).collect()).collect(),
                        r.iter().map(|row| row.iter().map(|&v| v.is_finite() && v > 0.0).collect()).collect()),
        Lsf::F64(r) => (r.clone(), r.iter().map(|row| row.iter().map(|&v| v.is_finite() && v > 0.0).collect()).collect()),
    };
    let mut fit_bad = vec![vec![false; nw]; nf];
    let mut gas = gas0;
    let mut error = err0;
    for i in 0..nf {
        for k in 0..nw {
            let e = error[i][k];
            let inv = 1.0 / (e * e);
            fit_bad[i][k] = x.bad[i][k] || !valid_lsf[i][k] || !gas[i][k].is_finite() || !e.is_finite() || e <= 0.0 || !inv.is_finite();
            if fit_bad[i][k] { gas[i][k] = f64::NAN; error[i][k] = f64::NAN; }
        }
    }
    let all_valid = valid_lsf.iter().all(|r| r.iter().all(|&b| b));
    let instrument: Vec<Vec<f64>> = if all_valid { lsf_rows } else {
        match x.lsf {
            Lsf::F32(r) => {
                let mean = masked_median_f32(r, &valid_lsf, nw);
                r.iter().zip(&valid_lsf).map(|(row, m)| (0..nw).map(|k| if m[k] { row[k] as f64 } else { mean[k] as f64 }).collect()).collect()
            }
            Lsf::F64(r) => {
                let mean = masked_median_f64(r, &valid_lsf, nw);
                r.iter().zip(&valid_lsf).map(|(row, m)| (0..nw).map(|k| if m[k] { row[k] } else { mean[k] }).collect()).collect()
            }
        }
    };

    let catalog = crate::lines::read_tab_el(&attr_str(info, "emission_lines_file_long")?).map_err(|e| e.to_string())?;
    let sigma_gas = match get(info, "sigma_gas") { None => return Err("AttributeError: 'types.SimpleNamespace' object has no attribute 'sigma_gas'".into()), Some(v) => py_float(v)? };
    let blended = blended_flags(&catalog, sigma_gas);
    let mut catalog_b = catalog.clone();
    for (r, &b) in catalog_b.iter_mut().zip(&blended) { r.blended = b as i64; }
    let span = float_get(info, "max_cluster_span", 300.0)?;
    let adjacent = float_get(info, "max_adjacent_distance", 100.0)?;
    let (clusters, _) = crate::lines::cluster_emission_lines(&catalog_b, span, adjacent).map_err(|e| e.to_string())?;
    let strong_rows = crate::lines::read_tab_el(&attr_str(info, "emission_lines_file")?).map_err(|e| e.to_string())?;
    let strong = crate::lines::select_pm_strong_clusters(&catalog_b, &strong_rows, span, adjacent).map_err(|e| e.to_string())?;
    let z = match get(info, "gas_prior_redshift") { None | Some(PyVal::None) => list_item(info, "redshift", 0)?, Some(v) => py_float(v)? };
    let half_width = match get(info, "gas_map_velocity_half_range_kms") {
        Some(v) => py_float(v)?,
        None => float_get(info, "velocity_tolerance", 100.0)?,
    };
    let fixed = match get(info, "gas_map_fixed_velocity") { None => false, Some(v) => str_to_bool(v)? };
    let workers = match get(info, "fiber_workers") { None => 1, Some(v) => py_int(v)? };
    let n_mc = { let v = match get(info, "N_MC") { None => 30, Some(v) => py_int(v)? }; if v > 30 { v } else { 30 } } as f64;
    let pm_args = pm_cluster_args(info)?;
    let el_ids: Vec<String> = catalog_b.iter().map(|r| r.id.clone()).collect();
    let el_wl: Vec<f64> = catalog_b.iter().map(|r| r.wl as f64).collect();
    let strong_cl: Vec<(Vec<String>, Vec<f64>)> = strong.iter().map(|c| (c.iter().map(|r| r.id.clone()).collect(), c.iter().map(|r| r.wl as f64).collect())).collect();
    let el_cl: Vec<(Vec<String>, Vec<f64>)> = clusters.iter().map(|c| (c.iter().map(|r| r.id.clone()).collect(), c.iter().map(|r| r.wl as f64).collect())).collect();
    let (crval, cdelt) = (wave[0], wave[1] - wave[0]);

    let seed = match get(info, "random_seed") {
        None | Some(PyVal::None) => return Err("Unsupported: measure_mw_foreground without random_seed (OS entropy); compare with a fixed seed".into()),
        Some(v) => py_int(v)?,
    };
    if seed < 0 { return Err("Unsupported: negative random_seed".into()); }
    let run_seed0 = crate::rng::RunSeed(Some((seed as u64, 0)));

    let measure_fiber = |i: usize, ctx: crate::fiber_parallel::WorkerCtx| -> Result<(MTable, MTable), String> {
        let continuum: Vec<f64> = x.stellar[i].iter().map(|&v| v * scale).collect();
        let mut pm = MTable { len: 1, cols: vec![] };
        pm.set_column("id", x.pt_id.data(i..i + 1));
        pm.set_column("id_fib", MData::I64(vec![i as i64]));
        let mut run_seed = run_seed0.clone();
        let mut rng = crate::rng::LegacyRandomState::new(0);
        let saved = run_seed.enter_fiber(2, i as u32, &mut rng);
        let body = (|| -> Result<(Vec<f64>, Vec<String>), String> {
            let mut log = Vec::new();
            let r = crate::pm_clusters::fit_rss_pm_clusters_log(wave, &gas[i], &error[i], &instrument[i], &continuum, &strong_cl, &mut pm, z, &pm_args,
                                                                Some(half_width), fixed, Some(z), Some(&fit_bad[i]), None, true, &mut rng, i as i64, &mut log);
            if !ctx.quiet { for l in &log { print!("{l}"); } }
            r.map_err(|e| format!("{e:?}"))?;
            pm = crate::pm_reconstruct::reconstruct_pm_from_strong(wave, &gas[i], &error[i], &instrument[i], &fit_bad[i], &el_ids, &el_wl, &el_cl,
                                                                   &pm, &continuum, 30.0, None).map_err(|e| format!("{e:?}"))?;
            let to = crate::flux_elines::TabOpts { random_state: run_seed.resolve(None), template_velocity_range: if half_width < 60.0 { half_width } else { 60.0 },
                                                   fixed_velocity: fixed, direct_names: true, ..Default::default() };
            let (data, meta) = crate::flux_elines::flux_elines_rss_ew_cl(&gas[i], 1, nw, crval, cdelt, n_mc, &el_wl, &el_ids, Some(&blended), &[z * C_KMS], &[0.8],
                                                                        Some(&error[i]), Some(&continuum), None, Some(&fit_bad[i]), 0, &to)
                .map_err(|e| match e {
                    crate::flux_elines::FluxElinesError::Value(m) => format!("ValueError: {m}"),
                    crate::flux_elines::FluxElinesError::LinAlg(m) => format!("LinAlgError: {m}"),
                    crate::flux_elines::FluxElinesError::Unsupported(m) => format!("Unsupported: {m}"),
                })?;
            let names = match meta { crate::flux_elines::NpMetadata::Names(v) => v, _ => return Err("Unsupported: NP metadata cards with _direct_names".into()) };
            Ok((data, names))
        })();
        run_seed.exit_fiber(saved, &mut rng);
        let (data, names) = body?;
        if fixed { nan_columns(&mut pm, "e_vel_")?; }
        let mut np_lines = MTable { len: 1, cols: names.iter().zip(&data).map(|(n, &v)| MCol { name: n.clone(), data: MData::F64(vec![v]), mask: None }).collect() };
        np_lines.set_column("id", x.pt_id.data(i..i + 1));
        np_lines.set_column("id_fib", MData::I64(vec![i as i64]));
        // add_emission_fit_quality(pm, ..., create_elines_model_pm(wave, pm)[0], ..., suffix='_pm') and the NP analogue
        let pm_names: Vec<String> = pm.cols.iter().map(|c| c.name.clone()).collect();
        let pm_model = crate::dap_tables::create_elines_model_pm(wave, &pm_names, &rows_f64(&pm, &pm_names), 1, 1.0, false)
            .map_err(|e| format!("{e:?}"))?.swap_remove(0);
        let mut pm_t = crate::rss_adopt_fit::mtable_to_tab(&pm);
        crate::dap_models::add_emission_fit_quality(&mut pm_t, wave, &[gas[i].clone()], &[pm_model], &[error[i].clone()], Some(&[fit_bad[i].clone()]), "_pm")
            .map_err(model_err)?;
        merge_tab_into(&mut pm, &pm_t);
        write_back_floats(&mut pm, &pm_t);
        let np_names: Vec<String> = np_lines.cols.iter().map(|c| c.name.clone()).collect();
        let np_model = crate::dap_tables::create_elines_model_el(wave, &np_names, &rows_f64(&np_lines, &np_names), 1, 1.0, false)
            .map_err(|e| format!("{e:?}"))?.swap_remove(0);
        let mut np_t = crate::rss_adopt_fit::mtable_to_tab(&np_lines);
        crate::dap_models::add_emission_fit_quality(&mut np_t, wave, &[gas[i].clone()], &[np_model], &[error[i].clone()], Some(&[fit_bad[i].clone()]), "")
            .map_err(model_err)?;
        merge_tab_into(&mut np_lines, &np_t);
        write_back_floats(&mut np_lines, &np_t);
        Ok((np_lines, pm))
    };

    println!("# Remeasuring the subtracted MW foreground in {nf} fibers");
    let mut np_acc = crate::table_accumulator::TableAccumulator::new(64)?;
    let mut pm_acc = crate::table_accumulator::TableAccumulator::new(64)?;
    let run = crate::fiber_parallel::fiber_results(&measure_fiber, nf as i64, workers, "lv_c02", false);
    print!("{}", run.stdout);
    for (np_row, pm_row) in run.rows { np_acc.append(np_row)?; pm_acc.append(pm_row)?; }
    if let Some(e) = run.error { return Err(e); }
    let mut np_lines = np_acc.finish()?;
    let mut pm = pm_acc.finish()?;

    let sn_cut = match get(info, "SN_CUT") { None => return Err("AttributeError: 'types.SimpleNamespace' object has no attribute 'SN_CUT'".into()), Some(v) => py_float(v)? };
    let (velocity, dispersion) = crate::gas_velocity_map::interpolate_ha_kinematics(x.pt_ra, x.pt_dec, &pm, sn_cut, "Halpha_6562.85")?;
    let center = z * C_KMS;
    let velocity: Vec<f64> = velocity.iter().map(|&v| if v.is_finite() { v } else { center }).collect();
    let sigma3 = list_item(info, "sigma", 3)?;
    let restart = match get(info, "pek_halpha_restart") { None => false, Some(v) => str_to_bool(v)? };
    let po = crate::pek_tools::PekOptions {
        lsf_spectrum: Some(instrument.clone()), bad_pixel_mask: Some(fit_bad.clone()),
        fixed_velocity: if fixed { Some(vec![center; nf]) } else { None },
        map_velocity_bounds: Some(vec![[center - half_width, center + half_width]; nf]),
        restart_velocity: if restart { Some(vec![center; nf]) } else { None },
        velocity_tolerance: opt_float(info, "pek_velocity_tolerance")?, dispersion_tolerance: opt_float(info, "pek_dispersion_tolerance")?,
        velocity_start: match get(info, "pek_velocity_start") { None => "np_weighted".into(), Some(v) => crate::pyyaml_dump::py_str(v)? },
        np_weighted_halfwidth: float_get(info, "pek_np_weighted_halfwidth", 20.0)?,
        flux_lower_nsigma: opt_float(info, "pek_flux_lower_nsigma")?, fit_padding: float_get(info, "pek_fit_padding", 20.0)?,
        max_cluster_span: float_get(info, "pek_max_cluster_span", 75.0)?, max_adjacent_distance: float_get(info, "pek_max_adjacent_distance", 25.0)?,
        fiber_workers: workers, sigma_max_kms: Some(sigma3), sigma_gas: Some(sigma_gas),
        line_window_n_sigma: float_get(info, "line_group_window_n_sigma", 3.0)?, fit_validity_n_sigma: float_get(info, "best_degenerate_n_sigma", 2.0)?,
        ..crate::pek_tools::PekOptions::default()
    };
    let cat_m = catalog_mtable(&catalog, &blended);
    let out = crate::pek_tools::fit_pek_rss(&gas, &error, &velocity, &dispersion, &cat_m, &pm, &np_lines, wave, &po).map_err(pek_err)?;
    for l in &out.printed { print!("{l}"); }
    let mut pek = out.result;
    pek.set_column("id", x.pt_id.data(0..nf));
    let mut pek_t = crate::rss_adopt_fit::mtable_to_tab(&pek);
    crate::dap_models::add_emission_fit_quality(&mut pek_t, wave, &gas, &out.model, &error, Some(&fit_bad), "_pek").map_err(model_err)?;
    merge_tab_into(&mut pek, &pek_t);
    write_back_floats(&mut pek, &pek_t);
    drop(out.model);
    add_sigma_mtable_rows(&mut np_lines, wave, &instrument, "")?;
    add_sigma_mtable_rows(&mut pm, wave, &instrument, "_pm")?;
    add_sigma_mtable_rows(&mut pek, wave, &instrument, "_pek")?;

    // select_best_emission_lines(catalog, np_lines, pm, pek, ...)
    use crate::dap_models::LineRef;
    let refs: Vec<LineRef> = catalog.iter().map(|r| LineRef { id: r.id.clone(), wl: r.wl as f64 }).collect();
    let cl: Vec<Vec<LineRef>> = clusters.iter().map(|c| c.iter().map(|r| LineRef { id: r.id.clone(), wl: r.wl as f64 }).collect()).collect();
    let retain = match get(info, "retain_partial") { None => false, Some(v) => str_to_bool(v)? };
    let mut tabs: [Option<crate::dap_models::Tab>; 3] = [Some(crate::rss_adopt_fit::mtable_to_tab(&np_lines)), Some(crate::rss_adopt_fit::mtable_to_tab(&pm)),
                                                         Some(crate::rss_adopt_fit::mtable_to_tab(&pek))];
    let ba = crate::dap_models::BestArgs { wl: wave, gas: &gas, err: &error, bad: Some(&fit_bad), clusters: Some(&cl), excluded: None, limits: &[],
                                           retain_partial: retain };
    let b = crate::dap_models::select_best_emission_lines(&refs, &mut tabs, &ba).map_err(model_err)?;
    let [t_np, t_pm, t_pek] = tabs;
    write_back_floats(&mut np_lines, &t_np.unwrap());
    write_back_floats(&mut pm, &t_pm.unwrap());
    write_back_floats(&mut pek, &t_pek.unwrap());
    let mut best = crate::two_component::best_to_mtable(&b, [Some(&np_lines), Some(&pm), Some(&pek)], nf);

    let anchor_name = "vel_Halpha_6562.85_best";
    let anchor0: Vec<f64> = match best.get(anchor_name) {
        Some(c) => { let v = mcol_f(&best, anchor_name)?; match &c.mask { Some(m) => v.iter().zip(m).map(|(&x, &mk)| if mk { f64::NAN } else { x }).collect(), None => v } }
        None => vec![f64::NAN; nf],
    };
    let anchor: Vec<f64> = anchor0.iter().map(|&a| if a.is_finite() { a } else { center }).collect();
    let keys = crate::strong_priority::line_keys(&el_ids, &el_wl);
    let mut best_t = crate::rss_adopt_fit::mtable_to_tab(&best);
    crate::gas_width_degen::correct_degenerate_best_groups(&mut best_t, &keys, wave, &gas, &error, &fit_bad, &instrument, &anchor, (sigma3, Some(sigma_gas)),
        float_get(info, "line_group_n_resolution", 3.0)?, float_get(info, "line_group_window_n_sigma", 3.0)?, float_get(info, "best_degenerate_n_sigma", 2.0)?,
        float_get(info, "best_degenerate_min_visible", 0.1)?)?;
    write_back_floats(&mut best, &best_t);
    let model = best_model(&best, wave)?;
    let methods: Vec<Vec<String>> = best.cols.iter().filter(|c| c.name.starts_with("best_method_") && c.name.ends_with("_best"))
        .map(|c| match &c.data { MData::Str(v) => v.clone(), _ => vec![String::new(); nf] }).collect();
    let (chi, rms) = crate::dap_models::add_best_global_quality(&methods, nf, &gas, &model, &error, &fit_bad).map_err(model_err)?;
    best.set_column("X_sq_BEST", MData::F64(chi));
    best.set_column("RMS_BEST", MData::F64(rms));
    let _ = tab_to_mtable;
    Ok(MwTables { np: np_lines, pm, pek, best })
}
