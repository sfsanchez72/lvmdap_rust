//! Exact translation of `load_input_data` (`dap_core.py:2014-2275`) for the LVM-frame branch, and of
//! `repair_masked_rss_spectra` (`dap_tools.py:909-989`).
//!
//! Translated: the LVMCFrame branch (`not in_cube`, `not lvmsim`, `not in_rss`), the mean LSF, the bad-pixel
//! map, and both `mask_to_val` branches. Not yet translated (explicit error): `--in_cube`, `--lvmsim`, `--in_rss`
//! (needs `read_MaStar_PT`/`read_RSS_PT`) and `--remask` (`detect_lvm_artifacts`).
use crate::npcompat::{nanmedian_axis0, np_interp, np_median, py_fixed, py_repr_f64};
use crate::readers::{load_lvm_rss, read_pt, Arr, HeaderSubset, LoadOptions, PtTable};
use fitsio::FitsFile;
use std::error::Error;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The subset of `args` read by `load_input_data`.
#[derive(Clone, Debug)]
pub struct InputArgs {
    pub lvm_file: String,
    pub in_cube: bool,
    pub lvmsim: bool,
    pub in_rss: bool,
    pub remask: bool,
    pub sigma_gas: f64,
}

pub struct InputData {
    pub wl: Vec<f64>,
    pub flux: Arr,
    pub eflux: Arr,
    pub hdr: HeaderSubset,
    pub lsf: Arr,
    pub tab_pt: PtTable,
    pub lsf_mean: Arr,
    pub input_mask: Arr,
    pub bad_pixels: Vec<bool>,
    pub nrow: usize,
    pub ncol: usize,
    pub log: Vec<String>,
}

fn as_f64(a: &Arr) -> Result<Vec<f64>> {
    Ok(match a {
        Arr::F64(v) => v.clone(),
        Arr::F32(v) => v.iter().map(|&x| x as f64).collect(),
        other => return Err(format!("dtype {} not yet replicated", other.dtype()).into()),
    })
}

fn finite_and_positive(a: &Arr) -> Result<(Vec<bool>, Vec<bool>)> {
    Ok(match a {
        Arr::F64(v) => (v.iter().map(|x| x.is_finite()).collect(), v.iter().map(|&x| x <= 0.0).collect()),
        Arr::F32(v) => (v.iter().map(|x| x.is_finite()).collect(), v.iter().map(|&x| x <= 0.0).collect()),
        other => return Err(format!("dtype {} not yet replicated", other.dtype()).into()),
    })
}

/// `repair_masked_rss_spectra(flux, eflux, bad_pixels, error_inflation)`; returns float64 copies.
pub fn repair_masked_rss_spectra(flux: &Arr, eflux: &Arr, bad: &[bool], ncol: usize, error_inflation: f64)
    -> Result<(Vec<f64>, Vec<f64>)> {
    let mut f = as_f64(flux)?;
    let mut e = as_f64(eflux)?;
    if f.len() != e.len() || f.len() != bad.len() || ncol == 0 || f.len() % ncol != 0 {
        return Err("ValueError: flux, eflux, bad_pixels must have identical 2D shapes".into());
    }
    let nrow = f.len() / ncol;
    let good: Vec<bool> = (0..f.len()).map(|i| !bad[i] && f[i].is_finite() && e[i].is_finite() && e[i] > 0.0).collect();
    // base_error = float(np.nanmedian(eflux[good])) if any else 1.0
    let typical: Vec<f64> = (0..f.len()).filter(|&i| good[i]).map(|i| e[i]).collect();
    let mut base_error = if typical.is_empty() {
        1.0
    } else {
        np_median(&typical) // _nanmedian1d: no NaN can remain here, so this is np.median
    };
    if !base_error.is_finite() || base_error <= 0.0 {
        base_error = 1.0;
    }
    let x: Vec<f64> = (0..ncol).map(|i| i as f64).collect();
    let mut fallback: Option<Vec<f64>> = None;
    for j in 0..nrow {
        let row = j * ncol..(j + 1) * ncol;
        let gj = &good[row.clone()];
        if gj.iter().all(|&g| g) {
            continue;
        }
        let valid_idx: Vec<f64> = (0..ncol).filter(|&i| gj[i]).map(|i| x[i]).collect();
        if !valid_idx.is_empty() {
            let fp: Vec<f64> = (0..ncol).filter(|&i| gj[i]).map(|i| f[row.start + i]).collect();
            let xb: Vec<f64> = (0..ncol).filter(|&i| !gj[i]).map(|i| x[i]).collect();
            let vals = np_interp(&xb, &valid_idx, &fp);
            for (k, i) in (0..ncol).filter(|&i| !gj[i]).enumerate() {
                f[row.start + i] = vals[k];
            }
        } else {
            if fallback.is_none() {
                // np.nanmedian(np.where(good, flux, nan), axis=0); good pixels are never modified
                let masked: Vec<f64> = (0..f.len()).map(|i| if good[i] { f[i] } else { f64::NAN }).collect();
                let fb = nanmedian_axis0(&masked, ncol);
                let gw: Vec<usize> = (0..ncol).filter(|&i| fb[i].is_finite()).collect();
                fallback = Some(if gw.is_empty() {
                    vec![0.0; ncol]
                } else {
                    let xp: Vec<f64> = gw.iter().map(|&i| i as f64).collect();
                    let fp: Vec<f64> = gw.iter().map(|&i| fb[i]).collect();
                    np_interp(&x, &xp, &fp)
                });
            }
            f[row.clone()].copy_from_slice(fallback.as_ref().unwrap());
        }
        let local: Vec<f64> = (0..ncol).filter(|&i| gj[i]).map(|i| e[row.start + i]).collect();
        let local_error = if local.is_empty() { base_error } else { np_median(&local) };
        // Python max(a, b) returns a unless b > a
        let m = if base_error > local_error { base_error } else { local_error };
        let v = m * error_inflation;
        for i in 0..ncol {
            if !gj[i] {
                e[row.start + i] = v;
            }
        }
    }
    Ok((f, e))
}

/// `load_input_data(args, ny_range, nx_range, sky_hack, mask_to_val, flux_scale)`.
pub fn load_input_data(args: &InputArgs, ny_range: Option<(i64, i64)>, nx_range: Option<(i64, i64)>,
                       sky_hack: bool, mask_to_val: bool, flux_scale: f64) -> Result<InputData> {
    if args.in_cube {
        return Err("--in_cube branch (load_3dcubegen_cube) not yet translated".into());
    }
    if args.lvmsim {
        return Err("--lvmsim branch (load_LVMSIM_rss) not yet translated".into());
    }
    if args.in_rss {
        return Err("--in_rss branch (read_MaStar_PT/read_RSS_PT) not yet translated".into());
    }
    let mut log = vec!["# Reading data in the LVMCFrame format...".to_string()];
    let o = LoadOptions { m2a: 1.0, flux_scale, ny_range, nx_range, sky_hack, get_lsf: true, get_mask: true };
    let r = load_lvm_rss(&args.lvm_file, &o)?;
    log.extend(r.log.iter().cloned());
    let mut wl = r.wl;
    if np_median(&wl) < 1.0 {
        wl = wl.iter().map(|&w| w * 10e9).collect();
    }
    let pt = read_pt(&args.lvm_file, "none", false, ny_range)?;
    log.push(format!("# Mean wavelength {}", py_repr_f64(np_median(&wl))));
    let (nrow, ncol) = (r.nrow, r.ncol);

    // 2. mean LSF from the untrimmed LSF extension of the file
    let lsf_mean = match raw_lsf_nanmedian(&args.lvm_file) {
        Ok(a) => a,
        Err(_) => Arr::F64(vec![args.sigma_gas * 1.0; ncol]),
    };

    // 3. bad pixels
    let input_mask = r.mask.ok_or("load_LVM_rss returned no mask")?;
    let im: Vec<bool> = match &input_mask {
        // `input_mask != 0` for any dtype (NaN != 0 is True in NumPy and in Rust)
        Arr::U8(v) => v.iter().map(|&m| m != 0).collect(),
        Arr::I16(v) => v.iter().map(|&m| m != 0).collect(),
        Arr::I32(v) => v.iter().map(|&m| m != 0).collect(),
        Arr::I64(v) => v.iter().map(|&m| m != 0).collect(),
        Arr::F32(v) => v.iter().map(|&m| m != 0.0).collect(),
        Arr::F64(v) => v.iter().map(|&m| m != 0.0).collect(),
    };
    if im.len() != nrow * ncol {
        return Err("ValueError: MASK shape != FLUX shape".into());
    }
    if args.remask {
        return Err("--remask (detect_lvm_artifacts) not yet translated".into());
    }
    let (ff, _) = finite_and_positive(&r.flux)?;
    let (ef, ep) = finite_and_positive(&r.eflux)?;
    let bad: Vec<bool> = (0..im.len()).map(|i| im[i] || !ff[i] || !ef[i] || ep[i]).collect();
    let nbad = bad.iter().filter(|&&b| b).count();
    let mean = nbad as f64 / bad.len() as f64;
    log.push(format!("# DRP MASK / invalid data: {} / {} pixels ({}%)", nbad, bad.len(), py_fixed(100.0 * mean, 3)));
    let (flux, eflux) = if mask_to_val {
        let (f, e) = repair_masked_rss_spectra(&r.flux, &r.eflux, &bad, ncol, 1e6)?;
        (Arr::F64(f), Arr::F64(e))
    } else {
        let mut f = as_f64(&r.flux)?;
        let mut e = as_f64(&r.eflux)?;
        for i in 0..bad.len() {
            if bad[i] {
                f[i] = f64::NAN;
                e[i] = f64::NAN;
            }
        }
        (Arr::F64(f), Arr::F64(e))
    };
    log.push("# Reading input fits file finished...".to_string());
    Ok(InputData { wl, flux, eflux, hdr: r.hdr, lsf: r.lsf.ok_or("no LSF")?, tab_pt: pt, lsf_mean,
                   input_mask, bad_pixels: bad, nrow, ncol, log })
}

/// Prefix of the log entries that stand for a `memory_diagnostics.report` checkpoint (never printed as text).
pub const MEM_MARK: &str = "\u{1}MEM ";

/// `np.nanmedian(fits.open(f)['LSF'].data, axis=0) / 2.354` in the LSF dtype.
fn raw_lsf_nanmedian(path: impl AsRef<Path>) -> Result<Arr> {
    let mut f = FitsFile::open(path.as_ref())?;
    let h = f.hdu("LSF")?;
    let (a, shape) = crate::readers::read_any(&mut f, &h)?;
    if shape.len() != 2 {
        return Err("LSF is not 2-D".into());
    }
    let ncol = shape[1];
    Ok(match a {
        Arr::F32(v) => Arr::F32(nanmedian_axis0(&v, ncol).into_iter().map(|x| x / 2.354_f32).collect()),
        Arr::F64(v) => Arr::F64(nanmedian_axis0(&v, ncol).into_iter().map(|x| x / 2.354).collect()),
        other => return Err(format!("LSF dtype {} not yet replicated", other.dtype()).into()),
    })
}

/// Configuration read by the `dap.py:420-509` block (resolved `args` values).
#[derive(Clone, Debug)]
pub struct PrepConfig {
    pub emission_lines_file: String,
    pub emission_lines_file_long: String,
    pub mask_file: Option<String>,
    pub sky_lines_file: Option<String>,
    pub sky_half_width: Option<f64>,
    pub sky_lsf_factor: f64,
    pub sigma_gas: f64,
    pub max_cluster_span: f64,
    pub max_adjacent_distance: f64,
}

pub struct Prepared {
    pub data: InputData,
    pub general_wave_mask: Vec<bool>,
    pub tab_el_strong: Vec<crate::lines::ElRow>,
    pub tab_el: Vec<crate::lines::ElRow>,
    pub el_cluster_id: Vec<i64>,
    pub el_clusters: Vec<Vec<crate::lines::ElRow>>,
    pub pm_strong_clusters: Vec<Vec<crate::lines::ElRow>>,
}

fn take_rows<T: Clone>(v: &[T], ncol: usize, keep: &[bool]) -> Vec<T> {
    keep.iter().enumerate().filter(|(_, &k)| k).flat_map(|(r, _)| v[r * ncol..(r + 1) * ncol].iter().cloned()).collect()
}

fn take_rows_arr(a: &Arr, ncol: usize, keep: &[bool]) -> Result<Arr> {
    Ok(match a {
        Arr::F64(v) => Arr::F64(take_rows(v, ncol, keep)),
        Arr::F32(v) => Arr::F32(take_rows(v, ncol, keep)),
        Arr::U8(v) => Arr::U8(take_rows(v, ncol, keep)),
        Arr::I16(v) => Arr::I16(take_rows(v, ncol, keep)),
        Arr::I32(v) => Arr::I32(take_rows(v, ncol, keep)),
        Arr::I64(v) => Arr::I64(take_rows(v, ncol, keep)),
    })
}

/// `dap.py:423-509`: strong list, fibre selection by `tab_PT['mask']`, general wavelength mask (with the second
/// repair when it excludes anything), line tagging, clustering and PM strong clusters, with the printed lines.
pub fn prepare_fit_inputs(mut d: InputData, cfg: &PrepConfig, mask_to_val: bool) -> Result<Prepared> {
    use crate::lines::*;
    let tab_el_strong = read_tab_el(&cfg.emission_lines_file)?;
    let keep = d.tab_pt.mask.clone();
    let ncol = d.ncol;
    let mut flux = take_rows_arr(&d.flux, ncol, &keep)?;
    let mut eflux = take_rows_arr(&d.eflux, ncol, &keep)?;
    d.lsf = take_rows_arr(&d.lsf, ncol, &keep)?;
    d.input_mask = take_rows_arr(&d.input_mask, ncol, &keep)?;
    let mut bad = take_rows(&d.bad_pixels, ncol, &keep);
    let t = &d.tab_pt;
    let sel = |i: usize| keep[i];
    let n = t.id.len();
    d.tab_pt = crate::readers::PtTable {
        id: (0..n).filter(|&i| sel(i)).map(|i| t.id[i].clone()).collect(),
        id_width: t.id_width,
        ra: (0..n).filter(|&i| sel(i)).map(|i| t.ra[i]).collect(),
        dec: (0..n).filter(|&i| sel(i)).map(|i| t.dec[i]).collect(),
        mask: (0..n).filter(|&i| sel(i)).map(|i| t.mask[i]).collect(),
        fiberid: (0..n).filter(|&i| sel(i)).map(|i| t.fiberid[i]).collect(),
        exposure: (0..n).filter(|&i| sel(i)).map(|i| t.exposure[i]).collect(),
    };
    let nsel = d.tab_pt.id.len();
    let lsf_mean_f64: Vec<f64> = as_f64(&d.lsf_mean)?;
    let gm = load_general_wavelength_mask(&d.wl, &cfg.mask_file, &cfg.sky_lines_file, cfg.sky_half_width,
                                          Some(&lsf_mean_f64), cfg.sky_lsf_factor)?;
    for r in 0..nsel {
        for c in 0..ncol {
            bad[r * ncol + c] |= gm[c];
        }
    }
    if gm.iter().any(|&g| g) {
        if mask_to_val {
            let (f, e) = repair_masked_rss_spectra(&flux, &eflux, &bad, ncol, 1e6)?;
            flux = Arr::F64(f);
            eflux = Arr::F64(e);
        } else {
            let mut f = as_f64(&flux)?;
            let mut e = as_f64(&eflux)?;
            for i in 0..bad.len() {
                if bad[i] {
                    f[i] = f64::NAN;
                    e[i] = f64::NAN;
                }
            }
            flux = Arr::F64(f);
            eflux = Arr::F64(e);
        }
    }
    let ngm = gm.iter().filter(|&&g| g).count();
    d.log.push(format!("# General wavelength mask: {} / {} wavelength samples excluded", ngm, gm.len()));
    d.hdr.naxis2 = nsel as i64;
    d.log.push(format!("# Number of spectra to analyze : {nsel}"));
    // memory_diagnostics checkpoints of dap.py 463 and 467 (expanded by the driver when it prints this log)
    d.log.push(format!("{MEM_MARK}after_fiber_selection"));
    d.log.push(format!("{MEM_MARK}after_original_rss_release"));
    d.flux = flux;
    d.eflux = eflux;
    d.bad_pixels = bad;
    d.nrow = nsel;

    let mut tab_el = read_tab_el(&cfg.emission_lines_file_long)?;
    let lsf_mean_f32: Vec<f32> = match &d.lsf_mean {
        Arr::F32(v) => v.clone(),
        other => return Err(format!("LSF_mean dtype {} not yet replicated in line tagging", other.dtype()).into()),
    };
    tag_lines(&mut tab_el, &d.wl, &lsf_mean_f32, cfg.sigma_gas)?;
    let (el_clusters, el_cluster_id) = cluster_emission_lines(&tab_el, cfg.max_cluster_span, cfg.max_adjacent_distance)?;
    let pm = select_pm_strong_clusters(&tab_el, &tab_el_strong, cfg.max_cluster_span, cfg.max_adjacent_distance)?;
    let npm: usize = pm.iter().map(|c| c.len()).sum();
    d.log.push(format!("# PM strong lines: {} / {} long-list lines", npm, tab_el.len()));
    Ok(Prepared { data: d, general_wave_mask: gm, tab_el_strong, tab_el, el_cluster_id, el_clusters, pm_strong_clusters: pm })
}
