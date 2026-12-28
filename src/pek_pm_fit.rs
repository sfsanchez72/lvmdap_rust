//! `lvmdap.pek_tools_PM_dependent.fit_pek_rss` (pinned 8d55494): the PM-dependent PEK fit, i.e. one
//! `scipy.optimize.least_squares(method='trf', x_scale='jac')` per fibre and line cluster, with shared velocity and
//! intrinsic variance, per-line fluxes and a constant background.
//!
//! Replicated, in order:
//! - the argument checks and their ValueError texts; `np.broadcast_to` of `vel_interp` / `disp_interp`;
//! - the LSF source: the catalogue `tab_el['lsf']` (sorted by `wl`, `np.interp` with edge values) or an LSF
//!   spectrum (`np.interp` with NaN outside the grid);
//! - the line names (`_line_key`), the duplicate check and `_clusters`;
//! - the result table: `id_fib` / `id` copied from `tab_PM`, or `id_fib = arange`; NaN columns per line and field;
//! - per fibre: the progress bar or the verbose header. Skipped fibres:
//!   - non-finite or non-positive starting kinematics;
//!   - no H-alpha LSF;
//!   - an empty variance interval;
//! - per cluster:
//!   - the window (`searchsorted` of padded bounds), the good pixels, the core mask and the median background;
//!   - the starting fluxes (mean of the finite PM and NP fluxes);
//!   - the bounded trf fit, where the residual is `(G @ p[:n] + p[n+2] - y) / ey`. NumPy's matmul dispatch
//!     goes through `linked_lines::matmul`;
//!   - the errors the reference catches, then success and finite x;
//!   - the SVD covariance `vt.T * s**-2 @ vt`. `s**-2` is libm `pow`; NumPy has no fast path for -2;
//!   - the rank test with NaN uncertainties;
//!   - the per-line outputs (EW from the median PM/NP continuum);
//!   - the model accumulation, and the verbose chi2 line;
//! - the final NaN masking of the model.

use crate::linked_lines::{cov_from_svd_weights, matmul, np_svd};
use crate::lsq_trf::{least_squares_opts, LsqError, LsqOptions};
use crate::npcompat::{np_interp, np_median, np_sum};
use crate::pek_tools::{clusters, line_key, print_progress_bar, table_value, PekError, FIELDS};
use crate::redshift::np_scalar_pow;
use crate::strong_priority::{MCol, MData, MTable};

const C: f64 = 299792.458;
const ROOT2PI: f64 = 2.5066282746310002; // np.sqrt(2 * np.pi)

/// Keyword arguments of `fit_pek_rss` (reference defaults in `Default`).
#[derive(Clone, Debug)]
pub struct PekPmOptions {
    pub lsf_spectrum: Option<Vec<Vec<f64>>>,
    pub bad_pixel_mask: Option<Vec<Vec<bool>>>,
    pub velocity_tolerance: f64,
    pub dispersion_tolerance: f64,
    pub fit_padding: f64,
    pub max_cluster_span: f64,
    pub max_adjacent_distance: f64,
    pub min_valid_pixels: i64,
    pub max_nfev: i64,
    pub verbose: bool,
}

impl Default for PekPmOptions {
    fn default() -> Self {
        Self { lsf_spectrum: None, bad_pixel_mask: None, velocity_tolerance: 5.0, dispersion_tolerance: 1.0, fit_padding: 20.0,
               max_cluster_span: 75.0, max_adjacent_distance: 25.0, min_valid_pixels: 8, max_nfev: 120, verbose: false }
    }
}

fn v(s: &str) -> PekError { PekError::Value(s.to_string()) }

fn broadcast(x: &[f64], n: usize) -> Result<Vec<f64>, PekError> {
    if x.len() == n { Ok(x.to_vec()) } else if x.len() == 1 { Ok(vec![x[0]; n]) } else {
        Err(v(&format!("operands could not be broadcast together with remapped shapes [original->remapped]: ({},)  and requested shape ({n},)", x.len())))
    }
}

/// `np.interp(x, xp, fp, left=np.nan, right=np.nan)`.
fn interp_nan(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let r = np_interp(x, xp, fp);
    x.iter().zip(r).map(|(&q, y)| if q.is_nan() || q < xp[0] || q > xp[xp.len() - 1] { f64::NAN } else { y }).collect()
}

fn bmax(a: f64, b: f64) -> f64 { if b > a { b } else { a } }

/// `np.clip(x, lo, hi)` for scalars (NaN propagates).
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let m = if x.is_nan() || lo.is_nan() { f64::NAN } else if x >= lo { x } else { lo };
    if m.is_nan() || hi.is_nan() { f64::NAN } else if m <= hi { m } else { hi }
}

/// `fit_pek_rss(gas_spectrum, error_spectrum, vel_interp, disp_interp, tab_el, tab_PM, tab_fe, wl=...)` for a 2-D
/// batch (a 1-D call is a batch of one; the caller takes `model[0]`). Returns (result table, model).
#[allow(clippy::too_many_arguments)]
pub fn fit_pek_rss_pm(gas: &[Vec<f64>], err: &[Vec<f64>], vel_interp: &[f64], disp_interp: &[f64], tab_el: &MTable,
                      tab_pm: &MTable, tab_fe: &MTable, wl: &[f64], o: &PekPmOptions) -> Result<(MTable, Vec<Vec<f64>>), PekError> {
    let nf = gas.len();
    let nw = gas.first().map_or(0, |r| r.len());
    if err.len() != nf || gas.iter().chain(err.iter()).any(|r| r.len() != nw) {
        return Err(v("gas_spectrum and error_spectrum shapes must agree"));
    }
    let wave = wl;
    if wave.len() != nw || !wave.iter().all(|x| x.is_finite()) || !wave.windows(2).all(|p| p[1] - p[0] > 0.0) {
        return Err(v("wl must be a finite, strictly increasing 1D wavelength array"));
    }
    if tab_pm.len != nf || tab_fe.len != nf {
        return Err(v("PM and NP tables must have exactly one row per RSS fiber in the same order"));
    }
    let vs = broadcast(vel_interp, nf)?;
    let ss = broadcast(disp_interp, nf)?;
    if o.velocity_tolerance <= 0.0 || o.dispersion_tolerance <= 0.0 || o.fit_padding <= 0.0 {
        return Err(v("Tolerances and fit_padding must be positive"));
    }
    let bad: Vec<Vec<bool>> = match &o.bad_pixel_mask {
        None => vec![vec![false; nw]; nf],
        Some(b) => {
            if b.len() != nf || b.iter().any(|r| r.len() != nw) { return Err(v("bad_pixel_mask shape mismatch")); }
            b.clone()
        }
    };
    let (cat, lsf): (Option<(Vec<f64>, Vec<f64>)>, Option<Vec<Vec<f64>>>) = match &o.lsf_spectrum {
        None => {
            let col = tab_el.get("lsf").ok_or(v("lsf_spectrum or tab_el[\"lsf\"] is required for LSF corrections"))?;
            let cat_lsf = col.as_float().map_err(PekError::Unsupported)?;
            let cat_w = tab_el.get("wl").ok_or(v("KeyError: 'wl'"))?.as_float().map_err(PekError::Unsupported)?;
            if cat_lsf.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                return Err(v("tab_el[\"lsf\"] must contain positive finite Gaussian sigmas (Angstrom)"));
            }
            let order = crate::np_argsort::np_argsort_f64(&cat_w);
            (Some((order.iter().map(|&k| cat_w[k]).collect(), order.iter().map(|&k| cat_lsf[k]).collect())), None)
        }
        Some(l) => {
            let rows = if l.len() == 1 && l[0].len() == nw { vec![l[0].clone(); nf] } else { l.clone() };
            if rows.len() != nf || rows.iter().any(|r| r.len() != nw) {
                return Err(v("lsf_spectrum must be (n_wave,) or (n_fiber,n_wave) in Gaussian sigma Angstrom"));
            }
            (None, Some(rows))
        }
    };
    let ids: Vec<String> = match &tab_el.get("id").ok_or(v("KeyError: 'id'"))?.data {
        MData::Str(s) => s.clone(), _ => return Err(PekError::Unsupported("non-text catalogue ids".into())),
    };
    let w_lines = tab_el.get("wl").ok_or(v("KeyError: 'wl'"))?.as_float().map_err(PekError::Unsupported)?;
    let line_names: Vec<String> = ids.iter().zip(&w_lines).map(|(n, &w)| line_key(n, w)).collect();
    {
        let mut u = line_names.clone();
        u.sort();
        u.dedup();
        if u.len() != line_names.len() { return Err(v("Two catalog lines have the same two-decimal identifier")); }
    }
    let groups = clusters(&w_lines, o.max_cluster_span, o.max_adjacent_distance)?;
    let mut result = MTable { len: nf, cols: vec![] };
    for name in ["id_fib", "id"] {
        if let Some(c) = tab_pm.get(name) { result.cols.push(c.clone()); }
    }
    if result.get("id_fib").is_none() {
        result.cols.push(MCol { name: "id_fib".into(), data: MData::I64((0..nf as i64).collect()), mask: None });
    }
    for key in &line_names {
        for field in FIELDS { result.cols.push(MCol { name: format!("{field}_{key}_pek"), data: MData::F64(vec![f64::NAN; nf]), mask: None }); }
    }
    let col_of = |r: &MTable, name: &str| r.cols.iter().position(|c| c.name == name).unwrap();
    let mut model = vec![vec![0.0f64; nw]; nf];
    let tv = |t: &MTable, i: usize, field: &str, key: &str, suffix: &str| table_value(Some(t), i as i64, field, key, suffix, f64::NAN);
    for i in 0..nf {
        if o.verbose {
            println!("\n### Fitting PEK lines {}/{nf}", i + 1);
        } else if let Some((t, e)) = print_progress_bar(i as i64, nf as i64, "Fitting PEK lines", 40) {
            print!("{t}{e}");
        }
        if !(vs[i].is_finite() && ss[i].is_finite() && ss[i] > 0.0) { continue; }
        let z1 = 1.0 + vs[i] / C;
        let lsf_ha = match (&cat, &lsf) {
            (_, Some(l)) => interp_nan(&[6562.85 * z1], wave, &l[i])[0],
            (Some((cw, cl)), None) => np_interp(&[6562.85], cw, cl)[0],
            _ => unreachable!(),
        };
        if !(lsf_ha.is_finite() && lsf_ha > 0.0) { continue; }
        let ha_min = bmax(0.0, ss[i] - o.dispersion_tolerance);
        let ha_max = ss[i] + o.dispersion_tolerance;
        let var_lo = bmax(0.0, ha_min * ha_min - lsf_ha * lsf_ha);
        let var_hi = bmax(0.0, ha_max * ha_max - lsf_ha * lsf_ha);
        if var_hi <= var_lo {
            if o.verbose { println!("PEK fiber {i}: no physical dispersion interval"); }
            continue;
        }
        let var0 = np_clip(bmax(0.0, ss[i] * ss[i] - lsf_ha * lsf_ha), var_lo, var_hi);
        for cluster in &groups {
            let rest: Vec<f64> = cluster.iter().map(|&k| w_lines[k]).collect();
            let names: Vec<&String> = cluster.iter().map(|&k| &line_names[k]).collect();
            let n = cluster.len();
            let inst: Vec<f64> = match (&cat, &lsf) {
                (_, Some(l)) => interp_nan(&rest.iter().map(|r| r * z1).collect::<Vec<_>>(), wave, &l[i]),
                (Some((cw, cl)), None) => np_interp(&rest, cw, cl),
                _ => unreachable!(),
            };
            if inst.iter().any(|x| !x.is_finite() || *x <= 0.0) { continue; }
            let rmin = rest.iter().copied().fold(f64::INFINITY, f64::min);
            let rmax = rest.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let low = rmin * z1 - o.fit_padding;
            let high = rmax * z1 + o.fit_padding;
            let a = wave.partition_point(|&x| x < low);
            let b = wave.partition_point(|&x| x < high);
            if (b as i64 - a as i64) < o.min_valid_pixels { continue; }
            let fit_good: Vec<bool> = (a..b).map(|k| !bad[i][k] && gas[i][k].is_finite() && err[i][k].is_finite() && err[i][k] > 0.0).collect();
            let ngood = fit_good.iter().filter(|&&g| g).count() as i64;
            if ngood < o.min_valid_pixels.max(n as i64 + 4) { continue; }
            let idx: Vec<usize> = (a..b).zip(&fit_good).filter(|(_, &g)| g).map(|(k, _)| k).collect();
            let x: Vec<f64> = idx.iter().map(|&k| wave[k]).collect();
            let y: Vec<f64> = idx.iter().map(|&k| gas[i][k]).collect();
            let ey: Vec<f64> = idx.iter().map(|&k| err[i][k]).collect();
            let predicted: Vec<f64> = rest.iter().map(|r| r * z1).collect();
            let width: Vec<f64> = inst.iter().map(|s| 3.0 * (var0 + s * s).sqrt()).collect();
            let core: Vec<bool> = x.iter().map(|&xx| predicted.iter().zip(&width).any(|(&p, &w)| (xx - p).abs() < w)).collect();
            let off: Vec<f64> = y.iter().zip(&core).filter(|(_, &c)| !c).map(|(&yy, _)| yy).collect();
            let background0 = if off.len() >= 3 { np_median(&off) } else { np_median(&y) };
            let mut starting = Vec::with_capacity(n);
            for key in &names {
                let cands = [tv(tab_pm, i, "flux", key, "_pm")?, tv(tab_fe, i, "flux", key, "")?];
                let valid: Vec<f64> = cands.iter().copied().filter(|q| q.is_finite()).collect();
                starting.push(if valid.is_empty() { 0.0 } else { np_sum(&valid) / valid.len() as f64 });
            }
            let m = x.len();
            let gmat = |vel: f64, v_intr: f64| -> Vec<f64> {
                let sig: Vec<f64> = inst.iter().map(|s| (v_intr + s * s).sqrt()).collect();
                let centers: Vec<f64> = rest.iter().map(|r| r * (1.0 + vel / C)).collect();
                let mut g = vec![0.0; m * n];
                for (r, &xx) in x.iter().enumerate() {
                    for q in 0..n {
                        let dx = (xx - centers[q]) / sig[q];
                        g[r * n + q] = (-0.5 * (dx * dx)).exp() / (ROOT2PI * sig[q]);
                    }
                }
                g
            };
            let residual = |p: &[f64]| -> Result<Vec<f64>, LsqError> {
                let g = gmat(p[n], p[n + 1]);
                let gp = matmul(&g, m, n, &p[..n], 1);
                Ok(gp.iter().zip(&y).zip(&ey).map(|((&gv, &yy), &e)| (gv + p[n + 2] - yy) / e).collect())
            };
            let mut p0 = starting.clone();
            p0.extend([vs[i], var0, background0]);
            let mut lo = vec![f64::NEG_INFINITY; n];
            lo.extend([vs[i] - o.velocity_tolerance, var_lo, f64::NEG_INFINITY]);
            let mut hi = vec![f64::INFINITY; n];
            hi.extend([vs[i] + o.velocity_tolerance, var_hi, f64::INFINITY]);
            let opts = LsqOptions { x_scale_jac: true, max_nfev: if o.max_nfev > 0 { Some(o.max_nfev as usize) } else { Some(0) }, ..LsqOptions::default() };
            let fit = match least_squares_opts(residual, &p0, &lo, &hi, &opts) {
                Ok(f) => f,
                Err(LsqError::Value(_)) | Err(LsqError::LinAlg(_)) => continue,
                Err(LsqError::Fun(e)) => return Err(PekError::Value(e)),
            };
            if !fit.success || !fit.x.iter().all(|q| q.is_finite()) { continue; }
            let p = fit.x.clone();
            let np_ = n + 3;
            let sig_out: Vec<f64> = inst.iter().map(|s| (p[n + 1] + s * s).sqrt()).collect();
            let uncertainty: Vec<f64> = match np_svd(&fit.jac, m, np_) {
                Ok((s, vt)) if s.len() == np_ && s[np_ - 1] > s[0] * 1e-10 => {
                    let w: Vec<f64> = s.iter().map(|&q| np_scalar_pow(q, -2.0)).collect();
                    let cov = cov_from_svd_weights(&vt, &w, np_);
                    (0..np_).map(|k| { let d = cov[k * np_ + k]; (if d.is_nan() { d } else if d >= 0.0 { d } else { 0.0 }).sqrt() }).collect()
                }
                _ => vec![f64::NAN; np_],
            };
            for (j, key) in names.iter().enumerate() {
                let set = |r: &mut MTable, field: &str, val: f64| {
                    let c = col_of(r, &format!("{field}_{key}_pek"));
                    if let MData::F64(d) = &mut r.cols[c].data { d[i] = val; }
                };
                set(&mut result, "flux", p[j]);
                set(&mut result, "e_flux", uncertainty[j]);
                set(&mut result, "vel", p[n]);
                set(&mut result, "e_vel", uncertainty[n]);
                set(&mut result, "disp", sig_out[j]);
                set(&mut result, "e_disp", if sig_out[j] > 0.0 { uncertainty[n + 1] / (2.0 * sig_out[j]) } else { f64::NAN });
                let mut continua = Vec::new();
                for (table, suff) in [(tab_pm, "_pm"), (tab_fe, "")] {
                    let of = tv(table, i, "flux", key, suff)?;
                    let oe = tv(table, i, "EW", key, suff)?;
                    if of.is_finite() && oe.is_finite() && oe.abs() > 1e-20 { continua.push(-of / oe); }
                }
                if !continua.is_empty() {
                    let continuum = np_median(&continua);
                    if continuum.abs() > 1e-20 {
                        set(&mut result, "EW", -p[j] / continuum.abs());
                        set(&mut result, "e_EW", uncertainty[j] / continuum.abs());
                    }
                }
                let amp = p[j] / (ROOT2PI * sig_out[j]);
                let center = rest[j] * (1.0 + p[n] / C);
                for k in a..b {
                    let xx = (wave[k] - center) / sig_out[j];
                    model[i][k] += amp * (-0.5 * (xx * xx)).exp();
                }
            }
            if o.verbose {
                let sq: Vec<f64> = fit.fun.iter().map(|f| f * f).collect();
                let reduced = np_sum(&sq) / bmax_i(y.len() as i64 - p.len() as i64, 1) as f64;
                println!("PEK fiber {i} cluster {}..{}: chi2_red={}, v={} km/s", names[0], names[n - 1],
                         crate::npcompat::py_format_f(reduced, 3), crate::npcompat::py_format_f(p[n], 2));
            }
        }
    }
    for i in 0..nf {
        for k in 0..nw {
            if bad[i][k] || !gas[i][k].is_finite() || !err[i][k].is_finite() || err[i][k] <= 0.0 { model[i][k] = f64::NAN; }
        }
    }
    Ok((result, model))
}

fn bmax_i(a: i64, b: i64) -> i64 { if b > a { b } else { a } }
