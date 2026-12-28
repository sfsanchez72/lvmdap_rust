//! `pyFIT3D/common/tools.py` stellar absorption indices: `indices_spec` and `get_index` (plot=0).
//! Noise comes from NumPy's global legacy RandomState (`np.random.normal(size=nw)`).
use crate::fit3d_gas::pdl_stats;
use crate::integrated::np_std;
use crate::npcompat::{np_median, np_sum};
use crate::pyfit3d_stats::py_int;
use crate::rng::LegacyRandomState;

/// `__indices__` names in dict order.
pub const INDEX_NAMES: [&str; 8] = ["Hd", "Hb", "Mgb", "Fe5270", "Fe5335", "D4000", "Hdmod", "Hg"];

/// `__indices__` with OLb/OLr appended as in `pyFIT3D.common.constants`.
fn indices_table() -> [[f64; 8]; 8] {
    let base: [[f64; 6]; 8] = [
        [4083.500, 4122.250, 4041.600, 4079.750, 4128.500, 4161.000],
        [4847.875, 4876.625, 4827.875, 4847.875, 4876.625, 4891.625],
        [5160.125, 5192.625, 5142.625, 5161.375, 5191.375, 5206.375],
        [5245.650, 5285.650, 5233.150, 5248.150, 5285.650, 5318.150],
        [5312.125, 5352.125, 5304.625, 5315.875, 5353.375, 5363.375],
        [4050.000, 4250.000, 3750.000, 3950.000, 0.000, 1.000],
        [4083.500, 4122.250, 4079.0, 4083.0, 4128.500, 4161.000],
        [4319.75, 4363.50, 4283.50, 4319.75, 4367.25, 4419.75],
    ];
    base.map(|r| [r[0], r[1], r[2], r[3], r[4], r[5], (r[2] + r[3]) / 2.0, (r[4] + r[5]) / 2.0])
}

/// NumPy integer indexing of a 1-D array (negatives wrap once, otherwise IndexError).
fn at(a: &[f64], i: i64) -> Result<f64, String> {
    let n = a.len() as i64;
    let j = if i < 0 { i + n } else { i };
    if j < 0 || j >= n { return Err(format!("IndexError: index {i} is out of bounds for axis 0 with size {n}")); }
    Ok(a[j as usize])
}

/// Band mean flux: interior pixels times cdelt, then the two fractional edge pixels, divided by the band width.
fn band(flux: &[f64], w0: f64, cdelt: f64, l1: f64, l2: f64) -> Result<f64, String> {
    let iw1 = (l1 - w0 - 0.5 * cdelt) / cdelt;
    let iw2 = (l2 - w0 - 0.5 * cdelt) / cdelt;
    let mut s = 0.0;
    for iw in py_int(iw1 + 1.0)?..py_int(iw2)? { s += at(flux, iw)? * cdelt; }
    let iw = py_int(iw1)?;
    let ff = (iw + 1) as f64 - iw1;
    s += at(flux, iw)? * ff * cdelt;
    let iw = py_int(iw2)?;
    let ff = iw2 - iw as f64;
    s += at(flux, iw)? * ff * cdelt;
    Ok(s / (l2 - l1))
}

/// `indices_spec(wave__w, flux_ssp__w, res__w, redshift, n_sim)` (plot=0, verbose off) with the pyFIT3D tables.
pub fn indices_spec(wave: &[f64], flux: &[f64], res: &[f64], redshift: f64, n_sim: usize, rng: &mut LegacyRandomState)
                    -> Result<(Vec<f64>, f64, f64), String> {
    let names: Vec<String> = INDEX_NAMES.iter().map(|s| s.to_string()).collect();
    let rows: Vec<Vec<f64>> = indices_table().iter().map(|r| r.to_vec()).collect();
    let (ew, med, std, _) = indices_spec_table(wave, flux, res, redshift, n_sim, rng, &names, &rows, &POS, 0)?;
    Ok((ew, med, std))
}

/// `_INDICES_POS` values in the order OL1, OL2, OLb1, OLb2, OLr1, OLr2, OLb, OLr.
pub const POS: [i64; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// `dap_tools.__indices__`: the same bands as pyFIT3D, but only the six band limits (no OLb/OLr columns).
pub fn dap_indices_table() -> Vec<Vec<f64>> {
    indices_table().iter().map(|r| r[..6].to_vec()).collect()
}

/// The body shared by `pyFIT3D tools.indices_spec` and `dap_tools.dap_indices_spec` (identical code), for an
/// `__indices__` table (`names`, equal-length `rows`) and `_INDICES_POS` positions `pos`, with plot=0.
/// - Column accesses follow NumPy indexing on the transposed table (negative positions wrap once; otherwise
///   IndexError with the column count, 0 for an empty table). The order is that of the Python statements.
/// - `median_filter(res, size=int(3*FWHM/cdelt))` only matters for its `int()` (the result is unused).
/// - `print_verbose` lines are returned when `verbose >= 1`.
#[allow(clippy::too_many_arguments)]
pub fn indices_spec_table(wave: &[f64], flux: &[f64], res: &[f64], redshift: f64, n_sim: usize, rng: &mut LegacyRandomState,
                          names: &[String], rows: &[Vec<f64>], pos: &[i64; 8], verbose: i64)
                          -> Result<(Vec<f64>, f64, f64, Vec<String>), String> {
    let nw = wave.len();
    let cdelt = at(wave, 1)? - at(wave, 0)?;
    let ncol = rows.first().map_or(0, |r| r.len());
    if rows.iter().any(|r| r.len() != ncol) { return Err("Unsupported: inhomogeneous __indices__ rows".into()); }
    let col = |p: i64| -> Result<usize, String> {
        let c = if rows.is_empty() { 0 } else { ncol } as i64;
        let j = if p < 0 { p + c } else { p };
        if j < 0 || j >= c { return Err(format!("IndexError: index {p} is out of bounds for axis 0 with size {c}")); }
        Ok(j as usize)
    };
    // wmin / wmax (plot only): the column reads can raise
    col(pos[2])?;
    col(pos[5])?;
    let fwhm = 2.0 * (2.0 * 2f64.ln()).powf(0.5) * 3.0 * cdelt;
    let st = pdl_stats(flux);
    let (mut flux, mut res) = (flux.to_vec(), res.to_vec());
    if st[0] == 0.0 && st[3] == st[4] {
        flux = vec![1.0; flux.len()];
        res = vec![100.0; flux.len()];
    }
    py_int(3.0 * fwhm / cdelt)?;
    let mut corr: Vec<Vec<f64>> = rows.iter().map(|r| r.iter().map(|v| v * (1.0 + redshift)).collect()).collect();
    let (b1, b2) = (col(pos[2])?, col(pos[3])?);
    let ob = col(pos[6])?;
    for r in corr.iter_mut() { r[ob] = (r[b1] + r[b2]) / 2.0; }
    let (r1, r2) = (col(pos[4])?, col(pos[5])?);
    let or = col(pos[7])?;
    for r in corr.iter_mut() { r[or] = (r[r1] + r[r2]) / 2.0; }
    let finite: Vec<f64> = flux.iter().copied().filter(|v| v.is_finite()).collect();
    let (med_flux, std_flux) = if finite.is_empty() { (f64::NAN, f64::NAN) } else { (np_median(&finite), np_std(&finite)) };
    let n_ind = rows.len();
    let mut ew_ki = vec![0.0; n_sim * n_ind];
    let mut log = Vec::new();
    for k in 0..n_sim {
        let noise: Vec<f64> = (0..nw).map(|_| rng.gauss()).collect();
        if res.len() != nw || flux.len() != nw { return Err("Unsupported: flux/res length differs from wave".into()); }
        let f: Vec<f64> = noise.iter().zip(&res).zip(&flux).map(|((&n, &r), &x)| x + n * r).collect();
        for (ii, name) in names.iter().enumerate() {
            let r = &corr[ii];
            let (lb1, lb2, lr1, lr2) = (r[b1], r[b2], r[r1], r[r2]);
            let (l1, l2) = (r[col(pos[0])?], r[col(pos[1])?]);
            let (lb, lr) = (r[ob], r[or]);
            if verbose >= 1 {
                let q = crate::npcompat::py_repr_f64;
                log.push(format!("L1:{}, L2:{}\nblue: Lb:{}, Lb1:{}, Lb2:{}\nred: Lr:{}, Lr1:{}, Lr2:{}", q(l1), q(l2), q(lb), q(lb1), q(lb2), q(lr), q(lr1), q(lr2)));
            }
            let ew = if name != "D4000" {
                let sb = band(&f, wave[0], cdelt, lb1, lb2)?;
                let sr = band(&f, wave[0], cdelt, lr1, lr2)?;
                let cont = |iw: i64| -> Result<f64, String> {
                    let w = at(wave, iw)?;
                    Ok(sb * ((lr - w) / (lr - lb)) + sr * ((w - lb) / (lr - lb)))
                };
                let mut ew = 0.0;
                let iw1 = (l1 - wave[0] - 0.5 * cdelt) / cdelt;
                let iw2 = (l2 - wave[0] - 0.5 * cdelt) / cdelt;
                for iw in py_int(iw1 + 1.0)?..py_int(iw2)? {
                    let c = cont(iw)?;
                    ew += (1.0 - at(&f, iw)? / c) * (at(wave, iw)? - at(wave, iw - 1)?);
                }
                let iw = py_int(iw1)?;
                let ff = (iw + 1) as f64 - iw1;
                let c = cont(iw)?;
                ew += (1.0 - at(&f, iw)? / c) * (at(wave, iw)? - at(wave, iw - 1)?) * ff;
                let iw = py_int(iw2)?;
                let ff = iw2 - iw as f64;
                let c = cont(iw)?;
                ew += (1.0 - at(&f, iw)? / c) * (at(wave, iw)? - at(wave, iw - 1)?) * ff;
                ew / (1.0 + redshift)
            } else {
                let sb = band(&f, wave[0], cdelt, lb1, lb2)?;
                let s = band(&f, wave[0], cdelt, l1, l2)?;
                if sb != 0.0 { s / sb } else { 1e16 }
            };
            ew_ki[k * n_ind + ii] = ew;
        }
    }
    Ok((ew_ki, med_flux, std_flux, log))
}

/// `dap_tools.dap_indices_spec(wave__w, flux_ssp__w, res__w, redshift, n_sim, plot=0, wl_half_range, verbose,
/// __indices__, _INDICES_POS)`. With the default 6-column `dap_tools.__indices__`, the OLb assignment raises
/// `IndexError: index 6 is out of bounds for axis 0 with size 6`, as in the reference.
#[allow(clippy::too_many_arguments)]
pub fn dap_indices_spec(wave: &[f64], flux: &[f64], res: &[f64], redshift: f64, n_sim: usize, rng: &mut LegacyRandomState,
                        table: Option<(&[String], &[Vec<f64>])>, pos: &[i64; 8], verbose: i64)
                        -> Result<(Vec<f64>, f64, f64, Vec<String>), String> {
    let (dn, dr);
    let (names, rows): (&[String], &[Vec<f64>]) = match table {
        Some(t) => t,
        None => { dn = INDEX_NAMES.iter().map(|s| s.to_string()).collect::<Vec<_>>(); dr = dap_indices_table(); (&dn, &dr) }
    };
    indices_spec_table(wave, flux, res, redshift, n_sim, rng, names, rows, pos, verbose)
}

/// Result of `get_index`: per index (EW, sigma_EW) arrays in `INDEX_NAMES` order, SN, e_SN, and the optional
/// (2 * 8 + 2, ny, nx) map when a segmentation is given.
pub struct IndexResult { pub ew: Vec<Vec<f64>>, pub sigma_ew: Vec<Vec<f64>>, pub sn: Vec<f64>, pub e_sn: Vec<f64>, pub cube: Option<Vec<f64>> }

/// `get_index(wave__w, flux_ssp__sw, res__sw, redshift__s, n_sim, plot=0, wl_half_range, seg__yx)`; spectra
/// are rows of C-contiguous (n_spectra, nw) arrays and `seg` is (ny, nx).
pub fn get_index(wave: &[f64], flux_sw: &[f64], res_sw: &[f64], nw: usize, redshift_s: &[f64], n_sim: usize,
                 seg: Option<(&[f64], usize, usize)>, rng: &mut LegacyRandomState) -> Result<IndexResult, String> {
    let n_spectra = if nw == 0 { 0 } else { flux_sw.len() / nw };
    let ni = INDEX_NAMES.len();
    let mut out = IndexResult { ew: vec![vec![0.0; n_spectra]; ni], sigma_ew: vec![vec![0.0; n_spectra]; ni], sn: vec![0.0; n_spectra],
                                e_sn: vec![0.0; n_spectra], cube: None };
    for i in 0..n_spectra {
        let redshift = at(redshift_s, i as i64)?;
        let res = &res_sw[i * nw..(i + 1) * nw];
        let flux: Vec<f64> = flux_sw[i * nw..(i + 1) * nw].iter().zip(res).map(|(a, b)| a + b).collect();
        let (ew_ki, med, std) = indices_spec(wave, &flux, res, redshift, n_sim, rng)?;
        for ii in 0..ni {
            let col: Vec<f64> = (0..n_sim).map(|k| ew_ki[k * ni + ii]).collect();
            out.ew[ii][i] = np_sum(&col) / n_sim as f64;
            out.sigma_ew[ii][i] = np_std(&col);
        }
        out.sn[i] = med;
        out.e_sn[i] = std;
    }
    if let Some((seg, ny, nx)) = seg {
        let nplane = ny * nx;
        let mut cube = vec![0.0; (2 * ni + 2) * nplane];
        for ix in 0..nx {
            for iy in 0..ny {
                let spec_i = py_int(seg[iy * nx + ix])?;
                let o = spec_i - 1;
                if o >= 0 {
                    let o = o as usize;
                    if o >= n_spectra { return Err(format!("IndexError: index {o} is out of bounds for axis 0 with size {n_spectra}")); }
                    let mut vals: Vec<f64> = (0..ni).map(|ii| out.ew[ii][o]).collect();
                    vals.push(out.sn[o]);
                    vals.extend((0..ni).map(|ii| out.sigma_ew[ii][o]));
                    vals.push(out.e_sn[o]);
                    for (p, v) in vals.into_iter().enumerate() { cube[p * nplane + iy * nx + ix] = v; }
                }
            }
        }
        out.cube = Some(cube);
    }
    Ok(out)
}

/// `read_indices_file(indices_file)` -> (names or None for an empty file, indices rows, e_indices rows). Lines are
/// split on single spaces (empty tokens dropped); the first line names the indices (every third token) and
/// rows without exactly 3 tokens per index become zeros.
pub fn read_indices_file(path: &std::path::Path) -> Result<(Option<Vec<String>>, Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
    let raw = std::fs::read(path).map_err(|e| format!("FileNotFoundError: {e}"))?;
    let text = String::from_utf8(raw).map_err(|_| "Unsupported: non-UTF-8 indices file".to_string())?;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut names: Option<Vec<String>> = None;
    let mut nindex = 0;
    let (mut ind, mut eind) = (Vec::new(), Vec::new());
    let conv = |t: &str| crate::dap_models::py_float(t).ok_or_else(|| format!("ValueError: could not convert string to float: '{t}'"));
    for line in text.split_inclusive('\n') {
        let line = line.replace("e4000", "D4000");
        let data: Vec<&str> = line.split(' ').filter(|x| !x.is_empty()).collect();
        if names.is_none() {
            let mut n: Vec<String> = data.iter().step_by(3).map(|s| s.to_string()).collect();
            nindex = n.len();
            let e: Vec<String> = n.iter().map(|s| format!("e_{s}")).collect();
            n.extend(e);
            names = Some(n);
        }
        if data.len() == 3 * nindex {
            ind.push(data.iter().skip(1).step_by(3).map(|t| conv(t)).collect::<Result<Vec<_>, _>>()?);
            eind.push(data.iter().skip(2).step_by(3).map(|t| conv(t)).collect::<Result<Vec<_>, _>>()?);
        } else {
            ind.push(vec![0.0; nindex]);
            eind.push(vec![0.0; nindex]);
        }
    }
    Ok((names, ind, eind))
}

/// `index_seg_cube(indices_file, segmentation_fits, indices_cube_fits)` with `now` = `time.time()`. Python fills
/// the cube with `np.empty`, so pixels with segment label < 1 hold whatever memory NumPy returned; here they are 0.
pub fn index_seg_cube(indices_file: &std::path::Path, segmentation_fits: &std::path::Path, indices_cube_fits: &str, version: &str, now: f64)
                      -> Result<(), String> {
    use crate::pyfits::{array_to_fits, get_data_from_fits, HeaderArg, Image, Pixels, Value};
    let fe = |e: crate::pyfits::FitsError| format!("{e:?}");
    let mut header: Vec<(String, Value)> = vec![("COMMENT".into(), Value::Str("FIT-header".into())), ("FILENAME".into(), Value::Str(indices_cube_fits.into()))];
    let (names, ind, eind) = read_indices_file(indices_file)?;
    let nindex = ind.first().map_or(0, |r| r.len());
    if ind.is_empty() { return Err("Unsupported: empty indices file".into()); }
    let names = names.unwrap_or_default();
    for i in 0..nindex {
        let j = i + nindex;
        for (k, n) in [(i, &names[i]), (j, &names[j])] {
            match header.iter_mut().find(|(key, _)| *key == format!("INDEX{k}")) {
                Some(e) => e.1 = Value::Str(n.clone()),
                None => header.push((format!("INDEX{k}"), Value::Str(n.clone()))),
            }
        }
    }
    let (img, _, _) = get_data_from_fits(segmentation_fits, 0).map_err(fe)?;
    let img = img.ok_or("TypeError: 'NoneType' object has no attribute 'shape'")?;
    if img.shape.len() != 2 {
        return Err(if img.shape.len() > 2 { "ValueError: too many values to unpack (expected 2)".to_string() }
                   else { format!("ValueError: not enough values to unpack (expected 2, got {})", img.shape.len()) });
    }
    let (ny, nx) = (img.shape[0], img.shape[1]);
    if ny * nx == 0 { return Err("ValueError: zero-size array to reduction operation maximum which has no identity".into()); }
    let seg: Vec<f64> = match &img.pixels {
        Pixels::U8(v) => v.iter().map(|&x| x as f64).collect(), Pixels::I16(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::I32(v) => v.iter().map(|&x| x as f64).collect(), Pixels::F32(v) => v.iter().map(|&x| x as f64).collect(),
        Pixels::F64(v) => v.clone(),
        Pixels::I64(v) => { if v.iter().any(|x| x.unsigned_abs() > (1u64 << 53)) { return Err("Unsupported: huge int64 labels".into()); } v.iter().map(|&x| x as f64).collect() }
    };
    let n_index = 2 * nindex;
    let plane = ny * nx;
    let mut cube = vec![0.0; n_index * plane];
    for ix in 0..nx {
        for iy in 0..ny {
            let o = py_int(seg[iy * nx + ix])? - 1;
            if o >= 0 {
                let o = o as usize;
                if o >= ind.len() { return Err(format!("IndexError: index {o} is out of bounds for axis 0 with size {}", ind.len())); }
                for (p, v) in ind[o].iter().chain(&eind[o]).enumerate() { cube[p * plane + iy * nx + ix] = *v; }
            }
        }
    }
    let image = Image { shape: vec![n_index, ny, nx], pixels: Pixels::F64(cube) };
    array_to_fits(std::path::Path::new(indices_cube_fits), &image, false, HeaderArg::Dict(&header), true, true, version, now).map_err(fe)
}
