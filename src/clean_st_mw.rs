//! `lvmdap/_cmdline/dap_clean_st_mw.py` helpers that build on verified ports.

use crate::npcompat::np_sum;

const C_KMS: f64 = 299792.458;

/// `np.ma` row mean (`dsum * 1. / cnt`) of a C-contiguous (n, m) array with mask `m`; masked rows -> NaN.
fn ma_row_mean(vals: &[f64], mask: &[bool], m: usize, r: usize) -> f64 {
    let row = &vals[r * m..(r + 1) * m];
    let mk = &mask[r * m..(r + 1) * m];
    let cnt = mk.iter().filter(|&&b| !b).count();
    if cnt == 0 { return f64::NAN; }
    let filled: Vec<f64> = row.iter().zip(mk).map(|(&v, &b)| if b { 0.0 } else { v }).collect();
    np_sum(&filled) * 1.0 / cnt as f64
}

/// `np.ma` row std (ddof 0): mean with keepdims, `danom *= danom`, `divide(danom.sum(axis), cnt)`, `sqrt`.
fn ma_row_std(vals: &[f64], mask: &[bool], m: usize, r: usize) -> f64 {
    let mean = ma_row_mean(vals, mask, m, r);
    let row = &vals[r * m..(r + 1) * m];
    let mk = &mask[r * m..(r + 1) * m];
    let cnt = mk.iter().filter(|&&b| !b).count();
    if cnt == 0 { return f64::NAN; }
    let sq: Vec<f64> = row.iter().zip(mk).map(|(&v, &b)| if b { 0.0 } else { let d = v - mean; d * d }).collect();
    (np_sum(&sq) / cnt as f64).sqrt()
}

/// `galaxy_mask(wave, observed, stellar, residual, mw, error, bad, lsf, band, z, half_width)`.
/// `observed`, `stellar`, `mw`, `error`, `bad`, `lsf` are (n, nw) row-major; `residual` is (n, nb) with
/// nb = count(band). Returns (galaxy flag per fibre, Halpha velocity per fibre or NaN).
#[allow(clippy::too_many_arguments)]
pub fn galaxy_mask(wave: &[f64], observed: &[f64], stellar: &[f64], residual: &[f64], mw: &[f64], error: &[f64], bad: &[bool],
                   lsf: &[f64], band: &[bool], z: f64, half_width: f64) -> Result<(Vec<bool>, Vec<f64>), String> {
    let nw = wave.len();
    if nw == 0 || observed.len() % nw != 0 { return Err("Unsupported: observed is not (n, nwave)".into()); }
    let n = observed.len() / nw;
    let bidx: Vec<usize> = (0..nw).filter(|&k| band[k]).collect();
    let nb = bidx.len();
    if residual.len() != n * nb { return Err("Unsupported: residual shape does not match the band selection (numpy.ma MaskError)".into()); }
    let mut cont = Vec::with_capacity(n * nb);
    let mut cmask = Vec::with_capacity(n * nb);
    let mut rmask = Vec::with_capacity(n * nb);
    let mut rabs = Vec::with_capacity(n * nb);
    for r in 0..n {
        for (j, &k) in bidx.iter().enumerate() {
            let s = stellar[r * nw + k];
            let b = bad[r * nw + k];
            cont.push(s);
            cmask.push(b || !s.is_finite());
            let q = residual[r * nb + j];
            rmask.push(b || !q.is_finite());
            rabs.push(q.abs());
        }
    }
    let hw = (half_width / 5.0).trunc() as i64;
    let velocities: Vec<f64> = (-hw..=hw).map(|o| z * C_KMS + (5 * o) as f64).collect();
    let mut flag = vec![false; n];
    let mut hv = vec![f64::NAN; n];
    for i in 0..n {
        let level = ma_row_mean(&cont, &cmask, nb, i);
        let noise = ma_row_std(&rabs, &rmask, nb, i);
        let detected = noise.is_finite() && noise > 0.0 && level > 2.0 * noise;
        let row = i * nw..(i + 1) * nw;
        let signal: Vec<f64> = row.clone().map(|k| observed[k] - stellar[k] - mw[k]).collect();
        let valid: Vec<bool> = row.clone().enumerate().map(|(j, k)| !bad[k] && signal[j].is_finite() && error[k].is_finite() && error[k] > 0.0
                                                                  && lsf[k].is_finite() && lsf[k] > 0.0).collect();
        let (flux, unc) = crate::multicomp::matched_line_grid(wave, &signal, &error[row.clone()], &valid, &lsf[row.clone()], &[6562.85], &velocities);
        let sn: Vec<f64> = (0..velocities.len()).map(|g| if flux[g].is_finite() && unc[g] > 0.0 { flux[g] / unc[g] } else { f64::NEG_INFINITY }).collect();
        if sn.is_empty() { return Err("ValueError: attempt to get argmax of an empty sequence".into()); }
        {
            // np.argmax: first maximum (NaN first if present)
            let mut peak = 0;
            for g in 1..sn.len() {
                if sn[peak].is_nan() { break; }
                if sn[g].is_nan() || sn[g] > sn[peak] { peak = g; }
            }
            if sn[peak] > 2.0 { hv[i] = velocities[peak]; }
        }
        flag[i] = detected || hv[i].is_finite();
    }
    Ok((flag, hv))
}
