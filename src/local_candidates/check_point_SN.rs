use std::cmp;

pub fn check_point_SN(
    ix: i64,
    iy: i64,
    ixp: i64,
    iyp: i64,
    area: i64,
    ha: &[f64],
    nx: usize,
    seg: &[i64],
    mask: &[i64],
    sn: &[f64],
    ha_peaks: &[f64],
    nr: i64,
    max_dist: f64,
    min_sn: f64,
    min_flux: f64,
    frac_peak: f64,
) -> (i64, i64, Vec<i64>, Vec<i64>) {
    let ny = ha.len() / nx;
    let mut seg = seg.to_vec();
    let mut mask = mask.to_vec();
    let mut area = area;
    let mut is_point = 0;

    if ix > 0 && ix < nx as i64 && iy > 0 && iy < ny as i64 {
        let ix = ix as usize;
        let iy = iy as usize;
        let ixp = ixp as usize;
        let iyp = iyp as usize;
        let dist = ((ix as f64 - ixp as f64).powi(2) + (iy as f64 - iyp as f64).powi(2)).sqrt();
        let SN = sn[iy * nx + ix];
        let Ha = ha[iy * nx + ix];
        let Ha_peak = ha[iyp * nx + ixp];

        if SN < min_sn {
            mask[iy * nx + ix] = 0;
            seg[iy * nx + ix] = 0;
        } else if dist < max_dist && Ha > min_flux && SN > min_sn && Ha > frac_peak * Ha_peak && seg[iy * nx + ix] == 0 {
            seg[iy * nx + ix] = nr;
            area += 1;
            is_point = 1;
            mask[iy * nx + ix] = 0;
        }
    }

    (is_point, area, seg, mask)
}
