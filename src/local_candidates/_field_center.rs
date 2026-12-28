use std::f64::consts::PI;

pub fn _field_center(
    binra: Option<f64>,
    bindec: Option<f64>,
    ra: &[f64],
    dec: &[f64],
    sci: &[bool],
) -> Option<(f64, f64)> {
    if let (Some(binra), Some(bindec)) = (binra, bindec) {
        if binra.is_finite() && bindec.is_finite() {
            return Some((binra, bindec));
        }
    }

    let deg2rad = PI / 180.0;
    let rad2deg = 180.0 / PI;

    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sz = 0.0_f64;
    let mut n: usize = 0;

    for i in 0..ra.len() {
        let ra_i = ra[i];
        let dec_i = dec[i];

        if ra_i.is_finite() && dec_i.is_finite() && sci[i] {
            let rr = ra_i * deg2rad;
            let dr = dec_i * deg2rad;

            let cos_dr = dr.cos();
            let x = cos_dr * rr.cos();
            let y = cos_dr * rr.sin();
            let z = dr.sin();

            sx += x;
            sy += y;
            sz += z;
            n += 1;
        }
    }

    if n == 0 {
        return None;
    }

    let x = sx / n as f64;
    let y = sy / n as f64;
    let z = sz / n as f64;

    let ra_scaled = y.atan2(x) * rad2deg;
    let mut m = ra_scaled % 360.0;
    if m != 0.0 && m < 0.0 {
        m += 360.0;
    }
    if m == 0.0 {
        m = 0.0;
    }

    let dec_c = z.atan2(x.hypot(y)) * rad2deg;

    Some((m, dec_c))
}
