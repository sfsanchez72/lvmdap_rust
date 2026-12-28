pub fn reddened_blackbody(wave: &[f64], temperature: f64, a0: f64, ext_wave: &[f64], ext: &[f64]) -> Vec<f64> {
    const HC_OVER_K_ANGSTROM: f64 = 143877687.7;
    let shape = wave.iter().map(|&w| {
        let shape_val = (6400.0 / w).powf(5.0) / (HC_OVER_K_ANGSTROM / (w * temperature)).exp_m1();
        shape_val
    }).collect::<Vec<f64>>();

    let redden = |wave: &[f64], spectrum: &[f64], a0: f64| {
        let mut out = vec![0.0; wave.len()];
        for i in 0..wave.len() {
            let e = interp(wave[i], ext_wave, ext);
            out[i] = shape[i] * 10.0_f64.powf((-0.4 * a0) * e);
        }
        out
    };

    redden(wave, &shape, a0)
}

fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x.is_nan() {
        return x;
    }
    let n = xp.len();
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x < xp[0] {
        return fp[0];
    }
    let j = xp.iter().enumerate().filter(|&(_, &val)| val <= x).map(|(i, _)| i).last().unwrap_or(0);
    if x == xp[j] || j == n - 1 {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        let r = slope * (x - xp[j + 1]) + fp[j + 1];
        if r.is_nan() && fp[j] == fp[j + 1] {
            return fp[j];
        }
        r
    } else {
        r
    }
}
