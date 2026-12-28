use std::f64;

pub fn redden(
    wave: &[f64],
    spectrum: &[f64],
    a0: f64,
    ext_wave: &[f64],
    ext: &[f64],
) -> Vec<f64> {
    let n = ext_wave.len();
    let mut out: Vec<f64> = Vec::with_capacity(wave.len());
    let k: f64 = -0.4 * a0;
    for (i, &x) in wave.iter().enumerate() {
        let e: f64 = if x.is_nan() {
            x
        } else if x > ext_wave[n - 1] {
            ext[n - 1]
        } else if x < ext_wave[0] {
            ext[0]
        } else {
            // find largest j with ext_wave[j] <= x
            let mut j: usize = 0;
            let mut lo: usize = 0;
            let mut hi: usize = n - 1;
            while lo <= hi {
                let mid = (lo + hi) / 2;
                if ext_wave[mid] <= x {
                    j = mid;
                    lo = mid + 1;
                } else {
                    if mid == 0 {
                        break;
                    }
                    hi = mid - 1;
                }
            }
            if x == ext_wave[j] || j == n - 1 {
                ext[j]
            } else {
                let slope = (ext[j + 1] - ext[j]) / (ext_wave[j + 1] - ext_wave[j]);
                let mut r = slope * (x - ext_wave[j]) + ext[j];
                if r.is_nan() {
                    r = slope * (x - ext_wave[j + 1]) + ext[j + 1];
                    if r.is_nan() && ext[j] == ext[j + 1] {
                        r = ext[j];
                    }
                }
                r
            }
        };
        let val = spectrum[i] * 10f64.powf(k * e);
        out.push(val);
    }
    out
}
