const _DEGREE: usize = 3;

pub fn _knots(x: &[f64], dw: f64) -> Vec<f64> {
    let mut lo = x[0];
    let mut hi = x[0];
    for &v in &x[1..] {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }

    let n_inner = (((hi - lo) / dw).ceil() as usize).max(1);
    let num = n_inner + 1;
    let div = num - 1;

    let mut out = vec![lo; _DEGREE];
    let start = out.len();

    let delta = hi - lo;
    let step = delta / (div as f64);

    for i in 0..num {
        let y = if step == 0.0 {
            ((i as f64) / (div as f64)) * delta + lo
        } else {
            (i as f64) * step + lo
        };
        out.push(y);
    }

    out[start + num - 1] = hi;
    out.extend_from_slice(&[hi; _DEGREE]);

    out
}
