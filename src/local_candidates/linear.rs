fn max_propagating_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

fn min_propagating_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

pub fn linear(x: &[f64], scale_min: Option<f64>, scale_max: Option<f64>) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }

    let lo = match scale_min {
        Some(value) => value,
        None => {
            let mut value = x[0];
            for &v in &x[1..] {
                value = min_propagating_nan(value, v);
            }
            value
        }
    };

    let hi = match scale_max {
        Some(value) => value,
        None => {
            let mut value = x[0];
            for &v in &x[1..] {
                value = max_propagating_nan(value, v);
            }
            value
        }
    };

    let denominator = hi - lo;
    let mut output = Vec::with_capacity(x.len());

    for &v in x {
        let c = min_propagating_nan(max_propagating_nan(v, lo), hi);
        let y = (c - lo) / denominator;

        if y < 0.0 {
            output.push(0.0);
        } else if y > 1.0 {
            output.push(1.0);
        } else {
            output.push(y);
        }
    }

    output
}
