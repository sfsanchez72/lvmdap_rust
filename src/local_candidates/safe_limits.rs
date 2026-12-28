pub fn safe_limits(values: &[f64], log: bool) -> (f64, f64) {
    let mut found = false;
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;

    for &value in values {
        if !value.is_finite() {
            continue;
        }
        if log && !(value > 0.0) {
            continue;
        }

        if !found {
            lo = value;
            hi = value;
            found = true;
        } else {
            if value < lo {
                lo = value;
            }
            if value > hi {
                hi = value;
            }
        }
    }

    if !found {
        return if log { (1.0, 10.0) } else { (0.0, 1.0) };
    }

    if lo == hi {
        if log {
            return (lo / 1.2, hi * 1.2);
        } else {
            let lo_margin = (lo.abs() * 0.05).max(1.0);
            let hi_margin = (hi.abs() * 0.05).max(1.0);
            return (lo - lo_margin, hi + hi_margin);
        }
    }

    (lo, hi)
}
