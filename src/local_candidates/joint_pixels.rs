const C: f64 = 299792.458;

pub fn joint_pixels(
    w: &[f64],
    y: &[f64],
    e: &[f64],
    bad: &[bool],
    rest_a: &[f64],
    grid_a: &[f64],
    rest_b: &[f64],
    grid_b: &[f64],
    padding: f64,
) -> Vec<i64> {
    let first_a = *grid_a.first().expect("grid_a must not be empty");
    let last_a = *grid_a.last().expect("grid_a must not be empty");
    let first_b = *grid_b.first().expect("grid_b must not be empty");
    let last_b = *grid_b.last().expect("grid_b must not be empty");

    let mut min_end = f64::INFINITY;
    let mut max_end = f64::NEG_INFINITY;
    let mut saw_nan = false;
    let mut observed = false;

    let mut visit = |value: f64| {
        observed = true;
        if value.is_nan() {
            saw_nan = true;
        } else {
            if value < min_end {
                min_end = value;
            }
            if value > max_end {
                max_end = value;
            }
        }
    };

    let factor_a_first = 1.0 + first_a / C;
    for &line in rest_a {
        visit(line * factor_a_first);
    }

    let factor_a_last = 1.0 + last_a / C;
    for &line in rest_a {
        visit(line * factor_a_last);
    }

    let factor_b_first = 1.0 + first_b / C;
    for &line in rest_b {
        visit(line * factor_b_first);
    }

    let factor_b_last = 1.0 + last_b / C;
    for &line in rest_b {
        visit(line * factor_b_last);
    }

    if !observed {
        panic!("ends must not be empty");
    }

    let (min_value, max_value) = if saw_nan {
        (f64::NAN, f64::NAN)
    } else {
        (min_end, max_end)
    };

    let lo = min_value - padding;
    let hi = max_value + padding;

    let mut result = Vec::with_capacity(w.len());
    for i in 0..w.len() {
        let keep = (w[i] >= lo)
            & (w[i] <= hi)
            & !bad[i]
            & y[i].is_finite()
            & e[i].is_finite()
            & (e[i] > 0.0);
        result.push(if keep { 1 } else { 0 });
    }

    result
}
