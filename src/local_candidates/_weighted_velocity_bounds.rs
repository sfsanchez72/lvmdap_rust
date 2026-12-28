pub fn _weighted_velocity_bounds(
    velocity: f64,
    error: f64,
    halfwidth: f64,
    map_lo: Option<f64>,
    map_hi: Option<f64>,
) -> (Vec<f64>, i64) {
    let py_max = |a: f64, b: f64| if b > a { b } else { a };
    let py_min = |a: f64, b: f64| if b < a { b } else { a };

    let halfwidth = if error.is_finite() {
        py_max(halfwidth, 3.0 * error)
    } else {
        halfwidth
    };

    let bounds_lo = velocity - halfwidth;
    let bounds_hi = velocity + halfwidth;

    let (map_lo, map_hi) = match (map_lo, map_hi) {
        (Some(map_lo), Some(map_hi)) => (map_lo, map_hi),
        _ => return (vec![bounds_lo, bounds_hi], 0),
    };

    let lo = py_max(bounds_lo, map_lo);
    let hi = py_min(bounds_hi, map_hi);

    if lo < hi {
        (vec![lo, hi], 0)
    } else {
        (vec![map_lo, map_hi], 1)
    }
}
