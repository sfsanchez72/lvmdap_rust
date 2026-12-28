pub fn _parabola(grid: &[f64], chi: &[f64], n_dof: f64) -> (f64, f64, i64) {
    let mut min_index: Option<usize> = None;
    let mut min_value = f64::NAN;

    for (idx, &value) in chi.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        match min_index {
            None => {
                min_index = Some(idx);
                min_value = value;
            }
            Some(_) => {
                if value < min_value {
                    min_index = Some(idx);
                    min_value = value;
                }
            }
        }
    }

    let i = min_index.expect("all values are NaN");
    let n = grid.len();

    let mut best = grid[i];
    let mut error = f64::NAN;
    let mut at_edge = false;

    let half_range = 0.5 * (grid[n - 1] - grid[0]);

    if i > 0
        && i + 1 < n
        && chi[i - 1].is_finite()
        && chi[i].is_finite()
        && chi[i + 1].is_finite()
    {
        let a = chi[i - 1];
        let b = chi[i];
        let c = chi[i + 1];
        let h = grid[1] - grid[0];
        let curvature = a - 2.0 * b + c;

        if curvature > 0.0 {
            best = grid[i] + h * (a - c) / (2.0 * curvature);
            let a_total = curvature / (2.0 * h * h) * n_dof;
            error = if a_total > 0.0 {
                (b.max(1e-12) / a_total).sqrt()
            } else {
                f64::NAN
            };
        }
    } else {
        at_edge = n > 1;
        error = if n > 1 { half_range } else { f64::NAN };
    }

    (best, error, if at_edge { 1 } else { 0 })
}
