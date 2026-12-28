pub fn joint_spatial_settings(
    common: Option<f64>,
    velocity: Option<f64>,
    flux: Option<f64>,
    neighbors: Option<f64>,
    iterations: Option<f64>,
) -> Option<(i64, i64, f64, f64, i64)> {
    // If all three are None, return the special sentinel value
    if common.is_none() && velocity.is_none() && flux.is_none() {
        return Some((0, 0, f64::NAN, f64::NAN, 0));
    }

    // Resolve velocity and flux
    let velocity = match velocity {
        Some(v) => v,
        None => common.unwrap_or(f64::NAN),
    };
    let flux = match flux {
        Some(f) => f,
        None => common.unwrap_or(f64::NAN),
    };

    // Validate velocity and flux
    if !velocity.is_finite() || velocity <= 0.0 {
        return None;
    }
    if !flux.is_finite() || flux <= 0.0 {
        return None;
    }

    // Resolve neighbors and iterations with defaults
    let neighbors = neighbors.unwrap_or(6.0);
    let iterations = iterations.unwrap_or(1.0);

    // Validate neighbors
    if neighbors.fract() != 0.0 || neighbors < 2.0 {
        return None;
    }

    // Validate iterations
    if iterations.fract() != 0.0 || iterations < 1.0 {
        return None;
    }

    Some((
        1,
        neighbors as i64,
        velocity,
        flux,
        iterations as i64,
    ))
}
