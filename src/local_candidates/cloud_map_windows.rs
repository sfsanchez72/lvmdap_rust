pub fn cloud_map_windows(
    gaia_velocity: f64,
    gaia_sigma: f64,
    correction: f64,
) -> Option<(f64, f64, f64, f64)> {
    if !gaia_velocity.is_finite()
        || !gaia_sigma.is_finite()
        || !correction.is_finite()
        || gaia_sigma < 0.0
    {
        return None;
    }

    let clipped_sigma = (2.0 * gaia_sigma).max(40.0).min(100.0);

    Some((
        gaia_velocity + correction,
        clipped_sigma,
        -60.0 + correction,
        80.0 + correction,
    ))
}
