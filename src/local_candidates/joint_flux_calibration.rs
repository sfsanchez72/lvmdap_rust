pub fn joint_flux_calibration(scale: Option<f64>, systematic: Option<f64>) -> Option<(f64, f64)> {
    let scale = scale.unwrap_or(1.0);
    let systematic = systematic.unwrap_or(0.0);

    if !scale.is_finite() || scale <= 0.0 || !systematic.is_finite() || systematic < 0.0 {
        None
    } else {
        Some((scale, systematic))
    }
}
