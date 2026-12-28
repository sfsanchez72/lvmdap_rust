pub fn chord(degrees: &[f64]) -> Vec<f64> {
    const PI_OVER_180: f64 = std::f64::consts::PI / 180.0;

    degrees
        .iter()
        .map(|&d| ((d * PI_OVER_180) / 2.0).sin() * 2.0)
        .collect()
}
