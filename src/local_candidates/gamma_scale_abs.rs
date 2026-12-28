pub fn gamma_scale_abs(x: &[f64], gamma: f64) -> Vec<f64> {
    x.iter().map(|&v| v.abs().powf(gamma)).collect()
}
