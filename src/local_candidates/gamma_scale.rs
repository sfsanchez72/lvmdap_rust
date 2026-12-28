pub fn gamma_scale(flux: &[f64], gamma: f64) -> Vec<f64> {
    flux.iter().map(|&x| x / x.abs() * x.abs().powf(gamma)).collect()
}
