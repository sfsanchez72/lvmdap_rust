pub fn profiles(wave: &[f64], center: &[f64], sigma: &[f64]) -> Vec<f64> {
    // Pre‑compute the constant sqrt(2π)
    let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();

    let n_wave = wave.len();
    let n_center = center.len();

    // Result array in C order: wave index varies fastest
    let mut result = vec![0.0_f64; n_wave * n_center];

    for i in 0..n_wave {
        for j in 0..n_center {
            let diff = wave[i] - center[j];
            let scaled = diff / sigma[j];
            let exponent = -0.5 * scaled * scaled;
            let denom = sqrt_2pi * sigma[j];
            result[i * n_center + j] = exponent.exp() / denom;
        }
    }

    result
}
