pub fn analytic_errors(
    wave: &[f64],
    error: &[f64],
    centers: &[f64],
    widths: &[f64],
    flux: &[f64],
    pixel_step: f64,
    chi2: f64,
    dof: f64,
) -> Vec<f64> {
    let n = centers.len();
    let mut result = vec![f64::NAN; 3 * n];

    if dof <= 0.0 || !chi2.is_finite() {
        return result;
    }

    let ratio = chi2 / dof;
    let max_value = if ratio > 1.0 { ratio } else { 1.0 };
    let inflation = max_value.sqrt();

    let c = 299792.458_f64;
    let pi = std::f64::consts::PI;

    for j in 0..n {
        let center = centers[j];

        let width = match widths.get(j) {
            Some(value) => *value,
            None => break,
        };

        let amplitude = match flux.get(j) {
            Some(value) => *value,
            None => break,
        };

        let mut near_values = Vec::new();
        for (&wave_value, &error_value) in wave.iter().zip(error.iter()) {
            if (wave_value - center).abs() <= 2.0 * width
                && error_value.is_finite()
                && error_value > 0.0
            {
                near_values.push(error_value);
            }
        }

        if near_values.is_empty() || !width.is_finite() || width <= 0.0 {
            continue;
        }

        near_values.sort_by(|a, b| a.total_cmp(b));
        let count = near_values.len();
        let median = if count == 0 {
            f64::NAN
        } else if count % 2 == 1 {
            (0.0 + near_values[count / 2]) / 1.0
        } else {
            ((0.0 + near_values[count / 2 - 1]) + near_values[count / 2]) / 2.0
        };

        let noise = median * inflation;
        result[j] = noise * (3.0 * pi.sqrt() * width * pixel_step).sqrt();

        let peak = amplitude.abs() / ((2.0 * pi).sqrt() * width);
        if peak.is_finite() && peak > 0.0 && center > 0.0 {
            result[2 * n + j] =
                (noise / peak) * ((2.0 * width * pixel_step / pi.sqrt()).sqrt());
            result[n + j] = c * result[2 * n + j] / center;
        }
    }

    result
}
