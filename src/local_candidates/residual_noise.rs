pub fn residual_noise(residual: &[f64], window: usize) -> Vec<f64> {
    let n = residual.len();
    let mut error = vec![f64::NAN; n];

    if n == 0 {
        return error;
    }

    let half = window / 2;

    for i in 0..n {
        if !residual[i].is_finite() {
            continue;
        }

        let start = i.saturating_sub(half);
        let end = i
            .saturating_add(half)
            .saturating_add(1)
            .min(n);

        let mut finite_samples = Vec::new();
        for &value in &residual[start..end] {
            if value.is_finite() {
                finite_samples.push(value);
            }
        }

        if finite_samples.len() < 5 {
            continue;
        }

        finite_samples.sort_by(|a, b| a.total_cmp(b));
        let count = finite_samples.len();
        let center = if count % 2 == 1 {
            finite_samples[count / 2]
        } else {
            (finite_samples[count / 2 - 1] + finite_samples[count / 2]) / 2.0
        };

        let mut deviations: Vec<f64> = finite_samples
            .into_iter()
            .map(|sample| (sample - center).abs())
            .collect();

        deviations.sort_by(|a, b| a.total_cmp(b));
        let deviation_count = deviations.len();
        let median_deviation = if deviation_count % 2 == 1 {
            deviations[deviation_count / 2]
        } else {
            (deviations[deviation_count / 2 - 1] + deviations[deviation_count / 2]) / 2.0
        };

        error[i] = 1.4826 * median_deviation;
    }

    error
}
