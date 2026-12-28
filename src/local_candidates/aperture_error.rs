fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();

    if n < 8 {
        let mut result = 0.0;
        let mut i = 0;
        while i < n {
            result += values[i];
            i += 1;
        }
        return result;
    }

    if n <= 128 {
        let mut accumulators = [0.0; 8];
        for i in 0..8 {
            accumulators[i] = values[i];
        }

        let mut i = 8;
        let limit = n - (n % 8);
        while i < limit {
            accumulators[0] += values[i];
            accumulators[1] += values[i + 1];
            accumulators[2] += values[i + 2];
            accumulators[3] += values[i + 3];
            accumulators[4] += values[i + 4];
            accumulators[5] += values[i + 5];
            accumulators[6] += values[i + 6];
            accumulators[7] += values[i + 7];
            i += 8;
        }

        let mut result =
            ((accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]))
                + ((accumulators[4] + accumulators[5])
                    + (accumulators[6] + accumulators[7]));

        while i < n {
            result += values[i];
            i += 1;
        }
        return result;
    }

    let mut split = n / 2;
    split -= split % 8;

    pairwise_sum(&values[..split]) + pairwise_sum(&values[split..])
}

pub fn aperture_error(
    wave: &[f64],
    error: &[f64],
    bad: &[bool],
    window: &[bool],
) -> f64 {
    let n = wave.len();
    if n < 2 {
        panic!("wave must contain at least two elements");
    }
    assert_eq!(error.len(), n);
    assert_eq!(bad.len(), n);
    assert_eq!(window.len(), n);

    let mut dl = vec![0.0; n];
    dl[0] = wave[1] - wave[0];
    dl[n - 1] = wave[n - 1] - wave[n - 2];

    let mut i = 1;
    while i + 1 < n {
        dl[i] = (wave[i + 1] - wave[i - 1]) / 2.0;
        i += 1;
    }

    let mut terms = Vec::new();
    i = 0;
    while i < n {
        let value = error[i];
        if window[i] && !bad[i] && value.is_finite() && value > 0.0 {
            let product = value * dl[i];
            terms.push(product * product);
        }
        i += 1;
    }

    if terms.is_empty() {
        return f64::NAN;
    }

    pairwise_sum(&terms).sqrt()
}
