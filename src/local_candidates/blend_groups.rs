pub fn blend_groups(
    centers: &[f64],
    inst_sigma: &[f64],
    n_resolution: f64,
) -> (Vec<i64>, Vec<i64>) {
    const FWHM_PER_SIGMA: f64 = 2.354;

    if centers.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // np.argsort(centers) (default kind, float64): NumPy 2.3.5 AVX2 tie order, NaN last (D8)
    let order: Vec<usize> = crate::np_argsort::np_argsort_f64(centers);

    let mut indices = Vec::with_capacity(centers.len());
    let mut lengths = Vec::new();
    let mut current_len: usize = 0;
    let mut previous: Option<usize> = None;

    for k in order {
        if current_len > 0 {
            if let Some(prev) = previous {
                let threshold =
                    (n_resolution * FWHM_PER_SIGMA) * inst_sigma[k];
                if centers[k] - centers[prev] > threshold {
                    lengths.push(current_len as i64);
                    current_len = 0;
                }
            }
        }

        indices.push(k as i64);
        current_len += 1;
        previous = Some(k);
    }

    if current_len > 0 {
        lengths.push(current_len as i64);
    }

    (indices, lengths)
}
