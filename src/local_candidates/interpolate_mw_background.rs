pub fn interpolate_mw_background(
    model: &[f64],
    variance: &[f64],
    bad: &[bool],
    background: &[bool],
    galaxy: &[bool],
    ncol: usize,
) -> (Vec<f64>, Vec<f64>, Vec<i64>, Vec<i64>, i64) {
    let nrow = background.len();
    let mut out_model = model.to_vec();
    let mut out_variance = variance.to_vec();
    let mut out_bad = bad.to_vec();
    let mut interpolated = vec![0_i64; nrow];
    let mut missing = 0_i64;

    for p in 0..ncol {
        let mut good = vec![false; nrow];
        let mut donors = Vec::new();

        for r in 0..nrow {
            let idx = r * ncol + p;
            let is_good = background[r]
                && !out_bad[idx]
                && out_model[idx].is_finite()
                && out_variance[idx].is_finite();
            good[r] = is_good;
            if is_good {
                donors.push(r);
            }
        }

        if donors.is_empty() {
            missing += 1;
            for r in 0..nrow {
                if galaxy[r] {
                    let idx = r * ncol + p;
                    out_bad[idx] = true;
                    out_model[idx] = f64::NAN;
                }
            }
            continue;
        }

        let nd = donors.len();

        for r in 0..nrow {
            if good[r] {
                continue;
            }

            let mut lo = 0_usize;
            let mut hi = nd;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if donors[mid] < r {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let k = lo;

            let left_idx = if k > 0 { k - 1 } else { 0 };
            let right_idx = if k < nd { k } else { nd - 1 };

            let left = donors[left_idx];
            let right = donors[right_idx];
            let span = right - left;

            let w = if span != 0 {
                ((r - left) as f64) / (span as f64)
            } else {
                0.0
            };

            let left_pos = left * ncol + p;
            let right_pos = right * ncol + p;
            let receiver_pos = r * ncol + p;

            let left_model = out_model[left_pos];
            let right_model = out_model[right_pos];
            let left_variance = out_variance[left_pos];
            let right_variance = out_variance[right_pos];

            let one_minus_w = 1.0 - w;
            let new_model = one_minus_w * left_model + w * right_model;
            let new_variance = (one_minus_w * one_minus_w) * left_variance
                + (w * w) * right_variance;

            out_model[receiver_pos] = new_model;
            out_variance[receiver_pos] = new_variance;
            out_bad[receiver_pos] = false;
            interpolated[r] = 1;
        }
    }

    let bad_i64 = out_bad
        .iter()
        .map(|&value| if value { 1_i64 } else { 0_i64 })
        .collect();

    (
        out_model,
        out_variance,
        bad_i64,
        interpolated,
        missing,
    )
}
