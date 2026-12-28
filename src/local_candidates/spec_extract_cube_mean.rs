pub fn spec_extract_cube_mean(
    data: &[f64],
    nw: usize,
    ny: usize,
    nx: usize,
    seg: &[i64],
) -> (Vec<f64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let ns_i64 = seg
        .iter()
        .copied()
        .max()
        .expect("seg must not be empty");
    assert!(ns_i64 >= 0, "ns must be nonnegative");

    let ns = ns_i64 as usize;
    let plane = ny.checked_mul(nx).expect("shape overflow");
    let out_len = ns.checked_mul(nw).expect("output size overflow");

    let mut out = vec![0.0_f64; out_len];
    let mut inv_seg = vec![0_i64; seg.len()];
    let mut x = vec![0_i64; ns];
    let mut y = vec![0_i64; ns];
    let mut npt = vec![0_i64; ns];

    let ns_i128 = ns_i64 as i128;

    for ix in 0..nx {
        for iy in 0..ny {
            let spatial = iy * nx + ix;
            let spec_i = seg[spatial];

            if spec_i == 0 {
                inv_seg[spatial] = 1;
            }

            let spec_i_out = (spec_i as i128) - 1;
            let out_idx_i128 = if spec_i_out < 0 {
                spec_i_out + ns_i128
            } else {
                spec_i_out
            };

            assert!(
                out_idx_i128 >= 0 && out_idx_i128 < ns_i128,
                "segment index out of bounds"
            );

            let out_idx = out_idx_i128 as usize;
            let out_base = out_idx.checked_mul(nw).expect("index overflow");

            for iw in 0..nw {
                let raw = data[iw * plane + spatial];
                let value = if raw.is_finite() { raw } else { 0.0 };
                out[out_base + iw] += value;
            }

            if spec_i_out >= 0 {
                let idx = spec_i_out as usize;
                x[idx] += ix as i64;
                y[idx] += iy as i64;
                npt[idx] += 1;
            }
        }
    }

    for i in 0..ns {
        let denom = npt[i] as f64;
        let base = i * nw;
        for iw in 0..nw {
            out[base + iw] = out[base + iw] / denom;
        }
    }

    (out, inv_seg, x, y, npt)
}
