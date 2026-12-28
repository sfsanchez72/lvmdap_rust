pub fn continuum_snr(continuum: f64, error: &[f64], valid: &[bool]) -> f64 {
    // Count true entries in `valid`
    let mut n_true: usize = 0;
    for &v in valid.iter() {
        if v {
            n_true += 1;
        }
    }

    // If no valid entries, sigma is NaN
    if n_true == 0 {
        return f64::NAN;
    }

    // Collect error values where valid
    let mut x: Vec<f64> = Vec::with_capacity(n_true);
    for (i, &v) in valid.iter().enumerate() {
        if v {
            x.push(error[i]);
        }
    }

    // Compute dot product with block accumulation
    let len_x: usize = x.len();
    let mut dot: f64 = 0.0;
    if len_x == 1 {
        dot = x[0] * x[0];
    } else {
        let n1: usize = len_x & !15; // largest multiple of 16 <= len_x
        let mut acc: [[f64; 4]; 4] = [[0.0; 4]; 4];
        let mut i: usize = 0;
        while i < n1 {
            for r in 0..4 {
                for l in 0..4 {
                    let e: usize = i + 4 * r + l;
                    acc[r][l] = x[e].mul_add(x[e], acc[r][l]);
                }
            }
            let mut red: [[f64; 2]; 4] = [[0.0; 2]; 4];
            for r in 0..4 {
                red[r][0] = acc[r][0] + acc[r][2];
                red[r][1] = acc[r][1] + acc[r][3];
            }
            let v45_0: f64 = red[0][0] + red[1][0];
            let v45_1: f64 = red[0][1] + red[1][1];
            let v67_0: f64 = red[2][0] + red[3][0];
            let v67_1: f64 = red[2][1] + red[3][1];
            dot = (v45_0 + v67_0) + (v45_1 + v67_1);
            i += 16;
        }
        // Remaining elements
        while i < len_x {
            dot += x[i] * x[i];
            i += 1;
        }
    }

    // Norm is sqrt(dot)
    let norm: f64 = dot.sqrt();

    // sigma = sqrt(pi/2) * norm / n_true
    let sigma: f64 = ((std::f64::consts::PI / 2.0).sqrt()) * norm / (n_true as f64);

    // Return continuum / sigma if sigma is finite and > 0, else NaN
    if sigma.is_finite() && sigma > 0.0 {
        continuum / sigma
    } else {
        f64::NAN
    }
}
