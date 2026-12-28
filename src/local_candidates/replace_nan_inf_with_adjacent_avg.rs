pub fn replace_nan_inf_with_adjacent_avg(x: &[f64], nx: usize) -> Vec<f64> {
    let ny = x.len() / nx;
    let mut result = vec![0.0; x.len()];
    
    // Copy input to result and create mask for finite values
    let mut mask = vec![false; x.len()];
    for i in 0..x.len() {
        result[i] = x[i];
        mask[i] = x[i].is_finite();
        if !mask[i] {
            result[i] = 0.0;
        }
    }
    
    // Define kernel (5x7)
    let kernel = [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    ];
    
    // Convolve sum
    let mut convolved_sum = vec![0.0; x.len()];
    for y in 0..ny {
        for x_idx in 0..nx {
            let mut sum = 0.0;
            let mut valid_count = 0.0;
            
            for ky in 0..5 {
                for kx in 0..7 {
                    let py = y as i32 + ky as i32 - 2;
                    let px = x_idx as i32 + kx as i32 - 3;
                    
                    // Clamp coordinates to boundary
                    let clamped_y = py.max(0).min((ny - 1) as i32) as usize;
                    let clamped_x = px.max(0).min((nx - 1) as i32) as usize;
                    
                    if py >= 0 && py < ny as i32 && px >= 0 && px < nx as i32 {
                        sum += result[clamped_y * nx + clamped_x] * kernel[ky][kx];
                        valid_count += kernel[ky][kx];
                    } else {
                        // Extend boundary by clamping
                        sum += result[clamped_y * nx + clamped_x] * kernel[ky][kx];
                        valid_count += kernel[ky][kx];
                    }
                }
            }
            
            convolved_sum[y * nx + x_idx] = sum;
        }
    }
    
    // Convolve mask
    let mut convolved_mask = vec![0.0; x.len()];
    for y in 0..ny {
        for x_idx in 0..nx {
            let mut sum = 0.0;
            
            for ky in 0..5 {
                for kx in 0..7 {
                    let py = y as i32 + ky as i32 - 2;
                    let px = x_idx as i32 + kx as i32 - 3;
                    
                    // Clamp coordinates to boundary
                    let clamped_y = py.max(0).min((ny - 1) as i32) as usize;
                    let clamped_x = px.max(0).min((nx - 1) as i32) as usize;
                    
                    if py >= 0 && py < ny as i32 && px >= 0 && px < nx as i32 {
                        sum += if mask[clamped_y * nx + clamped_x] { kernel[ky][kx] } else { 0.0 };
                    } else {
                        // Extend boundary by clamping
                        sum += if mask[clamped_y * nx + clamped_x] { kernel[ky][kx] } else { 0.0 };
                    }
                }
            }
            
            convolved_mask[y * nx + x_idx] = sum;
        }
    }
    
    // Calculate adjacent average
    let mut adjacent_avg = vec![0.0; x.len()];
    for i in 0..x.len() {
        if convolved_mask[i] > 0.0 {
            adjacent_avg[i] = convolved_sum[i] / convolved_mask[i];
        } else {
            adjacent_avg[i] = f64::NAN;
        }
    }
    
    // Replace NaN/Inf values with adjacent average
    for i in 0..x.len() {
        if !mask[i] {
            result[i] = adjacent_avg[i];
        }
    }
    
    result
}
