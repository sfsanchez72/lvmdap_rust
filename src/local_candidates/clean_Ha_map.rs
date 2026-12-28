// Rust 2021 edition
// No external dependencies – only the standard library is used.

const C_LIGHT: f64 = 299_792.458;

/// Compute the median of a slice of `f64`.  
/// If the slice is empty, `f64::NAN` is returned.
fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

/// Clean the Ha map.
///
/// * `v`   – velocity array in C order (row‑major).  
/// * `mask` – mask array in C order (row‑major).  
/// * `nx`   – number of columns.  
/// * `max_vel` – maximum velocity threshold.  
/// * `min_vel` – minimum velocity threshold.
///
/// Returns a tuple `(v, mask)` with the updated arrays.
pub fn clean_Ha_map(
    v: &[f64],
    mask: &[i64],
    nx: usize,
    max_vel: f64,
    min_vel: f64,
) -> (Vec<f64>, Vec<i64>) {
    let ny = v.len() / nx;
    // Work on owned copies so we can modify them.
    let mut v = v.to_vec();
    let mut mask = mask.to_vec();

    // 1. Median of all velocity values where mask == 1
    let mut med_vals = Vec::new();
    for (val, &m) in v.iter().zip(mask.iter()) {
        if m == 1 {
            med_vals.push(*val);
        }
    }
    let _v_med = median(&med_vals); // not used later

    // 2. Velocity > max_vel
    for i in 0..v.len() {
        if v[i] > max_vel {
            let lo = 6562.0 * (1.0 + v[i] / C_LIGHT);
            v[i] = (lo / 6583.0 - 1.0) * C_LIGHT;
            mask[i] = 1;
        }
    }

    // 3. Velocity < min_vel
    for i in 0..v.len() {
        if v[i] < min_vel {
            mask[i] = 0;
        }
    }

    // Helper to get index in 1‑D array
    let idx = |iy: usize, ix: usize| iy * nx + ix;

    // 4. First pass – fill zeros using median of neighbours
    for iy in 1..(ny - 1) {
        for ix in 1..(nx - 1) {
            let i = idx(iy, ix);
            if mask[i] == 0 {
                // 3×3 neighbourhood
                let mut neigh_vals = Vec::new();
                let mut sum_mask = 0i64;
                for r in (iy - 1)..=(iy + 1) {
                    for c in (ix - 1)..=(ix + 1) {
                        let j = idx(r, c);
                        sum_mask += mask[j];
                        let val = v[j];
                        if val.is_finite() && val > 0.0 {
                            neigh_vals.push(val);
                        }
                    }
                }
                if sum_mask > 5 {
                    let med = median(&neigh_vals);
                    v[i] = med;
                    mask[i] = 1;
                }
            }
        }
    }

    // 5. Second pass – fill remaining zeros (if any)
    for iy in 1..(ny - 1) {
        for ix in 1..(nx - 1) {
            let i = idx(iy, ix);
            if v[i] == 0.0 {
                let mut neigh_vals = Vec::new();
                let mut sum_mask = 0i64;
                for r in (iy - 1)..=(iy + 1) {
                    for c in (ix - 1)..=(ix + 1) {
                        let j = idx(r, c);
                        sum_mask += mask[j];
                        let val = v[j];
                        if val.is_finite() && val > 0.0 {
                            neigh_vals.push(val);
                        }
                    }
                }
                if sum_mask > 5 {
                    let med = median(&neigh_vals);
                    v[i] = med;
                    mask[i] = 1;
                }
            }
        }
    }

    (v, mask)
}
