use std::f64;

pub fn doublet_ratios(
    rest: &[f64],
    oii_low: Option<f64>,
    oii_high: Option<f64>,
    sii_low: Option<f64>,
    sii_high: Option<f64>,
) -> Option<(Vec<i64>, Vec<i64>, Vec<f64>, Vec<f64>)> {
    // Constants
    const DOUBLET_RATIOS: [(&str, f64, f64, (f64, f64)); 2] = [
        ("oii_doublet_ratio", 3728.82, 3726.03, (0.35, 1.50)),
        ("sii_doublet_ratio", 6716.44, 6730.82, (0.44, 1.45)),
    ];

    // Helper to find indices close to a value
    fn close_indices(rest: &[f64], target: f64) -> Vec<i64> {
        rest.iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if v.is_nan() {
                    None
                } else if (v - target).abs() <= 0.005 {
                    Some(i as i64)
                } else {
                    None
                }
            })
            .collect()
    }

    // Result containers
    let mut num_indices = Vec::new();
    let mut den_indices = Vec::new();
    let mut lows = Vec::new();
    let mut highs = Vec::new();

    for &(key, numerator, denominator, default) in &DOUBLET_RATIOS {
        // Determine bounds
        let (low, high) = if key == "oii_doublet_ratio" {
            if let (Some(l), Some(h)) = (oii_low, oii_high) {
                (l, h)
            } else {
                default
            }
        } else {
            if let (Some(l), Some(h)) = (sii_low, sii_high) {
                (l, h)
            } else {
                default
            }
        };

        // Validate bounds
        if !(low.is_finite() && high.is_finite() && (0.0 < low) && (low < high)) {
            return None;
        }

        // Find matching indices
        let num = close_indices(rest, numerator);
        let den = close_indices(rest, denominator);

        if num.len() == 1 && den.len() == 1 {
            num_indices.push(num[0]);
            den_indices.push(den[0]);
            lows.push(low);
            highs.push(high);
        }
    }

    Some((num_indices, den_indices, lows, highs))
}
