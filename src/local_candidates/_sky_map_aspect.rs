pub fn _sky_map_aspect(dec: &[f64]) -> f64 {
    let finite: Vec<f64> = dec.iter().filter(|&&x| x.is_finite()).cloned().collect();
    
    if finite.is_empty() {
        return 1.0;
    }
    
    let median = {
        let mut sorted = finite.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let len = sorted.len();
        if len % 2 == 0 {
            (sorted[len / 2 - 1] + sorted[len / 2]) / 2.0
        } else {
            sorted[len / 2]
        }
    };
    
    let median_rad = median.to_radians();
    let cos_median = median_rad.cos();
    let denominator = cos_median.max(1e-6);
    
    1.0 / denominator
}
