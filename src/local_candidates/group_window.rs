pub fn group_window(wave: &[f64], centers: &[f64], widths: &[f64], n_width: f64) -> Vec<i64> {
    let mut window = vec![0i64; wave.len()];
    for (center, &width) in centers.iter().zip(widths.iter()) {
        for (j, &w) in wave.iter().enumerate() {
            if (w - center).abs() <= n_width * width {
                window[j] = 1;
            }
        }
    }
    window
}
