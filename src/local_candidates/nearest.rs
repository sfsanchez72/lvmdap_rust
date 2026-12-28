pub fn nearest(ix: i64, iy: i64, xs: &[i64], ys: &[i64], previous: i64) -> i64 {
    let mut min_dist = 1e12;
    let mut result = previous;
    
    for ii in 0..xs.len() {
        let dx = (xs[ii] as f64) - (ix as f64);
        let dy = (ys[ii] as f64) - (iy as f64);
        let dist = (dx * dx + dy * dy).sqrt();
        
        if dist < min_dist {
            min_dist = dist;
            result = ii as i64;
        }
    }
    
    result
}
