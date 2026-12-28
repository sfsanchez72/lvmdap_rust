pub fn rotate(x: &[f64], y: &[f64], angle: Option<f64>) -> (Vec<f64>, Vec<f64>) {
    let angle = angle.unwrap_or(0.0);
    let theta = -1.0 * angle * std::f64::consts::PI / 180.0;
    let mut xx1 = Vec::with_capacity(x.len());
    let mut yy1 = Vec::with_capacity(y.len());
    
    for (&x_val, &y_val) in x.iter().zip(y.iter()) {
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();
        xx1.push(cos_theta * x_val - sin_theta * y_val);
        yy1.push(sin_theta * x_val + cos_theta * y_val);
    }
    
    (xx1, yy1)
}
