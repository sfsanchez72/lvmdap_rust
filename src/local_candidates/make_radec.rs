use std::f64::consts::PI;

pub fn rotate(xx: &[f64], yy: &[f64], angle: Option<f64>) -> (Vec<f64>, Vec<f64>) {
    let angle = angle.unwrap_or(0.0);
    let theta = -1.0 * angle * PI / 180.0;
    let xx1: Vec<f64> = xx.iter().zip(yy.iter())
        .map(|(&x, &y)| (theta.cos() * x - theta.sin() * y))
        .collect();
    let yy1: Vec<f64> = xx.iter().zip(yy.iter())
        .map(|(&x, &y)| (theta.sin() * x + theta.cos() * y))
        .collect();
    (xx1, yy1)
}

pub fn make_radec(xx0: &[f64], yy0: &[f64], ra: Option<f64>, dec: Option<f64>, pa: Option<f64>) -> (Vec<f64>, Vec<f64>) {
    const PLATESCALE: f64 = 112.36748321030637;
    let pa = pa.unwrap_or(0.0);
    let ra = ra.unwrap_or(0.0);
    let dec = dec.unwrap_or(0.0);
    let (xx, yy) = rotate(xx0, yy0, Some(pa));
    let ra_fib: Vec<f64> = xx.iter()
        .map(|&x| ra + x * PLATESCALE / 3600.0 / (dec * PI / 180.0).cos())
        .collect();
    let dec_fib: Vec<f64> = yy.iter()
        .map(|&y| dec - y * PLATESCALE / 3600.0)
        .collect();
    (ra_fib, dec_fib)
}
