use std::f64::consts::PI;

pub fn get_image_distance(ny: usize, nx: usize, x0: f64, y0: f64, pa: f64, ba: f64) -> Vec<f64> {
    let mut result = Vec::with_capacity(ny * nx);
    let a_b = 1.0 / ba;
    let cos_th = pa.cos();
    let sin_th = pa.sin();
    let a_b_sq = a_b * a_b;
    let cos_sq = cos_th * cos_th;
    let sin_sq = sin_th * sin_th;

    let a1 = cos_sq + a_b_sq * sin_sq;
    let a2 = -2.0 * cos_th * sin_th * (a_b_sq - 1.0);
    let a3 = sin_sq + a_b_sq * cos_sq;

    for i in 0..ny {
        let y = i as f64 - y0;
        let y2 = y * y;
        for j in 0..nx {
            let x = j as f64 - x0;
            let x2 = x * x;
            let xy = x * y;
            let val = (a1 * x2 + a2 * xy + a3 * y2).sqrt();
            result.push(val);
        }
    }
    result
}
