pub fn coordinates(ra: &[f64], dec: &[f64]) -> Vec<f64> {
    const DEG2RAD: f64 = std::f64::consts::PI / 180.0;

    let mut out = Vec::with_capacity(ra.len() * 3);
    for i in 0..ra.len() {
        let r = ra[i] * DEG2RAD;
        let d = dec[i] * DEG2RAD;

        let cos_r = r.cos();
        let cos_d = d.cos();
        let sin_r = r.sin();
        let sin_d = d.sin();

        out.push(cos_r * cos_d);
        out.push(sin_r * cos_d);
        out.push(sin_d);
    }
    out
}
