pub fn unit_vectors(ra: &[f64], dec: &[f64]) -> Vec<f64> {
    assert_eq!(ra.len(), dec.len());

    let deg_to_rad = std::f64::consts::PI / 180.0;
    let n = ra.len();
    let mut result = Vec::with_capacity(n * 3);

    for i in 0..n {
        let ra_rad = ra[i] * deg_to_rad;
        let dec_rad = dec[i] * deg_to_rad;

        let cos_dec = dec_rad.cos();
        let cos_ra = ra_rad.cos();
        result.push(cos_dec * cos_ra);

        let sin_ra = ra_rad.sin();
        result.push(cos_dec * sin_ra);

        result.push(dec_rad.sin());
    }

    result
}
