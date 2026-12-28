pub fn _unit_vec(ra_deg: &[f64], dec_deg: &[f64]) -> Vec<f64> {
    let ra = ra_deg.iter().map(|&x| x.to_radians()).collect::<Vec<f64>>();
    let dec = dec_deg.iter().map(|&x| x.to_radians()).collect::<Vec<f64>>();
    let cd = dec.iter().map(|&x| x.cos()).collect::<Vec<f64>>();
    
    let mut result = Vec::with_capacity(ra.len() * 3);
    for i in 0..ra.len() {
        result.push(cd[i] * ra[i].cos());
        result.push(cd[i] * ra[i].sin());
        result.push(dec[i].sin());
    }
    
    result
}
