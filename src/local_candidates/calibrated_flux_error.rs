pub fn calibrated_flux_error(
    error: &[f64],
    flux: &[f64],
    scale: f64,
    systematic: f64,
) -> Vec<f64> {
    if systematic == 0.0 {
        return error.iter().map(|&e| scale * e).collect();
    }

    let len = if error.len() == flux.len() {
        error.len()
    } else if error.len() == 1 {
        flux.len()
    } else if flux.len() == 1 {
        error.len()
    } else {
        panic!("incompatible array lengths");
    };

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let e = error[if error.len() == 1 { 0 } else { i }];
        let f = flux[if flux.len() == 1 { 0 } else { i }];
        let scaled_error = scale * e;
        let systematic_flux = systematic * f;
        out.push(scaled_error.hypot(systematic_flux));
    }
    out
}
