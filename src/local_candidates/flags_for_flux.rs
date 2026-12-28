pub fn flags_for_flux(
    flux: &[f64],
    lower: &[f64],
    upper_flag: &[f64],
    active: &[bool],
) -> Vec<i64> {
    let mut flags = vec![0_i64; flux.len()];

    for i in 0..flux.len() {
        if !lower[i].is_finite() {
            flags[i] = -1;
        }
    }

    for i in 0..flux.len() {
        if upper_flag[i].is_finite() && flux[i] > upper_flag[i] {
            flags[i] = 2;
        }
    }

    for i in 0..flux.len() {
        if active[i] {
            flags[i] = 1;
        }
    }

    flags
}
