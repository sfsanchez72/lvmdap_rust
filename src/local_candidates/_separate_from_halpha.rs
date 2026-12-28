pub fn _separate_from_halpha(rest: f64, halpha: f64, zmin: f64, zmax: f64) -> i64 {
    if rest * (1.0 + zmax) + 0.5 < halpha * (1.0 + zmin)
        || rest * (1.0 + zmin) - 0.5 > halpha * (1.0 + zmax)
    {
        1
    } else {
        0
    }
}
