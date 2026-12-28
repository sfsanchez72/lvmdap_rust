pub fn _cube_flux_factor(bunit: &str, user_factor: Option<f64>, native_flux_scale: f64) -> Option<f64> {
    if let Some(factor) = user_factor {
        if !factor.is_finite() || factor <= 0.0 {
            return None;
        }
        return Some(factor);
    }
    let unit = bunit.replace(' ', "").to_lowercase();
    if unit.contains("10^-16") || unit.contains("10**-16") || unit.contains("1e-16") || unit.contains("10-16") || unit.contains("10^(-16)") {
        return Some(native_flux_scale * 1e-16);
    }
    if unit.contains("erg") && (unit.contains("cm") || unit.contains("centimeter")) {
        return Some(native_flux_scale);
    }
    None
}
