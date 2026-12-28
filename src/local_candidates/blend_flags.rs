const C_KMS: f64 = 299792.458;
const HALPHA: f64 = 6562.85;

fn interp(x: f64, wave: &[f64], lsf: &[f64]) -> f64 {
    if wave.is_empty() || lsf.is_empty() || wave.len() != lsf.len() {
        return f64::NAN;
    }
    if x.is_nan() {
        return f64::NAN;
    }

    let last = wave.len() - 1;
    if x < wave[0] {
        return lsf[0];
    }
    if x > wave[last] {
        return lsf[last];
    }
    if x == wave[last] {
        return lsf[last];
    }
    if wave.len() == 1 {
        return lsf[0];
    }

    let hi = wave.partition_point(|&v| v <= x);
    let j = hi.saturating_sub(1);

    let slope = (lsf[j + 1] - lsf[j]) / (wave[j + 1] - wave[j]);
    slope * (x - wave[j]) + lsf[j]
}

pub fn blend_flags(
    wave: &[f64],
    lsf: &[f64],
    weak_rest: &[f64],
    strong_rest: &[f64],
    primary: f64,
    components: &[f64],
) -> Vec<i64> {
    let mut flags = vec![0_i64; weak_rest.len()];

    if !primary.is_finite() {
        return flags;
    }

    let ha_center = HALPHA * (1.0 + primary / C_KMS);
    let ha_width = interp(ha_center, wave, lsf).hypot(ha_center * 20.0 / C_KMS);
    let threshold = 2.5 * ha_width * C_KMS / ha_center;

    let mut distinct = Vec::new();
    for &component in components {
        if component.is_finite() && (component - primary).abs() > threshold {
            distinct.push(component);
        }
    }

    if distinct.is_empty() {
        return flags;
    }

    let mut strong_centers = Vec::with_capacity(strong_rest.len().saturating_mul(distinct.len()));
    for &strong in strong_rest {
        for &component in &distinct {
            strong_centers.push(strong * (1.0 + component / C_KMS));
        }
    }

    let weak_factor = 1.0 + primary / C_KMS;
    let weak_centers: Vec<f64> = weak_rest
        .iter()
        .map(|&weak| weak * weak_factor)
        .collect();

    let s: Vec<f64> = strong_centers
        .iter()
        .map(|&center| {
            interp(center, wave, lsf).hypot(center * 20.0 / C_KMS)
        })
        .collect();

    let w: Vec<f64> = weak_centers
        .iter()
        .map(|&center| {
            interp(center, wave, lsf).hypot(center * 20.0 / C_KMS)
        })
        .collect();

    for k in 0..weak_centers.len() {
        let weak_center = weak_centers[k];
        let weak_width = w[k];

        for m in 0..strong_centers.len() {
            if (weak_center - strong_centers[m]).abs() < 2.0 * weak_width.hypot(s[m]) {
                flags[k] = 1;
                break;
            }
        }
    }

    flags
}
