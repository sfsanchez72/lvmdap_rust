//! Display-only cube RGB projection with independent 99th-percentile scaling.
use crate::dap_misc::np_percentile_linear;

/// Input flux is flattened in wavelength, row, column order. A true element
/// in the optional mask excludes that sample throughout the preview.
pub fn create_rgb(
    flux: &[f64],
    wavelength: &[f64],
    shape: [usize; 2],
    passbands: [[f64; 2]; 3],
    mask: Option<&[bool]>,
) -> Result<Vec<[u8; 3]>, String> {
    let pixels = shape[0].checked_mul(shape[1]).ok_or("RGB dimensions overflow")?;
    let elements = pixels.checked_mul(wavelength.len()).ok_or("Cube dimensions overflow")?;
    if elements != flux.len() || mask.is_some_and(|m| m.len() != elements) {
        return Err("RGB cube, mask and wavelength shapes disagree".into());
    }
    let mut image = vec![[0; 3]; pixels];
    for (channel, [low, high]) in passbands.into_iter().enumerate() {
        if !low.is_finite() || !high.is_finite() || high < low {
            return Err("RGB passband limits must be finite and ordered".into());
        }
        let mut sums = vec![0.0; pixels];
        let mut counts = vec![0usize; pixels];
        for (plane, &wave) in wavelength.iter().enumerate() {
            if wave < low || wave > high || !wave.is_finite() {
                continue;
            }
            let offset = plane * pixels;
            for pixel in 0..pixels {
                let cell = offset + pixel;
                let value = flux[cell];
                if value.is_finite() && !mask.is_some_and(|m| m[cell]) {
                    sums[pixel] += value;
                    counts[pixel] += 1;
                }
            }
        }
        let means: Vec<_> = sums.into_iter().zip(counts).map(|(sum, count)| {
            if count == 0 { f64::NAN } else { sum / count as f64 }
        }).collect();
        let valid: Vec<_> = means.iter().copied().filter(|v| v.is_finite()).collect();
        if valid.is_empty() {
            continue;
        }
        let top = np_percentile_linear(&valid, &[99.0]).map_err(|err| format!("{err:?}"))?[0];
        if top.is_finite() && top > 0.0 {
            for (pixel, value) in image.iter_mut().zip(means) {
                if value.is_finite() {
                    pixel[channel] = (255.0 * (value / top).clamp(0.0, 1.0)).round() as u8;
                }
            }
        }
    }
    Ok(image)
}
