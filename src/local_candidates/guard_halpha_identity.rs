// Rust 2021 edition
// No external dependencies – only the standard library.

pub fn guard_halpha_identity(
    raw: &[f64],
    peak_wave: &[f64],
    peak_sn: &[f64],
    rest: f64,
    integrated_z: f64,
    halfwidth: f64,
    sn_cut: f64,
) -> (Vec<f64>, Vec<i64>) {
    const C_KMS: f64 = 299_792.458;

    // All input slices must have the same length.
    let len = raw.len();
    assert_eq!(peak_wave.len(), len);
    assert_eq!(peak_sn.len(), len);

    let mut out_values = Vec::with_capacity(len);
    let mut out_flags = Vec::with_capacity(len);

    for i in 0..len {
        let raw_val = raw[i];
        let peak_wave_val = peak_wave[i];
        let peak_sn_val = peak_sn[i];

        // Compute peak_z
        let peak_z = peak_wave_val / rest - 1.0;

        // Determine if the value should be replaced
        let replaced = raw_val.is_finite()
            && peak_z.is_finite()
            && peak_sn_val.is_finite()
            && (peak_sn_val >= sn_cut)
            && ((peak_z - integrated_z).abs() * C_KMS <= halfwidth)
            && ((peak_z - raw_val).abs() * C_KMS > halfwidth);

        // Output value: peak_z if replaced, otherwise raw
        let out_val = if replaced { peak_z } else { raw_val };
        out_values.push(out_val);
        out_flags.push(if replaced { 1 } else { 0 });
    }

    (out_values, out_flags)
}
