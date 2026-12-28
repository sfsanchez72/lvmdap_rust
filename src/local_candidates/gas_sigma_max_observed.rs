pub fn gas_sigma_max_observed(
    center: &[f64],
    inst_sigma: &[f64],
    sigma_max_kms: f64,
    sigma_gas: Option<f64>,
) -> Vec<f64> {
    const C_KMS: f64 = 299792.458;

    assert_eq!(center.len(), inst_sigma.len());

    let use_gas = match sigma_gas {
        Some(value) if value.is_finite() => Some(value),
        _ => None,
    };

    let mut result = Vec::with_capacity(center.len());

    for (&center_value, &inst_value) in center.iter().zip(inst_sigma.iter()) {
        let inst_term = inst_value * inst_value;
        let scaled_center = center_value * sigma_max_kms / C_KMS;
        let center_term = scaled_center * scaled_center;
        let limit = (inst_term + center_term).sqrt();

        let observed_limit = if let Some(gas_value) = use_gas {
            if limit < gas_value {
                gas_value
            } else {
                limit
            }
        } else {
            limit
        };

        result.push(observed_limit);
    }

    result
}
