pub fn derived_columns(
    compact: &str,
    vel_p: Option<&[f64]>,
    vel_s: Option<&[f64]>,
    ha_p: Option<&[f64]>,
    ha_s: Option<&[f64]>,
    n2_p: Option<&[f64]>,
    n2_s: Option<&[f64]>,
    s2_p: Option<&[f64]>,
    s2_s: Option<&[f64]>,
) -> (Vec<f64>, Vec<i64>) {
    let (primary, secondary) = if compact == "C01" {
        ("_best_C01", "_best_C02")
    } else if !compact.is_empty() {
        ("_best_c01", "_best_c02")
    } else {
        ("_best", "_best_sec")
    };

    let mut outputs: Vec<f64> = Vec::new();
    let mut codes: Vec<i64> = Vec::new();

    // Helper function to pair two slices
    let paired = |a_opt: Option<&[f64]>, b_opt: Option<&[f64]>, op: fn(f64, f64) -> f64| -> Option<Vec<f64>> {
        match (a_opt, b_opt) {
            (Some(a), Some(b)) => {
                let mut result = vec![f64::NAN; a.len()];
                for i in 0..a.len() {
                    if a[i].is_finite() && b[i].is_finite() {
                        result[i] = op(a[i], b[i]);
                    }
                }
                Some(result)
            }
            _ => None,
        }
    };

    // (1) dv = paired(vel_p, vel_s) with out = b - a -> code 0
    if let Some(dv) = paired(vel_p, vel_s, |a, b| b - a) {
        outputs.extend_from_slice(&dv);
        codes.push(0);
    }

    // (2) for line in [Halpha, NII, SII]: f = paired with out = a + b; if Some: push f
    let lines = [
        ("Halpha_6562.85", ha_p, ha_s),
        ("[NII]_6583.45", n2_p, n2_s),
        ("[SII]_6716.44", s2_p, s2_s),
    ];

    for (line_name, flux_p, flux_s) in lines.iter() {
        if let Some(f) = paired(*flux_p, *flux_s, |a, b| a + b) {
            outputs.extend_from_slice(&f);
            let code = match *line_name {
                "Halpha_6562.85" => 1,
                "[NII]_6583.45" => 3,
                "[SII]_6716.44" => 4,
                _ => unreachable!(),
            };
            codes.push(code);

            // Special handling for Halpha: compute frac_Halpha_sec
            if *line_name == "Halpha_6562.85" {
                let mut frac = vec![f64::NAN; f.len()];
                if let (Some(ha_s_vals), Some(flux_total)) = (ha_s, Some(&f)) {
                    for i in 0..flux_total.len() {
                        if flux_total[i].is_finite() && flux_total[i] != 0.0 {
                            frac[i] = ha_s_vals[i] / flux_total[i];
                        }
                    }
                }
                outputs.extend_from_slice(&frac);
                codes.push(2); // code for frac_Halpha_sec
            }
        }
    }

    (outputs, codes)
}
