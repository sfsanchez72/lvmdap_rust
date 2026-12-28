pub fn _stellar_search_parameters(
    centre: f64,
    step: f64,
    low: f64,
    high: f64,
) -> Option<(f64, f64, f64, f64)> {
    if !centre.is_finite()
        || !step.is_finite()
        || !low.is_finite()
        || !high.is_finite()
    {
        return None;
    }

    if low > high || step < 0.0 {
        return None;
    }

    let max_centre_low = if low > centre { low } else { centre };
    let clamped_centre = if high < max_centre_low {
        high
    } else {
        max_centre_low
    };

    let effective_step = if low < high { step } else { 0.0 };

    Some((clamped_centre, effective_step, low, high))
}
