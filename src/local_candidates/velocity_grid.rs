pub fn velocity_grid(v: f64, w: f64, step: f64) -> Vec<f64> {
    // If the width is zero, return a single element array containing v.
    if w == 0.0 {
        return vec![v];
    }

    // Number of points: 2 * ceil(w / step) + 1
    let num = 2 * (w / step).ceil() as usize + 1;

    let start = v - w;
    let stop = v + w;
    let delta = stop - start;

    let mut result = Vec::with_capacity(num);

    // Compute the step size used by numpy's linspace
    let div = (num - 1) as f64;
    let step_size = if div != 0.0 { delta / div } else { 0.0 };

    for i in 0..num {
        let y = if step_size == 0.0 {
            // When step_size is zero, use the fallback formula:
            // y = i / div * delta
            (i as f64 / div) * delta
        } else {
            // Normal case: y = i * step_size
            i as f64 * step_size
        } + start;
        result.push(y);
    }

    // Ensure the last element is exactly `stop`
    if let Some(last) = result.last_mut() {
        *last = stop;
    }

    result
}
