pub fn intervals(wave: &[f64], selected: &[bool]) -> Vec<f64> {
    let mut bounds = Vec::new();
    let mut prev = false;

    for (i, &cur) in selected.iter().enumerate() {
        if cur != prev {
            bounds.push(i);
        }
        prev = cur;
    }

    if prev != false {
        bounds.push(selected.len());
    }

    let mut result = Vec::with_capacity(bounds.len());
    let mut j = 0;
    while j + 1 < bounds.len() {
        result.push(wave[bounds[j]]);
        result.push(wave[bounds[j + 1] - 1]);
        j += 2;
    }

    result
}
