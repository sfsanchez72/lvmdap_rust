pub fn nearest_templates(grid: &[f64], temperature: f64, gravity: f64) -> (Vec<i64>, Vec<f64>) {
    // target vector
    let target = [temperature.log10(), gravity];

    // compute min and max for each column
    let mut min_teff = f64::INFINITY;
    let mut max_teff = f64::NEG_INFINITY;
    let mut min_logg = f64::INFINITY;
    let mut max_logg = f64::NEG_INFINITY;

    for i in 0..grid.len() / 2 {
        let teff = grid[2 * i];
        let logg = grid[2 * i + 1];
        if teff < min_teff { min_teff = teff; }
        if teff > max_teff { max_teff = teff; }
        if logg < min_logg { min_logg = logg; }
        if logg > max_logg { max_logg = logg; }
    }

    let widths = [max_teff - min_teff, max_logg - min_logg];

    // compute delta and distance
    let mut distance = Vec::with_capacity(grid.len() / 2);
    let mut indices: Vec<i64> = Vec::with_capacity(grid.len() / 2);

    for i in 0..grid.len() / 2 {
        let teff = grid[2 * i];
        let logg = grid[2 * i + 1];

        let delta_teff = if widths[0] > 0.0 {
            (teff - target[0]) / widths[0]
        } else {
            0.0
        };
        let delta_logg = if widths[1] > 0.0 {
            (logg - target[1]) / widths[1]
        } else {
            0.0
        };

        let dist = (delta_teff * delta_teff + delta_logg * delta_logg).sqrt();
        distance.push(dist);
        indices.push(i as i64);
    }

    // stable sort indices by distance, breaking ties by lower index
    indices.sort_by(|&a, &b| {
        let da = distance[a as usize];
        let db = distance[b as usize];
        match da.partial_cmp(&db) {
            Some(std::cmp::Ordering::Equal) => a.cmp(&b),
            Some(ord) => ord,
            None => std::cmp::Ordering::Equal,
        }
    });

    // take up to two results
    let result_indices: Vec<i64> = indices.iter().take(2).cloned().collect();
    let result_distances: Vec<f64> = result_indices.iter().map(|&i| distance[i as usize]).collect();

    (result_indices, result_distances)
}
