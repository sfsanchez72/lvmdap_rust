//! ConfigEmissionModel, pyFIT3D/common/gas_tools.py (LVM-DAP 2.1.6).

/// Select free parameters in model and parameter order (get_tofit, lines 392–420).
/// The caller supplies either the current guesses or an explicit parameter set.
/// As in Python, outer zip stops at the shortest input and each output row owns its data.
pub fn get_tofit(
    parameters: &[Vec<f64>],
    to_fit: &[Vec<bool>],
    links: &[Vec<i64>],
) -> Result<Vec<Vec<f64>>, &'static str> {
    parameters
        .iter()
        .zip(to_fit)
        .zip(links)
        .map(|((pars, mask), link)| {
            // NumPy broadcasts singleton dimensions before boolean indexing.
            if (mask.len() != link.len() && mask.len() != 1 && link.len() != 1)
                || (if mask.len() == 1 { link.len() } else { mask.len() }) != pars.len()
            {
                return Err("incompatible parameter mask");
            }
            Ok(pars
                .iter()
                .enumerate()
                .filter_map(|(j, &value)| {
                    let fit = mask[if mask.len() == 1 { 0 } else { j }];
                    let target = link[if link.len() == 1 { 0 } else { j }];
                    (fit && target == -1).then_some(value)
                })
                .collect())
        })
        .collect()
}

/// ConfigEmissionModel.vectorize_pars (gas_tools.py:502–532).
/// Like np.hstack, reject zero rows but allow rows with no selected parameters.
pub fn vectorize_pars(
    parameters: &[Vec<f64>],
    to_fit: &[Vec<bool>],
    links: &[Vec<i64>],
    only_tofit: bool,
) -> Result<Vec<f64>, &'static str> {
    let selected;
    let rows = if only_tofit {
        selected = get_tofit(parameters, to_fit, links)?;
        selected.as_slice()
    } else {
        parameters
    };
    if rows.is_empty() {
        return Err("need at least one array to concatenate");
    }
    Ok(rows.concat())
}

/// Split a parameter vector into model rows using NumPy's fitting-count-first rule.
pub fn list_pars<'a>(
    vector: &'a [f64],
    to_fit: &[Vec<bool>],
    links: &[Vec<i64>],
) -> Result<Vec<&'a [f64]>, &'static str> {
    let mut fitting = Vec::new();
    let mut all = Vec::new();
    for (mask, link) in to_fit.iter().zip(links) {
        if mask.len() != link.len() && mask.len() != 1 && link.len() != 1 {
            return Err("incompatible parameter mask");
        }
        let width = if mask.len() == 1 { link.len() } else { mask.len() };
        let count = (0..width).filter(|&i| {
            mask[if mask.len() == 1 { 0 } else { i }] &&
            link[if link.len() == 1 { 0 } else { i }] == -1
        }).count();
        fitting.push(count);
        all.push(width);
    }
    let widths = if vector.len() == fitting.iter().sum::<usize>() { fitting }
        else if vector.len() == all.iter().sum::<usize>() { all }
        else { return Err("unexpected parameter vector length"); };
    let mut tail = vector;
    Ok(widths.into_iter().map(|width| {
        let (row, rest) = tail.split_at(width);
        tail = rest;
        row
    }).collect())
}
