//! ConfigEmissionModel._set_linkings (gas_tools.py:349–390).

#[derive(Debug, PartialEq)]
pub enum LinkError {
    Index,
    UnsupportedOperator(f64),
}

/// Resolve links on a deep copy, in model order. Forward references therefore
/// read the original value, while backward references see earlier updates.
pub fn set_linkings(
    parameters: &[Vec<f64>],
    model_types: &[&str],
    links: &[Vec<i64>],
    pars_0: &[Vec<f64>],
    pars_1: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, LinkError> {
    let mut result = parameters.to_vec();
    let read = |rows: &[Vec<f64>], i: usize, j: usize| {
        rows.get(i)
            .and_then(|row| row.get(j))
            .copied()
            .ok_or(LinkError::Index)
    };
    for (i, kind) in model_types.iter().enumerate() {
        if *kind == "poly1d" {
            continue;
        }
        for (j, &link) in links.get(i).ok_or(LinkError::Index)?.iter().enumerate() {
            if link == -1 {
                continue;
            }
            let value = read(pars_0, i, j)?;
            let op = read(pars_1, i, j)?;
            if op != 0.0 && op != 1.0 {
                return Err(LinkError::UnsupportedOperator(op));
            }
            // One-based links are converted to Python list indices, including
            // negative indexing (link 0 refers to the last model).
            let index = link.checked_sub(1).ok_or(LinkError::Index)?;
            let target = if index < 0 {
                result.len() as i64 + index
            } else {
                index
            };
            let target = usize::try_from(target).map_err(|_| LinkError::Index)?;
            let source = read(&result, target, j)?;
            let dest = result
                .get_mut(i)
                .and_then(|row| row.get_mut(j))
                .ok_or(LinkError::Index)?;
            *dest = if op == 0.0 { value + source } else { value * source };
        }
    }
    Ok(result)
}

/// ConfigEmissionModel._correct_guess (gas_tools.py:328–347).
pub fn correct_guess(
    guess: &mut [Vec<f64>], model_types: &[&str], to_fit: &[Vec<bool>],
    links: &[Vec<i64>], pars_0: &[Vec<f64>], pars_1: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, LinkError> {
    for ((((pars, fit_mask), row_links), lower), upper) in guess
        .iter_mut()
        .zip(to_fit)
        .zip(links)
        .zip(pars_0)
        .zip(pars_1)
    {
        for i in 0..pars.len() {
            let below = pars[i] < lower[i];
            let above = pars[i] > upper[i];
            if fit_mask[i] && row_links[i] == -1 {
                if below {
                    pars[i] = lower[i];
                }
                if above {
                    pars[i] = upper[i];
                }
            }
        }
    }
    set_linkings(guess, model_types, links, pars_0, pars_1)
}
