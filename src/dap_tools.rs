//! `lvmdap/dap_tools.py`: `sort_table_by_id`.
use std::collections::HashMap;

/// `sort_table_by_id(table_to_sort, reference_table)` -> the row indices of `table_to_sort` in output order.
/// `order_dict` keeps the last reference position of a repeated id; rows whose id is absent are dropped; the rest
/// are ordered by `Table.sort('__order__')`, i.e. NumPy's default (unstable, SIMD-dispatched) argsort. That order is
/// unique only when the kept order values are distinct; ties are refused (Unsupported) instead of imitated.
/// The caller applies the permutation; the input table also gains no `__order__` column in Rust (Python adds one to
/// `table_to_sort` in place and leaves it there).
pub fn sort_table_by_id<T: Eq + std::hash::Hash>(ids_to_sort: &[T], reference_ids: &[T]) -> Result<Vec<usize>, String> {
    let mut order: HashMap<&T, i64> = HashMap::new();
    for (i, id) in reference_ids.iter().enumerate() { order.insert(id, i as i64); }
    let mut kept: Vec<(i64, usize)> = ids_to_sort.iter().enumerate()
        .map(|(i, id)| (*order.get(id).unwrap_or(&-1), i)).filter(|&(o, _)| o >= 0).collect();
    kept.sort_by_key(|&(o, _)| o);
    if kept.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err("Unsupported: repeated ids tie in NumPy's unstable argsort".into());
    }
    Ok(kept.into_iter().map(|(_, i)| i).collect())
}

/// `Table_mean_rows(input_table)` -> the one-row table of column means. Float columns: `np.nanmean` (NaN -> 0,
/// `np.sum`, divided by the finite count; float32 as float32(float64 / count)). Integer columns: `np.mean` with a
/// float64 accumulator (one 8192-element buffer; longer columns refused). Bool and text columns: the first value.
/// Masked columns (MaskedColumn semantics) and empty tables are refused.
pub fn table_mean_rows(t: &crate::strong_priority::MTable) -> Result<crate::strong_priority::MTable, String> {
    use crate::npcompat::np_sum;
    use crate::strong_priority::{MCol, MData, MTable};
    if t.len == 0 { return Err("Unsupported: empty table".into()); }
    let mut cols = Vec::new();
    for c in &t.cols {
        if c.mask.is_some() { return Err(format!("Unsupported: masked column {}", c.name)); }
        let data = match &c.data {
            MData::F64(v) => {
                let cnt = v.iter().filter(|x| !x.is_nan()).count();
                let arr: Vec<f64> = v.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
                MData::F64(vec![np_sum(&arr) / cnt as f64])
            }
            MData::F32(v) => {
                let cnt = v.iter().filter(|x| !x.is_nan()).count();
                let arr: Vec<f32> = v.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
                MData::F32(vec![(np_sum(&arr) as f64 / cnt as f64) as f32])
            }
            MData::I64(v) => {
                if v.len() > 8192 { return Err("Unsupported: integer column longer than one ufunc buffer".into()); }
                let arr: Vec<f64> = v.iter().map(|&x| x as f64).collect();
                MData::F64(vec![np_sum(&arr) / v.len() as f64])
            }
            MData::Bool(v) => MData::Bool(vec![v[0]]),
            MData::Str(v) => MData::Str(vec![v[0].clone()]),
        };
        cols.push(MCol { name: c.name.clone(), data, mask: None });
    }
    Ok(MTable { len: 1, cols })
}
