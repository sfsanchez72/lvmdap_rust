use std::collections::HashSet;

pub fn validate_ids(ids: &[i64], mask: &[bool]) -> Option<Vec<i64>> {
    if mask.iter().any(|&m| m) {
        return None;
    }

    if ids.iter().any(|&id| id <= 0) {
        return None;
    }

    let mut seen = HashSet::with_capacity(ids.len());
    for &id in ids {
        if !seen.insert(id) {
            return None;
        }
    }

    Some(ids.to_vec())
}
