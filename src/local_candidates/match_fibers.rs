use std::collections::HashMap;

pub fn match_fibers(a_ids: &[i64], b_ids: &[i64]) -> Option<(Vec<i64>, Vec<i64>)> {
    // Check for duplicates in a_ids
    let mut seen_a = std::collections::HashSet::new();
    for &id in a_ids {
        if !seen_a.insert(id) {
            return None;
        }
    }

    // Check for duplicates in b_ids
    let mut seen_b = std::collections::HashSet::new();
    for &id in b_ids {
        if !seen_b.insert(id) {
            return None;
        }
    }

    // Create mapping from b_ids to their indices
    let mut where_b = HashMap::new();
    for (i, &key) in b_ids.iter().enumerate() {
        where_b.insert(key, i as i64);
    }

    // Find indices in a_ids that also exist in b_ids
    let mut ia = Vec::new();
    for (i, &key) in a_ids.iter().enumerate() {
        if let Some(&idx) = where_b.get(&key) {
            ia.push(i as i64);
        }
    }

    // Map each index in ia to the corresponding index in b_ids
    let mut ib = Vec::new();
    for &i in &ia {
        let key = a_ids[i as usize];
        if let Some(&idx) = where_b.get(&key) {
            ib.push(idx);
        }
    }

    Some((ia, ib))
}
