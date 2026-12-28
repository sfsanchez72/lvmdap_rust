pub fn _spatial_range(value: Option<&[i64]>, length: i64) -> Option<(i64, i64)> {
    match value {
        None => Some((0, length)),
        Some(v) if v.len() != 2 => None,
        Some(v) => {
            let a = v[0];
            let b = v[1];
            if a < 0 || a >= b || b > length {
                None
            } else {
                Some((a, b))
            }
        }
    }
}
