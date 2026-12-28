pub fn hexdist(dq: &[i64], dr: &[i64]) -> Vec<i64> {
    assert_eq!(dq.len(), dr.len(), "dq and dr must have the same length");
    let mut out = Vec::with_capacity(dq.len());

    for (&a, &b) in dq.iter().zip(dr.iter()) {
        let abs_a = a.wrapping_abs();
        let abs_b = b.wrapping_abs();
        let sum_ab = a.wrapping_add(b).wrapping_abs();
        let total = abs_a.wrapping_add(abs_b).wrapping_add(sum_ab);
        out.push(total >> 1);
    }

    out
}
