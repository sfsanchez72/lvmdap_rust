pub fn _spread_bits(v: &[i64]) -> Vec<i64> {
    let mut result = vec![0; v.len()];
    for (i, &value) in v.iter().enumerate() {
        let mut v = value as u64;
        v |= v << 16;
        v &= 281470681808895;
        v |= v << 8;
        v &= 71777214294589695;
        v |= v << 4;
        v &= 1085102592571150095;
        v |= v << 2;
        v &= 3689348814741910323;
        v |= v << 1;
        v &= 6148914691236517205;
        result[i] = v as i64;
    }
    result
}
