pub fn _xyf2nest(order: i64, ix: &[i64], iy: &[i64], face: &[i64]) -> Vec<i64> {
    let spread_bits = |mut v: u64| -> u64 {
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
        v
    };

    ix.iter()
        .zip(iy.iter())
        .zip(face.iter())
        .map(|((&ix_val, &iy_val), &face_val)| {
            let face_shift = 2 * order;
            let spread_ix = spread_bits(ix_val as u64);
            let spread_iy = spread_bits(iy_val as u64);
            let result = (face_val << face_shift) + (spread_ix | (spread_iy << 1)) as i64;
            result
        })
        .collect()
}
