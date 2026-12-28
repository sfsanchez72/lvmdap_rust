pub fn _compress_bits(v: &[i64]) -> Vec<i64> {
    let mut result = Vec::with_capacity(v.len());
    
    for &value in v {
        let mut v = value as u64;
        
        v &= 0x5555555555555555;
        v = (v | (v >> 1)) & 0x3333333333333333;
        v = (v | (v >> 2)) & 0x0F0F0F0F0F0F0F0F;
        v = (v | (v >> 4)) & 0x00FF00FF00FF00FF;
        v = (v | (v >> 8)) & 0x0000FFFF0000FFFF;
        v = (v | (v >> 16)) & 0x00000000FFFFFFFF;
        
        result.push(v as i64);
    }
    
    result
}
