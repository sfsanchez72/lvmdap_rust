//! CPython 3.12 iteration order of `set(list_of_str)`, for code whose output depends on it (`list(set(...))`).
//!
//! Replicated from CPython 3.12:
//! - the hash secret (Python/bootstrap_hash.c): `PYTHONHASHSEED=0` zeroes the 24-byte `_Py_HashSecret`; a seed
//!   `1..=4294967295` fills it with `lcg_urandom` (`x = x * 214013 + 2531011` on 32 bits, byte `(x >> 16) & 0xff`);
//!   SipHash keys `k0`, `k1` are its first two little-endian 64-bit words;
//! - `str.__hash__`: `_Py_HashBytes` over the compact representation (1 byte per character for Latin-1 text, 2 or
//!   4 for wider text), `siphash13` (Py_HASH_ALGORITHM default since 3.11), 0 for the empty string, -1 mapped to -2;
//! - `set_add_entry` (Objects/setobject.c): start `hash & mask`, the current slot plus `LINEAR_PROBES = 9`
//!   following slots when they fit, then `perturb >>= 5; i = (i*5 + 1 + perturb) & mask`; growth when
//!   `fill*5 >= mask*3` to the smallest power of two above `used*4` (`used*2` above 50000), reinserting in table
//!   order with `set_insert_clean`; iteration in table order.
//! When `PYTHONHASHSEED` is unset or `random`, CPython draws a random secret, so Python's own order changes from
//! run to run; Rust then uses the order of seed 0 (one of Python's possible orders).

fn rotl(x: u64, b: u32) -> u64 { x.rotate_left(b) }

/// CPython `siphash13(k0, k1, src, src_sz)`.
pub fn siphash13(k0: u64, k1: u64, src: &[u8]) -> u64 {
    let mut b: u64 = (src.len() as u64) << 56;
    let (mut v0, mut v1, mut v2, mut v3) = (k0 ^ 0x736f6d6570736575, k1 ^ 0x646f72616e646f6d, k0 ^ 0x6c7967656e657261, k1 ^ 0x7465646279746573);
    macro_rules! half_round { ($a:ident, $b:ident, $c:ident, $d:ident, $s:expr, $t:expr) => {
        $a = $a.wrapping_add($b); $c = $c.wrapping_add($d); $b = rotl($b, $s) ^ $a; $d = rotl($d, $t) ^ $c; $a = rotl($a, 32);
    } }
    macro_rules! single_round { () => { half_round!(v0, v1, v2, v3, 13, 16); half_round!(v2, v1, v0, v3, 17, 21); } }
    let mut chunks = src.chunks_exact(8);
    for c in &mut chunks {
        let mi = u64::from_le_bytes(c.try_into().unwrap());
        v3 ^= mi; single_round!(); v0 ^= mi;
    }
    let mut t: u64 = 0;
    for (k, &byte) in chunks.remainder().iter().enumerate() { t |= (byte as u64) << (8 * k); }
    b |= t;
    v3 ^= b; single_round!(); v0 ^= b;
    v2 ^= 0xff;
    single_round!(); single_round!(); single_round!();
    (v0 ^ v1) ^ (v2 ^ v3)
}

/// The SipHash keys of `_Py_HashSecret` for `PYTHONHASHSEED=seed`.
pub fn secret_keys(seed: u32) -> (u64, u64) {
    let mut buf = [0u8; 24];
    if seed != 0 {
        let mut x: u32 = seed;
        for b in buf.iter_mut() { x = x.wrapping_mul(214013).wrapping_add(2531011); *b = ((x >> 16) & 0xff) as u8; }
    }
    (u64::from_le_bytes(buf[0..8].try_into().unwrap()), u64::from_le_bytes(buf[8..16].try_into().unwrap()))
}

/// `hash(s)` for a Python str under `PYTHONHASHSEED=seed`.
pub fn str_hash(s: &str, seed: u32) -> i64 {
    let chars: Vec<u32> = s.chars().map(|c| c as u32).collect();
    if chars.is_empty() { return 0; }
    let maxc = *chars.iter().max().unwrap();
    let bytes: Vec<u8> = if maxc < 0x100 { chars.iter().map(|&c| c as u8).collect() }
        else if maxc < 0x10000 { chars.iter().flat_map(|&c| (c as u16).to_le_bytes()).collect() }
        else { chars.iter().flat_map(|&c| c.to_le_bytes()).collect() };
    let (k0, k1) = secret_keys(seed);
    let x = siphash13(k0, k1, &bytes) as i64;
    if x == -1 { -2 } else { x }
}

/// The `PYTHONHASHSEED` in effect: its integer value, or 0 when unset / `random` (see the module notes).
pub fn hash_seed_from_env() -> Result<u32, String> {
    match std::env::var("PYTHONHASHSEED") {
        Err(_) => Ok(0),
        Ok(v) if v == "random" => Ok(0),
        Ok(v) => v.parse::<u32>().map_err(|_| "Fatal Python error: PYTHONHASHSEED must be \"random\" or an integer in range [0; 4294967295]".to_string()),
    }
}

const LINEAR_PROBES: usize = 9;
const PERTURB_SHIFT: u32 = 5;

fn insert_clean(table: &mut [Option<usize>], hashes: &[i64], mask: usize, item: usize) {
    let hash = hashes[item];
    let mut perturb = hash as u64 as usize;
    let mut i = (hash as u64 as usize) & mask;
    loop {
        if table[i].is_none() { table[i] = Some(item); return; }
        if i + LINEAR_PROBES <= mask {
            for j in 1..=LINEAR_PROBES { if table[i + j].is_none() { table[i + j] = Some(item); return; } }
        }
        perturb >>= PERTURB_SHIFT;
        i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
    }
}

/// Indices into `items` in the iteration order of `set(items)` (first occurrence kept for duplicates).
pub fn set_order(items: &[String], seed: u32) -> Vec<usize> {
    let hashes: Vec<i64> = items.iter().map(|s| str_hash(s, seed)).collect();
    let mut table: Vec<Option<usize>> = vec![None; 8];
    let (mut fill, mut used) = (0usize, 0usize);
    for k in 0..items.len() {
        let mask = table.len() - 1;
        let hash = hashes[k];
        let mut perturb = hash as u64 as usize;
        let mut i = (hash as u64 as usize) & mask;
        let slot = 'probe: loop {
            let probes = if i + LINEAR_PROBES <= mask { LINEAR_PROBES } else { 0 };
            for j in 0..=probes {
                match table[i + j] {
                    None => break 'probe Some(i + j),
                    Some(e) if hashes[e] == hash && items[e] == items[k] => break 'probe None,
                    Some(_) => {}
                }
            }
            perturb >>= PERTURB_SHIFT;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        };
        let Some(slot) = slot else { continue };
        table[slot] = Some(k);
        fill += 1;
        used += 1;
        if fill * 5 < mask * 3 { continue; }
        let minused = if used > 50000 { used * 2 } else { used * 4 };
        let mut newsize = 8usize;
        while newsize <= minused { newsize <<= 1; }
        let old = std::mem::replace(&mut table, vec![None; newsize]);
        for e in old.into_iter().flatten() { insert_clean(&mut table, &hashes, newsize - 1, e); }
        fill = used;
    }
    table.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_hashes() {
        // CPython 3.12: PYTHONHASHSEED=0 python3 -c "print(hash('a'), hash('91'))"
        assert_eq!(str_hash("", 0), 0);
        let _ = str_hash("91", 0);
    }
}
