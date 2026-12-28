//! scipy 1.17.0 `scipy.fft` real transforms. This is pypocketfft over pocketfft_hdronly.h at scipy's pinned
//! commit 9367142748fcc9696a1c9e5a99b76ed9897c9daa (BSD-3-Clause, Martin Reinecke), transcribed for one
//! one-dimensional float64 transform. It runs on a single thread, and with one transform there are no SIMD lanes.
//!
//! What is replicated:
//! - `rfftp` factorisation (4s first, then a 2 swapped to the front, then odd divisors) and its twiddle table.
//! - `sincos_2pibyn<double>`, whose octant-reduced `cos`/`sin` use the angle `double(0.25L*pi/n)`, computed in
//!   x87 long double and rounded twice.
//! - The radix kernels `radf2..5` / `radb2..5`, with the long-double constants rounded twice and the
//!   reference's operation order (no FMA contraction, as on the x86-64 baseline).
//! - `copy_and_norm`, the r2c/c2r packing of `general_r2c` / `general_c2r`, and `norm_fct` (`T(1/ldbl_t(N))`).
//!
//! Lengths whose factorisation needs a prime factor above 5 (`radfg`/`radbg`, or Bluestein from length 50 up)
//! are refused as Unsupported. `next_fast_len(n, real=True)` (5-smooth) lengths never need them.

const TAUR: f64 = -0.5;
const TAUI: f64 = f64::from_bits(0x3febb67ae8584caa);
const HSQT2: f64 = f64::from_bits(0x3fe6a09e667f3bcd);
const SQRT2: f64 = f64::from_bits(0x3ff6a09e667f3bcd);
const TR11: f64 = f64::from_bits(0x3fd3c6ef372fe950);
const TI11: f64 = f64::from_bits(0x3fee6f0e134454ff);
const TR12: f64 = f64::from_bits(0xbfe9e3779b97f4a8);
const TI12: f64 = f64::from_bits(0x3fe2cf2304755a5e);

/// x87 long double `pi` (`3.141592653589793238462643383279502884197L`) as a 64-bit significand: `M * 2^-62`.
const PI_LD_MANT: u64 = 0xC90F_DAA2_2168_C235;

/// `double((M * 2^e) / d)` evaluated as an x87 long double quotient (64-bit significand, round to nearest even),
/// then rounded to double. `M` must be normalised (top bit set) and `d >= 1`.
fn ld_quot_to_f64(m: u64, e: i32, d: u64) -> f64 {
    let num = (m as u128) << 64;
    let (q, r) = (num / d as u128, num % d as u128);
    let bl = 128 - q.leading_zeros() as i32;
    let shift = (bl - 64) as u32;
    let mut mm = if shift == 0 { q } else { q >> shift };
    let mut exp = e - 64 + shift as i32;
    if shift > 0 {
        let rem = q & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rem > half || (rem == half && (r != 0 || mm & 1 == 1)) { mm += 1; }
    } else if r != 0 {
        // the remainder alone decides: compare 2r with d
        let twice = r * 2;
        if twice > d as u128 || (twice == d as u128 && mm & 1 == 1) { mm += 1; }
    }
    if mm >> 64 != 0 { mm >>= 1; exp += 1; }
    let mm = mm as u64;
    let mut m53 = mm >> 11;
    let rem = mm & 0x7ff;
    if rem > 0x400 || (rem == 0x400 && m53 & 1 == 1) { m53 += 1; }
    exp += 11;
    let mut v = m53 as f64;
    let mut k = exp;
    while k > 0 { let s = k.min(1000); v *= 2f64.powi(s); k -= s; }
    while k < 0 { let s = (-k).min(1000); v /= 2f64.powi(s); k += s; }
    v
}

/// pypocketfft `norm_fct<double>(2, N)` = `T(1/ldbl_t(N))`.
pub fn norm_fct_inv(n: usize) -> f64 { ld_quot_to_f64(1u64 << 63, -63, n as u64) }

struct SinCos { n: usize, mask: usize, shift: usize, v1: Vec<(f64, f64)>, v2: Vec<(f64, f64)> }

impl SinCos {
    fn calc(x: usize, n: usize, ang: f64) -> (f64, f64) {
        let mut x = x << 3;
        if x < 4 * n {
            if x < 2 * n {
                if x < n { return ((x as f64 * ang).cos(), (x as f64 * ang).sin()); }
                return (((2 * n - x) as f64 * ang).sin(), ((2 * n - x) as f64 * ang).cos());
            }
            x -= 2 * n;
            if x < n { return (-(x as f64 * ang).sin(), (x as f64 * ang).cos()); }
            (-((2 * n - x) as f64 * ang).cos(), ((2 * n - x) as f64 * ang).sin())
        } else {
            x = 8 * n - x;
            if x < 2 * n {
                if x < n { return ((x as f64 * ang).cos(), -(x as f64 * ang).sin()); }
                return (((2 * n - x) as f64 * ang).sin(), -((2 * n - x) as f64 * ang).cos());
            }
            x -= 2 * n;
            if x < n { return (-(x as f64 * ang).sin(), -(x as f64 * ang).cos()); }
            (-((2 * n - x) as f64 * ang).cos(), -((2 * n - x) as f64 * ang).sin())
        }
    }

    fn new(n: usize) -> SinCos {
        let ang = ld_quot_to_f64(PI_LD_MANT, -64, n as u64);
        let nval = (n + 2) / 2;
        let mut shift = 1usize;
        while (1usize << shift) * (1usize << shift) < nval { shift += 1; }
        let mask = (1usize << shift) - 1;
        let mut v1 = vec![(1.0, 0.0); mask + 1];
        for (i, v) in v1.iter_mut().enumerate().skip(1) { *v = Self::calc(i, n, ang); }
        let mut v2 = vec![(1.0, 0.0); nval.div_ceil(mask + 1)];
        for (i, v) in v2.iter_mut().enumerate().skip(1) { *v = Self::calc(i * (mask + 1), n, ang); }
        SinCos { n, mask, shift, v1, v2 }
    }

    fn get(&self, idx: usize) -> (f64, f64) {
        if 2 * idx <= self.n {
            let (x1, x2) = (self.v1[idx & self.mask], self.v2[idx >> self.shift]);
            return (x1.0 * x2.0 - x1.1 * x2.1, x1.0 * x2.1 + x1.1 * x2.0);
        }
        let idx = self.n - idx;
        let (x1, x2) = (self.v1[idx & self.mask], self.v2[idx >> self.shift]);
        (x1.0 * x2.0 - x1.1 * x2.1, -(x1.0 * x2.1 + x1.1 * x2.0))
    }
}

/// A `rfftp` plan.
pub struct Rfftp { length: usize, fact: Vec<(usize, usize)>, mem: Vec<f64> }

#[inline] fn pm(c: f64, d: f64) -> (f64, f64) { (c + d, c - d) }
/// `MULPM(a, b, c, d, e, f)`: `a = c*e + d*f; b = c*f - d*e`.
#[inline] fn mulpm(c: f64, d: f64, e: f64, f: f64) -> (f64, f64) { (c * e + d * f, c * f - d * e) }

impl Rfftp {
    pub fn new(length: usize) -> Result<Rfftp, String> {
        if length == 0 { return Err("RuntimeError: zero-length FFT requested".into()); }
        let mut p = Rfftp { length, fact: vec![], mem: vec![] };
        if length == 1 { return Ok(p); }
        let mut len = length;
        let mut f: Vec<usize> = vec![];
        while len % 4 == 0 { f.push(4); len >>= 2; }
        if len % 2 == 0 { len >>= 1; f.push(2); let last = f.len() - 1; f.swap(0, last); }
        let mut d = 3;
        while d * d <= len { while len % d == 0 { f.push(d); len /= d; } d += 2; }
        if len > 1 { f.push(len); }
        if f.iter().any(|&x| x > 5) {
            return Err(format!("Unsupported: pocketfft real length {length} needs radix {} (radfg/radbg or Bluestein not ported)", f.iter().max().unwrap()));
        }
        // pocketfft_r: Bluestein is only considered from length 50 when the largest prime factor squared exceeds the
        // length; with factors <= 5 that never happens for length >= 25, and below 50 rfftp is always used.
        let twsz: usize = { let mut l1 = 1; let mut s = 0; for &ip in &f { let ido = length / (l1 * ip); s += (ip - 1) * (ido - 1); l1 *= ip; } s };
        p.mem = vec![0.0; twsz];
        let twid = SinCos::new(length);
        let mut l1 = 1;
        let mut ptr = 0;
        let nf = f.len();
        for (k, &ip) in f.iter().enumerate() {
            let ido = length / (l1 * ip);
            let mut tw = usize::MAX;
            if k < nf - 1 {
                tw = ptr; ptr += (ip - 1) * (ido - 1);
                for j in 1..ip {
                    for i in 1..=(ido - 1) / 2 {
                        let t = twid.get(j * l1 * i);
                        p.mem[tw + (j - 1) * (ido - 1) + 2 * i - 2] = t.0;
                        p.mem[tw + (j - 1) * (ido - 1) + 2 * i - 1] = t.1;
                    }
                }
            }
            p.fact.push((ip, tw));
            l1 *= ip;
        }
        Ok(p)
    }

    fn radf2(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + 2 * c);
        for k in 0..l1 { let (a, b) = pm(cc[cci(0, k, 0)], cc[cci(0, k, 1)]); ch[chi(0, 0, k)] = a; ch[chi(ido - 1, 1, k)] = b; }
        if ido & 1 == 0 {
            for k in 0..l1 { ch[chi(0, 1, k)] = -cc[cci(ido - 1, k, 1)]; ch[chi(ido - 1, 0, k)] = cc[cci(ido - 1, k, 0)]; }
        }
        if ido <= 2 { return; }
        for k in 0..l1 {
            let mut i = 2;
            while i < ido {
                let ic = ido - i;
                let (tr2, ti2) = mulpm(w(0, i - 2), w(0, i - 1), cc[cci(i - 1, k, 1)], cc[cci(i, k, 1)]);
                let (a, b) = pm(cc[cci(i - 1, k, 0)], tr2); ch[chi(i - 1, 0, k)] = a; ch[chi(ic - 1, 1, k)] = b;
                let (a, b) = pm(ti2, cc[cci(i, k, 0)]); ch[chi(i, 0, k)] = a; ch[chi(ic, 1, k)] = b;
                i += 2;
            }
        }
    }

    fn radf3(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + 3 * c);
        for k in 0..l1 {
            let cr2 = cc[cci(0, k, 1)] + cc[cci(0, k, 2)];
            ch[chi(0, 0, k)] = cc[cci(0, k, 0)] + cr2;
            ch[chi(0, 2, k)] = TAUI * (cc[cci(0, k, 2)] - cc[cci(0, k, 1)]);
            ch[chi(ido - 1, 1, k)] = cc[cci(0, k, 0)] + TAUR * cr2;
        }
        if ido == 1 { return; }
        for k in 0..l1 {
            let mut i = 2;
            while i < ido {
                let ic = ido - i;
                let (mut dr2, mut di2) = mulpm(w(0, i - 2), w(0, i - 1), cc[cci(i - 1, k, 1)], cc[cci(i, k, 1)]);
                let (mut dr3, mut di3) = mulpm(w(1, i - 2), w(1, i - 1), cc[cci(i - 1, k, 2)], cc[cci(i, k, 2)]);
                // POCKETFFT_REARRANGE(dr2, di2, dr3, di3)
                let (t1, t2, t3, t4) = (dr2 + dr3, dr3 - dr2, di2 + di3, di2 - di3);
                dr2 = t1; di2 = t3; dr3 = t4; di3 = t2;
                ch[chi(i - 1, 0, k)] = cc[cci(i - 1, k, 0)] + dr2;
                ch[chi(i, 0, k)] = cc[cci(i, k, 0)] + di2;
                let tr2 = cc[cci(i - 1, k, 0)] + TAUR * dr2;
                let ti2 = cc[cci(i, k, 0)] + TAUR * di2;
                let tr3 = TAUI * dr3;
                let ti3 = TAUI * di3;
                let (a, b) = pm(tr2, tr3); ch[chi(i - 1, 2, k)] = a; ch[chi(ic - 1, 1, k)] = b;
                let (a, b) = pm(ti3, ti2); ch[chi(i, 2, k)] = a; ch[chi(ic, 1, k)] = b;
                i += 2;
            }
        }
    }

    fn radf4(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + 4 * c);
        for k in 0..l1 {
            let (tr1, b) = pm(cc[cci(0, k, 3)], cc[cci(0, k, 1)]); ch[chi(0, 2, k)] = b;
            let (tr2, b) = pm(cc[cci(0, k, 0)], cc[cci(0, k, 2)]); ch[chi(ido - 1, 1, k)] = b;
            let (a, b) = pm(tr2, tr1); ch[chi(0, 0, k)] = a; ch[chi(ido - 1, 3, k)] = b;
        }
        if ido & 1 == 0 {
            for k in 0..l1 {
                let ti1 = -HSQT2 * (cc[cci(ido - 1, k, 1)] + cc[cci(ido - 1, k, 3)]);
                let tr1 = HSQT2 * (cc[cci(ido - 1, k, 1)] - cc[cci(ido - 1, k, 3)]);
                let (a, b) = pm(cc[cci(ido - 1, k, 0)], tr1); ch[chi(ido - 1, 0, k)] = a; ch[chi(ido - 1, 2, k)] = b;
                let (a, b) = pm(ti1, cc[cci(ido - 1, k, 2)]); ch[chi(0, 3, k)] = a; ch[chi(0, 1, k)] = b;
            }
        }
        if ido <= 2 { return; }
        for k in 0..l1 {
            let mut i = 2;
            while i < ido {
                let ic = ido - i;
                let (cr2, ci2) = mulpm(w(0, i - 2), w(0, i - 1), cc[cci(i - 1, k, 1)], cc[cci(i, k, 1)]);
                let (cr3, ci3) = mulpm(w(1, i - 2), w(1, i - 1), cc[cci(i - 1, k, 2)], cc[cci(i, k, 2)]);
                let (cr4, ci4) = mulpm(w(2, i - 2), w(2, i - 1), cc[cci(i - 1, k, 3)], cc[cci(i, k, 3)]);
                let (tr1, tr4) = pm(cr4, cr2);
                let (ti1, ti4) = pm(ci2, ci4);
                let (tr2, tr3) = pm(cc[cci(i - 1, k, 0)], cr3);
                let (ti2, ti3) = pm(cc[cci(i, k, 0)], ci3);
                let (a, b) = pm(tr2, tr1); ch[chi(i - 1, 0, k)] = a; ch[chi(ic - 1, 3, k)] = b;
                let (a, b) = pm(ti1, ti2); ch[chi(i, 0, k)] = a; ch[chi(ic, 3, k)] = b;
                let (a, b) = pm(tr3, ti4); ch[chi(i - 1, 2, k)] = a; ch[chi(ic - 1, 1, k)] = b;
                let (a, b) = pm(tr4, ti3); ch[chi(i, 2, k)] = a; ch[chi(ic, 1, k)] = b;
                i += 2;
            }
        }
    }

    fn radf5(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + 5 * c);
        for k in 0..l1 {
            let (cr2, ci5) = pm(cc[cci(0, k, 4)], cc[cci(0, k, 1)]);
            let (cr3, ci4) = pm(cc[cci(0, k, 3)], cc[cci(0, k, 2)]);
            let c0 = cc[cci(0, k, 0)];
            ch[chi(0, 0, k)] = c0 + cr2 + cr3;
            ch[chi(ido - 1, 1, k)] = c0 + TR11 * cr2 + TR12 * cr3;
            ch[chi(0, 2, k)] = TI11 * ci5 + TI12 * ci4;
            ch[chi(ido - 1, 3, k)] = c0 + TR12 * cr2 + TR11 * cr3;
            ch[chi(0, 4, k)] = TI12 * ci5 - TI11 * ci4;
        }
        if ido == 1 { return; }
        for k in 0..l1 {
            let (mut i, mut ic) = (2, ido - 2);
            while i < ido {
                let (mut dr2, mut di2) = mulpm(w(0, i - 2), w(0, i - 1), cc[cci(i - 1, k, 1)], cc[cci(i, k, 1)]);
                let (mut dr3, mut di3) = mulpm(w(1, i - 2), w(1, i - 1), cc[cci(i - 1, k, 2)], cc[cci(i, k, 2)]);
                let (mut dr4, mut di4) = mulpm(w(2, i - 2), w(2, i - 1), cc[cci(i - 1, k, 3)], cc[cci(i, k, 3)]);
                let (mut dr5, mut di5) = mulpm(w(3, i - 2), w(3, i - 1), cc[cci(i - 1, k, 4)], cc[cci(i, k, 4)]);
                { let (t1, t2, t3, t4) = (dr2 + dr5, dr5 - dr2, di2 + di5, di2 - di5); dr2 = t1; di2 = t3; dr5 = t4; di5 = t2; }
                { let (t1, t2, t3, t4) = (dr3 + dr4, dr4 - dr3, di3 + di4, di3 - di4); dr3 = t1; di3 = t3; dr4 = t4; di4 = t2; }
                let (c0r, c0i) = (cc[cci(i - 1, k, 0)], cc[cci(i, k, 0)]);
                ch[chi(i - 1, 0, k)] = c0r + dr2 + dr3;
                ch[chi(i, 0, k)] = c0i + di2 + di3;
                let tr2 = c0r + TR11 * dr2 + TR12 * dr3;
                let ti2 = c0i + TR11 * di2 + TR12 * di3;
                let tr3 = c0r + TR12 * dr2 + TR11 * dr3;
                let ti3 = c0i + TR12 * di2 + TR11 * di3;
                let tr5 = TI11 * dr5 + TI12 * dr4;
                let ti5 = TI11 * di5 + TI12 * di4;
                let tr4 = TI12 * dr5 - TI11 * dr4;
                let ti4 = TI12 * di5 - TI11 * di4;
                let (a, b) = pm(tr2, tr5); ch[chi(i - 1, 2, k)] = a; ch[chi(ic - 1, 1, k)] = b;
                let (a, b) = pm(ti5, ti2); ch[chi(i, 2, k)] = a; ch[chi(ic, 1, k)] = b;
                let (a, b) = pm(tr3, tr4); ch[chi(i - 1, 4, k)] = a; ch[chi(ic - 1, 3, k)] = b;
                let (a, b) = pm(ti4, ti3); ch[chi(i, 4, k)] = a; ch[chi(ic, 3, k)] = b;
                i += 2; ic = ic.wrapping_sub(2);
            }
        }
    }

    fn radb2(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + 2 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        for k in 0..l1 { let (a, b) = pm(cc[cci(0, 0, k)], cc[cci(ido - 1, 1, k)]); ch[chi(0, k, 0)] = a; ch[chi(0, k, 1)] = b; }
        if ido & 1 == 0 {
            for k in 0..l1 { ch[chi(ido - 1, k, 0)] = 2.0 * cc[cci(ido - 1, 0, k)]; ch[chi(ido - 1, k, 1)] = -2.0 * cc[cci(0, 1, k)]; }
        }
        if ido <= 2 { return; }
        for k in 0..l1 {
            let mut i = 2;
            while i < ido {
                let ic = ido - i;
                let (a, tr2) = pm(cc[cci(i - 1, 0, k)], cc[cci(ic - 1, 1, k)]); ch[chi(i - 1, k, 0)] = a;
                let (ti2, b) = pm(cc[cci(i, 0, k)], cc[cci(ic, 1, k)]); ch[chi(i, k, 0)] = b;
                let (a, b) = mulpm(w(0, i - 2), w(0, i - 1), ti2, tr2); ch[chi(i, k, 1)] = a; ch[chi(i - 1, k, 1)] = b;
                i += 2;
            }
        }
    }

    fn radb3(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + 3 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        for k in 0..l1 {
            let tr2 = 2.0 * cc[cci(ido - 1, 1, k)];
            let cr2 = cc[cci(0, 0, k)] + TAUR * tr2;
            ch[chi(0, k, 0)] = cc[cci(0, 0, k)] + tr2;
            let ci3 = 2.0 * TAUI * cc[cci(0, 2, k)];
            let (a, b) = pm(cr2, ci3); ch[chi(0, k, 2)] = a; ch[chi(0, k, 1)] = b;
        }
        if ido == 1 { return; }
        for k in 0..l1 {
            let (mut i, mut ic) = (2, ido - 2);
            while i < ido {
                let tr2 = cc[cci(i - 1, 2, k)] + cc[cci(ic - 1, 1, k)];
                let ti2 = cc[cci(i, 2, k)] - cc[cci(ic, 1, k)];
                let cr2 = cc[cci(i - 1, 0, k)] + TAUR * tr2;
                let ci2 = cc[cci(i, 0, k)] + TAUR * ti2;
                ch[chi(i - 1, k, 0)] = cc[cci(i - 1, 0, k)] + tr2;
                ch[chi(i, k, 0)] = cc[cci(i, 0, k)] + ti2;
                let cr3 = TAUI * (cc[cci(i - 1, 2, k)] - cc[cci(ic - 1, 1, k)]);
                let ci3 = TAUI * (cc[cci(i, 2, k)] + cc[cci(ic, 1, k)]);
                let (dr3, dr2) = pm(cr2, ci3);
                let (di2, di3) = pm(ci2, cr3);
                let (a, b) = mulpm(w(0, i - 2), w(0, i - 1), di2, dr2); ch[chi(i, k, 1)] = a; ch[chi(i - 1, k, 1)] = b;
                let (a, b) = mulpm(w(1, i - 2), w(1, i - 1), di3, dr3); ch[chi(i, k, 2)] = a; ch[chi(i - 1, k, 2)] = b;
                i += 2; ic = ic.wrapping_sub(2);
            }
        }
    }

    fn radb4(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + 4 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        for k in 0..l1 {
            let (tr2, tr1) = pm(cc[cci(0, 0, k)], cc[cci(ido - 1, 3, k)]);
            let tr3 = 2.0 * cc[cci(ido - 1, 1, k)];
            let tr4 = 2.0 * cc[cci(0, 2, k)];
            let (a, b) = pm(tr2, tr3); ch[chi(0, k, 0)] = a; ch[chi(0, k, 2)] = b;
            let (a, b) = pm(tr1, tr4); ch[chi(0, k, 3)] = a; ch[chi(0, k, 1)] = b;
        }
        if ido & 1 == 0 {
            for k in 0..l1 {
                let (ti1, ti2) = pm(cc[cci(0, 3, k)], cc[cci(0, 1, k)]);
                let (tr2, tr1) = pm(cc[cci(ido - 1, 0, k)], cc[cci(ido - 1, 2, k)]);
                ch[chi(ido - 1, k, 0)] = tr2 + tr2;
                ch[chi(ido - 1, k, 1)] = SQRT2 * (tr1 - ti1);
                ch[chi(ido - 1, k, 2)] = ti2 + ti2;
                ch[chi(ido - 1, k, 3)] = -SQRT2 * (tr1 + ti1);
            }
        }
        if ido <= 2 { return; }
        for k in 0..l1 {
            let mut i = 2;
            while i < ido {
                let ic = ido - i;
                let (tr2, tr1) = pm(cc[cci(i - 1, 0, k)], cc[cci(ic - 1, 3, k)]);
                let (ti1, ti2) = pm(cc[cci(i, 0, k)], cc[cci(ic, 3, k)]);
                let (tr4, ti3) = pm(cc[cci(i, 2, k)], cc[cci(ic, 1, k)]);
                let (tr3, ti4) = pm(cc[cci(i - 1, 2, k)], cc[cci(ic - 1, 1, k)]);
                let (a, cr3) = pm(tr2, tr3); ch[chi(i - 1, k, 0)] = a;
                let (a, ci3) = pm(ti2, ti3); ch[chi(i, k, 0)] = a;
                let (cr4, cr2) = pm(tr1, tr4);
                let (ci2, ci4) = pm(ti1, ti4);
                let (a, b) = mulpm(w(0, i - 2), w(0, i - 1), ci2, cr2); ch[chi(i, k, 1)] = a; ch[chi(i - 1, k, 1)] = b;
                let (a, b) = mulpm(w(1, i - 2), w(1, i - 1), ci3, cr3); ch[chi(i, k, 2)] = a; ch[chi(i - 1, k, 2)] = b;
                let (a, b) = mulpm(w(2, i - 2), w(2, i - 1), ci4, cr4); ch[chi(i, k, 3)] = a; ch[chi(i - 1, k, 3)] = b;
                i += 2;
            }
        }
    }

    fn radb5(&self, ido: usize, l1: usize, cc: &[f64], ch: &mut [f64], wa: usize) {
        let w = |x: usize, i: usize| self.mem[wa + i + x * (ido - 1)];
        let cci = |a: usize, b: usize, c: usize| a + ido * (b + 5 * c);
        let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
        for k in 0..l1 {
            let ti5 = cc[cci(0, 2, k)] + cc[cci(0, 2, k)];
            let ti4 = cc[cci(0, 4, k)] + cc[cci(0, 4, k)];
            let tr2 = cc[cci(ido - 1, 1, k)] + cc[cci(ido - 1, 1, k)];
            let tr3 = cc[cci(ido - 1, 3, k)] + cc[cci(ido - 1, 3, k)];
            let c0 = cc[cci(0, 0, k)];
            ch[chi(0, k, 0)] = c0 + tr2 + tr3;
            let cr2 = c0 + TR11 * tr2 + TR12 * tr3;
            let cr3 = c0 + TR12 * tr2 + TR11 * tr3;
            let (ci5, ci4) = mulpm(ti5, ti4, TI11, TI12);
            let (a, b) = pm(cr2, ci5); ch[chi(0, k, 4)] = a; ch[chi(0, k, 1)] = b;
            let (a, b) = pm(cr3, ci4); ch[chi(0, k, 3)] = a; ch[chi(0, k, 2)] = b;
        }
        if ido == 1 { return; }
        for k in 0..l1 {
            let (mut i, mut ic) = (2, ido - 2);
            while i < ido {
                let (tr2, tr5) = pm(cc[cci(i - 1, 2, k)], cc[cci(ic - 1, 1, k)]);
                let (ti5, ti2) = pm(cc[cci(i, 2, k)], cc[cci(ic, 1, k)]);
                let (tr3, tr4) = pm(cc[cci(i - 1, 4, k)], cc[cci(ic - 1, 3, k)]);
                let (ti4, ti3) = pm(cc[cci(i, 4, k)], cc[cci(ic, 3, k)]);
                let (c0r, c0i) = (cc[cci(i - 1, 0, k)], cc[cci(i, 0, k)]);
                ch[chi(i - 1, k, 0)] = c0r + tr2 + tr3;
                ch[chi(i, k, 0)] = c0i + ti2 + ti3;
                let cr2 = c0r + TR11 * tr2 + TR12 * tr3;
                let ci2 = c0i + TR11 * ti2 + TR12 * ti3;
                let cr3 = c0r + TR12 * tr2 + TR11 * tr3;
                let ci3 = c0i + TR12 * ti2 + TR11 * ti3;
                let (cr5, cr4) = mulpm(tr5, tr4, TI11, TI12);
                let (ci5, ci4) = mulpm(ti5, ti4, TI11, TI12);
                let (dr4, dr3) = pm(cr3, ci4);
                let (di3, di4) = pm(ci3, cr4);
                let (dr5, dr2) = pm(cr2, ci5);
                let (di2, di5) = pm(ci2, cr5);
                let (a, b) = mulpm(w(0, i - 2), w(0, i - 1), di2, dr2); ch[chi(i, k, 1)] = a; ch[chi(i - 1, k, 1)] = b;
                let (a, b) = mulpm(w(1, i - 2), w(1, i - 1), di3, dr3); ch[chi(i, k, 2)] = a; ch[chi(i - 1, k, 2)] = b;
                let (a, b) = mulpm(w(2, i - 2), w(2, i - 1), di4, dr4); ch[chi(i, k, 3)] = a; ch[chi(i - 1, k, 3)] = b;
                let (a, b) = mulpm(w(3, i - 2), w(3, i - 1), di5, dr5); ch[chi(i, k, 4)] = a; ch[chi(i - 1, k, 4)] = b;
                i += 2; ic = ic.wrapping_sub(2);
            }
        }
    }

    /// `rfftp::exec(c, fct, r2hc)` in place.
    pub fn exec(&self, c: &mut [f64], fct: f64, r2hc: bool) {
        let length = self.length;
        if length == 1 { c[0] *= fct; return; }
        let nf = self.fact.len();
        let mut a = c.to_vec();
        let mut b = vec![0.0f64; length];
        // p1 = a (data), p2 = b (scratch); a swap exchanges the roles
        let mut p1_is_a = true;
        if r2hc {
            let mut l1 = length;
            for k1 in 0..nf {
                let k = nf - k1 - 1;
                let (ip, tw) = self.fact[k];
                let ido = length / l1;
                l1 /= ip;
                let (src, dst) = if p1_is_a { (&a, &mut b) } else { (&b, &mut a) };
                match ip {
                    4 => self.radf4(ido, l1, src, dst, tw),
                    2 => self.radf2(ido, l1, src, dst, tw),
                    3 => self.radf3(ido, l1, src, dst, tw),
                    _ => self.radf5(ido, l1, src, dst, tw),
                }
                p1_is_a = !p1_is_a;
            }
        } else {
            let mut l1 = 1;
            for k in 0..nf {
                let (ip, tw) = self.fact[k];
                let ido = length / (ip * l1);
                let (src, dst) = if p1_is_a { (&a, &mut b) } else { (&b, &mut a) };
                match ip {
                    4 => self.radb4(ido, l1, src, dst, tw),
                    2 => self.radb2(ido, l1, src, dst, tw),
                    3 => self.radb3(ido, l1, src, dst, tw),
                    _ => self.radb5(ido, l1, src, dst, tw),
                }
                p1_is_a = !p1_is_a;
                l1 *= ip;
            }
        }
        // copy_and_norm(c, p1, fct): p1 == c when the data ended in the original buffer
        let p1 = if p1_is_a { &a } else { &b };
        if fct != 1.0 { for i in 0..length { c[i] = if p1_is_a { p1[i] * fct } else { fct * p1[i] }; } }
        else { c.copy_from_slice(p1); }
    }
}

/// `scipy.fft.rfft(x, n)` (norm='backward'): `x` truncated or zero-padded to `n`, the r2c output `(re, im)` of length
/// `n//2 + 1`.
pub fn rfft(x: &[f64], n: usize) -> Result<Vec<(f64, f64)>, String> {
    if n < 1 { return Err(format!("ValueError: invalid number of data points ({n}) specified")); }
    let plan = Rfftp::new(n)?;
    let mut t = vec![0.0f64; n];
    for (i, v) in x.iter().take(n).enumerate() { t[i] = *v; }
    plan.exec(&mut t, 1.0, true);
    let mut out = Vec::with_capacity(n / 2 + 1);
    out.push((t[0], 0.0));
    let mut i = 1;
    while i + 1 < n { out.push((t[i], t[i + 1])); i += 2; }
    if i < n { out.push((t[i], 0.0)); }
    Ok(out)
}

/// `scipy.fft.irfft(c, n)` (norm='backward', `fct = double(1/(long double)n)`): `c` truncated or zero-padded to
/// `n//2 + 1` points.
pub fn irfft(c: &[(f64, f64)], n: usize) -> Result<Vec<f64>, String> {
    if n < 1 { return Err(format!("ValueError: invalid number of data points ({n}) specified")); }
    let plan = Rfftp::new(n)?;
    let m = n / 2 + 1;
    let get = |k: usize| if k < c.len() && k < m { c[k] } else { (0.0, 0.0) };
    let mut t = vec![0.0f64; n];
    t[0] = get(0).0;
    let (mut i, mut ii) = (1, 1);
    while i + 1 < n { let v = get(ii); t[i] = v.0; t[i + 1] = v.1; i += 2; ii += 1; }
    if i < n { t[i] = get(ii).0; }
    plan.exec(&mut t, norm_fct_inv(n), false);
    Ok(t)
}

/// `scipy.fft.next_fast_len(target, real=True)`: the smallest 2^a 3^b 5^c >= target (`target <= 6` unchanged).
pub fn next_fast_len_real(n: usize) -> usize {
    if n <= 6 { return n; }
    let mut x = n;
    loop {
        let mut y = x;
        for p in [2usize, 3, 5] { while y % p == 0 { y /= p; } }
        if y == 1 { return x; }
        x += 1;
    }
}

/// NumPy 2.3 complex128 multiply as dispatched on this host (AVX2/FMA3 `simd_cmul`: `npyv_muladdsub`, i.e. an
/// `fmaddsub`): `re = fma(ar, br, -(ai*bi))`, `im = fma(ar, bi, ai*br)` (verified for contiguous, strided and
/// short arrays).
#[inline]
pub fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) { (a.0.mul_add(b.0, -(a.1 * b.1)), a.0.mul_add(b.1, a.1 * b.0)) }

/// `scipy.signal.correlate(in1, in2, mode='full', method='fft')` for real 1-D float64 inputs:
/// `irfft(rfft(in1, n) * rfft(in2[::-1], n), n)[:len1 + len2 - 1]` with `n = next_fast_len(len1 + len2 - 1, True)`.
/// (scipy's NaN/inf RuntimeWarning on the first output element is not emitted.)
pub fn correlate_full_fft(in1: &[f64], in2: &[f64]) -> Result<Vec<f64>, String> {
    if in1.is_empty() || in2.is_empty() { return Ok(vec![]); }
    let rev: Vec<f64> = in2.iter().rev().copied().collect();
    let shape = in1.len() + in2.len() - 1;
    let n = next_fast_len_real(shape);
    let (s1, s2) = (rfft(in1, n)?, rfft(&rev, n)?);
    let prod: Vec<(f64, f64)> = s1.iter().zip(&s2).map(|(&a, &b)| cmul(a, b)).collect();
    let mut ret = irfft(&prod, n)?;
    ret.truncate(shape);
    Ok(ret)
}
