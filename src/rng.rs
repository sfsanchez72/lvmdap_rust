//! NumPy 2.3.5 compatible SeedSequence (32-bit input words), PCG64 and
//! normal draws. Adapted from numpy/random; see notices/ for licensing.
use crate::tables::{FI, KI, WI};
fn mix(x: u32) -> u32 {
    x ^ (x >> 16)
}
pub fn seed_words(entropy: &[u32]) -> [u32; 8] {
    let mut h = 0x43b0d7e5u32;
    let mut hash = |x: u32| {
        let v = x ^ h;
        h = h.wrapping_mul(0x931e8875);
        mix(v.wrapping_mul(h))
    };
    let mut pool: [u32; 4] = std::array::from_fn(|i| hash(*entropy.get(i).unwrap_or(&0)));
    for i in 0..entropy.len().max(4) {
        for j in 0..4 {
            if j != i {
                let y = hash(if i < 4 { pool[i] } else { entropy[i] });
                pool[j] = mix(pool[j]
                    .wrapping_mul(0xca01f9dd)
                    .wrapping_sub(y.wrapping_mul(0x4973f715)));
            }
        }
    }
    let mut k = 0x8b51f9ddu32;
    std::array::from_fn(|i| {
        let v = pool[i % 4] ^ k;
        k = k.wrapping_mul(0x58f38ded);
        mix(v.wrapping_mul(k))
    })
}
/// NumPy `_coerce_to_uint32_array` for a non-negative Python int: little-endian 32-bit words
/// (`[0]` for zero).
pub fn int_words(mut x: u64) -> Vec<u32> {
    if x == 0 { return vec![0]; }
    let mut w = Vec::new();
    while x > 0 { w.push(x as u32); x >>= 32; }
    w
}
pub fn fiber_seed(base: u32, stage: u32, fiber: u32) -> u32 {
    seed_words(&[base, stage, fiber])[0]
}
#[derive(Clone)]
pub struct Generator {
    state: u128,
    inc: u128,
}
impl Generator {
    pub fn new(seed: u32) -> Self {
        Self::from_words(&seed_words(&[seed]))
    }
    /// PCG64 seeded from the 8 SeedSequence state words (`np.random.default_rng(int)` for any int width).
    pub fn from_words(w: &[u32; 8]) -> Self {
        let pair = |i: usize| (w[i] as u128) | ((w[i + 1] as u128) << 32);
        let initial = (pair(0) << 64) | pair(2);
        let seq = (pair(4) << 64) | pair(6);
        let mut r = Self {
            state: 0,
            inc: (seq << 1) | 1,
        };
        r.raw();
        r.state = r.state.wrapping_add(initial);
        r.raw();
        r
    }
    pub fn raw(&mut self) -> u64 {
        let mult = (2549297995355413924u128 << 64) | 4865540595714422341;
        self.state = self.state.wrapping_mul(mult).wrapping_add(self.inc);
        let s = self.state;
        ((s ^ (s >> 64)) as u64).rotate_right((s >> 122) as u32)
    }
    fn uniform(&mut self) -> f64 {
        (self.raw() >> 11) as f64 / 9007199254740992.0
    }
    pub fn normal(&mut self) -> f64 {
        loop {
            let bits = self.raw();
            let i = (bits & 255) as usize;
            let r = (bits >> 9) & 0xfffffffffffff;
            let mut x = r as f64 * WI[i];
            if bits & 256 != 0 {
                x = -x
            }
            if r < KI[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let a = -0.2736612373297583 * (-self.uniform()).ln_1p();
                    let b = -(-self.uniform()).ln_1p();
                    if 2. * b > a * a {
                        let z = 3.654152885361009 + a;
                        return if r & 256 == 0 { z } else { -z };
                    }
                }
            }
            if (FI[i - 1] - FI[i]) * self.uniform() + FI[i] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }
}

/// NumPy legacy `RandomState` (MT19937) as used through `np.random.seed/rand/randn` by FIT3D:
/// `mt19937_seed` (integer seed), `mt19937_gen`, 53-bit `random_sample`, and `legacy_gauss` (polar method with
/// the cached second deviate). `seed` resets the Gaussian cache, as `RandomState._legacy_seeding` does.
#[derive(Clone)]
pub struct LegacyRandomState {
    key: [u32; 624],
    pos: usize,
    has_gauss: bool,
    gauss: f64,
}

impl LegacyRandomState {
    pub fn new(seed: u32) -> Self {
        let mut s = LegacyRandomState { key: [0; 624], pos: 624, has_gauss: false, gauss: 0.0 };
        s.seed(seed);
        s
    }
    /// `np.random.seed(int)` (values outside [0, 2**32 - 1] raise in NumPy; callers check).
    pub fn seed(&mut self, seed: u32) {
        let mut x = seed;
        for pos in 0..624 {
            self.key[pos] = x;
            x = 1812433253u32.wrapping_mul(x ^ (x >> 30)).wrapping_add(pos as u32 + 1);
        }
        self.pos = 624;
        self.gauss = 0.0;
        self.has_gauss = false;
    }
    fn gen(&mut self) {
        const N: usize = 624;
        const M: usize = 397;
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        let mag = |y: u32| if y & 1 != 0 { MATRIX_A } else { 0 };
        let mut i = 0;
        while i < N - M {
            let y = (self.key[i] & UPPER) | (self.key[i + 1] & LOWER);
            self.key[i] = self.key[i + M] ^ (y >> 1) ^ mag(y);
            i += 1;
        }
        while i < N - 1 {
            let y = (self.key[i] & UPPER) | (self.key[i + 1] & LOWER);
            self.key[i] = self.key[i + M - N] ^ (y >> 1) ^ mag(y);
            i += 1;
        }
        let y = (self.key[N - 1] & UPPER) | (self.key[0] & LOWER);
        self.key[N - 1] = self.key[M - 1] ^ (y >> 1) ^ mag(y);
        self.pos = 0;
    }
    pub fn next_u32(&mut self) -> u32 {
        if self.pos == 624 {
            self.gen();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
    /// `random_sample()`: `(a >> 5) * 2**26 + (b >> 6)` over 2**53.
    pub fn random_sample(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) / 9007199254740992.0
    }
    /// `legacy_gauss()`.
    pub fn gauss(&mut self) -> f64 {
        if self.has_gauss {
            let t = self.gauss;
            self.has_gauss = false;
            self.gauss = 0.0;
            return t;
        }
        let (mut x1, mut x2, mut r2);
        loop {
            x1 = 2.0 * self.random_sample() - 1.0;
            x2 = 2.0 * self.random_sample() - 1.0;
            r2 = x1 * x1 + x2 * x2;
            if !(r2 >= 1.0 || r2 == 0.0) {
                break;
            }
        }
        let f = (-2.0 * r2.ln() / r2).sqrt();
        self.gauss = f * x1;
        self.has_gauss = true;
        f * x2
    }
    /// `np.random.rand(n)`.
    pub fn rand(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.random_sample()).collect()
    }
    /// `np.random.randn(n)`.
    pub fn randn(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.gauss()).collect()
    }
}

/// `lvmdap.random_seed`: the run-level `(base, count)` context variable, `resolve_random_seed` and
/// `fiber_random_state` (which also saves and restores the legacy global NumPy state).
#[derive(Clone, Debug, PartialEq)]
pub struct RunSeed(pub Option<(u64, u64)>);

impl RunSeed {
    /// `resolve_random_seed(seed)`: an explicit seed wins; otherwise `(base + count) % 2**32`, then count += 1.
    pub fn resolve(&mut self, seed: Option<u64>) -> Option<u64> {
        if seed.is_some() {
            return seed;
        }
        let (base, count) = self.0?;
        self.0 = Some((base, count + 1));
        Some((base + count) % (1u64 << 32))
    }
    /// Enter `fiber_random_state(stage, fiber)`: returns what must be restored on exit (run state and the legacy
    /// global RNG), after switching to the fiber stream and calling `np.random.seed(resolve_random_seed(None))`.
    /// With no run seed the context does nothing (`None`).
    pub fn enter_fiber(&mut self, stage: u32, fiber: u32, rng: &mut LegacyRandomState)
        -> Option<(RunSeed, LegacyRandomState)> {
        let (base, _) = self.0?;
        // SeedSequence([base, stage, fiber]): each Python int becomes its little-endian uint32 words
        let mut entropy = int_words(base);
        entropy.push(stage);
        entropy.push(fiber);
        let seed = seed_words(&entropy)[0] as u64;
        let saved = (self.clone(), rng.clone());
        self.0 = Some((seed, 0));
        let s = self.resolve(None).unwrap();
        rng.seed(s as u32);
        Some(saved)
    }
    pub fn exit_fiber(&mut self, saved: Option<(RunSeed, LegacyRandomState)>, rng: &mut LegacyRandomState) {
        if let Some((run, st)) = saved {
            *rng = st;
            *self = run;
        }
    }
}
