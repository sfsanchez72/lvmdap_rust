//! Exact NumPy / SciPy kernels used by translated LVM-DAP functions.
//!
//! * `np_sum`: `np.add.reduce` over a contiguous axis = identity `+0.0` plus NumPy's pairwise summation
//!   (8 accumulators, 128-element leaves, halving rounded down to a multiple of 8), in the array dtype.
//!   Order established empirically against NumPy 2.3.5 (0 mismatches over lengths 1-299, 1000, 4487,
//!   8193, 12401, 16385 in float32 and float64).
//! * `nanstd_rows`: `np.nanstd(a, axis=1)` with ddof=0, following `numpy.lib._nanfunctions_impl._nanvar`.
//! * `median_filter_rows`: `scipy.ndimage.median_filter(a, size=(1, k))` on a 2-D array, mode 'reflect'.
//!   SciPy routes 2-D input to the generic `NI_RankFilter`: a double buffer filled in footprint order with
//!   reflect-extended samples, then the recursive Hoare-style `NI_Select` for rank `k // 2`, cast back to
//!   the input dtype. With NaN in a window the outcome depends on this selection order, so it is ported.
use std::ops::{Add, Div, Mul, Sub};

pub trait Real: Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    const ZERO: Self;
    const NAN: Self;
    fn is_nan(self) -> bool;
    fn sqrt(self) -> Self;
    fn from_usize(n: usize) -> Self;
    fn to_f64(self) -> f64;
    fn from_f64(x: f64) -> Self;
}

macro_rules! real {
    ($t:ty) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const NAN: Self = <$t>::NAN;
            fn is_nan(self) -> bool { <$t>::is_nan(self) }
            fn sqrt(self) -> Self { <$t>::sqrt(self) }
            fn from_usize(n: usize) -> Self { n as $t }
            fn to_f64(self) -> f64 { self as f64 }
            fn from_f64(x: f64) -> Self { x as $t }
        }
    };
}
real!(f32);
real!(f64);

const PW_BLOCKSIZE: usize = 128;

/// NumPy `pairwise_sum` inner kernel (no identity).
pub fn pairwise_sum<T: Real>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        // NumPy starts this loop at -0.0; the identity add in `np_sum` makes the sign invisible
        let mut r = T::from_f64(-0.0);
        for &x in a {
            r = r + x;
        }
        r
    } else if n <= PW_BLOCKSIZE {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res = res + a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `np.sum(a)` along a contiguous axis: identity `+0.0` plus the pairwise kernel.
pub fn np_sum<T: Real>(a: &[T]) -> T {
    T::ZERO + pairwise_sum(a)
}

/// `np.nanstd(a, axis=1)` (ddof=0) for a C-contiguous (nrow, ncol) array.
pub fn nanstd_rows<T: Real>(a: &[T], ncol: usize) -> Vec<T> {
    a.chunks_exact(ncol)
        .map(|row| {
            // _replace_nan(a, 0)
            let mut arr: Vec<T> = row.iter().map(|&x| if x.is_nan() { T::ZERO } else { x }).collect();
            let cnt = row.iter().filter(|x| !x.is_nan()).count();
            // avg = np.sum(arr) / cnt   (true_divide by an intp count, in the array dtype)
            let avg = np_sum(&arr) / T::from_usize(cnt);
            for (v, &x) in arr.iter_mut().zip(row) {
                *v = if x.is_nan() { T::ZERO } else { *v - avg }; // subtract, then _copyto(arr, 0, mask)
            }
            for v in arr.iter_mut() {
                *v = *v * *v;
            }
            let dof = cnt as i64; // ddof = 0
            if dof <= 0 {
                T::NAN
            } else {
                (np_sum(&arr) / T::from_usize(cnt)).sqrt()
            }
        })
        .collect()
}

/// SciPy `NI_Select`: recursive partition around the first element; comparisons on doubles.
pub(crate) fn ni_select(buf: &mut [f64], min: usize, max: usize, rank: usize) -> f64 {
    if min == max {
        return buf[min];
    }
    let x = buf[min];
    let mut ii = min as isize - 1;
    let mut jj = max as isize + 1;
    loop {
        loop {
            jj -= 1;
            if !(buf[jj as usize] > x) {
                break;
            }
        }
        loop {
            ii += 1;
            if !(buf[ii as usize] < x) {
                break;
            }
        }
        if ii < jj {
            buf.swap(ii as usize, jj as usize);
        } else {
            break;
        }
    }
    let jj = jj as usize;
    let left = jj - min + 1;
    if rank < left {
        ni_select(buf, min, jj, rank)
    } else {
        ni_select(buf, jj + 1, max, rank - left)
    }
}

/// SciPy 'reflect' (half-sample symmetric) index extension, any distance from the array.
pub fn reflect_index(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let p = 2 * n;
    let mut k = i.rem_euclid(p);
    if k >= n {
        k = p - 1 - k;
    }
    k as usize
}

/// `scipy.ndimage.median_filter(a, size=(1, k))` for a C-contiguous (nrow, ncol) array, mode 'reflect'.
pub fn median_filter_rows<T: Real>(a: &[T], ncol: usize, k: usize) -> Vec<T> {
    let rank = k / 2;
    let half = (k / 2) as isize; // origin 0: footprint spans [-k//2, k - k//2 - 1]
    let mut out = Vec::with_capacity(a.len());
    let mut buf = vec![0f64; k];
    for row in a.chunks_exact(ncol) {
        for c in 0..ncol as isize {
            for (j, b) in buf.iter_mut().enumerate() {
                *b = row[reflect_index(c - half + j as isize, ncol)].to_f64();
            }
            out.push(T::from_f64(ni_select(&mut buf, 0, k - 1, rank)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sum_negative_zero_is_positive() {
        assert_eq!(np_sum(&[-0.0f64]).to_bits(), 0.0f64.to_bits());
        assert_eq!(np_sum(&[-0.0f64; 9]).to_bits(), 0.0f64.to_bits());
    }
    #[test]
    fn reflect() {
        let n = 5;
        let got: Vec<usize> = (-3..8).map(|i| reflect_index(i, n)).collect();
        assert_eq!(got, vec![2, 1, 0, 0, 1, 2, 3, 4, 4, 3, 2]);
    }
}

/// Median of non-NaN values in `v` by NumPy's rule: the middle order statistic, or `(low + high) / 2` in the
/// array dtype for an even count. Used by `np.median` (after its NaN check), `_nanmedian1d` and the masked
/// `_nanmedian_small` path, which all reduce to this formula. Empty input gives NaN.
pub fn median_of<T: Real>(mut v: Vec<T>) -> T {
    if v.is_empty() {
        return T::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        // the masked path sums low+high (equal) and halves; identical unless 2*x overflows
        let x = v[n / 2];
        (x + x) / T::from_f64(2.0)
    } else {
        (v[n / 2 - 1] + v[n / 2]) / T::from_f64(2.0)
    }
}

/// `np.median(a)` for a 1-D array: NaN if any element is NaN (`_median_nancheck`), else `median_of`.
/// `np.median` takes `mean` of the middle element(s); the sum starts from +0.0 (`np.median([-0.0])` is +0.0).
pub fn np_median<T: Real>(a: &[T]) -> T {
    if a.iter().any(|x| x.is_nan()) {
        return T::NAN;
    }
    let mut v = a.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        T::NAN
    } else if n % 2 == 1 {
        // mean of one element: add.reduce starts from +0.0, so -0.0 becomes +0.0
        (T::ZERO + v[n / 2]) / T::from_f64(1.0)
    } else {
        ((T::ZERO + v[n / 2 - 1]) + v[n / 2]) / T::from_f64(2.0)
    }
}

/// `np.nanmedian(a, axis=0)` for a C-contiguous (nrow, ncol) array.
pub fn nanmedian_axis0<T: Real>(a: &[T], ncol: usize) -> Vec<T> {
    let nrow = if ncol == 0 { 0 } else { a.len() / ncol };
    (0..ncol)
        .map(|c| {
            let col: Vec<T> = (0..nrow).map(|r| a[r * ncol + c]).filter(|x| !x.is_nan()).collect();
            if nrow < 600 {
                median_of(col)
            } else {
                np_median(&col)
            }
        })
        .collect()
}

/// `np.interp(x, xp, fp)` (float64), following NumPy's `arr_interp`: binary search, exact hits, slope form
/// `slope*(x - xp[j]) + fp[j]` with the NaN retry from the right end, and `fp[0]`/`fp[-1]` outside.
pub fn np_interp(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    let (lval, rval) = (fp[0], fp[n - 1]);
    x.iter()
        .map(|&xv| {
            if xv.is_nan() {
                return xv;
            }
            if n == 1 {
                return if xv < xp[0] { lval } else if xv > xp[0] { rval } else { fp[0] };
            }
            if xv > xp[n - 1] {
                return rval;
            }
            if xv < xp[0] {
                return lval;
            }
            // largest j with xp[j] <= xv
            let j = xp.partition_point(|&p| p <= xv).saturating_sub(1);
            if xv == xp[j] {
                return fp[j];
            }
            if j == n - 1 {
                return fp[j];
            }
            let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
            let mut r = slope * (xv - xp[j]) + fp[j];
            if r.is_nan() {
                r = slope * (xv - xp[j + 1]) + fp[j + 1];
                if r.is_nan() && fp[j] == fp[j + 1] {
                    r = fp[j];
                }
            }
            r
        })
        .collect()
}

/// Python `repr(float)` / NumPy `str(np.float64)`: shortest round-trip digits; scientific notation when the
/// decimal exponent is < -4 or >= 16.
///
/// Rust's shortest-digit generator breaks exact ties differently from Python's dtoa (mode 0). For
/// 1359694344624045.25 Rust gives `.3` and Python `.2`. So the digit count is taken from Rust's shortest form,
/// and the digits are re-rendered at that precision with correct rounding (round-half-even), which is what
/// dtoa returns.
pub fn py_repr_f64(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let short = format!("{x:e}");
    let n = short.split_once('e').unwrap().0.bytes().filter(|b| b.is_ascii_digit()).count();
    let exact = format!("{:.*e}", n - 1, x);
    let s = if exact.parse::<f64>().ok() == Some(x) { exact } else { short };
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    let neg = m.starts_with('-');
    let digits: String = m.chars().filter(|c| c.is_ascii_digit()).collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let sign = if neg { "-" } else { "" };
    if (-4..16).contains(&e) {
        if e >= 0 {
            let k = e as usize + 1;
            let (ip, fp) = if digits.len() > k { (digits[..k].to_string(), &digits[k..]) }
                           else { (format!("{digits:0<k$}"), "") };
            format!("{sign}{ip}.{}", if fp.is_empty() { "0" } else { fp })
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-e - 1) as usize))
        }
    } else {
        let rest = &digits[1..];
        format!("{sign}{}{}{}e{}{:02}", &digits[..1], if rest.is_empty() { "" } else { "." }, rest,
                if e < 0 { '-' } else { '+' }, e.abs())
    }
}

/// Python `format(x, '.{p}f')`: correctly rounded (round-half-even on the exact binary value).
pub fn py_fixed(x: f64, p: usize) -> String {
    format!("{x:.p$}")
}

#[cfg(test)]
mod more_tests {
    use super::*;
    #[test]
    fn fixed_ties_half_even() {
        assert_eq!(py_fixed(0.0625, 3), "0.062");
        assert_eq!(py_fixed(0.1875, 3), "0.188");
        assert_eq!(py_fixed(2.5, 0), "2");
    }
    #[test]
    fn repr() {
        assert_eq!(py_repr_f64(6573.5), "6573.5");
        assert_eq!(py_repr_f64(1e16), "1e+16");
        assert_eq!(py_repr_f64(1234567890123456.0), "1234567890123456.0");
        assert_eq!(py_repr_f64(0.0001), "0.0001");
        assert_eq!(py_repr_f64(0.00001234), "1.234e-05");
    }
}

/// OpenBLAS 0.3.30 `dgemv_t` (Haswell kernel, `kernel/x86_64/dgemv_t_4.c` + `dgemv_t_microk_haswell-4.c`) as
/// reached by NumPy `A @ v` for a C-contiguous float64 `A` of shape (k, m) and `v` of length m:
/// `y[j] = sum_i A[j, i] * v[i]` with OpenBLAS's blocking, lane order and FMA usage. The C tail for the last
/// `m % 4` elements was compiled as `y + fma(a2,x2, fma(a0,x0, a1*x1))` (and `fma(a,x,y)` for one element);
/// this contraction was established empirically against NumPy (`tests/extra/check_gemv.py`).
pub fn dgemv_t_haswell(a: &[f64], k: usize, m: usize, v: &[f64]) -> Vec<f64> {
    if fma_hw() {
        // SAFETY: the CPU supports AVX2 and FMA (checked at run time).
        return unsafe { dgemv_t_haswell_fma(a, k, m, v) };
    }
    dgemv_t_haswell_impl(a, k, m, v)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dgemv_t_haswell_fma(a: &[f64], k: usize, m: usize, v: &[f64]) -> Vec<f64> { dgemv_t_haswell_impl(a, k, m, v) }

#[inline(always)]
fn dgemv_t_haswell_impl(a: &[f64], k: usize, m: usize, v: &[f64]) -> Vec<f64> {
    let tail = 2u8;
    const NBMAX: usize = 2048;
    if k == 1 && m > 0 {
        // NumPy uses cblas_ddot when the output is 1 x 1
        return vec![ddot_haswell(&a[..m], v)];
    }
    let mut y = vec![0.0f64; k]; // beta = 0 -> y scaled to zero
    if m == 0 || k == 0 {
        return y;
    }
    let row = |j: usize| &a[j * m..(j + 1) * m];
    let m3 = m & 3;
    let mut m1 = (m & !3) as i64;
    let m2 = ((m & (NBMAX - 1)) - m3) as usize;
    let mut nb = NBMAX;
    let mut off = 0usize;
    let n0 = k / NBMAX;
    let n1 = (k % NBMAX) >> 2;
    let n2 = k & 3;
    while nb == NBMAX {
        m1 -= NBMAX as i64;
        if m1 < 0 {
            if m2 == 0 {
                break;
            }
            nb = m2;
        }
        let xs = &v[off..off + nb];
        // 4x4 microkernel: 4 FMA lanes per output, lane l = rows i ≡ l (mod 4); reduce (l0+l2)+(l1+l3)
        let k4 = |j: usize| -> f64 {
            let r = &row(j)[off..off + nb];
            let mut l = [0.0f64; 4];
            let mut i = 0;
            while i < nb {
                for t in 0..4 {
                    l[t] = r[i + t].mul_add(xs[i + t], l[t]);
                }
                i += 4;
            }
            (l[0] + l[2]) + (l[1] + l[3])
        };
        let mut j = 0;
        let groups = n0 * (NBMAX / 4) + n1;
        for _ in 0..groups {
            for t in 0..4 {
                let s = k4(j + t);
                y[j + t] = y[j + t] + s * 1.0; // add_y: y + src*alpha (mulpd, addpd)
            }
            j += 4;
        }
        if n2 & 2 != 0 {
            // 4x2 SSE kernel: per output 2 lanes (rows i, i+2 | i+1, i+3), mul then add; hadd l0 + l1
            for t in 0..2 {
                let r = &row(j + t)[off..off + nb];
                let (mut l0, mut l1) = (0.0f64, 0.0f64);
                let mut i = 0;
                while i < nb {
                    l0 = l0 + r[i] * xs[i];
                    l1 = l1 + r[i + 1] * xs[i + 1];
                    l0 = l0 + r[i + 2] * xs[i + 2];
                    l1 = l1 + r[i + 3] * xs[i + 3];
                    i += 4;
                }
                y[j + t] = y[j + t] + (l0 + l1) * 1.0;
            }
            j += 2;
        }
        if n2 & 1 != 0 {
            // 4x1 SSE kernel: xmm10 = rows (i, i+1), xmm9 = rows (i+2, i+3); then xmm10 += xmm9, hadd
            let r = &row(j)[off..off + nb];
            let (mut a0, mut a1, mut b0, mut b1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut i = 0;
            while i < nb {
                a0 = a0 + r[i] * xs[i];
                a1 = a1 + r[i + 1] * xs[i + 1];
                b0 = b0 + r[i + 2] * xs[i + 2];
                b1 = b1 + r[i + 3] * xs[i + 3];
                i += 4;
            }
            let (c0, c1) = (a0 + b0, a1 + b1);
            y[j] = y[j] + (c0 + c1) * 1.0;
        }
        off += nb;
    }
    if m3 == 0 {
        return y;
    }
    let base = m - m3;
    let x0 = v[base];
    for j in 0..k {
        let r = &row(j)[base..];
        y[j] = match (m3, tail) {
            (1, 0) => y[j] + r[0] * x0,
            (1, _) => r[0].mul_add(x0, y[j]),
            (2, 0) => y[j] + (r[0] * x0 + r[1] * v[base + 1]),
            (2, 1) => y[j] + r[1].mul_add(v[base + 1], r[0] * x0),
            (2, _) => y[j] + r[0].mul_add(x0, r[1] * v[base + 1]),
            (_, 0) => y[j] + ((r[0] * x0 + r[1] * v[base + 1]) + r[2] * v[base + 2]),
            (_, 1) => y[j] + r[2].mul_add(v[base + 2], r[1].mul_add(v[base + 1], r[0] * x0)),
            (_, _) => y[j] + r[2].mul_add(v[base + 2], r[0].mul_add(x0, r[1] * v[base + 1])),
        };
    }
    y
}

/// OpenBLAS 0.3.30 `ddot` (Haswell, single thread, unit strides, n <= 10000 or one thread): 16 FMA lanes over
/// blocks of 16 (4 registers x 4 lanes), each register reduced to (l0+l2, l1+l3), then (r4+r5)+(r6+r7), then
/// the horizontal add; the `n % 16` tail is `dot += y[i]*x[i]` without FMA contraction (established
/// empirically against NumPy).
pub fn ddot_haswell(x: &[f64], y: &[f64]) -> f64 {
    // With the OpenBLAS of the pinned NumPy linked in (feature openblas64), call its cblas_ddot: the very routine
    // NumPy's DOUBLE_dot (np.dot, np.correlate/np.convolve) calls, with the same kernel selection on this CPU.
    #[cfg(feature = "openblas64")]
    if x.len() == y.len() && blas_ddot_enabled() {
        // SAFETY: both slices hold n contiguous values.
        return unsafe { scipy_ddot(x.len() as i64, x.as_ptr(), 1, y.as_ptr(), 1) };
    }
    if fma_hw() {
        // SAFETY: the CPU supports AVX2 and FMA (checked at run time).
        return unsafe { ddot_haswell_fma(x, y) };
    }
    ddot_haswell_impl(x, y)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn ddot_haswell_fma(x: &[f64], y: &[f64]) -> f64 { ddot_haswell_impl(x, y) }

#[inline(always)]
fn ddot_haswell_impl(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let n1 = n & !15;
    let mut dot = 0.0f64;
    if n1 > 0 {
        let mut acc = [[0.0f64; 4]; 4];
        let mut i = 0;
        while i < n1 {
            for r in 0..4 {
                for l in 0..4 {
                    let e = i + 4 * r + l;
                    acc[r][l] = y[e].mul_add(x[e], acc[r][l]);
                }
            }
            i += 16;
        }
        let red: Vec<[f64; 2]> = acc.iter().map(|a| [a[0] + a[2], a[1] + a[3]]).collect();
        let v45 = [red[0][0] + red[1][0], red[0][1] + red[1][1]];
        let v67 = [red[2][0] + red[3][0], red[2][1] + red[3][1]];
        let v = [v45[0] + v67[0], v45[1] + v67[1]];
        dot = v[0] + v[1];
    }
    for i in n1..n {
        dot = dot + y[i] * x[i];
    }
    dot
}

/// OpenBLAS 0.3.30 `dgemv_n` (Haswell: `kernel/x86_64/dgemv_n_4.c` with the 4x4/4x2 AVX2 kernels of
/// `dgemv_n_microk_haswell-4.c` and the SSE 4x1 kernel), alpha = 1, beta = 0, unit increments.
/// `a` is column-major with `lda` = `m` (m output rows, n input columns). This is what NumPy `A @ v` reaches for an
/// F-ordered (k, m) operand such as `x[:, boolean_mask]` (cblas RowMajor/Trans, i.e. ColMajor/NoTrans).
/// The scalar C code for the last `m % 4` rows is not FMA-contracted (`tail` = 0, the only form matching NumPy
/// on 356 shapes x 3 seeds; the variants are kept for the replay check `tests/extra/check_gemv.py`).
pub fn dgemv_n_haswell_variant(a: &[f64], m: usize, n: usize, x: &[f64], tail: u8) -> Vec<f64> {
    if fma_hw() {
        // SAFETY: the CPU supports AVX2 and FMA (checked at run time).
        return unsafe { dgemv_n_haswell_variant_fma(a, m, n, x, tail) };
    }
    dgemv_n_haswell_variant_impl(a, m, n, x, tail)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dgemv_n_haswell_variant_fma(a: &[f64], m: usize, n: usize, x: &[f64], tail: u8) -> Vec<f64> { dgemv_n_haswell_variant_impl(a, m, n, x, tail) }

#[inline(always)]
fn dgemv_n_haswell_variant_impl(a: &[f64], m: usize, n: usize, x: &[f64], tail: u8) -> Vec<f64> {
    const NBMAX: usize = 2048;
    let lda = m;
    let mut y = vec![0.0f64; m];
    if m == 0 || n == 0 {
        return y;
    }
    let at = |r: usize, c: usize| a[r + c * lda];
    let n1 = n >> 2;
    let n2 = n & 3;
    let m3 = m & 3;
    let mut m1 = (m & !3) as i64;
    let m2 = (m & (NBMAX - 1)) - m3;
    let mut nb = NBMAX;
    let mut off = 0usize;
    while nb == NBMAX {
        m1 -= NBMAX as i64;
        if m1 < 0 {
            if m2 == 0 {
                break;
            }
            nb = m2;
        }
        let mut c = 0usize;
        for _ in 0..n1 {
            for r in off..off + nb {
                let t4 = at(r, c + 2).mul_add(x[c + 2], at(r, c) * x[c]);
                let t5 = at(r, c + 3).mul_add(x[c + 3], at(r, c + 1) * x[c + 1]);
                y[r] = 1.0f64.mul_add(t4 + t5, y[r]);
            }
            c += 4;
        }
        if n2 & 2 != 0 {
            for r in off..off + nb {
                let s = at(r, c) * x[c] + at(r, c + 1) * x[c + 1];
                y[r] = 1.0f64.mul_add(s, y[r]);
            }
            c += 2;
        }
        if n2 & 1 != 0 {
            let x0 = x[c] * 1.0;
            for r in off..off + nb {
                y[r] = y[r] + at(r, c) * x0;
            }
        }
        off += nb;
    }
    if m3 == 0 {
        return y;
    }
    let base = off;
    let fma_acc = |t: f64, p: f64, q: f64| if tail == 0 { t + p * q } else { p.mul_add(q, t) };
    // two-product step `t += p0*q0 + p1*q1` as compiled
    let two = |t: f64, p0: f64, q0: f64, p1: f64, q1: f64| match tail {
        0 => t + (p0 * q0 + p1 * q1),
        1 => t + p1.mul_add(q1, p0 * q0),
        _ => t + p0.mul_add(q0, p1 * q1),
    };
    let mut temps = [0.0f64; 3];
    if (m3 == 3 && lda == 3) || (m3 == 2 && lda == 2) {
        let rows = m3;
        let mut i = 0;
        while i < (n & !3) {
            for r in 0..rows {
                temps[r] = two(temps[r], at(base + r, i), x[i], at(base + r, i + 1), x[i + 1]);
            }
            for r in 0..rows {
                temps[r] = two(temps[r], at(base + r, i + 2), x[i + 2], at(base + r, i + 3), x[i + 3]);
            }
            i += 4;
        }
        while i < n {
            for r in 0..rows {
                temps[r] = fma_acc(temps[r], at(base + r, i), x[i]);
            }
            i += 1;
        }
    } else if m3 == 1 && lda == 1 {
        let mut i = 0;
        while i < (n & !3) {
            let s = match tail {
                0 => ((a[i] * x[i] + a[i + 1] * x[i + 1]) + a[i + 2] * x[i + 2]) + a[i + 3] * x[i + 3],
                _ => a[i + 3].mul_add(x[i + 3], a[i + 2].mul_add(x[i + 2], a[i + 1].mul_add(x[i + 1], a[i] * x[i]))),
            };
            temps[0] = temps[0] + s;
            i += 4;
        }
        while i < n {
            temps[0] = fma_acc(temps[0], a[i], x[i]);
            i += 1;
        }
    } else {
        for i in 0..n {
            for r in 0..m3 {
                temps[r] = fma_acc(temps[r], at(base + r, i), x[i]);
            }
        }
    }
    for r in 0..m3 {
        y[base + r] = if tail == 0 { y[base + r] + 1.0 * temps[r] } else { 1.0f64.mul_add(temps[r], y[base + r]) };
    }
    y
}

/// `dgemv_n_haswell_variant` with the compiled form established against NumPy.
pub fn dgemv_n_haswell(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    dgemv_n_haswell_variant(a, m, n, x, 0)
}

/// NumPy `A @ v` for an F-ordered float64 operand of shape (k, m) (strides (8, 8k), e.g. `x[:, boolean_mask]`):
/// `ddot` when k == 1 (1x1 output), zeros when m == 0, otherwise `dgemv_n`. `a` holds the values row-major.
pub fn matvec_forder(a: &[f64], k: usize, m: usize, v: &[f64]) -> Vec<f64> {
    if k == 0 {
        return vec![];
    }
    if m == 0 {
        return vec![0.0; k];
    }
    if k == 1 {
        return vec![ddot_haswell(&a[..m], v)];
    }
    let cm: Vec<f64> = (0..m).flat_map(|c| (0..k).map(move |r| a[r * m + c])).collect();
    dgemv_n_haswell(&cm, k, m, v)
}

/// Python `format(x, '.{p}f')` including `nan`/`inf` spellings.
pub fn py_format_f(x: f64, p: usize) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    format!("{x:.p$}")
}

/// Python `format(x, '.{p}g')` / `'%.{p}g' % x` (no `#` flag): `p` significant digits, fixed notation when
/// the rounded decimal exponent is in [-4, p), trailing zeros and point removed, exponent with >= 2 digits.
pub fn py_format_g(x: f64, p: usize) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    let p = p.max(1);
    let s = format!("{:.*e}", p - 1, x);
    let (m, e) = s.split_once('e').unwrap();
    let e: i64 = e.parse().unwrap();
    let strip = |t: &str| -> String {
        if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').to_string() } else { t.to_string() }
    };
    if e >= -4 && e < p as i64 {
        strip(&format!("{:.*}", (p as i64 - 1 - e) as usize, x))
    } else {
        format!("{}e{}{:02}", strip(m), if e < 0 { '-' } else { '+' }, e.abs())
    }
}

/// `scipy.ndimage.median_filter(a, size=(ky, kx), mode='reflect')` on a C-contiguous (ny, nx) array (SciPy 1.17).
/// The footprint is a full ky x kx rectangle, so filter_size = ky*kx and rank = filter_size // 2:
/// - filter_size 1 (rank 0 -> minimum_filter with no axis > 1) copies the input;
/// - filter_size 2 (rank = size - 1) goes through SciPy's maximum_filter1d, which is not ported (Err);
/// - otherwise NI_RankFilter fills the buffer in footprint C order with reflected indices (origin 0) and runs
///   NI_Select on doubles.
/// SciPy's NI_InitFilterOffsets maps a reflect offset that is a multiple of -2*len below -2*len to index -1, an
/// out-of-bounds read (undefined behaviour). This happens exactly when `k // 2 >= 4 * n` on an axis with n > 1,
/// and such footprints return Err (see port/discrepancies.md).
pub fn median_filter_2d(a: &[f64], ny: usize, nx: usize, ky: usize, kx: usize) -> Result<Vec<f64>, String> {
    if ky == 0 || kx == 0 {
        return Err("RuntimeError: incorrect filter size".into());
    }
    if (ny > 1 && ky / 2 >= 4 * ny) || (nx > 1 && kx / 2 >= 4 * nx) {
        return Err("footprint reaches SciPy's out-of-bounds reflect offset (undefined behaviour, not replicable)".into());
    }
    let size = ky * kx;
    if size == 1 {
        return Ok(a.to_vec());
    }
    if size == 2 {
        return Err("median_filter with two footprint elements uses maximum_filter1d (not ported)".into());
    }
    let (hy, hx) = ((ky / 2) as isize, (kx / 2) as isize);
    let mut buf = vec![0f64; size];
    let mut out = Vec::with_capacity(a.len());
    for y in 0..ny as isize {
        for x in 0..nx as isize {
            let mut k = 0;
            for fy in 0..ky as isize {
                let yy = reflect_index(y - hy + fy, ny);
                for fx in 0..kx as isize {
                    buf[k] = a[yy * nx + reflect_index(x - hx + fx, nx)];
                    k += 1;
                }
            }
            out.push(ni_select(&mut buf, 0, size - 1, size / 2));
        }
    }
    Ok(out)
}

/// True when the CPU has AVX2 and FMA: the BLAS emulations above then run with the hardware `vfmadd` instruction
/// for `f64::mul_add` instead of the libm `fma()` call. Both are the correctly rounded fused multiply-add, so the
/// results are identical; only the speed differs.
pub fn fma_hw() -> bool {
    static HW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HW.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
                         && std::env::var_os("LVMDAP_NO_HW_FMA").is_none())
}

#[cfg(test)]
mod fma_dispatch_tests {
    use super::*;
    /// The hardware-FMA and libm `fma()` paths of the BLAS emulations agree bit for bit.
    #[test]
    fn hw_fma_paths_are_bit_identical() {
        if !fma_hw() { return; }
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0 };
        for n in [1usize, 3, 7, 15, 16, 17, 31, 33, 100, 583, 1001, 4099] {
            let x: Vec<f64> = (0..n).map(|_| r() * 1e3).collect();
            let y: Vec<f64> = (0..n).map(|_| r()).collect();
            // SAFETY: fma_hw() checked the CPU features.
            assert_eq!(ddot_haswell_impl(&x, &y).to_bits(), unsafe { ddot_haswell_fma(&x, &y) }.to_bits(), "ddot n={n}");
        }
        for (k, m) in [(2usize, 5usize), (3, 17), (7, 64), (5, 2051), (13, 300)] {
            let a: Vec<f64> = (0..k * m).map(|_| r()).collect();
            let v: Vec<f64> = (0..m).map(|_| r()).collect();
            let bits = |w: Vec<f64>| w.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(dgemv_t_haswell_impl(&a, k, m, &v)), bits(unsafe { dgemv_t_haswell_fma(&a, k, m, &v) }), "gemv_t {k}x{m}");
            let xv: Vec<f64> = (0..k).map(|_| r()).collect();
            for tail in 0..3u8 {
                assert_eq!(bits(dgemv_n_haswell_variant_impl(&a, m, k, &xv, tail)), bits(unsafe { dgemv_n_haswell_variant_fma(&a, m, k, &xv, tail) }),
                           "gemv_n {m}x{k} tail {tail}");
            }
        }
    }
}

#[cfg(feature = "openblas64")]
#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_ddot64_"]
    fn scipy_ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
}

/// cblas_ddot of the linked OpenBLAS for `ddot_haswell` (off with `LVMDAP_NO_BLAS_DDOT`, for A/B checks).
#[cfg(feature = "openblas64")]
fn blas_ddot_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LVMDAP_NO_BLAS_DDOT").is_none())
}

#[cfg(all(test, feature = "openblas64"))]
mod blas_ddot_tests {
    /// cblas_ddot of the pinned OpenBLAS and the Haswell emulation agree bit for bit on this CPU.
    #[test]
    fn blas_ddot_matches_emulation() {
        let mut s = 0x2545f4914f6cdd1du64;
        let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0 };
        for n in [1usize, 5, 15, 16, 17, 63, 583, 1166, 4099, 9999, 10001, 36392] {
            let x: Vec<f64> = (0..n).map(|_| r() * 1e4).collect();
            let y: Vec<f64> = (0..n).map(|_| r()).collect();
            // SAFETY: n contiguous values each.
            let b = unsafe { super::scipy_ddot(n as i64, x.as_ptr(), 1, y.as_ptr(), 1) };
            assert_eq!(b.to_bits(), super::ddot_haswell_impl(&x, &y).to_bits(), "n={n}");
        }
    }
}
