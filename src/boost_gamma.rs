//! Boost.Math (scipy 1.17.0 `subprojects/boost_math`, Boost.Math 5e088ffe) for double under scipy's `SpecialPolicy`
//! (promote_double<false>, default error policies: errors throw and scipy's wrapper turns them into NaN):
//! `non_central_chi_squared` cdf (`scipy.special.chndtr`), `gamma_p` / `gamma_q` (`gamma_incomplete_imp`),
//! `gamma_p_derivative`, `regularised_gamma_prefix` (lanczos13m53), `igamma_temme_large` (53-bit), `erfc` (53-bit
//! `erf_imp`), `log1pmx`, and `lgamma` at integer arguments. Statement-by-statement translation; GCC's
//! BOOST_MATH_POLY_METHOD / RATIONAL_METHOD 3 evaluators are in `boost_horner`. `long double` literals are rounded to
//! the x87 64-bit significand and then to double (as `static_cast<double>(...L)` does on x86-64); `float` literals are
//! rounded to float.
//!
//! Scope: integer `a` (all calls made by `chndtr` with an even number of degrees of freedom, e.g. the `df = 2` of
//! `gaia_stars.aperture_lookup`). Paths needing `a < 1`, half-integer or non-integer `lgamma`, or `tgamma(a + 1)` with
//! `a + 1 >= 170` return `BoostError::Unported` instead of a value.
#![allow(clippy::excessive_precision, clippy::needless_return, clippy::all)]
use crate::boost_horner::poly;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoostError { Domain, Overflow, Evaluation, Unported }
type R = Result<f64, BoostError>;

const EPS: f64 = f64::EPSILON;
const MAX_SERIES: u64 = 1_000_000;
const LOG_MAX: f64 = 709.0;
const LOG_MIN: f64 = -708.0;
const ROOT_EPS: f64 = 0.1490116119384765625e-7;
const G: f64 = 6.024680040776729583740234375; // lanczos13m53::g()
const E: f64 = std::f64::consts::E;
const PI: f64 = std::f64::consts::PI;

#[inline]
fn bmin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
#[inline]
fn bmax(a: f64, b: f64) -> f64 { if a < b { b } else { a } }

/// `lanczos13m53::lanczos_sum_expG_scaled<double>` as specialised in `detail/lanczos_sse2.hpp` (selected on x86-64):
/// numerator / denominator pairs in SSE2 lanes, even and odd coefficients accumulated in x^2, then `even + odd * x`;
/// a plain Horner scheme in 1/x beyond `lim = 4.76886e+25`.
fn lanczos_sum_expg_scaled(x: f64) -> f64 {
    let (n, d) = (&LANCZOS_EXPG_NUM, &LANCZOS_EXPG_DEN);
    let lim = 4.76886e+25;
    if x > lim {
        let z = 1.0 / x;
        let num = ((((((((((((n[0] * z + n[1]) * z + n[2]) * z + n[3]) * z + n[4]) * z + n[5]) * z + n[6]) * z + n[7]) * z + n[8]) * z + n[9]) * z + n[10]) * z + n[11]) * z + n[12]);
        let den = ((((((((((((d[0] * z + d[1]) * z + d[2]) * z + d[3]) * z + d[4]) * z + d[5]) * z + d[6]) * z + d[7]) * z + d[8]) * z + d[9]) * z + d[10]) * z + d[11]) * z + d[12]);
        return num / den;
    }
    let x2 = x * x;
    let (mut en, mut ed) = (n[12], d[12]);
    let (mut on, mut od) = (n[11], d[11]);
    for (e, o) in [(10usize, 9usize), (8, 7), (6, 5), (4, 3), (2, 1)] {
        en = en * x2 + n[e]; ed = ed * x2 + d[e];
        on = on * x2 + n[o]; od = od * x2 + d[o];
    }
    en = en * x2 + n[0]; ed = ed * x2 + d[0];
    on *= x; od *= x;
    en += on; ed += od;
    en / ed
}
#[doc(hidden)]
pub fn lanczos_pub(z: f64) -> f64 { lanczos_sum_expg_scaled(z) }

/// `tools::sum_series(func, factor, max_terms, init)`; Err when `check_series_iterations` would raise.
fn sum_series(mut next: impl FnMut() -> f64, factor: f64, init: f64) -> R {
    let mut counter = MAX_SERIES;
    let mut result = init;
    loop {
        let t = next();
        result += t;
        if !((factor * result).abs() < t.abs()) { break; }
        counter -= 1;
        if counter == 0 { break; }
    }
    if MAX_SERIES - counter >= MAX_SERIES { return Err(BoostError::Evaluation); }
    Ok(result)
}

/// `boost::math::log1pmx(x)`.
pub fn log1pmx(x: f64) -> R {
    if x < -1.0 { return Err(BoostError::Domain); }
    if x == -1.0 { return Err(BoostError::Overflow); }
    let a = x.abs();
    if a > 0.95f32 as f64 { return Ok((1.0 + x).ln() - x); }
    if a < EPS { return Ok(-x * x / 2.0); }
    let mult = -x;
    let mut prod = -1.0f64;
    let mut k: i32 = 0;
    // s(); -- the first term is discarded
    prod *= mult; k += 1; let _ = prod / k as f64;
    sum_series(|| { prod *= mult; k += 1; prod / k as f64 }, EPS, 0.0)
}

/// `boost::math::round` (half away from zero through ceil / floor) then `llround`.
fn llround(v: f64) -> Result<i64, BoostError> {
    if !v.is_finite() { return Err(BoostError::Evaluation); }
    let r = if -0.5 < v && v < 0.5 { 0.0 } else if v > 0.0 { let c = v.ceil(); if 0.5 < c - v { c - 1.0 } else { c } }
            else { let f = v.floor(); if 0.5 < v - f { f + 1.0 } else { f } };
    let max_val = 9223372036854775808.0f64; // ldexp(1, 63)
    if r >= max_val || r < -max_val { return Err(BoostError::Evaluation); }
    Ok(r as i64)
}

/// `boost::math::lgamma(z)` for integer `z >= 1` (lgamma_small_imp tag 64 for z < 15, `log(tgamma(z))` through the
/// factorial table for 15 <= z < 100, the lanczos13m53 form beyond).
pub fn lgamma_int(z: f64) -> R {
    if !(z >= 1.0 && z.floor() == z) { return Err(BoostError::Unported); }
    if z < 15.0 {
        let mut z = z;
        let mut result = 0.0f64;
        let zm1 = z - 1.0;
        let mut zm2 = z - 2.0;
        if zm1 == 0.0 || zm2 == 0.0 { return Ok(result); }
        // z > 2 and integer: the recurrence reaches z = 2 exactly, so r = zm2 * (z + 1) = 0
        if z >= 3.0 {
            loop { z -= 1.0; zm2 -= 1.0; result += z.ln(); if !(z >= 3.0) { break; } }
            zm2 = z - 2.0;
        }
        let r = zm2 * (z + 1.0);
        let rr = poly(&LGAMMA_GT2_P, zm2) / poly(&LGAMMA_GT2_Q, zm2);
        let y = 0.158963680267333984375e0f32 as f64;
        result += r * y + r * rr;
        Ok(result)
    } else if z < 100.0 {
        Ok(FACTORIALS[(z as usize) - 1].ln())
    } else {
        let zgh = z + G - 0.5;
        let mut result = zgh.ln() - 1.0;
        result *= z - 0.5f32 as f64;
        if result * EPS < 20.0 { result += lanczos_sum_expg_scaled(z).ln(); }
        Ok(result)
    }
}

/// `detail::regularised_gamma_prefix(a, z, pol, lanczos13m53)` for `a >= 1`.
pub fn regularised_gamma_prefix(a: f64, z: f64) -> R {
    if z >= f64::MAX || (a > 0.0 && z == 0.0) { return Ok(0.0); }
    let agh = a + G - 0.5;
    let mut prefix: f64;
    let d = ((z - a) - G + 0.5) / agh;
    if a < 1.0 {
        return Err(BoostError::Unported);
    } else if (d * d * a).abs() <= 100.0 && a > 150.0 {
        prefix = a * log1pmx(d)? + z * (0.5 - G) / agh;
        prefix = prefix.exp();
    } else {
        let alz = a * (z / agh).ln();
        let amz = a - z;
        if bmin(alz, amz) <= LOG_MIN || bmax(alz, amz) >= LOG_MAX {
            let amza = amz / a;
            if bmin(alz, amz) / 2.0 > LOG_MIN && bmax(alz, amz) / 2.0 < LOG_MAX {
                let sq = (z / agh).powf(a / 2.0) * (amz / 2.0).exp();
                prefix = sq * sq;
            } else if bmin(alz, amz) / 4.0 > LOG_MIN && bmax(alz, amz) / 4.0 < LOG_MAX && z > a {
                let sq = (z / agh).powf(a / 4.0) * (amz / 4.0).exp();
                prefix = sq * sq;
                prefix *= prefix;
            } else if amza > LOG_MIN && amza < LOG_MAX {
                prefix = ((z * amza.exp()) / agh).powf(a);
            } else {
                prefix = (alz + amz).exp();
            }
        } else {
            prefix = (z / agh).powf(a) * amz.exp();
        }
    }
    prefix *= (agh / E).sqrt() / lanczos_sum_expg_scaled(a);
    Ok(prefix)
}

/// `boost::math::gamma_p_derivative(a, x)`.
pub fn gamma_p_derivative(a: f64, x: f64) -> R {
    if a <= 0.0 { return Err(BoostError::Domain); }
    if x < 0.0 { return Err(BoostError::Domain); }
    if x == 0.0 {
        return if a > 1.0 { Ok(0.0) } else if a == 1.0 { Ok(1.0) } else { Err(BoostError::Overflow) };
    }
    let mut f1 = regularised_gamma_prefix(a, x)?;
    if f1 == 0.0 {
        f1 = a * x.ln() - x - lgamma_int(a)? - x.ln();
        f1 = f1.exp();
    } else {
        f1 /= x;
    }
    Ok(f1)
}

fn lower_gamma_series(a: f64, z: f64, init: f64) -> R {
    let mut a = a;
    let mut result = 1.0f64;
    sum_series(|| { let r = result; a += 1.0; result *= z / a; r }, EPS, init)
}

fn upper_gamma_fraction(a: f64, z: f64, eps: f64) -> f64 {
    // upper_incomplete_gamma_fract: z' = z - a + 1, k = 0; each call: ++k, z' += 2, (k * (a - k), z')
    let mut zz = z - a + 1.0;
    let mut k: i32 = 0;
    let mut g = || { k += 1; zz += 2.0; ((k as f64) * (a - k as f64), zz) };
    let tiny = 16.0 * f64::MIN_POSITIVE;
    let (a0, b0) = g();
    let mut f = b0;
    if f == 0.0 { f = tiny; }
    let mut c = f;
    let mut d = 0.0f64;
    loop {
        let (av, bv) = g();
        d = bv + av * d;
        if d == 0.0 { d = tiny; }
        c = bv + av / c;
        if c == 0.0 { c = tiny; }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if !((delta - 1.0).abs() > eps) { break; }
    }
    1.0 / (z - a + 1.0 + a0 / f)
}

fn finite_gamma_q(a: f64, x: f64) -> f64 {
    let e = (-x).exp();
    let mut sum = e;
    if sum != 0.0 {
        let mut term = sum;
        let mut n: u32 = 1;
        while (n as f64) < a {
            term /= n as f64;
            term *= x;
            sum += term;
            n += 1;
        }
    }
    sum
}

fn incomplete_tgamma_large_x(a: f64, x: f64) -> R {
    let mut a_poch = a - 1.0;
    let mut term = 1.0f64;
    sum_series(|| { let r = term; term *= a_poch / x; a_poch -= 1.0; r }, EPS, 0.0)
}

/// 53-bit `erf_imp(z, invert)`.
pub fn erf_imp(z: f64, invert: bool) -> R {
    if z.is_nan() { return Err(BoostError::Domain); }
    let mut z = z;
    let mut invert = invert;
    let mut prefix_multiplier: i32 = 1;
    let mut prefix_adder: i32 = 0;
    if z < 0.0 {
        z = -z;
        if !invert { prefix_multiplier = -1; }
        else if z > 0.5 { prefix_adder = 2; prefix_multiplier = -1; }
        else { invert = false; prefix_adder = 1; }
    }
    let result: f64;
    let split = |z: f64| -> f64 {
        let (m, expon) = frexp(z);
        let mut hi = ldexp(m, 26).floor();
        hi = ldexp(hi, expon - 26);
        let lo = z - hi;
        let sq = z * z;
        let err_sqr = ((hi * hi - sq) + 2.0 * hi * lo) + lo * lo;
        (-sq).exp() * (-err_sqr).exp() / z
    };
    if z < 0.5 {
        if z < 1e-10 {
            result = if z == 0.0 { 0.0 } else { z * (1.125f32 as f64) + z * ERF_C };
        } else {
            let y = 1.044948577880859375f32 as f64;
            let zz = z * z;
            result = z * (y + poly(&ERF_SMALL_P, zz) / poly(&ERF_SMALL_Q, zz));
        }
    } else if if invert { z < 28.0 } else { z < 5.93f32 as f64 } {
        invert = !invert;
        if z < 1.5 {
            let y = 0.405935764312744140625f32 as f64;
            let mut r = y + poly(&ERFC_1_5_P, z - 0.5) / poly(&ERFC_1_5_Q, z - 0.5);
            r *= (-z * z).exp() / z;
            result = r;
        } else if z < 2.5 {
            let y = 0.50672817230224609375f32 as f64;
            let r = y + poly(&ERFC_2_5_P, z - 1.5) / poly(&ERFC_2_5_Q, z - 1.5);
            result = r * split(z);
        } else if z < 4.5 {
            let y = 0.5405750274658203125f32 as f64;
            let r = y + poly(&ERFC_4_5_P, z - 3.5) / poly(&ERFC_4_5_Q, z - 3.5);
            result = r * split(z);
        } else {
            let y = 0.5579090118408203125f32 as f64;
            let r = y + poly(&ERFC_LARGE_P, 1.0 / z) / poly(&ERFC_LARGE_Q, 1.0 / z);
            result = r * split(z);
        }
    } else {
        result = 0.0;
        invert = !invert;
    }
    if invert {
        prefix_adder += prefix_multiplier;
        prefix_multiplier = -prefix_multiplier;
    }
    Ok(prefix_adder as f64 + prefix_multiplier as f64 * result)
}

/// `boost::math::erfc(z)`.
pub fn erfc(z: f64) -> R { erf_imp(z, true) }

fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() { return (x, 0); }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let (m, e) = frexp(x * f64::from_bits(0x4350000000000000)); // 2^54
        return (m, e - 54);
    }
    let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52));
    (m, exp - 1022)
}

fn ldexp(x: f64, e: i32) -> f64 {
    // exact power-of-two scaling; erf_imp only scales within the normal range (|e| <= 1022)
    debug_assert!((-1022..=1023).contains(&e));
    x * f64::from_bits(((e + 1023) as u64) << 52)
}

/// `igamma_temme_large(a, x, pol, integral_constant<int, 53>)`.
fn igamma_temme_large(a: f64, x: f64) -> R {
    let sigma = (x - a) / a;
    let phi = -log1pmx(sigma)?;
    let y = a * phi;
    let mut z = (2.0 * phi).sqrt();
    if x < a { z = -z; }
    let mut w = [0.0f64; 10];
    w[0] = poly(&TEMME_C0, z);
    w[1] = poly(&TEMME_C1, z);
    w[2] = poly(&TEMME_C2, z);
    w[3] = poly(&TEMME_C3, z);
    w[4] = poly(&TEMME_C4, z);
    w[5] = poly(&TEMME_C5, z);
    w[6] = poly(&TEMME_C6, z);
    w[7] = poly(&TEMME_C7, z);
    w[8] = poly(&TEMME_C8, z);
    w[9] = TEMME_W9;
    let mut result = poly(&w, 1.0 / a);
    result *= (-y).exp() / (2.0 * PI * a).sqrt();
    if x < a { result = -result; }
    result += erfc(y.sqrt())? / 2.0;
    Ok(result)
}

/// `gamma_incomplete_imp(a, x, normalised = true, invert)` (no derivative).
pub fn gamma_incomplete(a: f64, x: f64, invert: bool) -> R {
    if a <= 0.0 { return Err(BoostError::Domain); }
    if x < 0.0 { return Err(BoostError::Domain); }
    let mut invert = invert;
    let mut result: f64;
    let is_small_a = (a < 30.0) && (a <= x + 1.0) && (x < LOG_MAX);
    let (is_int, is_half_int) = if is_small_a {
        let fa = a.floor();
        let i = fa == a;
        (i, if i { false } else { (fa - a).abs() == 0.5 })
    } else { (false, false) };
    let eval_method: i32;
    if x == 0.0 {
        eval_method = 2;
    } else if is_int && x > 0.6 {
        invert = !invert; eval_method = 0;
    } else if is_half_int && x > 0.2 {
        return Err(BoostError::Unported);
    } else if x < ROOT_EPS && a > 1.0 {
        eval_method = 6;
    } else if x > 1000.0 && (a < x || (a - 50.0).abs() / x < 1.0) {
        invert = !invert; eval_method = 7;
    } else if x < 0.5 {
        eval_method = if -0.4 / x.ln() < a { 2 } else { 3 };
    } else if x < 1.1 {
        eval_method = if x * 0.75 < a { 2 } else { 3 };
    } else {
        let mut use_temme = false;
        if a > 20.0 {
            let sigma = ((x - a) / a).abs();
            if a > 200.0 {
                if 20.0 / a > sigma * sigma { use_temme = true; }
            } else if sigma < 0.4 { use_temme = true; }
        }
        if use_temme { eval_method = 5; }
        else if x - (1.0 / (3.0 * x)) < a { eval_method = 2; }
        else { eval_method = 4; invert = !invert; }
    }
    match eval_method {
        0 => { result = finite_gamma_q(a, x); }
        2 => {
            result = regularised_gamma_prefix(a, x)?;
            if result != 0.0 {
                let mut init_value = 0.0f64;
                let mut optimised_invert = false;
                if invert {
                    init_value = 1.0;
                    init_value /= result;
                    init_value *= -a;
                    optimised_invert = true;
                }
                result *= lower_gamma_series(a, x, init_value)? / a;
                if optimised_invert { invert = false; result = -result; }
            }
        }
        3 => { return Err(BoostError::Unported); }
        4 => {
            result = regularised_gamma_prefix(a, x)?;
            if result != 0.0 { result *= upper_gamma_fraction(a, x, EPS); }
        }
        5 => {
            result = igamma_temme_large(a, x)?;
            if x >= a { invert = !invert; }
        }
        6 => {
            // pow(x, a) / tgamma(a + 1): integer a + 1 < max_factorial (170) through the table
            let ap1 = a + 1.0;
            if !(ap1.floor() == ap1 && ap1 < 170.0) { return Err(BoostError::Unported); }
            result = x.powf(a) / FACTORIALS[(ap1 as usize) - 1];
            result *= 1.0 - a * x / (a + 1.0);
        }
        7 => {
            result = regularised_gamma_prefix(a, x)?;
            result /= x;
            if result != 0.0 { result *= incomplete_tgamma_large_x(a, x)?; }
        }
        _ => unreachable!(),
    }
    if result > 1.0 { result = 1.0; }
    if invert { result = 1.0 - result; }
    Ok(result)
}

pub fn gamma_q(a: f64, x: f64) -> R { gamma_incomplete(a, x, true) }
pub fn gamma_p(a: f64, x: f64) -> R { gamma_incomplete(a, x, false) }

fn ncx2_q(x: f64, f: f64, theta: f64, init_sum: f64) -> R {
    if x == 0.0 { return Ok(1.0); }
    let lambda = theta / 2.0;
    let del = f / 2.0;
    let y = x / 2.0;
    let errtol = EPS;
    let mut sum = init_sum;
    let k = llround(lambda)?;
    let mut poisf = gamma_p_derivative((1 + k) as f64, lambda)?;
    let mut poisb = poisf * k as f64 / lambda;
    let mut gamf = gamma_q(del + k as f64, y)?;
    let mut xtermf = gamma_p_derivative(del + 1.0 + k as f64, y)?;
    let mut xtermb = xtermf * (del + k as f64) / y;
    let mut gamb = gamf - xtermb;
    let mut i = k;
    while ((i - k) as u64) < MAX_SERIES {
        let term = poisf * gamf;
        sum += term;
        poisf *= lambda / (i + 1) as f64;
        gamf += xtermf;
        xtermf *= y / (del + i as f64 + 1.0);
        if ((sum == 0.0) || ((term / sum).abs() < errtol)) && (term >= poisf * gamf) { break; }
        i += 1;
    }
    if ((i - k) as u64) >= MAX_SERIES { return Err(BoostError::Evaluation); }
    let mut i = k - 1;
    while i >= 0 {
        let term = poisb * gamb;
        sum += term;
        poisb *= i as f64 / lambda;
        xtermb *= (del + i as f64) / y;
        gamb -= xtermb;
        if (sum == 0.0) || ((term / sum).abs() < errtol) { break; }
        i -= 1;
    }
    Ok(sum)
}

fn ncx2_p_ding(x: f64, f: f64, theta: f64, init_sum: f64) -> R {
    if x == 0.0 { return Ok(0.0); }
    let mut tk = gamma_p_derivative(f / 2.0 + 1.0, x / 2.0)?;
    let lambda = theta / 2.0;
    let mut vk = (-lambda).exp();
    let mut uk = vk;
    let mut sum = init_sum + tk * vk;
    if sum == 0.0 { return Ok(sum); }
    let errtol = EPS;
    let mut i: i32 = 1;
    let mut lterm: f64;
    let mut term = 0.0f64;
    while (i as u64) < MAX_SERIES {
        tk = tk * x / (f + 2.0 * i as f64);
        uk = uk * lambda / i as f64;
        vk = vk + uk;
        lterm = term;
        term = vk * tk;
        sum += term;
        if ((term / sum).abs() < errtol) && (term <= lterm) { break; }
        i += 1;
    }
    if (i as u64) >= MAX_SERIES { return Err(BoostError::Evaluation); }
    Ok(sum)
}

fn ncx2_p(y: f64, n: f64, lambda: f64, init_sum: f64) -> R {
    if y == 0.0 { return Ok(0.0); }
    let errtol = EPS;
    let mut errorf = 0.0f64;
    let mut errorb = 0.0f64;
    let x = y / 2.0;
    let del = lambda / 2.0;
    let k = llround(del)?;
    let a = n / 2.0 + k as f64;
    let mut gamkf = gamma_p(a, x)?;
    if lambda == 0.0 { return Ok(gamkf); }
    let mut gamkb = gamkf;
    let mut poiskf = gamma_p_derivative((k + 1) as f64, del)?;
    let mut poiskb = poiskf;
    let mut xtermf = gamma_p_derivative(a, x)?;
    let mut xtermb = xtermf * x / a;
    let mut sum = init_sum + poiskf * gamkf;
    if sum == 0.0 { return Ok(sum); }
    let mut i: i32 = 1;
    while (i as i64) <= k {
        xtermb *= (a - i as f64 + 1.0) / x;
        gamkb += xtermb;
        poiskb = poiskb * (k - i as i64 + 1) as f64 / del;
        errorf = errorb;
        errorb = gamkb * poiskb;
        sum += errorb;
        if ((errorb / sum).abs() < errtol) && (errorb <= errorf) { break; }
        i += 1;
    }
    i = 1;
    loop {
        xtermf = xtermf * x / (a + i as f64 - 1.0);
        gamkf = gamkf - xtermf;
        poiskf = poiskf * del / (k + i as i64) as f64;
        errorf = poiskf * gamkf;
        sum += errorf;
        i += 1;
        if !(((errorf / sum).abs() > errtol) && ((i as u64) < MAX_SERIES)) { break; }
    }
    if (i as u64) >= MAX_SERIES { return Err(BoostError::Evaluation); }
    Ok(sum)
}

/// `detail::non_central_chi_squared_cdf(x, k, l, invert = false)` for `l != 0`.
fn ncx2_cdf_boost(x: f64, k: f64, l: f64) -> R {
    let mut invert = false;
    let mut result: f64;
    if l == 0.0 {
        return Err(BoostError::Unported); // chi_squared cdf: not reached through scipy's chndtr wrapper with l != 0
    } else if x > k + l {
        result = ncx2_q(x, k, l, if invert { 0.0 } else { -1.0 })?;
        invert = !invert;
    } else if l < 200.0 {
        result = ncx2_p_ding(x, k, l, if invert { -1.0 } else { 0.0 })?;
    } else {
        result = ncx2_p(x, k, l, if invert { -1.0 } else { 0.0 })?;
    }
    if invert { result = -result; }
    // checked_narrowing_cast<double>: overflow check only
    if result.abs() > f64::MAX { return Err(BoostError::Overflow); }
    Ok(result)
}

/// `scipy.special.chndtr(x, df, nc)` (`ncx2_cdf_wrap<double>`). `Err(Unported)` outside the integer-`a` scope.
pub fn chndtr(x: f64, k: f64, l: f64) -> R {
    if x.is_nan() || k.is_nan() || l.is_nan() { return Ok(f64::NAN); }
    if k < 0.0 || x < 0.0 || l < 0.0 { return Ok(f64::NAN); }
    if l == 0.0 && (k == 0.0 || x.is_infinite()) { return Ok(1.0); }
    if l == 0.0 && k.is_infinite() { return Ok(0.0); }
    if k == 0.0 || (!l.is_infinite() && k.is_infinite()) { return Ok(f64::NAN); }
    if l.is_infinite() { return Ok(if x.is_infinite() { f64::NAN } else { 0.0 }); }
    if x.is_infinite() && !k.is_infinite() { return Ok(1.0); }
    if !(k / 2.0 >= 1.0 && (k / 2.0).floor() == k / 2.0) { return Err(BoostError::Unported); }
    let y = match ncx2_cdf_boost(x, k, l) {
        Ok(v) => v,
        Err(BoostError::Unported) => return Err(BoostError::Unported),
        Err(_) => f64::NAN,
    };
    if y < 0.0 || y > 1.0 { return Ok(f64::NAN); }
    Ok(y)
}

const LANCZOS_EXPG_NUM: [f64; 13] = [
    f64::from_bits(0x418b2298cf4eca2e) /* 56906521.913471565 */,
    f64::from_bits(0x4198bf15ec772306) /* 103794043.11634454 */,
    f64::from_bits(0x4194972fed270dce) /* 86363131.2881386 */,
    f64::from_bits(0x4184aa644a98efce) /* 43338889.32467614 */,
    f64::from_bits(0x416bdba142ce50ea) /* 14605578.087685067 */,
    f64::from_bits(0x414a903813d667e3) /* 3481712.154980646 */,
    f64::from_bits(0x41225e073bfd7560) /* 601859.6171681099 */,
    f64::from_bits(0x40f28df4b04add10) /* 75999.29304014542 */,
    f64::from_bits(0x40bb2bffe5f3508a) /* 6955.999602515376 */,
    f64::from_bits(0x407c1f1ce7b3dd77) /* 449.9445569063168 */,
    f64::from_bits(0x40338519fe638382) /* 19.519927882476175 */,
    f64::from_bits(0x3fe0509f77f7c44b) /* 0.5098416655656676 */,
    f64::from_bits(0x3f78d44d6a172145) /* 0.006061842346248907 */,
];

const LANCZOS_EXPG_DEN: [f64; 13] = [
    f64::from_bits(0x0000000000000000) /* 0.0 */,
    f64::from_bits(0x418308a800000000) /* 39916800.0 */,
    f64::from_bits(0x419cbd6980000000) /* 120543840.0 */,
    f64::from_bits(0x41a1fda6b0000000) /* 150917976.0 */,
    f64::from_bits(0x4199187170000000) /* 105258076.0 */,
    f64::from_bits(0x4185eeb690000000) /* 45995730.0 */,
    f64::from_bits(0x41697171e0000000) /* 13339535.0 */,
    f64::from_bits(0x41441f7b00000000) /* 2637558.0 */,
    f64::from_bits(0x4115d0bc00000000) /* 357423.0 */,
    f64::from_bits(0x40dfe78000000000) /* 32670.0 */,
    f64::from_bits(0x409e140000000000) /* 1925.0 */,
    f64::from_bits(0x4050800000000000) /* 66.0 */,
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
];

const TEMME_C0: [f64; 15] = [
    f64::from_bits(0xbfd5555555555555) /* -0.3333333333333333 */,
    f64::from_bits(0x3fb5555555555555) /* 0.08333333333333333 */,
    f64::from_bits(0xbf8e573ac901e574) /* -0.014814814814814815 */,
    f64::from_bits(0x3f52f684bda12f68) /* 0.0011574074074074073 */,
    f64::from_bits(0x3f371de3a556c734) /* 0.0003527336860670194 */,
    f64::from_bits(0xbf276e06fec7273b) /* -0.0001787551440329218 */,
    f64::from_bits(0x3f048c5892f7cd83) /* 3.919263178522438e-05 */,
    f64::from_bits(0xbec255370652afc2) /* -2.1854485106799924e-06 */,
    f64::from_bits(0xbebf1b22f594c6b5) /* -1.85406221071516e-06 */,
    f64::from_bits(0x3eabd6d21e4b4109) /* 8.296711340953087e-07 */,
    f64::from_bits(0xbe87b5f9a2d0465c) /* -1.7665952736826078e-07 */,
    f64::from_bits(0x3e3ccf5ceb7f0d9f) /* 6.707853543401498e-09 */,
    f64::from_bits(0x3e46097d55c37c1c) /* 1.0261809784240309e-08 */,
    f64::from_bits(0xbe32d2197c7a2faa) /* -4.382036018453353e-09 */,
    f64::from_bits(0x3e0f6e66d24d5c8a) /* 9.14769958223679e-10 */,
];

const TEMME_C1: [f64; 13] = [
    f64::from_bits(0xbf5e573ac901e574) /* -0.001851851851851852 */,
    f64::from_bits(0xbf6c71c71c71c71c) /* -0.003472222222222222 */,
    f64::from_bits(0x3f65ac056b015ac0) /* 0.0026455026455026454 */,
    f64::from_bits(0xbf50394f6f09e723) /* -0.0009902263374485596 */,
    f64::from_bits(0x3f2af83440e53dbc) /* 0.00020576131687242798 */,
    f64::from_bits(0xbe9af83440e53dbc) /* -4.018775720164609e-07 */,
    f64::from_bits(0xbef2fa4ae89e5af0) /* -1.8098550334489977e-05 */,
    f64::from_bits(0x3ee00a9cabd6b83e) /* 7.64916091608111e-06 */,
    f64::from_bits(0xbebb0bdfcc629cba) /* -1.6120900894563446e-06 */,
    f64::from_bits(0x3e33f59230a8357c) /* 4.647127802807434e-09 */,
    f64::from_bits(0x3e8280f2cde3f847) /* 1.378633446915721e-07 */,
    f64::from_bits(0xbe6ee23d0cba8aee) /* -5.752545603517705e-08 */,
    f64::from_bits(0x3e49aa7a30de114c) /* 1.1951628599778148e-08 */,
];

const TEMME_C2: [f64; 11] = [
    f64::from_bits(0x3f70ee643b990ee6) /* 0.004133597883597883 */,
    f64::from_bits(0xbf65f7268edab4c8) /* -0.0026813271604938273 */,
    f64::from_bits(0x3f4948b0fcd6e9e0) /* 0.0007716049382716049 */,
    f64::from_bits(0x3ec0db20a88f4696) /* 2.0093878600823047e-06 */,
    f64::from_bits(0xbf1c253efaa1a933) /* -0.00010736653226365161 */,
    f64::from_bits(0x3f0bbf43daf4fe53) /* 5.2923448829120125e-05 */,
    f64::from_bits(0xbeeac2d05890f2c3) /* -1.2760635188618728e-05 */,
    f64::from_bits(0x3e626154ae39151d) /* 3.423578734096138e-08 */,
    f64::from_bits(0x3eb7058929663936) /* 1.3721957309062932e-06 */,
    f64::from_bits(0xbea522cb05171911) /* -6.298992138380055e-07 */,
    f64::from_bits(0x3e832ac81c15d3d7) /* 1.4280614206064242e-07 */,
];

const TEMME_C3: [f64; 9] = [
    f64::from_bits(0x3f4547d93b34e2b6) /* 0.0006494341563786008 */,
    f64::from_bits(0x3f2e13ce465fa859) /* 0.00022947209362139917 */,
    f64::from_bits(0xbf3ebfb188b7ca00) /* -0.0004691894943952557 */,
    f64::from_bits(0x3f318b9b5bf2d984) /* 0.00026772063206283885 */,
    f64::from_bits(0xbf13d2a3a29b5d9d) /* -7.561801671883977e-05 */,
    f64::from_bits(0xbe90152a1871f27a) /* -2.396505113867297e-07 */,
    f64::from_bits(0x3ee73df462204ef4) /* 1.1082654115347302e-05 */,
    f64::from_bits(0xbed7cd6f27b3f020) /* -5.6749528269915965e-06 */,
    f64::from_bits(0x3eb7e0201539310e) /* 1.4230900732435883e-06 */,
];

const TEMME_C4: [f64; 7] = [
    f64::from_bits(0xbf4c3e0b02da7bf9) /* -0.0008618882909167117 */,
    f64::from_bits(0x3f49b0ff6874f2c4) /* 0.0007840392217200666 */,
    f64::from_bits(0xbf33999a85a4237a) /* -0.0002990724803031902 */,
    f64::from_bits(0xbeb88f2ae1def9d0) /* -1.4638452578843418e-06 */,
    f64::from_bits(0x3f116908b48ce058) /* 6.641498215465122e-05 */,
    f64::from_bits(0xbf04ce3fd902bcad) /* -3.968365047179435e-05 */,
    f64::from_bits(0x3ee7db4c02846e81) /* 1.1375726970678419e-05 */,
];

const TEMME_C5: [f64; 9] = [
    f64::from_bits(0xbf36128ac5a4fa71) /* -0.00033679855336635813 */,
    f64::from_bits(0xbf1247604839c039) /* -6.972813758365858e-05 */,
    f64::from_bits(0x3f322be87360ef1f) /* 0.0002772753244959392 */,
    f64::from_bits(0xbf2a2042c5148e27) /* -0.00019932570516188847 */,
    f64::from_bits(0x3f11d1e9cb24760b) /* 6.797780477937208e-05 */,
    f64::from_bits(0x3e830bdcf208080e) /* 1.419062920643967e-07 */,
    f64::from_bits(0xbeec823fc1b3cc36) /* -1.3594048189768693e-05 */,
    f64::from_bits(0x3ee0d0e229150428) /* 8.018470256334202e-06 */,
    f64::from_bits(0xbec338eb19652fd9) /* -2.291481176508095e-06 */,
];

const TEMME_C6: [f64; 7] = [
    f64::from_bits(0x3f4168ef1b0931c8) /* 0.0005313079364639922 */,
    f64::from_bits(0xbf436773bdb97b48) /* -0.0005921664373536939 */,
    f64::from_bits(0x3f31c0950d3ecb9d) /* 0.0002708782096718045 */,
    f64::from_bits(0x3eaa8411da6cab49) /* 7.902353232660328e-07 */,
    f64::from_bits(0xbf15600945495b37) /* -8.153969367561969e-05 */,
    f64::from_bits(0x3f0d6bdf83130dc1) /* 5.61168275310625e-05 */,
    f64::from_bits(0xbef3382f4cf48618) /* -1.8329116582843375e-05 */,
];

const TEMME_C7: [f64; 5] = [
    f64::from_bits(0x3f3691879c01efb4) /* 0.00034436760689237765 */,
    f64::from_bits(0x3f0b1d75d3346711) /* 5.171790908260592e-05 */,
    f64::from_bits(0xbf35f3385098cebf) /* -0.00033493161081142234 */,
    f64::from_bits(0x3f326eeb5ece1d9f) /* 0.0002812695154763237 */,
    f64::from_bits(0xbf1cc642787368ce) /* -0.00010976582244684731 */,
];

const TEMME_C8: [f64; 3] = [
    f64::from_bits(0xbf45629b3187b744) /* -0.0006526239185953094 */,
    f64::from_bits(0x3f4b8239c670e690) /* 0.0008394987206720873 */,
    f64::from_bits(0xbf3cb967b4446107) /* -0.000438297098541721 */,
];

const ERF_SMALL_P: [f64; 5] = [
    f64::from_bits(0x3fb55bb50429b6d0) /* 0.08343058921465318 */,
    f64::from_bits(0xbfd5a47f6049a01e) /* -0.3381651344593609 */,
    f64::from_bits(0xbfaa1c8cf1be61e7) /* -0.050999073514677744 */,
    f64::from_bits(0xbf7fa6f563ab4349) /* -0.007727583458021333 */,
    f64::from_bits(0xbf35275a10372cd4) /* -0.0003227801209646057 */,
];

const ERF_SMALL_Q: [f64; 5] = [
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x3fdd1ec93c6014b3) /* 0.455004033050794 */,
    f64::from_bits(0x3fb667dbdc6ee008) /* 0.08752226001422525 */,
    f64::from_bits(0x3f819563bb281b53) /* 0.008585719250744061 */,
    f64::from_bits(0x3f384eabadac6fe0) /* 0.000370900071787748 */,
];

const ERFC_1_5_P: [f64; 6] = [
    f64::from_bits(0xbfb91c770d9d3c38) /* -0.09809059221628125 */,
    f64::from_bits(0x3fc6cc761c5cdfd0) /* 0.17811466584112035 */,
    f64::from_bits(0x3fc872cf216e5f4b) /* 0.19100369579677542 */,
    f64::from_bits(0x3fb6c17f596974e1) /* 0.08889003689678844 */,
    f64::from_bits(0x3f93f917b098b969) /* 0.01950490012512188 */,
    f64::from_bits(0x3f5d8f8dba7bf515) /* 0.0018042453829701423 */,
];

const ERFC_1_5_Q: [f64; 7] = [
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x3ffd8fbb46b1d05e) /* 1.8475907098300222 */,
    f64::from_bits(0x3ff6d20b0730d505) /* 1.4262800484551132 */,
    f64::from_bits(0x3fe27f68988b9f55) /* 0.5780528048899024 */,
    f64::from_bits(0x3fbfb4b28dd2f601) /* 0.12385097467900864 */,
    f64::from_bits(0x3f8738a6d80ccf03) /* 0.011338523357700142 */,
    f64::from_bits(0x3ecc5000f148a68e) /* 3.3751147248309467e-06 */,
];

const ERFC_2_5_P: [f64; 6] = [
    f64::from_bits(0xbf98ef3808bfbe3a) /* -0.024350047620769845 */,
    f64::from_bits(0x3fa3ca7645df54c9) /* 0.03865403750357072 */,
    f64::from_bits(0x3fa680608a766075) /* 0.04394818964209516 */,
    f64::from_bits(0x3f91fd54bd6a6244) /* 0.017567943631180208 */,
    f64::from_bits(0x3f6a89fbecd94db8) /* 0.0032396240629084215 */,
    f64::from_bits(0x3f2ee97293c42ffb) /* 0.00023583911559688073 */,
];

const ERFC_2_5_Q: [f64; 6] = [
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x3ff8a37ddbaa96d0) /* 1.5399149494855244 */,
    f64::from_bits(0x3fef6fd9e749acf5) /* 0.9824037091579202 */,
    f64::from_bits(0x3fd4d8cee8caf21a) /* 0.3257329247824444 */,
    f64::from_bits(0x3facdf6fb1d81fe3) /* 0.05639218374204782 */,
    f64::from_bits(0x3f70cf09d7005348) /* 0.004103697239789046 */,
];

const ERFC_4_5_P: [f64; 6] = [
    f64::from_bits(0x3f683066cd0bf15a) /* 0.0029527671653097167 */,
    f64::from_bits(0x3f8c22e68cf6b2c5) /* 0.013738442589635533 */,
    f64::from_bits(0x3f813840e0e2140c) /* 0.008408076155555853 */,
    f64::from_bits(0x3f616f46da1af76b) /* 0.0021282562091461863 */,
    f64::from_bits(0x3f3066d54ccd32a6) /* 0.00025026996154479465 */,
    f64::from_bits(0x3ee7be0b780f7e4f) /* 1.1321240664884757e-05 */,
];

const ERFC_4_5_Q: [f64; 6] = [
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x3ff0acc2fcb1378b) /* 1.0421781416693843 */,
    f64::from_bits(0x3fdc538522309af5) /* 0.4425976594815631 */,
    f64::from_bits(0x3fb88993f34aac72) /* 0.09584927263010615 */,
    f64::from_bits(0x3f85b48e7dd47e9b) /* 0.010598290648487654 */,
    f64::from_bits(0x3f3f6b2fb953735b) /* 0.00047941126952171447 */,
];

const ERFC_LARGE_P: [f64; 7] = [
    f64::from_bits(0x3f79b9a82141fdac) /* 0.006280571706269649 */,
    f64::from_bits(0x3f91f5bd4085c48d) /* 0.01753898340524933 */,
    f64::from_bits(0xbfcb383063c1348d) /* -0.21265225287280423 */,
    f64::from_bits(0xbfe601c882adf2bf) /* -0.68771768115365 */,
    f64::from_bits(0xc0046a330b7811e1) /* -2.5518551727311523 */,
    f64::from_bits(0xc009d17fc9bea3fb) /* -3.2272945176414374 */,
    f64::from_bits(0xc0068a52784ed044) /* -2.817540111451338 */,
];

const ERFC_LARGE_Q: [f64; 7] = [
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x40065732e0a14960) /* 2.792577509805753 */,
    f64::from_bits(0x40261d0ae6a5ca5e) /* 11.056723792780016 */,
    f64::from_bits(0x402fdc7da2dc1122) /* 15.930646027911795 */,
    f64::from_bits(0x4036efce09ed8250) /* 22.93673765228806 */,
    f64::from_bits(0x402b0349176f08c7) /* 13.506417019180288 */,
    f64::from_bits(0x4015efb5c445a48f) /* 5.484091822386417 */,
];

const ERF_C: f64 = f64::from_bits(0x3f6baea08536da23);

const FACTORIALS: [f64; 171] = [
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x3ff0000000000000) /* 1.0 */,
    f64::from_bits(0x4000000000000000) /* 2.0 */,
    f64::from_bits(0x4018000000000000) /* 6.0 */,
    f64::from_bits(0x4038000000000000) /* 24.0 */,
    f64::from_bits(0x405e000000000000) /* 120.0 */,
    f64::from_bits(0x4086800000000000) /* 720.0 */,
    f64::from_bits(0x40b3b00000000000) /* 5040.0 */,
    f64::from_bits(0x40e3b00000000000) /* 40320.0 */,
    f64::from_bits(0x4116260000000000) /* 362880.0 */,
    f64::from_bits(0x414baf8000000000) /* 3628800.0 */,
    f64::from_bits(0x418308a800000000) /* 39916800.0 */,
    f64::from_bits(0x41bc8cfc00000000) /* 479001600.0 */,
    f64::from_bits(0x41f7328cc0000000) /* 6227020800.0 */,
    f64::from_bits(0x42344c3b28000000) /* 87178291200.0 */,
    f64::from_bits(0x4273077775800000) /* 1307674368000.0 */,
    f64::from_bits(0x42b3077775800000) /* 20922789888000.0 */,
    f64::from_bits(0x42f437eeecd80000) /* 355687428096000.0 */,
    f64::from_bits(0x4336beecca730000) /* 6402373705728000.0 */,
    f64::from_bits(0x437b02b930689000) /* 1.21645100408832e+17 */,
    f64::from_bits(0x43c0e1b3be415a00) /* 2.43290200817664e+18 */,
    f64::from_bits(0x4406283be9b5c620) /* 5.109094217170944e+19 */,
    f64::from_bits(0x444e77526159f06c) /* 1.1240007277776077e+21 */,
    f64::from_bits(0x4495e5c335f8a4ce) /* 2.585201673888498e+22 */,
    f64::from_bits(0x44e06c52687a7b9a) /* 6.204484017332394e+23 */,
    f64::from_bits(0x4529a940c33f6121) /* 1.5511210043330986e+25 */,
    f64::from_bits(0x4574d9849ea37eeb) /* 4.0329146112660565e+26 */,
    f64::from_bits(0x45c19787e5d9f316) /* 1.0888869450418352e+28 */,
    f64::from_bits(0x460ec92dd23d6967) /* 3.0488834461171387e+29 */,
    f64::from_bits(0x465be6518687a785) /* 8.841761993739702e+30 */,
    f64::from_bits(0x46aa27ec6e1f2d0d) /* 2.6525285981219107e+32 */,
    f64::from_bits(0x46f956ad0aae33a4) /* 8.222838654177922e+33 */,
    f64::from_bits(0x474956ad0aae33a4) /* 2.631308369336935e+35 */,
    f64::from_bits(0x479a21627303a541) /* 8.683317618811886e+36 */,
    f64::from_bits(0x47ebc3789a33df96) /* 2.9523279903960416e+38 */,
    f64::from_bits(0x483e5dcbe8a8bc8c) /* 1.0333147966386145e+40 */,
    f64::from_bits(0x489114c2b2deea0f) /* 3.7199332678990125e+41 */,
    f64::from_bits(0x48e3c0011ed1bea1) /* 1.3763753091226346e+43 */,
    f64::from_bits(0x493774015499125f) /* 5.230226174666011e+44 */,
    f64::from_bits(0x498c95619f1a8e64) /* 2.0397882081197444e+46 */,
    f64::from_bits(0x49e1dd5d037098fe) /* 8.159152832478977e+47 */,
    f64::from_bits(0x4a36e39f2c684406) /* 3.345252661316381e+49 */,
    f64::from_bits(0x4a8e0ac0ea48d948) /* 1.40500611775288e+51 */,
    f64::from_bits(0x4ae42f399d68f1fc) /* 6.041526306337383e+52 */,
    f64::from_bits(0x4b3bc0ef38704cbb) /* 2.658271574788449e+54 */,
    f64::from_bits(0x4b9383a833aef5f3) /* 1.1962222086548019e+56 */,
    f64::from_bits(0x4bec0d41ca4b818e) /* 5.502622159812089e+57 */,
    f64::from_bits(0x4c4499bc508f7324) /* 2.5862324151116818e+59 */,
    f64::from_bits(0x4c9ee69a78d72cb6) /* 1.2413915592536073e+61 */,
    f64::from_bits(0x4cf7a88e4484be3b) /* 6.082818640342675e+62 */,
    f64::from_bits(0x4d527baf2587b49e) /* 3.0414093201713376e+64 */,
    f64::from_bits(0x4dad751f23d047dc) /* 1.5511187532873822e+66 */,
    f64::from_bits(0x4e07ef294d193a63) /* 8.065817517094388e+67 */,
    f64::from_bits(0x4e63d20e33d8e45a) /* 4.2748832840600255e+69 */,
    f64::from_bits(0x4ec0b93bfbbf00ac) /* 2.308436973392414e+71 */,
    f64::from_bits(0x4f1cbe5f18b04928) /* 1.2696403353658276e+73 */,
    f64::from_bits(0x4f792693359a4003) /* 7.109985878048635e+74 */,
    f64::from_bits(0x4fd6665b1bbd6102) /* 4.0526919504877214e+76 */,
    f64::from_bits(0x50344cc291239fea) /* 2.3505613312828785e+78 */,
    f64::from_bits(0x5092b6c35dccd76c) /* 1.3868311854568984e+80 */,
    f64::from_bits(0x50f18b5727f009f5) /* 8.32098711274139e+81 */,
    f64::from_bits(0x5150b8cf1210c97e) /* 5.075802138772248e+83 */,
    f64::from_bits(0x51b0330899804332) /* 3.146997326038794e+85 */,
    f64::from_bits(0x520fe478ee34844a) /* 1.98260831540444e+87 */,
    f64::from_bits(0x526fe478ee34844a) /* 1.2688693218588417e+89 */,
    f64::from_bits(0x52d0320568f6ab2e) /* 8.247650592082472e+90 */,
    f64::from_bits(0x5330b395943e6087) /* 5.443449390774431e+92 */,
    f64::from_bits(0x53917c0097314d0d) /* 3.647111091818868e+94 */,
    f64::from_bits(0x53f293c0a0a461de) /* 2.4800355424368305e+96 */,
    f64::from_bits(0x5454074bad313983) /* 1.711224524281413e+98 */,
    f64::from_bits(0x54b5e7fac56dd6e8) /* 1.1978571669969892e+100 */,
    f64::from_bits(0x55184d5a3305da69) /* 8.504785885678623e+101 */,
    f64::from_bits(0x557b5705796695b6) /* 6.1234458376886085e+103 */,
    f64::from_bits(0x55df2f423e7902c4) /* 4.4701154615126844e+105 */,
    f64::from_bits(0x564207524c1df599) /* 3.307885441519386e+107 */,
    f64::from_bits(0x56a5209471331bd0) /* 2.48091408113954e+109 */,
    f64::from_bits(0x570916b0466cb107) /* 1.8854947016660504e+111 */,
    f64::from_bits(0x576e2f4c14bac4fc) /* 1.4518309202828587e+113 */,
    f64::from_bits(0x57d264d25ca1d009) /* 1.1324281178206297e+115 */,
    f64::from_bits(0x5836b473aa57bccc) /* 8.946182130782976e+116 */,
    f64::from_bits(0x589c619094edabff) /* 7.156945704626381e+118 */,
    f64::from_bits(0x5901f5bd7e3e66d7) /* 5.797126020747368e+120 */,
    f64::from_bits(0x596702dac9bff3c4) /* 4.753643337012842e+122 */,
    f64::from_bits(0x59cdd7b3bda4f022) /* 3.945523969720659e+124 */,
    f64::from_bits(0x5a33958df4743d96) /* 3.314240134565353e+126 */,
    f64::from_bits(0x5a9a02a088aa61cb) /* 2.81710411438055e+128 */,
    f64::from_bits(0x5b0179c3dbd279b5) /* 2.4227095383672734e+130 */,
    f64::from_bits(0x5b67c1863ed21d72) /* 2.107757298379528e+132 */,
    f64::from_bits(0x5bd0550c4b30743e) /* 1.8548264225739844e+134 */,
    f64::from_bits(0x5c36b645188f61a6) /* 1.650795516090846e+136 */,
    f64::from_bits(0x5c9ff0512a89a152) /* 1.4857159644817615e+138 */,
    f64::from_bits(0x5d06b4d9b43dd8b0) /* 1.352001527678403e+140 */,
    f64::from_bits(0x5d7051fc798c73bf) /* 1.2438414054641308e+142 */,
    f64::from_bits(0x5dd7b722e0a01831) /* 1.1567725070816416e+144 */,
    f64::from_bits(0x5e416a7d9cf591c4) /* 1.087366156656743e+146 */,
    f64::from_bits(0x5ea9da1274fc845f) /* 1.032997848823906e+148 */,
    f64::from_bits(0x5f13638dd7bd6347) /* 9.916779348709496e+149 */,
    f64::from_bits(0x5f7d62e2fafb0a78) /* 9.619275968248212e+151 */,
    f64::from_bits(0x5fe67fb5c8283404) /* 9.426890448883248e+153 */,
    f64::from_bits(0x605166c698cf183b) /* 9.332621544394415e+155 */,
    f64::from_bits(0x60bb30964ec395dc) /* 9.332621544394415e+157 */,
    f64::from_bits(0x612574569a265440) /* 9.42594775983836e+159 */,
    f64::from_bits(0x619118b502d68b23) /* 9.614466715035127e+161 */,
    f64::from_bits(0x61fb83c3509147ec) /* 9.90290071648618e+163 */,
    f64::from_bits(0x62665b0eb1760a70) /* 1.0299016745145628e+166 */,
    f64::from_bits(0x62d256b20d92d490) /* 1.081396758240291e+168 */,
    f64::from_bits(0x633e5f96e67b300e) /* 1.1462805637347084e+170 */,
    f64::from_bits(0x63a963e824aafa2c) /* 1.226520203196138e+172 */,
    f64::from_bits(0x64156c4bdef04315) /* 1.324641819451829e+174 */,
    f64::from_bits(0x64823e389bd89920) /* 1.4438595832024937e+176 */,
    f64::from_bits(0x64ef5af14bdc472f) /* 1.588245541522743e+178 */,
    f64::from_bits(0x655b30dd3fc905ba) /* 1.7629525510902446e+180 */,
    f64::from_bits(0x65c7cac197cfe503) /* 1.974506857221074e+182 */,
    f64::from_bits(0x663500fee805882d) /* 2.2311927486598138e+184 */,
    f64::from_bits(0x66a2b4e306a4ed48) /* 2.5435597334721877e+186 */,
    f64::from_bits(0x6710ce83f7f82d2f) /* 2.925093693493016e+188 */,
    f64::from_bits(0x677e764f3171d1e4) /* 3.393108684451898e+190 */,
    f64::from_bits(0x67ebd824633209db) /* 3.969937160808721e+192 */,
    f64::from_bits(0x6859ab418b722116) /* 4.684525849754291e+194 */,
    f64::from_bits(0x68c7dd36efa41ac2) /* 5.574585761207606e+196 */,
    f64::from_bits(0x69365f6380a9d916) /* 6.689502913449127e+198 */,
    f64::from_bits(0x69a5262c0fa08f37) /* 8.094298525273444e+200 */,
    f64::from_bits(0x6a142861fee50880) /* 9.875044200833601e+202 */,
    f64::from_bits(0x6a835ece2af0162b) /* 1.214630436702533e+205 */,
    f64::from_bits(0x6af2c3d7b998957a) /* 1.506141741511141e+207 */,
    f64::from_bits(0x6b625340ab3f01f9) /* 1.882677176888926e+209 */,
    f64::from_bits(0x6bd209f3a89205f1) /* 2.372173242880047e+211 */,
    f64::from_bits(0x6c41e5dfc140e1e5) /* 3.0126600184576594e+213 */,
    f64::from_bits(0x6cb1e5dfc140e1e5) /* 3.856204823625804e+215 */,
    f64::from_bits(0x6d2209ab80c363a9) /* 4.974504222477287e+217 */,
    f64::from_bits(0x6d9251d22ec67138) /* 6.466855489220474e+219 */,
    f64::from_bits(0x6e02bfbd1bdf17df) /* 8.47158069087882e+221 */,
    f64::from_bits(0x6e7355bb04be109e) /* 1.1182486511960043e+224 */,
    f64::from_bits(0x6ee4171452ed7d44) /* 1.4872707060906857e+226 */,
    f64::from_bits(0x6f55082946d09f23) /* 1.9929427461615188e+228 */,
    f64::from_bits(0x6fc62e9b88b007d7) /* 2.6904727073180504e+230 */,
    f64::from_bits(0x70379185413b0855) /* 3.659042881952549e+232 */,
    f64::from_bits(0x70a939c09fd12eeb) /* 5.012888748274992e+234 */,
    f64::from_bits(0x711b3243ac4d8695) /* 6.917786472619489e+236 */,
    f64::from_bits(0x718d88957d1c3026) /* 9.615723196941089e+238 */,
    f64::from_bits(0x720026b1c06b6a55) /* 1.3462012475717526e+241 */,
    f64::from_bits(0x7271ca9fcdf65321) /* 1.898143759076171e+243 */,
    f64::from_bits(0x72e3bcc9487d4439) /* 2.695364137888163e+245 */,
    f64::from_bits(0x73560ce8defbf238) /* 3.854370717180073e+247 */,
    f64::from_bits(0x73c8ce85fadb707e) /* 5.5502938327393044e+249 */,
    f64::from_bits(0x743c19f3c62c956f) /* 8.047926057471992e+251 */,
    f64::from_bits(0x74b006cd07056d39) /* 1.1749972043909107e+254 */,
    f64::from_bits(0x752267cf76103b70) /* 1.727245890454639e+256 */,
    f64::from_bits(0x75954807e082c4b9) /* 2.5563239178728654e+258 */,
    f64::from_bits(0x7608c5d92b583900) /* 3.80892263763057e+260 */,
    f64::from_bits(0x767d07da7ecb62cc) /* 5.713383956445855e+262 */,
    f64::from_bits(0x76f11fa1e0c9f746) /* 8.62720977423324e+264 */,
    f64::from_bits(0x776455903aefd5a3) /* 1.3113358856834524e+267 */,
    f64::from_bits(0x77d84e466672ad5d) /* 2.0063439050956823e+269 */,
    f64::from_bits(0x784d3e2cb341f894) /* 3.0897696138473508e+271 */,
    f64::from_bits(0x78c1b4a51088f182) /* 4.789142901463394e+273 */,
    f64::from_bits(0x793594292c26e656) /* 7.471062926282894e+275 */,
    f64::from_bits(0x79aa77ba8027b686) /* 1.1729568794264145e+278 */,
    f64::from_bits(0x7a2055e51b1882a7) /* 1.853271869493735e+280 */,
    f64::from_bits(0x7a944ab297a8724b) /* 2.9467022724950384e+282 */,
    f64::from_bits(0x7b095d5f3d928ede) /* 4.7147236359920616e+284 */,
    f64::from_bits(0x7b7fe771cb7257b3) /* 7.590705053947219e+286 */,
    f64::from_bits(0x7bf4307602be5b7f) /* 1.2296942187394494e+289 */,
    f64::from_bits(0x7c69b5b6477e6884) /* 2.0044015765453026e+291 */,
    f64::from_bits(0x7ce07868c5ccfaf4) /* 3.287218585534296e+293 */,
    f64::from_bits(0x7d553b370efa3b7f) /* 5.423910666131589e+295 */,
    f64::from_bits(0x7dcb88cb676c8529) /* 9.003691705778438e+297 */,
    f64::from_bits(0x7e41f63cb077cade) /* 1.503616514864999e+300 */,
    f64::from_bits(0x7eb7932fa79d3a43) /* 2.5260757449731984e+302 */,
    f64::from_bits(0x7f2f2054eb4d96ec) /* 4.269068009004705e+304 */,
    f64::from_bits(0x7fa4ab7864418639) /* 7.257415615307999e+306 */,
];

const LGAMMA_GT2_P: [f64; 7] = [f64::from_bits(0xbf9277ea84a79660), f64::from_bits(0x3f99bacce980eda2), f64::from_bits(0x3fa94c4f0f5dda93), f64::from_bits(0x3f91a9c3974c00e0), f64::from_bits(0xbf3100e8919cbf56), f64::from_bits(0xbf41ba51d8f8cad8), f64::from_bits(0xbf01048e1bc83de0)];
const LGAMMA_GT2_Q: [f64; 8] = [f64::from_bits(0x3ff0000000000000), f64::from_bits(0x3fff64796f5eb9d7), f64::from_bits(0x3ff7aee2ba96b052), f64::from_bits(0x3fe153141fe2a50b), f64::from_bits(0x3fb94e42ef0e201c), f64::from_bits(0x3f80d2072f6682b3), f64::from_bits(0x3f2d7b9c08f45155), f64::from_bits(0xbe8dfa57ae9449ae)];
const TEMME_W9: f64 = f64::from_bits(0xbf438dff1cc96982);
