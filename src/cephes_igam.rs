//! `scipy.special.chdtr(df, x)` = xsf (0d0a593f, scipy 1.17.0) `cephes::chdtr` -> `igam(df / 2, x / 2)`, with
//! `igamc`, `igam_fac`, `igam_series`, `igamc_continued_fraction`, `igamc_series`, cephes `lgam` (x > 0),
//! `lanczos_sum_expg_scaled` (`ratevl`), `log1p`, `log1pmx`, `expm1`, translated statement by statement. This is the
//! `nc == 0` route of `scipy.stats.ncx2._cdf` (`chi2._cdf`).
//!
//! Scope: the uniform asymptotic series (`a > 20` near `x`) and `lgam1p` through the Hurwitz zeta Taylor series
//! (`igamc_series` with `a != 1` and `|a| <= 0.5` or `|a - 1| < 0.5`) return `Err(Unported)`.
#![allow(clippy::excessive_precision, clippy::all)]

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unported;
type R = Result<f64, Unported>;

const MAXITER: i32 = 2000;
const MACHEP: f64 = 1.11022302462515654042E-16;
const MAXLOG: f64 = 7.09782712893383996732E2;
const BIG: f64 = 4.503599627370496e15;
const BIGINV: f64 = 2.22044604925031308085e-16;
const LANCZOS_G: f64 = 6.024680040776729583740234375;
const EXPG_NUM: [f64; 13] = [
    0.006061842346248906525783753964555936883222, 0.5098416655656676188125178644804694509993,
    19.51992788247617482847860966235652136208, 449.9445569063168119446858607650988409623,
    6955.999602515376140356310115515198987526, 75999.29304014542649875303443598909137092,
    601859.6171681098786670226533699352302507, 3481712.15498064590882071018964774556468,
    14605578.08768506808414169982791359218571, 43338889.32467613834773723740590533316085,
    86363131.28813859145546927288977868422342, 103794043.1163445451906271053616070238554,
    56906521.91347156388090791033559122686859,
];
const EXPG_DEN: [f64; 13] = [1.0, 66.0, 1925.0, 32670.0, 357423.0, 2637558.0, 13339535.0, 45995730.0, 105258076.0,
                             150917976.0, 120543840.0, 39916800.0, 0.0];
const GAMMA_A: [f64; 5] = [8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
                           -2.77777777730099687205E-3, 8.33333333333331927722E-2];
const GAMMA_B: [f64; 6] = [-1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
                           -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5];
const GAMMA_C: [f64; 6] = [-3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
                           -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6];
const LS2PI: f64 = 0.91893853320467274178;
const MAXLGM: f64 = 2.556348e305;
const UNITY_LP: [f64; 7] = [4.5270000862445199635215E-5, 4.9854102823193375972212E-1, 6.5787325942061044846969E0,
                            2.9911919328553073277375E1, 6.0949667980987787057556E1, 5.7112963590585538103336E1,
                            2.0039553499201281259648E1];
const UNITY_LQ: [f64; 6] = [1.5062909083469192043167E1, 8.3047565967967209469434E1, 2.2176239823732856465394E2,
                            3.0909872225312059774938E2, 2.1642788614495947685003E2, 6.0118660497603843919306E1];
const UNITY_EP: [f64; 3] = [1.2617719307481059087798E-4, 3.0299440770744196129956E-2, 9.9999999999999999991025E-1];
const UNITY_EQ: [f64; 4] = [3.0019850513866445504159E-6, 2.5244834034968410419224E-3, 2.2726554820815502876593E-1,
                            2.0000000000000000000897E0];

/// cephes `polevl(x, coef, N)`.
fn polevl(x: f64, coef: &[f64], n: usize) -> f64 {
    let mut ans = coef[0];
    for c in &coef[1..=n] { ans = ans * x + c; }
    ans
}

/// cephes `p1evl(x, coef, N)` (leading coefficient 1).
fn p1evl(x: f64, coef: &[f64], n: usize) -> f64 {
    let mut ans = x + coef[0];
    for c in &coef[1..n] { ans = ans * x + c; }
    ans
}

/// cephes `ratevl(x, num, M, denom, N)`.
fn ratevl(x: f64, num: &[f64], m: usize, denom: &[f64], n: usize) -> f64 {
    let absx = x.abs();
    let (y, rev) = if absx > 1.0 { (1.0 / x, true) } else { (x, false) };
    let idx = |k: usize, len: usize| if rev { len - k } else { k };
    let mut num_ans = num[idx(0, m)];
    for i in 1..=m { num_ans = num_ans * y + num[idx(i, m)]; }
    let mut den_ans = denom[idx(0, n)];
    for i in 1..=n { den_ans = den_ans * y + denom[idx(i, n)]; }
    if absx > 1.0 { x.powi((m as i32) - (n as i32)) * num_ans / den_ans } else { num_ans / den_ans }
}

fn lanczos_sum_expg_scaled(x: f64) -> f64 { ratevl(x, &EXPG_NUM, 12, &EXPG_DEN, 12) }

/// cephes `log1p`.
fn log1p(x: f64) -> f64 {
    let mut z = 1.0 + x;
    if z < std::f64::consts::FRAC_1_SQRT_2 || z > std::f64::consts::SQRT_2 { return z.ln(); }
    z = x * x;
    z = -0.5 * z + x * (z * polevl(x, &UNITY_LP, 6) / p1evl(x, &UNITY_LQ, 6));
    x + z
}

/// cephes `log1pmx`.
pub fn log1pmx(x: f64) -> f64 {
    if x.abs() < 0.5 {
        let mut xfac = x;
        let mut res = 0.0f64;
        let mut n: u64 = 2;
        while n < 500 {
            xfac *= -x;
            let term = xfac / n as f64;
            res += term;
            if term.abs() < MACHEP * res.abs() { break; }
            n += 1;
        }
        res
    } else {
        log1p(x) - x
    }
}

/// cephes `expm1`.
fn expm1(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { x } else if x > 0.0 { x } else { -1.0 };
    }
    if x < -0.5 || x > 0.5 { return x.exp() - 1.0; }
    let xx = x * x;
    let mut r = x * polevl(xx, &UNITY_EP, 2);
    r = r / (polevl(xx, &UNITY_EQ, 3) - r);
    r + r
}

/// cephes `lgam(x)` for `x > 0` (the reflection branch for `x < -34` is outside the scope).
pub fn lgam(x: f64) -> R {
    if !x.is_finite() { return Ok(x); }
    if x < 0.0 { return Err(Unported); }
    if x < 13.0 {
        let mut z = 1.0f64;
        let mut p = 0.0f64;
        let mut u = x;
        while u >= 3.0 { p -= 1.0; u = x + p; z *= u; }
        while u < 2.0 {
            if u == 0.0 { return Ok(f64::INFINITY); }
            z /= u; p += 1.0; u = x + p;
        }
        if z < 0.0 { z = -z; }
        if u == 2.0 { return Ok(z.ln()); }
        p -= 2.0;
        let x = x + p;
        let p = x * polevl(x, &GAMMA_B, 5) / p1evl(x, &GAMMA_C, 6);
        return Ok(z.ln() + p);
    }
    if x > MAXLGM { return Ok(f64::INFINITY); }
    if x >= 1000.0 {
        let q = (x - 0.5) * x.ln() - x + LS2PI;
        if x > 1.0e8 { return Ok(q); }
        let p = 1.0 / (x * x);
        let p = ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p + 0.0833333333333333333333) / x;
        return Ok(q + p);
    }
    let q = (x - 0.5) * x.ln() - x + LS2PI;
    let p = 1.0 / (x * x);
    Ok(q + polevl(p, &GAMMA_A, 4) / x)
}

fn lgam1p(x: f64) -> R {
    if x.abs() <= 0.5 { return if x == 0.0 { Ok(0.0) } else { Err(Unported) }; }
    if (x - 1.0).abs() < 0.5 { return if x == 1.0 { Ok(x.ln() + 0.0) } else { Err(Unported) }; }
    lgam(x + 1.0)
}

fn igam_fac(a: f64, x: f64) -> R {
    if (a - x).abs() > 0.4 * a.abs() {
        let ax = a * x.ln() - x - lgam(a)?;
        if ax < -MAXLOG { return Ok(0.0); }
        return Ok(ax.exp());
    }
    let fac = a + LANCZOS_G - 0.5;
    let mut res = (fac / std::f64::consts::E).sqrt() / lanczos_sum_expg_scaled(a);
    if a < 200.0 && x < 200.0 {
        res *= (a - x).exp() * (x / fac).powf(a);
    } else {
        let num = x - a - LANCZOS_G + 0.5;
        res *= (a * log1pmx(num / fac) + x * (0.5 - LANCZOS_G) / fac).exp();
    }
    Ok(res)
}

fn igamc_continued_fraction(a: f64, x: f64) -> R {
    let ax = igam_fac(a, x)?;
    if ax == 0.0 { return Ok(0.0); }
    let mut y = 1.0 - a;
    let mut z = x + y + 1.0;
    let mut c = 0.0f64;
    let mut pkm2 = 1.0f64;
    let mut qkm2 = x;
    let mut pkm1 = x + 1.0;
    let mut qkm1 = z * x;
    let mut ans = pkm1 / qkm1;
    for _ in 0..MAXITER {
        c += 1.0;
        y += 1.0;
        z += 2.0;
        let yc = y * c;
        let pk = pkm1 * z - pkm2 * yc;
        let qk = qkm1 * z - qkm2 * yc;
        let t;
        if qk != 0.0 {
            let r = pk / qk;
            t = ((ans - r) / r).abs();
            ans = r;
        } else {
            t = 1.0;
        }
        pkm2 = pkm1; pkm1 = pk; qkm2 = qkm1; qkm1 = qk;
        if pk.abs() > BIG { pkm2 *= BIGINV; pkm1 *= BIGINV; qkm2 *= BIGINV; qkm1 *= BIGINV; }
        if t <= MACHEP { break; }
    }
    Ok(ans * ax)
}

fn igam_series(a: f64, x: f64) -> R {
    let ax = igam_fac(a, x)?;
    if ax == 0.0 { return Ok(0.0); }
    let mut r = a;
    let mut c = 1.0f64;
    let mut ans = 1.0f64;
    for _ in 0..MAXITER {
        r += 1.0;
        c *= x / r;
        ans += c;
        if c <= MACHEP * ans { break; }
    }
    Ok(ans * ax / a)
}

fn igamc_series(a: f64, x: f64) -> R {
    let mut fac = 1.0f64;
    let mut sum = 0.0f64;
    let mut n: i32 = 1;
    while n < MAXITER {
        fac *= -x / n as f64;
        let term = fac / (a + n as f64);
        sum += term;
        if term.abs() <= MACHEP * sum.abs() { break; }
        n += 1;
    }
    let logx = x.ln();
    let term = -expm1(a * logx - lgam1p(a)?);
    Ok(term - (a * logx - lgam(a)?).exp() * sum)
}

fn asymptotic_needed(a: f64, x: f64) -> bool {
    let absxma_a = (x - a).abs() / a;
    (a > 20.0 && a < 200.0 && absxma_a < 0.3) || (a > 200.0 && absxma_a < 4.5 / a.sqrt())
}

/// cephes `igamc(a, x)`.
pub fn igamc(a: f64, x: f64) -> R {
    if a.is_nan() || x.is_nan() { return Ok(f64::NAN); }
    if x < 0.0 || a < 0.0 { return Ok(f64::NAN); }
    if a == 0.0 { return Ok(if x > 0.0 { 0.0 } else { f64::NAN }); }
    if x == 0.0 { return Ok(1.0); }
    if a.is_infinite() { return Ok(if x.is_infinite() { f64::NAN } else { 1.0 }); }
    if x.is_infinite() { return Ok(0.0); }
    if asymptotic_needed(a, x) { return Err(Unported); }
    if x > 1.1 {
        if x < a { Ok(1.0 - igam_series(a, x)?) } else { igamc_continued_fraction(a, x) }
    } else if x <= 0.5 {
        if -0.4 / x.ln() < a { Ok(1.0 - igam_series(a, x)?) } else { igamc_series(a, x) }
    } else if x * 1.1 < a {
        Ok(1.0 - igam_series(a, x)?)
    } else {
        igamc_series(a, x)
    }
}

/// cephes `igam(a, x)`.
pub fn igam(a: f64, x: f64) -> R {
    if a.is_nan() || x.is_nan() { return Ok(f64::NAN); }
    if x < 0.0 || a < 0.0 { return Ok(f64::NAN); }
    if a == 0.0 { return Ok(if x > 0.0 { 1.0 } else { f64::NAN }); }
    if x == 0.0 { return Ok(0.0); }
    if a.is_infinite() { return Ok(if x.is_infinite() { f64::NAN } else { 0.0 }); }
    if x.is_infinite() { return Ok(1.0); }
    if asymptotic_needed(a, x) { return Err(Unported); }
    if x > 1.0 && x > a { return Ok(1.0 - igamc(a, x)?); }
    igam_series(a, x)
}

/// `scipy.special.chdtr(df, x)`.
pub fn chdtr(df: f64, x: f64) -> R {
    if x < 0.0 { return Ok(f64::NAN); }
    igam(df / 2.0, x / 2.0)
}
