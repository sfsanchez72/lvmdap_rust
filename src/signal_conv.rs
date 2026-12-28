//! `np.convolve` and `scipy.signal.convolve` for real float64 1-D arrays, and
//! `pyFIT3D/modelling/stellar.convolve` (LVM-DAP 2.1.6).
//!
//! `np.convolve(a, v, mode)` is NumPy 2.3.5 `correlate(a, v[::-1], mode)`. `PyArray_Correlate` first copies both
//! arrays to C-contiguous (`NPY_ARRAY_DEFAULT`). `_pyarray_correlate` then computes:
//! - the left edge with `DOUBLE_dot` over shrinking windows;
//! - the centre with `small_correlate` (kernels of at most 11 taps: an unrolled sequential `s += d*k` from 0) or
//!   `DOUBLE_dot`;
//! - the right edge with `DOUBLE_dot` again.
//!
//! For contiguous strides, `DOUBLE_dot` is `0. + cblas_ddot(n, ...)`, calling the same OpenBLAS as NumPy.
//!
//! `scipy.signal.convolve(method='auto')` follows scipy 1.17.0:
//! - `choose_conv_method` uses `_fftconv_faster`: `_conv_ops` and the fitted 1-D constants.
//! - The fft branch is `fftconvolve`: `irfft(rfft(in1, n) * rfft(in2, n), n)` with `n = next_fast_len`, sliced to
//!   the full size and then `_centered` for 'same'. If an input has length 1 there are no axes left, so it is the
//!   broadcast product.
//! - The direct branch is `np.convolve` when `_np_conv_ok`; otherwise it would be `_sigtools._correlateND`
//!   (Unsupported).
//! - The NaN/inf RuntimeWarning is reported through the returned flag.

#[link(name = "scipy_openblas64_")]
extern "C" {
    #[link_name = "scipy_cblas_ddot64_"]
    fn ddot(n: i64, x: *const f64, incx: i64, y: *const f64, incy: i64) -> f64;
}

/// `DOUBLE_dot` on contiguous data: `sum = 0.; sum += cblas_ddot(chunk, ...)` (one chunk below 2^30).
fn np_dot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let mut sum = 0.0f64;
    let mut off = 0usize;
    let chunk_max = 1usize << 30;
    while off < n {
        let c = (n - off).min(chunk_max);
        // SAFETY: both slices hold at least off + c values; unit strides.
        sum += unsafe { ddot(c as i64, x[off..].as_ptr(), 1, y[off..].as_ptr(), 1) };
        off += c;
    }
    sum
}

/// `_pyarray_correlate(ap1, ap2, mode)` for contiguous float64 (mode 0 valid, 1 same, 2 full), with the swap when
/// `len(ap1) < len(ap2)` (`inverted`, which `PyArray_Correlate` ignores).
fn pyarray_correlate(a1: &[f64], a2: &[f64], mode: u8) -> Result<Vec<f64>, String> {
    if a1.is_empty() { return Err("ValueError: first array argument cannot be empty".into()); }
    if a2.is_empty() { return Err("ValueError: second array argument cannot be empty".into()); }
    let (ap1, ap2) = if a1.len() < a2.len() { (a2, a1) } else { (a1, a2) };
    let (n1, n2) = (ap1.len(), ap2.len());
    let (mut length, n_left, n_right) = match mode {
        0 => (n1 - n2 + 1, 0usize, 0usize),
        1 => { let l = n2 / 2; (n1, l, n2 - l - 1) }
        _ => (n1 + n2 - 1, n2 - 1, n2 - 1),
    };
    let mut out = Vec::with_capacity(length);
    let mut ip1 = 0usize;
    let mut ip2 = n_left as isize;
    let mut n = n2 - n_left;
    for _ in 0..n_left {
        out.push(np_dot(&ap1[ip1..ip1 + n], &ap2[ip2 as usize..ip2 as usize + n]));
        n += 1;
        ip2 -= 1;
    }
    let ip2u = ip2 as usize;
    let mid = n1 - n2 + 1;
    if n <= 11 {
        // small_correlate(d = ap1 + ip1, nd = mid, k = ap2 + ip2, nk = n)
        for i in 0..mid {
            let mut s = 0.0f64;
            for k in 0..n { s += ap1[ip1 + i + k] * ap2[ip2u + k]; }
            out.push(s);
        }
        ip1 += mid;
    } else {
        for _ in 0..mid {
            out.push(np_dot(&ap1[ip1..ip1 + n], &ap2[ip2u..ip2u + n]));
            ip1 += 1;
        }
    }
    for _ in 0..n_right {
        n -= 1;
        out.push(np_dot(&ap1[ip1..ip1 + n], &ap2[ip2u..ip2u + n]));
        ip1 += 1;
    }
    length = length.min(out.len());
    out.truncate(length);
    Ok(out)
}

/// `np.convolve(a, v, mode)` with mode `'valid'`, `'same'` or `'full'`.
pub fn np_convolve(a: &[f64], v: &[f64], mode: &str) -> Result<Vec<f64>, String> {
    let (a, v) = if v.len() > a.len() { (v, a) } else { (a, v) };
    if a.is_empty() { return Err("ValueError: a cannot be empty".into()); }
    if v.is_empty() { return Err("ValueError: v cannot be empty".into()); }
    let m = match mode { "valid" => 0, "same" => 1, "full" => 2, _ => return Err("Unsupported: np.convolve mode".into()) };
    let rev: Vec<f64> = v.iter().rev().copied().collect();
    pyarray_correlate(a, &rev, m)
}

/// `_fftconv_faster(x, h, mode)` for 1-D shapes.
pub fn fftconv_faster(s1: usize, s2: usize, mode: &str) -> bool {
    let direct_ops: i128 = match mode {
        "full" => (s1 * s2) as i128,
        "valid" => if s2 >= s1 { ((s2 - s1 + 1) * s1) as i128 } else { ((s1 - s2 + 1) * s2) as i128 },
        _ => if s1 < s2 { (s1 * s2) as i128 } else { (s1 * s2) as i128 - ((s2 / 2) * s2.div_ceil(2)) as i128 },
    };
    let nfull = s1 + s2 - 1;
    let fft_ops = ((3 * nfull) as f64) * (nfull as f64).ln();
    let offset = -1e-3;
    let (o_fft, o_direct, o_offset) = match mode {
        "valid" => (1.89095737e-9, 2.1364985e-10, offset),
        "full" => (1.7649070e-9, 2.1414831e-10, offset),
        _ => if s2 <= s1 { (3.2646654e-9, 2.8478277e-10, offset) } else { (3.21635404e-9, 1.1773253e-8, -1e-5) },
    };
    o_fft * fft_ops < o_direct * (direct_ops as f64) + o_offset
}

/// `fftconvolve(in1, in2, mode)` for real 1-D float64.
pub fn fftconvolve(in1: &[f64], in2: &[f64], mode: &str) -> Result<Vec<f64>, String> {
    if in1.is_empty() || in2.is_empty() { return Ok(vec![]); }
    let (mut a, mut b) = (in1, in2);
    // _init_freq_conv_axes: axes of length 1 are dropped before the 'valid' swap test
    if mode == "valid" && a.len() != 1 && b.len() != 1 && a.len() < b.len() { std::mem::swap(&mut a, &mut b); }
    let (s1, s2) = (a.len(), b.len());
    let ret: Vec<f64> = if s1 == 1 || s2 == 1 {
        // no convolution axes: the broadcast product, shape max(s1, s2)
        let n = s1.max(s2);
        (0..n).map(|i| a[if s1 == 1 { 0 } else { i }] * b[if s2 == 1 { 0 } else { i }]).collect()
    } else {
        let shape = s1 + s2 - 1;
        let n = crate::pocketfft::next_fast_len_real(shape);
        let (f1, f2) = (crate::pocketfft::rfft(a, n)?, crate::pocketfft::rfft(b, n)?);
        let prod: Vec<(f64, f64)> = f1.iter().zip(&f2).map(|(&x, &y)| crate::pocketfft::cmul(x, y)).collect();
        let mut r = crate::pocketfft::irfft(&prod, n)?;
        r.truncate(shape);
        r
    };
    let axes_empty = s1 == 1 || s2 == 1;
    Ok(match mode {
        "full" => ret,
        "same" => centered(&ret, s1),
        _ => {
            let want = if axes_empty { ret.len() } else { s1 - s2 + 1 };
            centered(&ret, want)
        }
    })
}

/// `_centered(arr, newshape)` in 1-D.
fn centered(arr: &[f64], newlen: usize) -> Vec<f64> {
    let cur = arr.len() as i64;
    let start = (cur - newlen as i64).div_euclid(2);
    let end = start + newlen as i64;
    let (s, e) = (start.clamp(0, cur) as usize, end.clamp(0, cur) as usize);
    if s >= e { return vec![]; }
    arr[s..e].to_vec()
}

/// `scipy.signal.convolve(in1, in2, mode, method='auto')` for real 1-D float64 -> (output, the NaN/inf
/// RuntimeWarning of the fft branch).
pub fn signal_convolve_auto(in1: &[f64], in2: &[f64], mode: &str) -> Result<(Vec<f64>, bool), String> {
    let (mut volume, mut kernel) = (in1, in2);
    if mode == "valid" {
        let ok1 = volume.len() >= kernel.len();
        let ok2 = kernel.len() >= volume.len();
        if !(ok1 || ok2) { return Err("ValueError: For 'valid' mode, one must be at least as large as the other in every dimension".into()); }
        if !ok1 { std::mem::swap(&mut volume, &mut kernel); }
    }
    if fftconv_faster(volume.len(), kernel.len(), mode) {
        let out = fftconvolve(volume, kernel, mode)?;
        let warn = out.first().is_some_and(|x| !x.is_finite());
        return Ok((out, warn));
    }
    let np_ok = match mode { "full" | "valid" => true, _ => volume.len() >= kernel.len() };
    if !np_ok { return Err("Unsupported: scipy _sigtools._correlateND direct convolution not ported".into()); }
    Ok((np_convolve(volume, kernel, mode)?, false))
}

/// `stellar.convolve(wl, sed, kernel, nx=100)`: `sed` padded by `nx` copies of its end values on each side,
/// convolved ('same', method auto) with `kernel / kernel.sum()`, then unpadded. `kernel=None` returns `sed`.
pub fn stellar_convolve(wl_len: usize, sed: &[f64], kernel: Option<&[f64]>, nx: usize) -> Result<Vec<f64>, String> {
    let Some(kernel) = kernel else { return Ok(sed.to_vec()) };
    let nwl = wl_len + 2 * nx;
    let mut s = vec![0.0f64; nwl];
    if sed.is_empty() { return Err("IndexError: index 0 is out of bounds for axis 0 with size 0".into()); }
    if sed.len() != nwl - 2 * nx {
        return Err(format!("ValueError: could not broadcast input array from shape ({},) into shape ({},)", sed.len(), nwl.saturating_sub(2 * nx)));
    }
    for v in s.iter_mut().take(nx) { *v = sed[0]; }
    s[nx..nwl - nx].copy_from_slice(sed);
    for v in s.iter_mut().skip(nwl - nx) { *v = sed[sed.len() - 1]; }
    let ks = crate::npcompat::np_sum(kernel);
    let k: Vec<f64> = kernel.iter().map(|&x| x / ks).collect();
    let (out, _) = signal_convolve_auto(&s, &k, "same")?;
    Ok(out[nx..nwl - nx].to_vec())
}

/// `analysis/stats.downgrade_resolution(wavelength, spectrum, sigma, verbose)`: `dwl = np.diff(wavelength)[0]`;
/// a scalar sigma convolves once with `gaussian_kernel(sigma/dwl)` (`convolve(mode='same', method='fft')`) unless
/// `2.355*sigma_ < 2` (the input is returned). A per-pixel sigma convolves for each pixel and keeps sample j.
/// The tqdm bar (stderr, verbose) is not reproduced. Returns the spectrum and the count of fft NaN/inf warnings.
pub fn downgrade_resolution(wavelength: &[f64], spectrum: &[f64], sigma: &[f64], scalar: bool) -> Result<(Vec<f64>, usize), String> {
    if wavelength.len() < 2 {
        return Err(format!("IndexError: index 0 is out of bounds for axis 0 with size {}", wavelength.len().saturating_sub(1)));
    }
    let dwl = wavelength[1] - wavelength[0];
    let conv = |sig: f64| -> Result<(Vec<f64>, bool), String> {
        let kernel = crate::analysis_stats::gaussian_kernel(sig, 50);
        let out = fftconvolve(spectrum, &kernel, "same")?;
        let warn = out.first().is_some_and(|x| !x.is_finite());
        Ok((out, warn))
    };
    if scalar {
        let sigma_ = sigma[0] / dwl;
        if 2.355 * sigma_ < 2.0 { return Ok((spectrum.to_vec(), 0)); }
        let (out, w) = conv(sigma_)?;
        return Ok((out, w as usize));
    }
    let mut out = Vec::with_capacity(wavelength.len());
    let mut warns = 0;
    for j in 0..wavelength.len() {
        let sj = *sigma.get(j).ok_or_else(|| format!("IndexError: index {j} is out of bounds for axis 0 with size {}", sigma.len()))? / dwl;
        if 2.355 * sj < 2.0 {
            out.push(*spectrum.get(j).ok_or_else(|| format!("IndexError: index {j} is out of bounds for axis 0 with size {}", spectrum.len()))?);
            continue;
        }
        let (c, w) = conv(sj)?;
        warns += w as usize;
        out.push(*c.get(j).ok_or_else(|| format!("IndexError: index {j} is out of bounds for axis 0 with size {}", c.len()))?);
    }
    Ok((out, warns))
}
