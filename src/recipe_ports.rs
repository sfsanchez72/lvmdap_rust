//! Claude ports of recipe-backed functions that the local workers could not produce (BLOCKED tasks),
//! validated with the same pinned recipe harness as the local candidates.
/// NumPy pairwise summation (`pairwise_sum` in umath loops), as used by `np.sum` / `np.mean` on contiguous float64.
pub(crate) fn np_pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut s = 0.0;
        for &x in a { s += x; }
        s
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n { for k in 0..8 { r[k] += a[i + k]; } i += 8; }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { s += a[i]; i += 1; }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_pairwise_sum(&a[..n2]) + np_pairwise_sum(&a[n2..])
    }
}

/// NumPy `ndarray.min()` / `.max()`: NaN propagates.
fn np_min(a: &[f64]) -> f64 { let mut m = a[0]; for &x in &a[1..] { if x.is_nan() || m.is_nan() { return f64::NAN; } if x < m { m = x; } } if m.is_nan() { f64::NAN } else { m } }
fn np_max(a: &[f64]) -> f64 { let mut m = a[0]; for &x in &a[1..] { if x.is_nan() || m.is_nan() { return f64::NAN; } if x > m { m = x; } } if m.is_nan() { f64::NAN } else { m } }

/// `gaia_photometry.scale_shape`.
pub fn scale_shape(observed: &[f64], synthetic: &[f64]) -> f64 {
    let ok = |v: &[f64]| v.iter().all(|&x| x.is_finite() && x > 0.0);
    if !(ok(observed) && ok(synthetic)) { return f64::NAN; }
    let d: Vec<f64> = observed.iter().zip(synthetic).map(|(o, s)| o.ln() - s.ln()).collect();
    (np_pairwise_sum(&d) / d.len() as f64).exp()
}

/// `analysis.img_scale.sqrt`. `math.sqrt` of a negative range raises ValueError (outside the recipe domain).
pub fn sqrt(x: &[f64], scale_min: Option<f64>, scale_max: Option<f64>) -> Vec<f64> {
    let lo = scale_min.unwrap_or_else(|| np_min(x));
    let hi = scale_max.unwrap_or_else(|| np_max(x));
    let den = (hi - lo).sqrt();
    x.iter().map(|&v| {
        // ndarray.clip(min, max) = minimum(maximum(v, lo), hi), NaN-propagating
        let c = if v.is_nan() || lo.is_nan() || hi.is_nan() { f64::NAN } else { (if v < lo { lo } else { v }).min(hi) };
        let mut c = c - lo;
        if c < 0.0 { c = 0.0; }
        c.sqrt() / den
    }).collect()
}

/// `analysis.img_scale.asinh`.
pub fn asinh(x: &[f64], scale_min: Option<f64>, scale_max: Option<f64>, non_linear: f64) -> Vec<f64> {
    let lo = scale_min.unwrap_or_else(|| np_min(x));
    let hi = scale_max.unwrap_or_else(|| np_max(x));
    let factor = ((hi - lo) / non_linear).asinh();
    x.iter().map(|&v| {
        if v < lo { 0.0 } else if v > hi { 1.0 } else if v >= lo && v <= hi { ((v - lo) / non_linear).asinh() / factor } else { v }
    }).collect()
}

/// `np.gradient` of a 1-D float64 array with unit spacing (edge_order 1); needs len >= 2.
pub(crate) fn np_gradient(w: &[f64]) -> Vec<f64> {
    let n = w.len();
    let mut d = vec![0.0; n];
    d[0] = w[1] - w[0];
    d[n - 1] = w[n - 1] - w[n - 2];
    for i in 1..n - 1 { d[i] = (w[i + 1] - w[i - 1]) / 2.0; }
    d
}

/// `gas_width.aperture_flux`.
pub fn aperture_flux(wave: &[f64], flux: &[f64], bad: &[bool], window: &[bool]) -> f64 {
    let dl = np_gradient(wave);
    let t: Vec<f64> = (0..wave.len()).filter(|&i| window[i] && !bad[i] && flux[i].is_finite()).map(|i| flux[i] * dl[i]).collect();
    if t.is_empty() { f64::NAN } else { np_pairwise_sum(&t) }
}

/// `np.linspace(start, stop, num)` (endpoint=True), NumPy 2.x algorithm.
fn np_linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 { return vec![]; }
    let div = (num - 1) as f64;
    let delta = stop - start;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if num > 1 {
        let step = delta / div;
        if step == 0.0 { for v in y.iter_mut() { *v = *v / div * delta; } } else { for v in y.iter_mut() { *v *= step; } }
    } else {
        for v in y.iter_mut() { *v *= delta; }
    }
    for v in y.iter_mut() { *v += start; }
    if num > 1 { y[num - 1] = stop; }
    y
}

/// NumPy `np.median` of a 1-D slice: NaN if any NaN, else the middle value or the mean of the two middle values.
fn np_median1(a: &[f64]) -> f64 {
    if a.is_empty() || a.iter().any(|x| x.is_nan()) { return f64::NAN; }
    let mut v = a.to_vec();
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// `dap_tools.adaptive_smooth`.
pub fn adaptive_smooth(data: &[f64], start_width: f64, end_width: f64) -> Vec<f64> {
    let n = data.len();
    let ks: Vec<i64> = np_linspace(start_width, end_width, n).iter().map(|&k| k as i64).collect();
    (0..n).map(|i| {
        let h = ks[i].div_euclid(2);
        let s = (i as i64 - h).max(0) as usize;
        let e = ((i as i64 + h + 1).min(n as i64)).max(0) as usize;
        np_median1(&data[s.min(e)..e])
    }).collect()
}

/// `np.arange(start, stop, step)` for float64 arguments.
fn np_arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    let len = if len > 0.0 { len as usize } else { 0 };
    // NumPy fills arange as start, start + delta, then start + i*delta with delta = (start+step) - start
    if len == 0 { return vec![]; }
    let delta = (start + step) - start;
    (0..len).map(|i| if i == 0 { start } else { start + i as f64 * delta }).collect()
}

/// `dap_tools.find_redshift` (f_peak is unused by the reference).
pub fn find_redshift(w_peak: &[f64], w_ref: &[f64], z_min: f64, z_max: f64, d_z: f64, ds: f64) -> f64 {
    let zs = np_arange(z_min, z_max, d_z);
    let nref = w_ref.len() as f64;
    let wz: Vec<f64> = zs.iter().map(|&z| {
        let mut w = 0.0;
        for &wp in w_peak { for &wr in w_ref { let t = (wp - wr * (1.0 + z)) / ds; w = w + (-0.5 * (t * t)).exp() / nref; } }
        w
    }).collect();
    // np.argmax: the first NaN wins, otherwise the first maximum
    let best = match wz.iter().position(|v| v.is_nan()) {
        Some(k) => k,
        None => { let mut k = 0; for i in 1..wz.len() { if wz[i] > wz[k] { k = i; } } k }
    };
    zs[best]
}

/// `np.interp(x, xp, fp)` for increasing xp (NumPy `arr_interp`).
fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x.is_nan() { return f64::NAN; }
    if x < xp[0] { return fp[0]; }
    if x > xp[n - 1] { return fp[n - 1]; }
    if x == xp[n - 1] { return fp[n - 1]; }
    let j = xp.partition_point(|&v| v <= x) - 1;
    if xp[j] == x { return fp[j]; }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        let r2 = slope * (x - xp[j + 1]) + fp[j + 1];
        if r2.is_nan() && fp[j] == fp[j + 1] { return fp[j]; }
        return r2;
    }
    r
}

/// `dap_tools.get_den_levels`; returns (levels_cont, den_map_p).
pub fn get_den_levels(den_map: &[f64], conts: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mx = np_max(den_map);
    let p: Vec<f64> = den_map.iter().map(|d| d / mx).collect();
    let total = np_pairwise_sum(&p);
    let cuts = np_arange(0.0, 1.0, 0.01);
    let vals: Vec<f64> = cuts.iter().map(|&c| { let s: Vec<f64> = p.iter().copied().filter(|&v| v > c).collect(); np_pairwise_sum(&s) / total }).collect();
    (conts.iter().map(|&c| np_interp(c, &cuts, &vals)).collect(), p)
}

/// NumPy pairwise summation on contiguous float32 (float32 accumulators).
pub(crate) fn np_pairwise_sum_f32(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        let mut s = 0.0f32;
        for &x in a { s += x; }
        s
    } else if n <= 128 {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n { for k in 0..8 { r[k] += a[i + k]; } i += 8; }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { s += a[i]; i += 1; }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_pairwise_sum_f32(&a[..n2]) + np_pairwise_sum_f32(&a[n2..])
    }
}

/// `dap_tools.get_den_levels` on a float32 map: `den_map / np.max(den_map)` and the sums stay float32 (the ratios
/// are float32 values, interpolated by `np.interp` in float64). Returns (levels_cont, den_map_p).
pub fn get_den_levels_f32(den_map: &[f32], conts: &[f64]) -> (Vec<f64>, Vec<f32>) {
    let mut mx = den_map[0];
    for &x in &den_map[1..] { if x.is_nan() || mx.is_nan() { mx = f32::NAN; break; } if x > mx { mx = x; } }
    let p: Vec<f32> = den_map.iter().map(|d| d / mx).collect();
    let total = np_pairwise_sum_f32(&p);
    let cuts = np_arange(0.0, 1.0, 0.01);
    let vals: Vec<f64> = cuts.iter().map(|&c| {
        let s: Vec<f32> = p.iter().copied().filter(|&v| v as f64 > c).collect();
        (np_pairwise_sum_f32(&s) / total) as f64
    }).collect();
    (conts.iter().map(|&c| np_interp(c, &cuts, &vals)).collect(), p)
}

/// `np.linspace(start, stop, num)` (crate-visible).
pub(crate) fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> { np_linspace(start, stop, num) }

/// `gas_width.gas_sigma_max_intrinsic_kms` (with `gas_sigma_max_observed`).
pub fn gas_sigma_max_intrinsic_kms(center: &[f64], inst_sigma: &[f64], sigma_max_kms: f64, sigma_gas: Option<f64>) -> Vec<f64> {
    const C_KMS: f64 = 299792.458;
    // np.maximum propagates NaN from either argument
    let np_maximum = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else if b > a { b } else { a };
    center.iter().zip(inst_sigma).map(|(&c, &s)| {
        let t = c * sigma_max_kms / C_KMS;
        let mut obs = (s * s + t * t).sqrt();
        if let Some(g) = sigma_gas { if g.is_finite() { obs = np_maximum(obs, g); } }
        C_KMS * np_maximum(0.0, obs * obs - s * s).sqrt() / c
    }).collect()
}

/// `stellar_ccf._main_lobe`; returns (centre, width, peak).
pub fn _main_lobe(velocity: &[f64], ccf: &[f64]) -> (f64, f64, f64) {
    let pi = match ccf.iter().position(|v| v.is_nan()) {
        Some(k) => k,
        None => { let mut k = 0; for i in 1..ccf.len() { if ccf[i] > ccf[k] { k = i; } } k }
    };
    let peak = ccf[pi];
    // a NaN peak fails `peak <= 0` and propagates through the weighted averages, as in Python
    if peak <= 0.0 { return (f64::NAN, f64::NAN, peak); }
    let start = match (0..pi).rev().find(|&i| ccf[i] <= 0.0) { Some(i) => i + 1, None => 0 };
    let stop = match (pi + 1..ccf.len()).find(|&i| ccf[i] <= 0.0) { Some(i) => i, None => ccf.len() };
    if stop - start < 3 { return (f64::NAN, f64::NAN, peak); }
    let v = &velocity[start..stop];
    let w = &ccf[start..stop];
    let sw = np_pairwise_sum(w);
    let vw: Vec<f64> = v.iter().zip(w).map(|(a, b)| a * b).collect();
    let centre = np_pairwise_sum(&vw) / sw;
    let dw: Vec<f64> = v.iter().zip(w).map(|(a, b)| { let d = a - centre; d * d * b }).collect();
    (centre, (np_pairwise_sum(&dw) / sw).sqrt(), peak)
}

/// `pyFIT3D tools.get_ellipse_pars(image, x0, y0)` (mask None); image is C-ordered (ny, nx). Returns (pa, ba).
pub fn get_ellipse_pars(image: &[f64], nx: usize, x0: f64, y0: f64) -> (f64, f64) {
    let ny = image.len() / nx;
    let (mut im, mut fx, mut fy, mut fxy) = (vec![], vec![], vec![], vec![]);
    for iy in 0..ny {
        for ix in 0..nx {
            let y = iy as f64 - y0;
            let x = ix as f64 - x0;
            let (x2, y2, xy) = (x * x, y * y, x * y);
            let r2 = x2 + y2;
            if r2 > 0.0 {
                let v = image[iy * nx + ix];
                im.push(v);
                fx.push(x2 / r2 * v);
                fy.push(y2 / r2 * v);
                fxy.push(xy / r2 * v);
            }
        }
    }
    let norm = np_pairwise_sum(&im);
    let mxx = np_pairwise_sum(&fx) / norm;
    let myy = np_pairwise_sum(&fy) / norm;
    let mxy = np_pairwise_sum(&fxy) / norm;
    let (q, u) = (mxx - myy, mxy);
    let pa = u.atan2(q) / 2.0;
    let s = (2.0 * pa).sin();
    (pa, (s - u) / (s + u))
}

/// `pyFIT3D tools.check_point`; returns (is_point, seg, mask) after the in-place updates. The discarded
/// `check_max` call and the unused `frac_dist` / `dist_max_now` values have no observable effect (Python raises
/// IndexError when nr != 1 and ha_peaks has fewer than 2 entries; outside the recipe domain).
pub fn check_point(ix: i64, iy: i64, ixp: i64, iyp: i64, ha: &[f64], nx: usize, seg: &[i64], mask: &[i64], _ha_peaks: &[f64],
                   nr: i64, max_dist_peak: f64, min_flux: f64, frac_peak: f64) -> (i64, Vec<i64>, Vec<i64>) {
    let ny = ha.len() / nx;
    let (mut seg, mut mask) = (seg.to_vec(), mask.to_vec());
    let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
    let mut is_point = 0;
    if ix > 0 && ix < nx as i64 && iy > 0 && iy < ny as i64 {
        let k = iy as usize * nx + ix as usize;
        let ha_v = ha[k];
        let ha_peak = ha[iyp as usize * nx + ixp as usize];
        if dist < max_dist_peak && ha_v > min_flux && ha_v > frac_peak * ha_peak && seg[k] == 0 {
            seg[k] = nr;
            is_point = 1;
            mask[k] = 0;
        }
    }
    (is_point, seg, mask)
}

/// `pyFIT3D tools.spec_extract_cube_error(error, seg)` (badpix and fov_selection None; the progress print is
/// omitted). error is C-ordered (nw, ny, nx). Spaxels with seg == 0 accumulate into the last spectrum
/// through Python's negative index (pinned).
pub fn spec_extract_cube_error(error: &[f64], nw: usize, ny: usize, nx: usize, seg: &[i64])
    -> (Vec<f64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let ns = seg.iter().copied().max().unwrap() as usize;
    let med = np_median1(error);
    let (lo, hi) = (0.001 * med, 10.0 * med);
    // np.clip == minimum(maximum(e, lo), hi), both NaN-propagating
    let clip = |e: f64| {
        let a = if e.is_nan() || lo.is_nan() { f64::NAN } else if lo > e { lo } else { e };
        if a.is_nan() || hi.is_nan() { f64::NAN } else if hi < a { hi } else { a }
    };
    let plane = ny * nx;
    let mut out = vec![0.0f64; ns * nw];
    let mut inv_seg = vec![0i64; plane];
    let (mut x, mut y, mut npt) = (vec![0i64; ns], vec![0i64; ns], vec![0i64; ns]);
    for ix in 0..nx {
        for iy in 0..ny {
            let k = iy * nx + ix;
            let spec_i = seg[k];
            if spec_i == 0 { inv_seg[k] = 1; }
            let so = spec_i - 1;
            let row = if so < 0 { (so + ns as i64) as usize } else { so as usize };
            for iw in 0..nw {
                let e = clip(error[iw * plane + k]);
                let v = e * e;
                out[row * nw + iw] += if v.is_finite() { v } else { 0.0 };
            }
            if so >= 0 {
                let s = so as usize;
                x[s] += ix as i64;
                y[s] += iy as i64;
                npt[s] += 1;
            }
        }
    }
    for i in 0..ns {
        for iw in 0..nw { out[i * nw + iw] /= npt[i] as f64; }
    }
    for v in out.iter_mut() { *v = (v.abs() / 10.0).sqrt(); }
    (out, inv_seg, x, y, npt)
}

// ---- Batch 3 recipes BLOCKED after the worker attempts (Claude ports, 22 Dec 2026) ----

/// `np.mean` (pairwise sum from +0.0; empty -> NaN).
fn np_mean0(a: &[f64]) -> f64 { (0.0 + np_pairwise_sum(a)) / a.len() as f64 }

/// `ndarray.std()` (ddof=0): squared deviations summed pairwise.
fn np_std0(a: &[f64]) -> f64 {
    let m = np_mean0(a);
    let d: Vec<f64> = a.iter().map(|&v| (v - m) * (v - m)).collect();
    ((0.0 + np_pairwise_sum(&d)) / a.len() as f64).sqrt()
}

fn sky_sig_clip(x: &[f64], sig_fract: f64, percent_fract: f64, max_iter: i64, centre: fn(&[f64]) -> f64) -> (f64, i64) {
    let mut work = x.to_vec();
    let mut old = centre(&work);
    let clip = |w: &[f64], c: f64| -> Vec<f64> {
        let sig = np_std0(w);
        let (up, lo) = (c + sig_fract * sig, c - sig_fract * sig);
        w.iter().copied().filter(|&v| v < up && v > lo).collect()
    };
    work = clip(&work, old);
    let mut new = centre(&work);
    let mut it = 0i64;
    while (old - new).abs() / new > percent_fract && it < max_iter {
        it += 1;
        old = new;
        work = clip(&work, old);
        new = centre(&work);
    }
    (new, it)
}

/// `analysis.img_scale.sky_median_sig_clip(input_arr, sig_fract, percent_fract, max_iter)` on the raveled array.
pub fn sky_median_sig_clip(x: &[f64], sig_fract: f64, percent_fract: f64, max_iter: i64) -> (f64, i64) {
    sky_sig_clip(x, sig_fract, percent_fract, max_iter, crate::npcompat::np_median::<f64>)
}

/// `analysis.img_scale.sky_mean_sig_clip(input_arr, sig_fract, percent_fract, max_iter)` on the raveled array.
pub fn sky_mean_sig_clip(x: &[f64], sig_fract: f64, percent_fract: f64, max_iter: i64) -> (f64, i64) {
    sky_sig_clip(x, sig_fract, percent_fract, max_iter, np_mean0)
}

/// `np.nanmedian` along axis 0 for fewer than 600 rows (masked-array median: `((0.0+lo)+hi)/2`, odd counts use
/// the middle value twice).
fn nanmedian_small(col: &[f64]) -> f64 {
    let mut v: Vec<f64> = col.iter().copied().filter(|x| !x.is_nan()).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = v.len();
    if m == 0 { f64::NAN } else if m % 2 == 1 { ((0.0 + v[m / 2]) + v[m / 2]) / 2.0 } else { ((0.0 + v[m / 2 - 1]) + v[m / 2]) / 2.0 }
}

/// `foreground_cleaning.neighbor_statistics(spectra, valid, distances)` for (nrow, ncol) C-ordered inputs with
/// nrow < 600; `distances` empty means None. Returns (center, error, count).
pub fn neighbor_statistics(spectra: &[f64], valid: &[bool], ncol: usize, distances: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<i64>) {
    let nrow = if ncol == 0 { 0 } else { spectra.len() / ncol };
    assert!(nrow < 600, "nanmedian uses a different algorithm from 600 rows");
    let mut valid = valid.to_vec();
    let mut weights = vec![];
    if !distances.is_empty() {
        let coincident: Vec<bool> = distances.iter().map(|&d| d == 0.0).collect();
        if coincident.iter().any(|&c| c) {
            for r in 0..nrow { for c in 0..ncol { valid[r * ncol + c] &= coincident[r]; } }
            weights = coincident.iter().map(|&c| if c { 1.0 } else { 0.0 }).collect();
        } else {
            weights = distances.iter().map(|&d| 1.0 / d).collect();
        }
    }
    let values: Vec<f64> = spectra.iter().zip(&valid).map(|(&s, &v)| if v { s } else { f64::NAN }).collect();
    let count: Vec<i64> = (0..ncol).map(|c| (0..nrow).filter(|&r| valid[r * ncol + c]).count() as i64).collect();
    let mut center: Vec<f64> = (0..ncol).map(|c| nanmedian_small(&(0..nrow).map(|r| values[r * ncol + c]).collect::<Vec<_>>())).collect();
    let mad: Vec<f64> = (0..ncol)
        .map(|c| nanmedian_small(&(0..nrow).map(|r| (values[r * ncol + c] - center[c]).abs()).collect::<Vec<_>>()))
        .collect();
    let error: Vec<f64> = (0..ncol).map(|c| if count[c] > 0 { (1.4826 * mad[c]) / (count[c] as f64).sqrt() } else { f64::NAN }).collect();
    if !distances.is_empty() {
        // np.sum(axis=0): one column -> contiguous pairwise sum; more columns -> rows added in order from +0.0
        let colsum = |t: &dyn Fn(usize, usize) -> f64, c: usize| -> f64 {
            if ncol == 1 {
                0.0 + np_pairwise_sum(&(0..nrow).map(|r| t(r, c)).collect::<Vec<_>>())
            } else {
                (0..nrow).fold(0.0, |s, r| s + t(r, c))
            }
        };
        for c in 0..ncol {
            let weight = colsum(&|r, c| weights[r] * if valid[r * ncol + c] { 1.0 } else { 0.0 }, c);
            let total = colsum(&|r, c| weights[r] * if valid[r * ncol + c] { spectra[r * ncol + c] } else { 0.0 }, c);
            center[c] = if weight > 0.0 { total / weight } else { f64::NAN };
        }
    }
    (center, error, count)
}

/// `bin_frame.square_coordinates(column_stack((x, y)))`: integer grid (ix, iy) per position, flattened; None for
/// each Python ValueError (non-finite, fewer than two positions per axis, unequal pitch, duplicates).
pub fn square_coordinates(x: &[f64], y: &[f64]) -> Option<Vec<i64>> {
    if !x.iter().chain(y).all(|v| v.is_finite()) {
        return None;
    }
    let uniq = |a: &[f64]| -> (Vec<f64>, Vec<i64>) {
        let mut u: Vec<f64> = a.to_vec();
        u.sort_by(|p, q| p.partial_cmp(q).unwrap());
        u.dedup_by(|p, q| p == q);
        let inv = a.iter().map(|v| u.partition_point(|w| w < v) as i64).collect();
        (u, inv)
    };
    let (ux, ix) = uniq(x);
    let (uy, iy) = uniq(y);
    if ux.len().min(uy.len()) < 2 {
        return None;
    }
    let steps: Vec<f64> = ux.windows(2).chain(uy.windows(2)).map(|w| w[1] - w[0]).collect();
    let med = crate::npcompat::np_median(&steps);
    if !steps.iter().all(|&s| (s - med).abs() <= 1e-4 * med.abs()) {
        return None;
    }
    let mut rows: Vec<(i64, i64)> = ix.iter().copied().zip(iy.iter().copied()).collect();
    let grid: Vec<i64> = rows.iter().flat_map(|&(a, b)| [a, b]).collect();
    rows.sort();
    rows.dedup();
    if rows.len() != x.len() {
        return None;
    }
    Some(grid)
}

extern "C" { fn pow(x: f64, y: f64) -> f64; }

/// NumPy float64 scalar / Python float `x ** 2`: glibc `pow` (kept opaque so LLVM does not fold it to `x * x`).
pub(crate) fn libm_sq(x: f64) -> f64 {
    // SAFETY: libm pow on plain doubles.
    unsafe { pow(x, std::hint::black_box(2.0)) }
}

/// `two_component._kinematics(wave, lsf, fitted, index, rest)` with fitted = {'vel': vel, 'disp': disp}: None, or
/// (v, intrinsic). Err for Python's IndexError. `np.interp` is the exact NumPy port (exact hits, NaN retry).
pub fn kinematics(wave: &[f64], lsf: &[f64], vel: &[f64], disp: &[f64], index: usize, rest: f64) -> Result<Option<(f64, f64)>, String> {
    const C_KMS: f64 = 299792.458;
    let v = *vel.get(index).ok_or_else(|| format!("index {index} is out of bounds for axis 0 with size {}", vel.len()))?;
    let center = rest * (1.0 + v / C_KMS);
    let width = *disp.get(index).ok_or_else(|| format!("index {index} is out of bounds for axis 0 with size {}", disp.len()))?;
    if !(v.is_finite() && width.is_finite() && width > 0.0) {
        return Ok(None);
    }
    if wave.is_empty() {
        return Err("array of sample points is empty".into());
    }
    let inst = crate::npcompat::np_interp(&[center], wave, lsf)[0];
    // np.float64 ** 2 is npy_pow -> glibc pow (not always the correctly rounded product); builtin max(0.0, d)
    // keeps 0.0 for NaN
    let d = libm_sq(width) - libm_sq(inst);
    let d = if d > 0.0 { d } else { 0.0 };
    Ok(Some((v, d.sqrt() * C_KMS / center)))
}

/// Recipe ABI of `_kinematics`: (0, NaN, NaN) for None, else (1, v, intrinsic).
pub fn _kinematics(wave: &[f64], lsf: &[f64], vel: &[f64], disp: &[f64], index: usize, rest: f64) -> (i64, f64, f64) {
    match kinematics(wave, lsf, vel, disp, index, rest).expect("valid index") {
        None => (0, f64::NAN, f64::NAN),
        Some((v, s)) => (1, v, s),
    }
}

/// Python `round(x, 2)` for a float: the correctly rounded decimal (half-even on the exact binary value), read back.
fn py_round2(x: f64) -> f64 {
    if !x.is_finite() { return x; }
    format!("{x:.2}").parse::<f64>().unwrap()
}

/// `stellar_nnls.detect_lines(wl, flux, eflux, model, bad, lsf_obs, rest, z, tol_kms, window)` -> (mask, found).
#[allow(clippy::too_many_arguments)]
pub fn detect_lines(wl: &[f64], flux: &[f64], eflux: &[f64], model: &[f64], bad: &[bool], lsf_obs: f64, rest: &[f64],
                    z: f64, tol_kms: f64, window: &[f64]) -> (Vec<bool>, Vec<f64>) {
    const C_KMS: f64 = 299792.458;
    let n = wl.len();
    let mut mask = vec![false; n];
    let mut found = vec![];
    let residual: Vec<f64> = flux.iter().zip(model).map(|(f, m)| f - m).collect();
    for &line in rest {
        let centre = line * (1.0 + z);
        if !(window[0] - 10.0 < centre && centre < window[1] + 10.0) {
            continue;
        }
        let half = 3.0 * lsf_obs + centre * tol_kms / C_KMS;
        let near: Vec<bool> = wl.iter().map(|&w| (w - centre).abs() <= half).collect();
        let use_: Vec<usize> = (0..n).filter(|&i| near[i] && !bad[i]).collect();
        if use_.len() < 3 {
            continue;
        }
        let r: Vec<f64> = use_.iter().map(|&i| residual[i]).collect();
        let e: Vec<f64> = use_.iter().map(|&i| eflux[i] * eflux[i]).collect();
        if 0.0 + np_pairwise_sum(&r) > 3.0 * (0.0 + np_pairwise_sum(&e)).sqrt() {
            for i in 0..n { mask[i] |= near[i]; }
            found.push(py_round2(line));
        }
    }
    (mask, found)
}

/// `analysis.img_scale.log(inputArray, scale_min, scale_max)`. None for Python's ValueError from
/// `math.log10(scale_max - scale_min)` (difference <= 0); a NaN difference gives factor NaN (no error).
pub fn log(x: &[f64], scale_min: Option<f64>, scale_max: Option<f64>) -> Option<Vec<f64>> {
    if x.is_empty() && (scale_min.is_none() || scale_max.is_none()) {
        return None; // min()/max() of an empty array: ValueError
    }
    let lo = scale_min.unwrap_or_else(|| np_min(x));
    let hi = scale_max.unwrap_or_else(|| np_max(x));
    let d = hi - lo;
    if d <= 0.0 {
        return None;
    }
    let factor = d.log10();
    Some(x.iter().map(|&v| {
        if v < lo { 0.0 } else if v > hi { 1.0 } else if v >= lo && v <= hi { v.log10() / factor } else { v }
    }).collect())
}

/// `gaia_photometry.mean_line_free(wave, spectra, bad)` for (nrow, ncol) C-ordered float64 spectra. `bad` is the
/// (nrow, ncol) mask, or a per-column mask broadcast over the rows: NaN-masked `np.nanmean(axis=0)` (NaN -> 0 sums:
/// pairwise when ncol == 1, rows in order from +0.0 otherwise; divided by the count), then
/// `np.interp(wave, wave[good], shape[good])`. None below two finite columns.
pub fn mean_line_free(wave: &[f64], spectra: &[f64], bad: &[bool], ncol: usize) -> Option<Vec<f64>> {
    let nrow = if ncol == 0 { 0 } else { spectra.len() / ncol };
    let full = bad.len() == spectra.len() && nrow > 1;
    let val = |r: usize, c: usize| { let v = spectra[r * ncol + c]; if bad[if full { r * ncol + c } else { c }] || !v.is_finite() { f64::NAN } else { v } };
    let shape: Vec<f64> = (0..ncol).map(|c| {
        let col: Vec<f64> = (0..nrow).map(|r| { let v = val(r, c); if v.is_nan() { 0.0 } else { v } }).collect();
        let cnt = (0..nrow).filter(|&r| !val(r, c).is_nan()).count();
        let tot = if ncol == 1 { 0.0 + np_pairwise_sum(&col) } else { col.iter().fold(0.0, |s, &v| s + v) };
        tot / cnt as f64
    }).collect();
    line_free_interp(wave, &shape)
}

/// `mean_line_free` for float32 spectra: the NaN -> 0 sums accumulate in float32 (rows in order; pairwise when
/// ncol == 1) and `_divide_by_count` divides in float64 into the float32 result (`true_divide(out=tot)`).
pub fn mean_line_free_f32(wave: &[f64], spectra: &[f32], bad: &[bool], ncol: usize) -> Option<Vec<f64>> {
    let nrow = if ncol == 0 { 0 } else { spectra.len() / ncol };
    let full = bad.len() == spectra.len() && nrow > 1;
    let val = |r: usize, c: usize| { let v = spectra[r * ncol + c]; if bad[if full { r * ncol + c } else { c }] || !v.is_finite() { f32::NAN } else { v } };
    let shape: Vec<f64> = (0..ncol).map(|c| {
        let col: Vec<f32> = (0..nrow).map(|r| { let v = val(r, c); if v.is_nan() { 0.0 } else { v } }).collect();
        let cnt = (0..nrow).filter(|&r| !val(r, c).is_nan()).count();
        let tot: f32 = if ncol == 1 { 0.0f32 + crate::npcompat::np_sum(&col) } else { col.iter().fold(0.0f32, |s, &v| s + v) };
        ((tot as f64) / cnt as f64) as f32 as f64
    }).collect();
    line_free_interp(wave, &shape)
}

fn line_free_interp(wave: &[f64], shape: &[f64]) -> Option<Vec<f64>> {
    let good: Vec<usize> = (0..shape.len()).filter(|&c| shape[c].is_finite()).collect();
    if good.len() < 2 {
        return None;
    }
    let xp: Vec<f64> = good.iter().map(|&c| wave[c]).collect();
    let fp: Vec<f64> = good.iter().map(|&c| shape[c]).collect();
    Some(crate::npcompat::np_interp(wave, &xp, &fp))
}

/// The per-row continuum of `gaia_stars.limits` for float32 `flux` (`np.where(valid, flux, nan)` stays float32,
/// so the medians are float32: even counts give `float32(lo + hi) / 2`). `error` is float64.
pub fn gaia_continuum_f32(flux: &[f32], error: &[f64], bad: &[bool], ncol: usize) -> Vec<f64> {
    let n = if ncol == 0 { 0 } else { flux.len() / ncol };
    let valid = |i: usize| !bad[i] && flux[i].is_finite() && error[i].is_finite() && error[i] > 0.0;
    (0..n).map(|r| {
        let mut v: Vec<f32> = (r * ncol..(r + 1) * ncol).filter(|&i| valid(i)).map(|i| flux[i]).collect();
        if v.is_empty() { return f64::NAN; }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let k = v.len();
        let (lo, hi) = if k % 2 == 1 { (v[k / 2], v[k / 2]) } else { (v[k / 2 - 1], v[k / 2]) };
        // np.median (axis >= 600): odd (0 + mid) / 1, even ((0 + lo) + hi) / 2; np.ma.median the same with lo = hi
        (if k % 2 == 1 && ncol >= 600 { (0.0f32 + lo) / 1.0 } else { ((0.0f32 + lo) + hi) / 2.0 }) as f64
    }).collect()
}

/// `step3_refine.chord(arcsec)` for a Python/NumPy float64 scalar: `2 * np.sin(np.deg2rad(arcsec / 3600) / 2)`.
/// np.deg2rad multiplies by the constant pi/180; float64 np.sin is the libm call on this (non-AVX512) build.
pub fn step3_chord(arcsec: f64) -> f64 {
    2.0 * ((arcsec / 3600.0) * (std::f64::consts::PI / 180.0) / 2.0).sin()
}

/// `eline(w, W, F, D, V, dap_fwhm)` of `_cmdline/sim_spec_rsp.py` and `_cmdline/gen_output_model.py` (identical
/// bodies) for a float64 wavelength array and float64 scalars: c = 299792.0, `w0 = W*(1 + V/c)`,
/// `sigma = D/dap_fwhm`, `e1 = exp(-0.5*((w - w0)/sigma)**2)` (array `**2` is x*x), and
/// `F*e1 / (sigma*(2*3.1416)**0.5)` with the Python-float constant `(2*3.1416)**0.5` (C pow).
pub fn eline(w: &[f64], wl: f64, f: f64, d: f64, v: f64, dap_fwhm: f64) -> Vec<f64> {
    extern "C" { fn pow(x: f64, y: f64) -> f64; }
    let c = 299792.0;
    let w0 = wl * (1.0 + v / c);
    let sigma = d / dap_fwhm;
    let k = sigma * unsafe { pow(std::hint::black_box(2.0 * 3.1416), std::hint::black_box(0.5)) };
    w.iter().map(|&x| {
        let t = (x - w0) / sigma;
        f * (-0.5 * (t * t)).exp() / k
    }).collect()
}

/// `pyFIT3D tools.proceed_loop`; returns (is_point, seg, mask) after the in-place updates of the spiral search.
/// Maps are C-ordered (ny, nx). Each step calls `check_point` (its discarded `check_max` call has no side effects);
/// Python's leaked loop variables are reproduced (every range has at least one element since delta >= 2).
#[allow(clippy::too_many_arguments)]
pub fn proceed_loop(ixp: i64, iyp: i64, is_point: i64, tmp_ha: &[f64], ha: &[f64], nx: usize, seg: &[i64], mask: &[i64],
                    ha_peaks: &[f64], nr: i64, flux_limit_peak: f64, max_dist_peak: f64, min_flux: f64, frac_peak: f64)
                    -> (i64, Vec<i64>, Vec<i64>) {
    let ny = ha.len() / nx;
    let (nxi, nyi) = (nx as i64, ny as i64);
    let (mut seg, mut mask) = (seg.to_vec(), mask.to_vec());
    let _ = ha_peaks;
    let ha_peak = ha[iyp as usize * nx + ixp as usize];
    let mut point = |ix: i64, iy: i64, seg: &mut Vec<i64>, mask: &mut Vec<i64>| -> i64 {
        let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
        if ix > 0 && ix < nxi && iy > 0 && iy < nyi {
            let k = iy as usize * nx + ix as usize;
            let v = ha[k];
            if dist < max_dist_peak && v > min_flux && v > frac_peak * ha_peak && seg[k] == 0 {
                seg[k] = nr;
                mask[k] = 0;
                return 1;
            }
        }
        0
    };
    let (mut delta, mut sig) = (2i64, 0);
    let (mut ix, mut iy, mut ixp_, mut iyp_) = (ixp, iyp, ixp, iyp);
    let k0 = iyp as usize * nx + ixp as usize;
    seg[k0] = nr;
    mask[k0] = 0;
    let mut is_point = is_point;
    loop {
        if sig == 0 {
            for y in iyp_ + 1..iyp_ + delta { iy = y; is_point = point(ix, iy, &mut seg, &mut mask); }
            for x in ixp_ + 1..ixp_ + delta { ix = x; is_point = point(ix, iy, &mut seg, &mut mask); }
            sig = 1;
        } else {
            for y in (iyp_ - delta + 1..iyp_).rev() { iy = y; is_point = point(ix, iy, &mut seg, &mut mask); }
            for x in (ixp_ - delta + 1..ixp_).rev() { ix = x; is_point = point(ix, iy, &mut seg, &mut mask); }
            sig = 0;
        }
        delta += 1;
        ixp_ = ix;
        iyp_ = iy;
        let dist = (((ix - ixp) * (ix - ixp) + (iy - iyp) * (iy - iyp)) as f64).sqrt();
        let ha_now = if ix > 0 && ix < nxi && iy > 0 && iy < nyi { tmp_ha[iy as usize * nx + ix as usize] } else { 0.0 };
        if dist > 1.5 * max_dist_peak || ha_now > 10.0 * flux_limit_peak {
            break;
        }
    }
    (is_point, seg, mask)
}

/// Python slice bounds `[start:stop]` (step 1) normalised for a length-n axis.
fn py_slice(start: i64, stop: i64, n: usize) -> (usize, usize) {
    let n = n as i64;
    let norm = |v: i64| if v < 0 { (v + n).max(0) } else { v.min(n) };
    let (a, b) = (norm(start), norm(stop));
    (a as usize, b.max(a) as usize)
}

/// `pyFIT3D tools.smooth_spec_clip_cube(cube, wavebox_width, sigma, wavepix_min, wavepix_max)` for a float64
/// C-ordered (nw, ny, nx) cube. Pinned behaviour:
/// - `data__yw = cube[:, :, ix]` has shape (nw, ny), so `[:, wavepix_min:wavepix_max]` slices the spatial y axis
///   (with the bounds clamped against nw);
/// - `finite.any()` skips slices whose finite values are all zero (or empty);
/// - `np.clip` to the finite min/max of `pdl_stats` (NaN stays NaN);
/// - `scipy.ndimage.median_filter(size=(w, 1), mode='wrap')`. For w == 1 SciPy returns a copy (rank 0, a
///   minimum filter of size 1), and for w >= 3 it runs NI_RankFilter (NI_Select on the periodic window
///   [i - w//2, i - w//2 + w - 1] in footprint order).
///
/// Err for w == 2 (SciPy's separable maximum filter; not used by the pinned caller, which passes 75) and for
/// w == 0. `sigma` is unused, as in Python.
pub fn smooth_spec_clip_cube(cube: &[f64], nw: usize, ny: usize, nx: usize, wavebox_width: usize, _sigma: f64,
                             wavepix_min: i64, wavepix_max: i64) -> Result<Vec<f64>, String> {
    if wavebox_width == 0 || wavebox_width == 2 {
        return Err(format!("median_filter size {wavebox_width} outside the replicated rank-filter paths"));
    }
    let wmin = if wavepix_min < 1 { 1 } else { wavepix_min };
    let wmax = if wavepix_max > nw as i64 - 2 { nw as i64 - 2 } else { wavepix_max };
    let (a, b) = py_slice(wmin, wmax, ny);
    let mut out = cube.to_vec();
    let at = |w: usize, y: usize, x: usize| cube[(w * ny + y) * nx + x];
    let half = (wavebox_width / 2) as isize;
    let mut buf = vec![0f64; wavebox_width];
    for ix in 0..nx {
        let finite: Vec<f64> = (0..nw).flat_map(|w| (a..b).map(move |y| (w, y))).map(|(w, y)| at(w, y, ix)).filter(|v| v.is_finite()).collect();
        if !finite.iter().any(|&v| v != 0.0) {
            continue;
        }
        let st = crate::fit3d_gas::pdl_stats(&finite);
        let (lo, hi) = (st[3], st[4]);
        let clip = |e: f64| {
            let t = if e.is_nan() || lo.is_nan() { f64::NAN } else if lo > e { lo } else { e };
            if t.is_nan() || hi.is_nan() { f64::NAN } else if hi < t { hi } else { t }
        };
        for y in 0..ny {
            let col: Vec<f64> = (0..nw).map(|w| clip(at(w, y, ix))).collect();
            for w in 0..nw {
                let v = if wavebox_width == 1 {
                    col[w]
                } else {
                    for (j, slot) in buf.iter_mut().enumerate() {
                        *slot = col[(w as isize - half + j as isize).rem_euclid(nw as isize) as usize];
                    }
                    crate::npcompat::ni_select(&mut buf, 0, wavebox_width - 1, wavebox_width / 2)
                };
                out[(w * ny + y) * nx + ix] = v;
            }
        }
    }
    Ok(out)
}

/// `spatial_gas_seed._measured_peaks(wave, gas, good, peak_threshold)` -> (pixels, centers). Fewer than five good
/// pixels gives empty outputs. Otherwise the gas spectrum is filled with `np.interp` over the good pixels, and
/// pyFIT3D `peak_finder(wave, filled, 2, peak_threshold, dmin=2)` runs (verbose off). Hyperbolic centres are kept
/// only for interior peaks with both neighbours good, else `wave[pixel]`. Peaks are kept when good, the centre is
/// finite and gas > 0.
pub fn measured_peaks(wave: &[f64], gas: &[f64], good: &[bool], peak_threshold: f64) -> (Vec<i64>, Vec<f64>) {
    let idx: Vec<usize> = (0..wave.len()).filter(|&i| good[i]).collect();
    if idx.len() < 5 {
        return (vec![], vec![]);
    }
    let xp: Vec<f64> = idx.iter().map(|&i| wave[i]).collect();
    let fp: Vec<f64> = idx.iter().map(|&i| gas[i]).collect();
    let filled = crate::npcompat::np_interp(wave, &xp, &fp);
    let mut log = Vec::new();
    let pk = crate::redshift::peak_finder(wave, &filled, 2, peak_threshold, 2, false, &mut log);
    let n = wave.len();
    let (mut px, mut cs) = (Vec::new(), Vec::new());
    for (j, &p) in pk.i_peaks.iter().enumerate() {
        let interior = p > 0 && p < n - 1;
        let neighbors = interior && good[p - 1] && good[p + 1];
        let c = if neighbors { pk.wave_hyperb[j] } else { wave[p] };
        if good[p] && c.is_finite() && gas[p] > 0.0 {
            px.push(p as i64);
            cs.push(c);
        }
    }
    (px, cs)
}

/// `spatial_gas_seed.measure_peak_seed(wave, gas, error, good, rest, zmin, zmax, halpha, peak_threshold)` ->
/// (z, center, flux, flux/error), all NaN when absent. Peaks are those of `_measured_peaks` whose centre lies in
/// any `rest*(1+zmin) .. rest*(1+zmax)` window. A single peak needs `halpha` and
/// `zmin <= center/halpha - 1 <= zmax`, and then uses `rest = [halpha]`. The redshift comes from `find_redshift`
/// with `d_z = 5/C_KMS` and `ds = 0.5`. The strongest peak within 0.5 A of a redshifted rest line is returned
/// (`np.argmax`: first maximum).
#[allow(clippy::too_many_arguments)]
pub fn measure_peak_seed(wave: &[f64], gas: &[f64], error: &[f64], good: &[bool], rest: &[f64], zmin: f64, zmax: f64,
                         halpha: Option<f64>, peak_threshold: f64) -> (f64, f64, f64, f64) {
    const C_KMS: f64 = 299792.458;
    let absent = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    let (px, cs) = measured_peaks(wave, gas, good, peak_threshold);
    let (lo, hi): (Vec<f64>, Vec<f64>) = (rest.iter().map(|r| r * (1.0 + zmin)).collect(), rest.iter().map(|r| r * (1.0 + zmax)).collect());
    let keep: Vec<usize> = (0..px.len()).filter(|&j| (0..rest.len()).any(|k| cs[j] >= lo[k] && cs[j] <= hi[k])).collect();
    let px: Vec<usize> = keep.iter().map(|&j| px[j] as usize).collect();
    let cs: Vec<f64> = keep.iter().map(|&j| cs[j]).collect();
    if px.is_empty() {
        return absent;
    }
    let single;
    let rest: &[f64] = if px.len() == 1 {
        match halpha {
            Some(h) => {
                let zz = cs[0] / h - 1.0;
                if !(zmin <= zz && zz <= zmax) {
                    return absent;
                }
                single = [h];
                &single
            }
            None => return absent,
        }
    } else {
        rest
    };
    let z = find_redshift(&cs, rest, zmin, zmax, 5.0 / C_KMS, 0.5);
    let shifted: Vec<f64> = rest.iter().map(|r| r * (1.0 + z)).collect();
    let matched: Vec<usize> = (0..cs.len())
        .filter(|&j| {
            let d: Vec<f64> = shifted.iter().map(|s| (cs[j] - s).abs()).collect();
            // np.min propagates NaN
            let m = d.iter().copied().fold(f64::INFINITY, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else if b < a { b } else { a });
            m <= 0.5
        })
        .collect();
    if matched.is_empty() {
        return absent;
    }
    let vals: Vec<f64> = matched.iter().map(|&j| gas[px[j]]).collect();
    let am = match vals.iter().position(|v| v.is_nan()) {
        Some(i) => i,
        None => (1..vals.len()).fold(0, |m, i| if vals[i] > vals[m] { i } else { m }),
    };
    let best = matched[am];
    let p = px[best];
    (z, cs[best], gas[p], gas[p] / error[p])
}

/// `np.dot` of float64 vectors of length 1 or 2 (measured on this NumPy/OpenBLAS build): n == 1 gives the bare
/// product (sign kept); n == 2 gives `(0.0 + a0*b0) + a1*b1` (no FMA; a (-0, -0) sum becomes +0).
fn small_dot(a: &[f64], b: &[f64]) -> f64 {
    if a.len() == 1 { a[0] * b[0] } else { (0.0 + a[0] * b[0]) + a[1] * b[1] }
}

/// `spatial_gas_seed.guess_halpha_flux(wave, gas, error, lsf, good, center)` -> (flux, S/N), NaN pair when missing.
/// Linear weights between the bracketing pixels (`np.searchsorted` left; an exact hit uses one pixel with
/// weight 1). intensity = dot(w, gas), noise = norm(w*error) = sqrt(dot), sigma = dot(w, lsf).
/// Returns `(intensity*sqrt(2*pi))*sigma` and `intensity/noise`.
pub fn guess_halpha_flux(wave: &[f64], gas: &[f64], error: &[f64], lsf: &[f64], good: &[bool], center: f64) -> (f64, f64) {
    let missing = (f64::NAN, f64::NAN);
    if !center.is_finite() || wave.len() < 2 {
        return missing;
    }
    let j = wave.iter().take_while(|&&w| w < center).count(); // searchsorted left (NaN never < center)
    if j == wave.len() {
        return missing;
    }
    let (pixels, weights): (Vec<usize>, Vec<f64>) = if wave[j] == center {
        (vec![j], vec![1.0])
    } else if j == 0 {
        return missing;
    } else {
        let fraction = (center - wave[j - 1]) / (wave[j] - wave[j - 1]);
        (vec![j - 1, j], vec![1.0 - fraction, fraction])
    };
    if !pixels.iter().all(|&p| good[p]) {
        return missing;
    }
    let pick = |v: &[f64]| -> Vec<f64> { pixels.iter().map(|&p| v[p]).collect() };
    let intensity = small_dot(&weights, &pick(gas));
    let we: Vec<f64> = weights.iter().zip(pick(error)).map(|(w, e)| w * e).collect();
    let noise = small_dot(&we, &we).sqrt();
    let sigma = small_dot(&weights, &pick(lsf));
    if !(intensity.is_finite() && noise.is_finite() && noise > 0.0 && sigma.is_finite() && sigma > 0.0) {
        return missing;
    }
    (intensity * (2.0 * std::f64::consts::PI).sqrt() * sigma, intensity / noise)
}

/// Python `int(s, base)` for a str (base 10 or 16): Unicode Nd digits and non-ASCII White_Space are first mapped to
/// ASCII (CPython `_PyUnicode_TransformDecimalAndSpaceToASCII`), then ASCII whitespace is stripped, an optional
/// sign, for base 16 an optional 0x/0X prefix, and single underscores between digits (also right after the prefix)
/// are accepted. Err (ValueError) otherwise, and Err for values beyond i64 (outside the replicated domain).
fn py_int_base(s: &str, base: u32) -> Result<i64, String> {
    let err = || format!("ValueError: invalid literal for int() with base {base}: {s:?}");
    let mapped: String = s.chars().map(|c| if (c as u32) < 128 { c } else if c.is_whitespace() { ' ' } else { nd_to_ascii(c).unwrap_or(c) }).collect();
    let t = mapped.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r'));
    let (neg, t) = match t.as_bytes().first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    let (t, prefixed) = if base == 16 && t.len() >= 2 && (t.starts_with("0x") || t.starts_with("0X")) { (&t[2..], true) } else { (t, false) };
    let t = if prefixed && t.starts_with('_') { &t[1..] } else { t };
    if t.is_empty() || t.starts_with('_') || t.ends_with('_') || t.contains("__") {
        return Err(err());
    }
    let mut v: i64 = 0;
    for c in t.chars().filter(|&c| c != '_') {
        let d = c.to_digit(base).ok_or_else(err)? as i64;
        v = v.checked_mul(base as i64).and_then(|x| x.checked_add(d)).ok_or("OverflowError: beyond i64 (outside domain)")?;
    }
    Ok(if neg { -v } else { v })
}

fn py_int16(s: &str) -> Result<i64, String> { py_int_base(s, 16) }

/// `hex_to_rgb(value)` of `cmapCLC` / `cmaps_CLC` (identical): strip '#' from both ends, then `int(chunk, 16)`
/// for chunks of `len // 3` characters starting at 0, step `len // 3` (the last chunk may be short). Err when
/// `len < 3` (range() step 0) or a chunk is not a base-16 literal. Indices count characters (Python str).
pub fn hex_to_rgb(value: &str) -> Result<Vec<i64>, String> {
    let chars: Vec<char> = value.trim_matches('#').chars().collect();
    let lv = chars.len();
    let step = lv / 3;
    if step == 0 {
        return Err("ValueError: range() arg 3 must not be zero".into());
    }
    (0..lv).step_by(step).map(|i| py_int16(&chars[i..(i + step).min(lv)].iter().collect::<String>())).collect()
}

/// `rgb_to_dec(value)`: `[v / 256 for v in value]` (int true division, correctly rounded).
pub fn rgb_to_dec(value: &[i64]) -> Vec<f64> {
    value.iter().map(|&v| v as f64 / 256.0).collect()
}

/// Python `re` IGNORECASE comparison of one pattern letter (ASCII lowercase) with a subject character, including
/// sre's extra folds for the letters used here: i ~ U+0130/U+0131, s ~ U+017F, k ~ U+212A.
fn re_icase_eq(p: char, c: char) -> bool {
    if c.to_ascii_lowercase() == p {
        return true;
    }
    matches!((p, c), ('i', '\u{130}') | ('i', '\u{131}') | ('s', '\u{17f}') | ('k', '\u{212a}'))
}

fn re_icase_prefix<'a>(s: &'a str, lit: &str) -> Option<&'a str> {
    let mut it = s.char_indices();
    for p in lit.chars() {
        let (_, c) = it.next()?;
        if p == '_' { if c != '_' { return None; } } else if !re_icase_eq(p.to_ascii_lowercase(), c) { return None; }
    }
    Some(it.next().map(|(k, _)| &s[k..]).unwrap_or(""))
}

/// `production_products.MEASUREMENT.match(name)` (re.IGNORECASE, anchored at the start).
fn measurement_match(name: &str) -> bool {
    let rest = re_icase_prefix(name, "e_").unwrap_or(name);
    let first = ["flux_", "vel_", "disp_", "ew_", "sigma_kms_"];
    // (?:e_)? is optional: try with and without the prefix, as the regex backtracks
    if first.iter().any(|l| re_icase_prefix(rest, l).is_some() || re_icase_prefix(name, l).is_some()) {
        return true;
    }
    ["best_method_", "valid_", "blend_", "degen_", "fbound_", "rbound_", "x_sq_", "rms_"].iter().any(|l| re_icase_prefix(name, l).is_some())
}

/// `production_products.compact_measurement(name)` (truthiness of the pinned expression).
pub fn compact_measurement(name: &str) -> bool {
    const IDS: [&str; 4] = ["id", "id_fib", "fiberid", "ID"];
    let primary = name.strip_suffix("_sec").unwrap_or(name);
    if IDS.contains(&name) {
        return true;
    }
    measurement_match(name)
        && !["X_SQ_NP", "RMS_NP", "X_SQ_PM", "RMS_PM", "X_SQ_PEK", "RMS_PEK"].contains(&primary.to_uppercase().as_str())
        && !(primary.starts_with("vel_w_") || primary.starts_with("e_vel_w_"))
        && !(primary.ends_with("_seq") || primary.ends_with("_raw"))
}

/// `production_products.component_column(name, component)`.
pub fn component_column(name: &str, component: i64) -> String {
    if ["id", "id_fib", "fiberid", "ID"].contains(&name) {
        return name.to_string();
    }
    let base = if component == 2 { name.strip_suffix("_sec").unwrap_or(name) } else { name };
    format!("{base}_C{component:02}")
}

/// `production_products.legacy_component_column(name)`.
pub fn legacy_component_column(name: &str) -> String {
    if let Some(s) = name.strip_suffix("_c01") { return s.to_string(); }
    if let Some(s) = name.strip_suffix("_c02") { return format!("{s}_sec"); }
    name.to_string()
}

/// `production_products.compact_extension_name(stem, chunk, component)`.
pub fn compact_extension_name(stem: &str, chunk: i64, component: i64) -> String {
    format!("{stem}_{chunk}_C{component:02}")
}

/// `EMISSION_EXTENSION.fullmatch(name)` followed by `component_extension(name, match)`; None when the name does
/// not match. FITS EXTNAMEs are ASCII, so `\d` reduces to ASCII digits. Err for chunk numbers beyond i64.
pub fn component_extension(name: &str) -> Result<Option<(String, i64)>, String> {
    let rest = match ["NP", "PM", "PEK", "BEST"].iter().find_map(|p| name.strip_prefix(p)) { Some(r) => r, None => return Ok(None) };
    let rest = match rest.strip_prefix("_ELINES_") { Some(r) => r, None => return Ok(None) };
    let rest = match rest.strip_prefix(['B', 'R', 'I']) { Some(r) => r, None => return Ok(None) };
    let start2 = name.len() - rest.len();
    let (sec, digits) = match rest.strip_prefix("_SEC") { Some(d) => (true, d), None => (false, rest) };
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return Ok(None);
    }
    let start3 = name.len() - digits.len();
    let chunk = if digits.is_empty() { 1 } else { digits.parse::<i64>().map_err(|_| "chunk beyond i64".to_string())? };
    let component = if sec { 2 } else { 1 };
    let stem = if sec { &name[..start2] } else { &name[..start3] };
    Ok(Some((compact_extension_name(stem, chunk, component), component)))
}

/// Python `str.strip()` whitespace: Unicode White_Space plus the separators U+001C..U+001F.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// `production_products.compact_average_rows(sources, parameters)` for string arrays (NumPy `astype(str)` of
/// str values; fixed-width unicode drops trailing NULs, so callers pass the stored strings).
pub fn compact_average_rows(sources: &[String], parameters: &[String]) -> Vec<bool> {
    sources.iter().zip(parameters).map(|(s, p)| {
        let (s, p) = (py_strip(s), py_strip(p));
        s != "PM" && !p.starts_with("X_sq") && !p.starts_with("RMS") && !p.ends_with("_seq")
    }).collect()
}

/// Argument of `resolve_output_profile`: None, a str, or any other object (never equal to the two names).
pub enum ProfileArg<'a> { None, Str(&'a str), Other }

/// `production_products.resolve_output_profile(value, debug)`; Err carries the pinned ValueError message.
pub fn resolve_output_profile(value: ProfileArg, debug: bool) -> Result<String, String> {
    match value {
        ProfileArg::None => Ok(if debug { "full" } else { "compact" }.to_string()),
        ProfileArg::Str(s) if s == "full" || s == "compact" => Ok(s.to_string()),
        _ => Err("ValueError: output_profile must be full or compact".into()),
    }
}

/// Argument of `resolve_output_precision`: a Python int/bool (as i64), float, str or other object.
pub enum PrecisionArg<'a> { Int(i64), Float(f64), Str(&'a str), Other }

/// `output_precision.resolve_output_precision(value)`: `value in (32, '32')` -> 32, `value in (64, '64')` -> 64
/// (numeric equality, so 32.0 matches), else ValueError.
pub fn resolve_output_precision(value: PrecisionArg) -> Result<i64, String> {
    let is = |n: i64| match value {
        PrecisionArg::Int(v) => v == n,
        PrecisionArg::Float(v) => v == n as f64,
        PrecisionArg::Str(s) => s == n.to_string(),
        PrecisionArg::Other => false,
    };
    if is(32) { Ok(32) } else if is(64) { Ok(64) } else { Err("ValueError: output_float_precision must be 32 or 64".into()) }
}

/// `output_precision.keep_double(name)`: lower-cased `_` tokens intersect the coordinate/epoch/redshift set, or the
/// key starts with wavelength/redshift/mjd, or `re.search('_z(?![a-z]{2})', key)`.
pub fn keep_double(name: &str) -> bool {
    let key = name.to_lowercase();
    const SET: [&str; 12] = ["ra", "dec", "wl", "wave", "wavelength", "lambda", "mjd", "jd", "time", "epoch", "redshift", "z"];
    if key.split('_').any(|t| SET.contains(&t)) {
        return true;
    }
    if key.starts_with("wavelength") || key.starts_with("redshift") || key.starts_with("mjd") {
        return true;
    }
    let c: Vec<char> = key.chars().collect();
    (0..c.len().saturating_sub(1)).any(|i| {
        c[i] == '_' && c[i + 1] == 'z' && !(i + 4 <= c.len() && c[i + 2].is_ascii_lowercase() && c[i + 3].is_ascii_lowercase())
    })
}

/// `pointing_type.lv_result` / `other_result`: the classification record (values passed through).
#[derive(Clone, Debug, PartialEq)]
pub struct PointingResult { pub kind: &'static str, pub name: Option<String>, pub redshift: Option<f64>, pub source: String }

/// `lv_result(name, redshift, source)`.
pub fn lv_result(name: &str, redshift: f64, source: &str) -> PointingResult {
    PointingResult { kind: "lv", name: Some(name.to_string()), redshift: Some(redshift), source: source.to_string() }
}

/// `other_result(source)`.
pub fn other_result(source: &str) -> PointingResult {
    PointingResult { kind: "other", name: None, redshift: None, source: source.to_string() }
}

/// Zero code points of the Unicode 15.0 (CPython 3.12) decimal-digit (Nd) runs; each run holds digits 0..9.
const ND_ZEROS: [u32; 68] = [0x30,0x660,0x6f0,0x7c0,0x966,0x9e6,0xa66,0xae6,0xb66,0xbe6,0xc66,0xce6,0xd66,0xde6,0xe50,0xed0,0xf20,0x1040,0x1090,0x17e0,0x1810,0x1946,0x19d0,0x1a80,0x1a90,0x1b50,0x1bb0,0x1c40,0x1c50,0xa620,0xa8d0,0xa900,0xa9d0,0xa9f0,0xaa50,0xabf0,0xff10,0x104a0,0x10d30,0x11066,0x110f0,0x11136,0x111d0,0x112f0,0x11450,0x114d0,0x11650,0x116c0,0x11730,0x118e0,0x11950,0x11c50,0x11d50,0x11da0,0x11f50,0x16a60,0x16ac0,0x16b50,0x1d7ce,0x1d7d8,0x1d7e2,0x1d7ec,0x1d7f6,0x1e140,0x1e2f0,0x1e4f0,0x1e950,0x1fbf0];

/// CPython's `_PyUnicode_TransformDecimalAndSpaceToASCII` digit mapping: an Nd character -> its ASCII digit.
fn nd_to_ascii(c: char) -> Option<char> {
    let u = c as u32;
    ND_ZEROS.iter().find(|&&z| u >= z && u < z + 10).map(|&z| char::from(b'0' + (u - z) as u8))
}

/// Python `float(str)`: Unicode decimal digits map to ASCII; Unicode White_Space is stripped (U+001C..U+001F are
/// not); then a sign, decimal/exponent forms with single underscores between digits, or inf/infinity/nan in any
/// case. None for ValueError.
pub fn py_float_str(s: &str) -> Option<f64> {
    let mapped: String = s.chars().map(|c| if c.is_whitespace() { ' ' } else { nd_to_ascii(c).unwrap_or(c) }).collect();
    let t = mapped.trim_matches(' ');
    let b: Vec<char> = t.chars().collect();
    for (k, &c) in b.iter().enumerate() {
        if !c.is_ascii() || c == ' ' { return None; }
        if c == '_' && !(k > 0 && k + 1 < b.len() && b[k - 1].is_ascii_digit() && b[k + 1].is_ascii_digit()) {
            return None;
        }
    }
    let clean: String = b.iter().filter(|&&c| c != '_').collect();
    let low = clean.to_ascii_lowercase();
    let body = low.strip_prefix(['+', '-']).unwrap_or(&low);
    if ["inf", "infinity", "nan"].contains(&body) {
        let v = if body == "nan" { f64::NAN } else { f64::INFINITY };
        return Some(if low.starts_with('-') { -v } else { v });
    }
    if body.is_empty() || body.starts_with(['+', '-']) || !body.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '+' | '-')) { return None; }
    clean.parse::<f64>().ok()
}

/// Argument of `pointing_type.number`.
pub enum NumberArg<'a> { Masked, None, Float(f64), Int(i64), Str(&'a str) }

/// `pointing_type.number(value)`: NaN for masked values and for float() TypeError/ValueError.
pub fn pointing_number(value: NumberArg) -> f64 {
    match value {
        NumberArg::Masked | NumberArg::None => f64::NAN,
        NumberArg::Float(v) => v,
        NumberArg::Int(v) => v as f64,
        NumberArg::Str(s) => py_float_str(s).unwrap_or(f64::NAN),
    }
}

/// Primary-header `EXPOSURE` value as `bin_frame._exposure_number` sees it (`header.get('EXPOSURE', '')`).
pub enum HeaderValue<'a> { Missing, Int(i64), Float(f64), Bool(bool), Str(&'a str) }

/// `bin_frame._exposure_number(source, header)` with `name` = `source.name`:
/// - first `(?<!\d)\d{8}(?!\d)` match in the name, where `\d` is any Unicode Nd digit and the match keeps the
///   original characters;
/// - otherwise `str(EXPOSURE).strip()` must fullmatch `[0-9]{1,8}`, and is returned `zfill(8)`;
/// - otherwise the pinned ValueError.
pub fn exposure_number(name: &str, exposure: HeaderValue) -> Result<String, String> {
    let c: Vec<char> = name.chars().collect();
    let dig = |ch: char| nd_to_ascii(ch).is_some();
    let mut i = 0;
    while i + 8 <= c.len() {
        if (i == 0 || !dig(c[i - 1])) && c[i..i + 8].iter().all(|&ch| dig(ch)) && (i + 8 == c.len() || !dig(c[i + 8])) {
            return Ok(c[i..i + 8].iter().collect());
        }
        i += 1;
    }
    let text = match exposure {
        HeaderValue::Missing => String::new(),
        HeaderValue::Int(v) => v.to_string(),
        HeaderValue::Float(v) => crate::npcompat::py_repr_f64(v),
        HeaderValue::Bool(b) => if b { "True".into() } else { "False".into() },
        HeaderValue::Str(s) => s.to_string(),
    };
    let v = py_strip(&text);
    if !(1..=8).contains(&v.len()) || !v.bytes().all(|b| b.is_ascii_digit()) {
        return Err("ValueError: Need an eight-digit exposure number in the filename or a valid primary EXPOSURE".into());
    }
    Ok(format!("{v:0>8}"))
}

/// Python `str(int(x))` for a float: ValueError for NaN, OverflowError for inf. Integral f64 values beyond i64
/// are printed exactly (Rust fixed-precision formatting is exact, like Python's arbitrary-precision int).
fn py_int_float_str(x: f64) -> Result<String, String> {
    if x.is_nan() { return Err("ValueError: cannot convert float NaN to integer".into()); }
    if x.is_infinite() { return Err("OverflowError: cannot convert float infinity to integer".into()); }
    let t = x.trunc();
    if (-9223372036854775808.0..9223372036854775808.0).contains(&t) { Ok((t as i64).to_string()) } else { Ok(format!("{t:.0}")) }
}

/// Python text-mode `readline()` split of a file read with universal newlines.
fn py_lines(text: &str) -> Vec<String> {
    let t = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = vec![];
    let mut rest = t.as_str();
    while !rest.is_empty() {
        match rest.find('\n') { Some(k) => { out.push(rest[..=k].to_string()); rest = &rest[k + 1..]; } None => { out.push(rest.to_string()); rest = ""; } }
    }
    out
}

/// `tools.redshift_config(input_config, redshift, output_config)` on the config text. Returns `(stdout, file)`:
/// with no output file, everything goes to stdout; otherwise stdout only gets the `NC=` line. On an error the
/// already-written prefix is returned with the Err (Python leaves it in the stream / file; the file is not closed
/// explicitly). Each system line has its first two fields scaled as `str(int(int(f) * (1 + z)))`.
pub fn redshift_config(text: &str, redshift: f64, to_file: bool) -> (String, String, Result<(), String>) {
    let (mut so, mut fo) = (String::new(), String::new());
    let lines = py_lines(text);
    let mut it = lines.into_iter();
    let mut next = || it.next().unwrap_or_default();
    macro_rules! out { ($s:expr) => { if to_file { fo.push_str(&$s) } else { so.push_str(&$s) } } }
    for _ in 0..3 { let l = next(); out!(l); }
    let line = next();
    let n = match py_int_base(&line, 10) { Ok(n) => n, Err(e) => return (so, fo, Err(e)) };
    out!(line);
    so.push_str(&format!("NC={n}\n"));
    let zf = 1.0 + redshift;
    for _ in 0..n.max(0) {
        let line = next();
        let mut sl: Vec<String> = line.split(' ').map(|x| x.to_string()).collect();
        for k in 0..2 {
            if k >= sl.len() { return (so, fo, Err("IndexError: list index out of range".into())); }
            let r = py_int_base(&sl[k], 10).and_then(|v| py_int_float_str(v as f64 * zf));
            match r { Ok(v) => sl[k] = v, Err(e) => return (so, fo, Err(e)) }
        }
        out!(sl.join(" "));
    }
    let rest: Vec<String> = std::iter::from_fn(|| { let l = next(); if l.is_empty() { None } else { Some(l) } }).collect();
    out!(rest.join(" ").replace("\n ", "\n"));
    (so, fo, Ok(()))
}

/// `dap_tools.make_line(wave, r1, sci, wl_shift_vel, whichone)`. `r1` is (nfib, nw) C order, `sci` holds fibre indices
/// (Python fancy indexing, negative allowed), and `whichone` is the Python key. Each band sums
/// `np.sum(r1[:, iis], axis=1)` over the strictly masked columns. The fancy-indexed copy is F-ordered, so the sum is
/// sequential over columns from +0.0, or pairwise (`np_sum`) for a single fibre. An unknown key returns Ok(None) (Python returns None); an out-of-range index returns Err
/// (IndexError).
pub fn make_line<T: crate::npcompat::Real>(wave: &[f64], r1: &[T], sci: &[i64], wl_shift_vel: f64, whichone: &str) -> Result<Option<Vec<T>>, String> {
    make_line_core(wave.len(), &|j, lo, hi| wave[j] > lo && wave[j] < hi, r1, sci, wl_shift_vel, whichone)
}

/// `make_line` with a float32 `wave` (e.g. a FITS WAVE plane): `wave > 6560 + v/3e5*6560` compares a float32 array
/// with a weak Python float, so NumPy casts the bound to float32 and compares in float32.
pub fn make_line_wave_f32<T: crate::npcompat::Real>(wave: &[f32], r1: &[T], sci: &[i64], wl_shift_vel: f64, whichone: &str) -> Result<Option<Vec<T>>, String> {
    make_line_core(wave.len(), &|j, lo, hi| wave[j] > lo as f32 && wave[j] < hi as f32, r1, sci, wl_shift_vel, whichone)
}

/// The body of `make_line`; `inside(j, lo_bound, hi_bound)` is the strict band test in the dtype of `wave`.
fn make_line_core<T: crate::npcompat::Real>(nw: usize, inside: &dyn Fn(usize, f64, f64) -> bool, r1: &[T], sci: &[i64], wl_shift_vel: f64,
                                         whichone: &str) -> Result<Option<Vec<T>>, String> {
    let nfib = if nw == 0 { 0 } else { r1.len() / nw };
    let band = |lo: f64, hi: f64| -> Result<Vec<T>, String> {
        let idx: Vec<usize> = (0..nw).filter(|&j| inside(j, lo + wl_shift_vel / 300000.0 * lo, hi + wl_shift_vel / 300000.0 * hi)).collect();
        // r1[:, iis] is an F-ordered copy: with nfib > 1, np.sum(axis=1) adds the columns in order from +0.0; with one
        // fibre the copy is also C-contiguous and NumPy uses its pairwise row sum
        let sums: Vec<T> = (0..nfib).map(|f| {
            let row: Vec<T> = idx.iter().map(|&j| r1[f * nw + j]).collect();
            if nfib == 1 { crate::npcompat::np_sum(&row) } else { row.iter().fold(T::ZERO, |a, &b| a + b) }
        }).collect();
        sci.iter().map(|&s| {
            let k = if s < 0 { s + nfib as i64 } else { s };
            if k < 0 || k >= nfib as i64 { Err(format!("IndexError: index {s} is out of bounds for axis 0 with size {nfib}")) } else { Ok(sums[k as usize]) }
        }).collect()
    };
    // Python evaluates every band before choosing (all IndexErrors surface regardless of the key)
    let ha = band(6560.0, 6570.0)?; let ha_cont = band(6600.0, 6610.0)?;
    let sii1 = band(6715.0, 6725.0)?; let sii2 = band(6730.0, 6740.0)?; let _sii_cont = band(6700.0, 6710.0)?;
    let siii = band(9065.0, 9075.0)?; let oiii = band(5000.0, 5015.0)?;
    let o4363 = band(4360.0, 4365.0)?; let o4363c = band(4375.0, 4380.0)?; let oii = band(3720.0, 3732.0)?;
    let n5755 = band(5752.0, 5758.0)?; let n5755c = band(5710.0, 5715.0)?; let n5755c2 = band(5770.0, 5775.0)?;
    let r = band(5500.0, 6900.0)?;
    let zip = |a: &[T], b: &[T], f: &dyn Fn(T, T) -> T| a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect::<Vec<T>>();
    Ok(match whichone {
        "ha" => Some(ha),
        "ha_sub" => Some(zip(&ha, &ha_cont, &|a, b| a - b)),
        "sii" => Some(zip(&sii1, &sii2, &|a, b| a + b)),
        "sii_ratio" => Some(zip(&sii1, &sii2, &|a, b| if a + b < T::from_f64(10.0) { T::NAN } else { a / b })),
        "siii" => Some(siii),
        "oiii" => Some(oiii),
        "oii" => Some(oii),
        "oiii4363" => Some(zip(&o4363, &o4363c, &|a, b| a - b)),
        "nii5755" => Some((0..n5755.len()).map(|k| n5755[k] - (n5755c[k] + n5755c2[k]) / T::from_f64(2.0)).collect()),
        "r_cont" => Some(r),
        _ => None,
    })
}

/// `cube_io._spatial_cube_invalid_mask`: invalid = non-finite or zero flux, or non-finite or non-positive error;
/// binary dilation with a 1 x (2r+1) x (2r+1) footprint (outside the cube counts as valid), cut to the ROI. The
/// wavelength blocking cannot change the result (the footprint is one plane deep), but its argument check is kept.
/// Returns (mask in (nw, y1-y0, x1-x0) C order, count of initially invalid ROI pixels); errors follow the Python
/// check order.
#[allow(clippy::too_many_arguments)]
pub fn spatial_cube_invalid_mask(flux: &[f64], error: &[f64], nw: usize, ny: usize, nx: usize, x0: i64, x1: i64, y0: i64,
                                 y1: i64, radius: i64, wavelength_block: i64) -> Result<(Vec<bool>, i64), String> {
    if flux.len() != error.len() || flux.len() != nw * ny * nx {
        return Err("flux and error cubes must have identical 3D shape".into());
    }
    if !(0 <= x0 && x0 < x1 && x1 <= nx as i64 && 0 <= y0 && y0 < y1 && y1 <= ny as i64) {
        return Err("cube mask ROI exceeds the input cube dimensions".into());
    }
    if radius < 0 {
        return Err("spatial mask radius must be a nonnegative integer".into());
    }
    if wavelength_block < 1 {
        return Err("wavelength_block must be positive".into());
    }
    let bad = |i: usize| !flux[i].is_finite() || flux[i] == 0.0 || !error[i].is_finite() || error[i] <= 0.0;
    let (nyi, nxi) = (ny as i64, nx as i64);
    let mut mask = Vec::with_capacity(nw * ((y1 - y0) * (x1 - x0)) as usize);
    let mut initially = 0i64;
    for w in 0..nw {
        let plane = w * ny * nx;
        for y in y0..y1 {
            for x in x0..x1 {
                if bad(plane + (y * nxi + x) as usize) {
                    initially += 1;
                }
                let mut hit = false;
                'n: for yy in (y - radius).max(0)..=(y + radius).min(nyi - 1) {
                    for xx in (x - radius).max(0)..=(x + radius).min(nxi - 1) {
                        if bad(plane + (yy * nxi + xx) as usize) {
                            hit = true;
                            break 'n;
                        }
                    }
                }
                mask.push(hit);
            }
        }
    }
    Ok((mask, initially))
}

/// NumPy median helpers used by `gaia_stars.limits`, on the NaN-free values `v`.
fn np_median_sorted(mut v: Vec<f64>) -> f64 {
    // np.median of a 1-D array: NaN -> NaN; odd -> 0.0 + mid; even -> ((0.0 + lo) + hi) / 2.0
    if v.is_empty() {
        // mean of an empty array: 0.0 / 0.0 at run time, the x86 default NaN (sign bit set)
        return f64::from_bits(0xfff8_0000_0000_0000);
    }
    // _median_nancheck returns the NaN element itself (sign and payload kept, e.g. -NaN from inf - inf)
    if let Some(&nan) = v.iter().rev().find(|x| x.is_nan()) {
        return nan;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = v.len();
    if k % 2 == 1 { (0.0 + v[k / 2]) / 1.0 } else { ((0.0 + v[k / 2 - 1]) + v[k / 2]) / 2.0 }
}

fn nanmedian_row(vals: Vec<f64>, axis_len: usize) -> f64 {
    // np.nanmedian(..., axis=1): axis length < 600 -> np.ma.median ((0.0 + lo) + hi) / 2 with lo = hi for odd counts;
    // otherwise np.median of the NaN-free values
    if vals.is_empty() {
        return f64::NAN;
    }
    if axis_len >= 600 {
        return np_median_sorted(vals);
    }
    let mut v = vals;
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = v.len();
    let (lo, hi) = if k % 2 == 1 { (v[k / 2], v[k / 2]) } else { (v[k / 2 - 1], v[k / 2]) };
    ((0.0 + lo) + hi) / 2.0
}

/// `gaia_stars.limits(flux, error, bad)` on (n, ncol) C-order arrays: per-row continuum (masked nanmedian), the
/// 3-sigma statistical and scatter flux limits, and their Gaia G magnitudes (G_ZERO = 25000000.0).
pub fn gaia_limits(flux: &[f64], error: &[f64], bad: &[bool], ncol: usize) -> (Vec<f64>, f64, f64, f64, f64) {
    let n = if ncol == 0 { 0 } else { flux.len() / ncol };
    let valid = |i: usize| !bad[i] && flux[i].is_finite() && error[i].is_finite() && error[i] > 0.0;
    let mut continuum = vec![f64::NAN; n];
    let mut cnt = vec![0usize; n];
    for r in 0..n {
        let vals: Vec<f64> = (r * ncol..(r + 1) * ncol).filter(|&i| valid(i)).map(|i| flux[i]).collect();
        cnt[r] = vals.len();
        if !vals.is_empty() {
            continuum[r] = nanmedian_row(vals, ncol);
        }
    }
    let good: Vec<usize> = (0..n).filter(|&r| cnt[r] > 0).collect();
    if good.is_empty() {
        return (continuum, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let per: Vec<f64> = good.iter().map(|&r| {
        let e: Vec<f64> = (r * ncol..(r + 1) * ncol).filter(|&i| valid(i)).map(|i| error[i]).collect();
        nanmedian_row(e, ncol) / (cnt[r] as f64).sqrt()
    }).collect();
    let stat = 3.0 * np_median_sorted(per);
    // np.nanquantile(continuum, 0.9), linear method
    let mut c: Vec<f64> = continuum.iter().copied().filter(|x| !x.is_nan()).collect();
    c.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = if c.is_empty() { f64::NAN } else {
        let g = (c.len() - 1) as f64 * 0.9;
        let lo = g.floor() as usize;
        let hi = (lo + 1).min(c.len() - 1);
        let t = g - lo as f64;
        let (a, b) = (c[lo], c[hi]);
        let d = b - a;
        if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
    };
    let faint: Vec<f64> = good.iter().map(|&r| continuum[r]).filter(|&x| x <= q).collect();
    let mf = np_median_sorted(faint.clone());
    let scat = (3.0 * 1.4826) * np_median_sorted(faint.iter().map(|&f| (f - mf).abs()).collect());
    let mag = |f: f64| if f > 0.0 { -2.5 * (f / 25000000.0).log10() } else { f64::NAN };
    (continuum, stat, scat, mag(stat), mag(scat))
}

/// `dap_tools.find_continuum(spec_s, niter, thresh, median_box_max, median_box_min)`: iterative continuum mask from
/// the pyFIT3D running median, then adaptive smoothing; np.interp over the surviving pixels, and a final SciPy
/// 'reflect' median filter when median_box_min > 3. An empty mask makes np.interp raise ValueError ("array of sample
/// points is empty"). The SciPy filter is exact for finite data, which the final np.interp guarantees.
pub fn find_continuum(spec: &[f64], niter: usize, thresh: f64, median_box_max: i64, median_box_min: i64) -> Result<Vec<f64>, String> {
    use crate::npcompat::np_interp;
    let n = spec.len();
    let org = spec.to_vec();
    let mut s = spec.to_vec();
    let mut median_box = median_box_max;
    // np.nanmin: the smallest non-NaN value (NaN for all-NaN input); lim = -1 * |nanmin|
    let nanmin = spec.iter().copied().filter(|x| !x.is_nan()).fold(f64::NAN, |m, x| if m.is_nan() || x < m { x } else { m });
    let lim = -1.0 * nanmin.abs();
    let mut mask: Vec<bool> = s.iter().map(|&x| x > lim).collect();
    if median_box < 0 {
        return Err("negative median box is outside the modelled domain".into());
    }
    let mut m = crate::redshift::st_median_filter(median_box as usize, &s);
    let pixels: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let count = |mk: &[bool]| mk.iter().filter(|&&b| b).count();
    let mut len_in = count(&mask);
    let interp_masked = |vals: &[f64], mk: &[bool]| -> Result<Vec<f64>, String> {
        let xp: Vec<f64> = (0..n).filter(|&i| mk[i]).map(|i| pixels[i]).collect();
        if xp.is_empty() {
            return Err("ValueError: array of sample points is empty".into());
        }
        let fp: Vec<f64> = (0..n).filter(|&i| mk[i]).map(|i| vals[i]).collect();
        Ok(np_interp(&pixels, &xp, &fp))
    };
    for _ in 0..niter {
        for i in 0..n {
            let ratio = if s[i] != 0.0 { m[i] / s[i] } else { 0.0 };
            mask[i] = mask[i] && ratio > thresh;
        }
        let l = count(&mask);
        if l == len_in {
            break;
        }
        len_in = l;
        s = interp_masked(&s, &mask)?;
        m = adaptive_smooth(&s, median_box as f64, median_box_max as f64);
        median_box = (median_box as f64 * 0.5) as i64;
        if median_box < median_box_min {
            median_box = median_box_min;
        }
    }
    let s = interp_masked(&org, &mask)?;
    if median_box_min > 3 {
        Ok(crate::npcompat::median_filter_rows(&s, n.max(1), median_box_min as usize))
    } else {
        Ok(s)
    }
}

/// `pyFIT3D tools.vel_eline(flux, wave, nsearch, imin, wave_ref, set_first_peak)` for nsearch >= 1. The pinned quirks
/// are kept: the `set_first_peak` test reads `flux[j - i]` with the stale inner-loop index from the previous j
/// (0 at first, then nsearch - 1); `dmin = 0` never rejects; and the velocity is re-evaluated every iteration from the
/// peaks found so far. mean/std use NumPy pairwise sums (std ddof = 1).
pub fn vel_eline(flux: &[f64], wave: &[f64], nsearch: usize, imin: f64, wave_ref: f64, set_first_peak: bool) -> Result<(f64, i64, i64), String> {
    use crate::npcompat::np_sum;
    const C: f64 = 299792.458;
    let n = flux.len();
    if nsearch == 0 || wave.len() < 2 {
        return Err("nsearch >= 1 and two wavelengths are required (other inputs index outside the pinned domain)".into());
    }
    let fin: Vec<f64> = flux.iter().copied().filter(|x| x.is_finite()).collect();
    let mut y_max = -1e12;
    let mut y_min = 1e12;
    let above: Vec<f64> = fin.iter().copied().filter(|&x| x > y_max).collect();
    if !above.is_empty() {
        y_max = above.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    let below: Vec<f64> = fin.iter().copied().filter(|&x| x < y_min).collect();
    if !below.is_empty() {
        y_min = below.iter().copied().fold(f64::INFINITY, f64::min);
    }
    let (crval, cdelt) = (wave[0], wave[1] - wave[0]);
    let med = np_sum(flux) / n as f64;
    let dev: Vec<f64> = flux.iter().map(|&x| { let d = x - med; d * d }).collect();
    let sig = (np_sum(&dev) / (n as f64 - 1.0)).sqrt();
    let (mut vel, mut mask_out, mut npeaks) = (0.0f64, 0i64, 0i64);
    let mut i = 0usize;
    let mut pix: Vec<usize> = vec![];
    let mut peak_y_max: Vec<f64> = vec![];
    let hi = n.saturating_sub(nsearch);
    for j in nsearch..hi {
        let mut peak = if set_first_peak { flux[j - i] > med + 2.0 * sig } else { true };
        for ii in 0..nsearch {
            i = ii;
            if flux[j - ii] < flux[j - ii - 1] { peak = false; }
            if flux[j + ii] < flux[j + ii + 1] { peak = false; }
        }
        if peak && flux[j] < imin * y_max { peak = false; }
        if peak && npeaks > 0 && (j as i64 - pix[npeaks as usize - 1] as i64) < 0 { peak = false; }
        if peak {
            pix.push(j);
            // black_box keeps the negations as written: LLVM may fold (-a) + b into b - a, which changes the sign
            // of a NaN that NumPy propagates
            let (fa, fb, fc) = std::hint::black_box((-flux[j - 1], -flux[j], -flux[j + 1]));
            let den = fa + fc - 2.0 * fb;
            let par = if den != 0.0 { (j + 1) as f64 - 1.0 * ((fc - fb) / den + 0.5) } else { 0.0 };
            peak_y_max.push(par);
            npeaks += 1;
        }
        if y_max > y_min && y_min != 0.0 {
            let wp = |k: usize| crval + cdelt * peak_y_max[k];
            match npeaks {
                1 => { vel = (wp(0) / wave_ref - 1.0) * C; mask_out = 1; }
                2 => { vel = (wp(0) / wave_ref - 1.0) * C; mask_out = 2; }
                3 => { vel = (wp(1) / wave_ref - 1.0) * C; mask_out = 2; }
                _ => {}
            }
        }
    }
    Ok((vel, mask_out, npeaks))
}

/// `dap_tools.find_redshift_spec(wave, spec, w_min, w_max, w_min_ne, w_max_ne, w_ref, do_plot, z_min, z_max, d_z, ds)`
/// -> (z, stdout lines).
/// - The threshold is `50*nanstd(spec[w_min-60 < wave < w_min-30])/nanmax(spec[mask_w])`, clipped to [0.1, 0.8]
///   (NaN stays NaN).
/// - Peaks come from `peak_finder(wave[mask_w], spec[mask_w]/nanmax, 1, dmin=2)`, keeping flux > threshold. The
///   `# f_peaks auto_redshift` line uses NumPy `str(ndarray)`.
/// - `find_redshift` (default ds 0.5) runs when fewer than 1.5*len(w_ref) peaks remain, with `(6562.85, 6562.85)`
///   for at most one peak. Otherwise z = z_min.
/// - `ds` and `w_min_ne`/`w_max_ne` are unused by the reference. `do_plot` (matplotlib) is refused.
#[allow(clippy::too_many_arguments)]
pub fn find_redshift_spec(wave: &[f64], spec: &[f64], w_min: f64, w_max: f64, w_ref: &[f64], do_plot: bool, z_min: f64,
                          z_max: f64, d_z: f64) -> Result<(f64, Vec<String>), String> {
    if do_plot { return Err("Unsupported: find_redshift_spec do_plot (matplotlib) not ported".into()); }
    let sel = |lo: f64, hi: f64| -> Vec<usize> { (0..wave.len()).filter(|&i| wave[i] > lo && wave[i] < hi).collect() };
    let mw = sel(w_min, w_max);
    let mb = sel(w_min - 60.0, w_min - 30.0);
    let std_dev = crate::elines::nanstd_ddof(&mb.iter().map(|&i| spec[i]).collect::<Vec<_>>(), 0);
    if mw.is_empty() { return Err("ValueError: zero-size array to reduction operation fmax which has no identity".into()); }
    // np.nanmax: fmax reduction, NaN only when every value is NaN
    let nanmax = mw.iter().map(|&i| spec[i]).fold(f64::NAN, f64::max);
    let mut thr = 50.0 * std_dev / nanmax;
    if thr < 0.1 { thr = 0.1; }
    if thr > 0.8 { thr = 0.8; }
    let w: Vec<f64> = mw.iter().map(|&i| wave[i]).collect();
    let f: Vec<f64> = mw.iter().map(|&i| spec[i] / nanmax).collect();
    let mut log = Vec::new();
    let pk = crate::redshift::peak_finder(&w, &f, 1, thr, 2, false, &mut log);
    let keep: Vec<usize> = (0..pk.flux.len()).filter(|&k| pk.flux[k] > thr).collect();
    let f_peaks: Vec<f64> = keep.iter().map(|&k| pk.flux[k]).collect();
    let w_peaks: Vec<f64> = keep.iter().map(|&k| pk.wave_hyperb[k]).collect();
    let out = vec![format!("# f_peaks auto_redshift : {} using threshold: {}", crate::np_arrayprint::array_str_f64(&f_peaks),
                           crate::npcompat::py_repr_f64(thr))];
    let z = if (f_peaks.len() as f64) < 1.5 * w_ref.len() as f64 {
        let q = (z_max - z_min) / d_z;
        if q.is_nan() { return Err("ValueError: arange: cannot compute length".into()); }
        if q.is_infinite() { return Err("Unsupported: np.arange with an infinite length".into()); }
        if np_arange(z_min, z_max, d_z).is_empty() { return Err("ValueError: attempt to get argmax of an empty sequence".into()); }
        if f_peaks.len() > 1 { find_redshift(&w_peaks, w_ref, z_min, z_max, d_z, 0.5) }
        else { find_redshift(&w_peaks, &[6562.85, 6562.85], z_min, z_max, d_z, 0.5) }
    } else { z_min };
    Ok((z, out))
}
