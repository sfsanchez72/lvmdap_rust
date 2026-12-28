//! `lvmdap.cmapCLC` / `lvmdap.cmaps_CLC`: `get_continuous_cmap`, `vel_cmap`, `vel_map`, `vel_map_CLC`, and the
//! part of matplotlib 3.11 `LinearSegmentedColormap` they rely on.
//!
//! Replicated:
//! - `get_continuous_cmap(hex_list, float_list)`:
//!   - `rgb_to_dec(hex_to_rgb(h))` per colour (`crate::recipe_ports`);
//!   - a falsy `float_list` (None or empty) becomes `list(np.linspace(0, 1, n))`;
//!   - one `[x, v, v]` row per float per channel (IndexError when `float_list` is longer than `hex_list`);
//!   - `LinearSegmentedColormap('my_cmp', segmentdata=cdict, N=256)`.
//! - `_create_lookup_table(N, data, gamma=1)`:
//!   - the x[0]/x[-1] and increasing-order ValueErrors (raised when the colormap is first used);
//!   - `searchsorted` (side left) and the `distance` formula, so repeated x give 0/0 = NaN;
//!   - `np.clip` to [0, 1] (NaN kept).
//! - The LUT has N + 3 rows: alpha 1, then under = lut[0], over = lut[N-1], bad = (0, 0, 0, 0).
//! - `Colormap.__call__(X, alpha=None, bytes)` on float or integer arrays:
//!   - floats are scaled by N, with N mapped to N-1;
//!   - the under/over/bad masks are computed before the `astype(int)` truncation;
//!   - `take(mode='clip')`; with `bytes`, `(lut * 255).astype(uint8)`.
//! Refused (Unsupported): alpha arguments, masked arrays and the scalar tuple form (callers pass arrays).

use crate::recipe_ports::{hex_to_rgb, rgb_to_dec};

/// `np.linspace(start, stop, num)` (endpoint=True, float64), as `stellar_grid::np_linspace` (that module needs
/// the openblas64 feature).
fn np_linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 { return vec![]; }
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num).map(|i| if step == 0.0 { (i as f64 / div) * delta + start } else { i as f64 * step + start }).collect();
    if num > 1 { y[num - 1] = stop; }
    y
}

/// A `LinearSegmentedColormap` built from (x, y0, y1) rows per channel (no alpha channel).
#[derive(Clone, Debug)]
pub struct LinearSegmentedColormap { pub name: String, pub n: usize, pub segments: [Vec<[f64; 3]>; 3] }

/// `_create_lookup_table(N, data, gamma=1.0)` for an (M, 3) table.
pub fn create_lookup_table(n: usize, data: &[[f64; 3]]) -> Result<Vec<f64>, String> {
    if data.is_empty() { return Err("IndexError: index 0 is out of bounds for axis 0 with size 0".into()); }
    let x: Vec<f64> = data.iter().map(|r| r[0]).collect();
    let (y0, y1): (Vec<f64>, Vec<f64>) = data.iter().map(|r| (r[1], r[2])).unzip();
    if x[0] != 0.0 || x[x.len() - 1] != 1.0 { return Err("ValueError: data mapping points must start with x=0 and end with x=1".into()); }
    if x.windows(2).any(|w| w[1] - w[0] < 0.0) { return Err("ValueError: data mapping points must have x in increasing order".into()); }
    let clip = |v: f64| if v.is_nan() { v } else { v.max(0.0).min(1.0) };
    if n == 1 { return Ok(vec![clip(y0[y0.len() - 1])]); }
    let nm1 = (n - 1) as f64;
    let xs: Vec<f64> = x.iter().map(|v| v * nm1).collect();
    // ** 1.0 is exact
    let xind: Vec<f64> = np_linspace(0.0, 1.0, n).iter().map(|v| nm1 * v).collect();
    let mut lut = Vec::with_capacity(n);
    lut.push(y1[0]);
    for &xi in &xind[1..n - 1] {
        // np.searchsorted(x, xi, side='left'): first index with x[i] >= xi (NaN sorts last)
        let ind = xs.iter().position(|&v| !(v < xi)).unwrap_or(xs.len());
        // numpy indexes x[ind - 1] with ind == 0 as x[-1] and ind == len as out of bounds (IndexError)
        if ind == xs.len() { return Err(format!("IndexError: index {ind} is out of bounds for axis 0 with size {}", xs.len())); }
        let im1 = if ind == 0 { xs.len() - 1 } else { ind - 1 };
        let distance = (xi - xs[im1]) / (xs[ind] - xs[im1]);
        lut.push(distance * (y0[ind] - y1[im1]) + y1[im1]);
    }
    lut.push(y0[y0.len() - 1]);
    Ok(lut.into_iter().map(clip).collect())
}

/// Input of `Colormap.__call__`: a float or an integer array.
#[derive(Clone, Debug)]
pub enum CmapInput { F64(Vec<f64>), I64(Vec<i64>) }

/// Output: float RGBA rows, or uint8 rows with `bytes=True`.
#[derive(Clone, Debug, PartialEq)]
pub enum Rgba { F64(Vec<[f64; 4]>), U8(Vec<[u8; 4]>) }

impl LinearSegmentedColormap {
    /// `self._lut` after `_init()`: N + 3 rows.
    pub fn lut(&self) -> Result<Vec<[f64; 4]>, String> {
        let mut ch = Vec::new();
        for s in &self.segments { ch.push(create_lookup_table(self.n, s)?); }
        let mut lut: Vec<[f64; 4]> = (0..self.n).map(|i| [ch[0][i], ch[1][i], ch[2][i], 1.0]).collect();
        let (first, last) = (lut[0], lut[self.n - 1]);
        lut.push(first);
        lut.push(last);
        lut.push([0.0; 4]);
        Ok(lut)
    }

    /// `cmap(X, bytes=bytes)` for a 1-D array.
    pub fn call(&self, x: &CmapInput, bytes: bool) -> Result<Rgba, String> {
        let lut = self.lut()?;
        let n = self.n as i64;
        let (iu, io, ib) = (n, n + 1, n + 2);
        let idx: Vec<i64> = match x {
            CmapInput::F64(v) => v.iter().map(|&x0| {
                let mut xa = x0 * n as f64;
                if xa == n as f64 { xa = (n - 1) as f64; }
                if xa.is_nan() { ib }
                else if xa < 0.0 { iu }
                else if xa >= n as f64 { io }
                else { xa as i64 } // truncation of a value in [0, N)
            }).collect(),
            CmapInput::I64(v) => v.iter().map(|&k| if k < 0 { iu } else if k >= n { io } else { k }).collect(),
        };
        let take = |k: i64| k.clamp(0, lut.len() as i64 - 1) as usize;
        Ok(if bytes {
            Rgba::U8(idx.iter().map(|&k| { let r = lut[take(k)]; r.map(|c| (c * 255.0) as u8) }).collect())
        } else {
            Rgba::F64(idx.iter().map(|&k| lut[take(k)]).collect())
        })
    }
}

/// `get_continuous_cmap(hex_list, float_list=None)`.
pub fn get_continuous_cmap(hex_list: &[&str], float_list: Option<&[f64]>) -> Result<LinearSegmentedColormap, String> {
    let rgb: Vec<Vec<f64>> = hex_list.iter().map(|h| hex_to_rgb(h).map(|v| rgb_to_dec(&v))).collect::<Result<_, _>>()?;
    let fl: Vec<f64> = match float_list {
        Some(f) if !f.is_empty() => f.to_vec(),
        _ => np_linspace(0.0, 1.0, rgb.len()),
    };
    let mut segments: [Vec<[f64; 3]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (num, seg) in segments.iter_mut().enumerate() {
        for (i, &f) in fl.iter().enumerate() {
            let c = rgb.get(i).ok_or("IndexError: list index out of range")?;
            let v = *c.get(num).ok_or("IndexError: list index out of range")?;
            seg.push([f, v, v]);
        }
    }
    Ok(LinearSegmentedColormap { name: "my_cmp".into(), n: 256, segments })
}

pub const HEX_LIST_CLC: [&str; 11] = ["#01025a", "#193476", "#376b94", "#5ea1ba", "#a3dbe6", "#423f46", "#f1b691", "#db6d52", "#aa2c24", "#800d20", "#531132"];
pub const HEX_LIST: [&str; 11] = ["#01025a", "#193476", "#376b94", "#5ea1ba", "#a3dbe6", "#f1ee8e", "#f1b691", "#db6d52", "#aa2c24", "#800d20", "#531132"];

/// `cmapCLC.vel_cmap()`: the CLC list reversed.
pub fn vel_cmap() -> Result<LinearSegmentedColormap, String> {
    let mut h = HEX_LIST_CLC.to_vec();
    h.reverse();
    get_continuous_cmap(&h, None)
}

/// `cmaps_CLC.vel_map()`.
pub fn vel_map() -> Result<LinearSegmentedColormap, String> { get_continuous_cmap(&HEX_LIST, None) }

/// `cmaps_CLC.vel_map_CLC()`.
pub fn vel_map_clc() -> Result<LinearSegmentedColormap, String> { get_continuous_cmap(&HEX_LIST_CLC, None) }
