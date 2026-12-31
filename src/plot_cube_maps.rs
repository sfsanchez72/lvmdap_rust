//! kuva (SVG) rendering of pyFIT3D `tools.ReadDatacubes._plot_SSP_maps`, `_plot_ELINES_maps`, `_plot_indices_maps` and
//! `_plot_flux_elines_maps` (owner
//! decision, 24 Dec 2026: figures of the core scripts use kuva). Reviewed against the pinned Python and against
//! DeepSeek's untrusted drafts (which were not used as is).
//!
//! Replicated from the Python, per map in dictionary order:
//! - `sel = (v != 0) & np.isfinite(v)`; maps with no selected pixel are skipped.
//! - `vmin, vmax = np.percentile(v[sel], [2, 98])` (linear interpolation, values in C order).
//! - File names `{name}_SSP_{k}` and `{name}_flux_elines_{k}_{k2}` (SVG here instead of PDF).
//! - The colour bar is labelled with the map's unit, the title with its description; `imshow(origin='lower')`.
//!
//! kuva equivalents and limits:
//! - `imshow(vmin, vmax)` saturates colours outside the limits. kuva's heatmap normalises to the data range, so the
//!   values are clipped to `[vmin, vmax]` first, which gives the same colour mapping (viridis, matplotlib's default).
//! - NaN pixels (transparent in matplotlib) are drawn in kuva's NaN colour.
//! - kuva 0.6 does not label heatmap colour bars: the unit is appended to the title as `desc [unit]`.
//! - `fontsize=10`, `labelsize=10` and `_figsize_default` have no exact kuva counterpart (kuva's defaults are used).
//! - Pixel row 0 is drawn at the bottom, as `origin='lower'`.
//! - Square pixels (`with_equal_aspect`), titles wrapped at 55 characters, and for `log_*` SSP/ELINES maps the label
//!   states the logarithm (presentation changes requested by the owner; the Python labels the colour bar `yr`).

use crate::dap_misc::np_percentile_linear;
use crate::pyfits::Pixels;
use kuva::backend::svg::SvgBackend;
use kuva::plot::heatmap::Heatmap;
use kuva::render::layout::Layout;
use kuva::render::plots::Plot;
use kuva::render::render::render_multiple;
#[cfg(feature = "rizzma")]
use rizzma::{Figure, Mappable};

fn values(p: &Pixels) -> Result<Vec<f64>, String> {
    match p {
        Pixels::F32(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        Pixels::F64(v) => Ok(v.clone()),
        _ => Err("Unsupported: integer map".into()),
    }
}

/// One `imshow` panel: `None` when the map has no `(v != 0) & isfinite(v)` pixel (the Python skips it).
pub fn map_svg_kuva(map: &Pixels, nx: usize, ny: usize, unit: &str, desc: &str) -> Result<Option<String>, String> {
    let v = values(map)?;
    if v.len() != nx * ny {
        return Err(format!("ValueError: map of {} pixels for a {ny}x{nx} image", v.len()));
    }
    let sel: Vec<f64> = v.iter().copied().filter(|x| *x != 0.0 && x.is_finite()).collect();
    if sel.is_empty() {
        return Ok(None);
    }
    // np.percentile on the selected pixels: on float32 maps NumPy interpolates in float32
    let (vmin, vmax) = match map {
        Pixels::F32(_) => {
            let s32: Vec<f32> = sel.iter().map(|&x| x as f32).collect();
            let p = np_percentile_linear(&s32, &{ let (a, b) = crate::plot_backend::map_percentiles(); [a, b] }).map_err(|e| format!("{e:?}"))?;
            (p[0], p[1])
        }
        _ => {
            let p = np_percentile_linear(&sel, &{ let (a, b) = crate::plot_backend::map_percentiles(); [a, b] }).map_err(|e| format!("{e:?}"))?;
            (p[0], p[1])
        }
    };
    let rows: Vec<Vec<f64>> = (0..ny)
        .map(|j| (0..nx).map(|i| { let x = v[j * nx + i]; if x.is_nan() { x } else { x.clamp(vmin, vmax) } }).collect())
        .collect();
    let hm = Heatmap::new().with_data(rows).with_cell_size(1.0);
    let plots = vec![Plot::Heatmap(hm)];
    // kuva 0.6 never labels a heatmap's colour bar, so the unit (matplotlib's `cb.set_label`) goes in the title
    let title = if unit.is_empty() { desc.to_string() } else { format!("{desc} [{unit}]") };
    // square pixels (matplotlib imshow's default aspect='equal') and wrapped titles (owner request, 24 Dec 2026)
    let layout = Layout::auto_from_plots(&plots).with_title(title).with_title_wrap(55).with_equal_aspect();
    Ok(Some(SvgBackend.render_scene(&render_multiple(plots, layout))))
}

pub fn map_svg(map: &Pixels, nx: usize, ny: usize, unit: &str, desc: &str) -> Result<Option<String>, String> {
    crate::plot_dispatch!(map_svg_kuva(map, nx, ny, unit, desc), map_svg_rizzma(map, nx, ny, unit, desc))
}

#[cfg(feature = "rizzma")]
fn wrap_title(text: &str, width: usize) -> String {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let line = lines.last_mut().expect("at least one line");
        if line.is_empty() {
            line.push_str(word);
        } else if line.chars().count() + 1 + word.chars().count() <= width {
            line.push(' ');
            line.push_str(word);
        } else {
            lines.push(word.to_owned());
        }
    }
    lines.join("\n")
}

/// Rizzma twin of `map_svg`: one `imshow` panel, `None` when the map has no selected pixel.
#[cfg(feature = "rizzma")]
pub fn map_svg_rizzma(map: &Pixels, nx: usize, ny: usize, unit: &str, desc: &str) -> Result<Option<String>, String> {
    let v = values(map)?;
    if v.len() != nx * ny {
        return Err(format!("ValueError: map of {} pixels for a {ny}x{nx} image", v.len()));
    }
    let sel: Vec<f64> = v.iter().copied().filter(|x| *x != 0.0 && x.is_finite()).collect();
    if sel.is_empty() {
        return Ok(None);
    }
    // np.percentile on the selected pixels: on float32 maps NumPy interpolates in float32
    let (vmin, vmax) = match map {
        Pixels::F32(_) => {
            let s32: Vec<f32> = sel.iter().map(|&x| x as f32).collect();
            let p = np_percentile_linear(&s32, &{ let (a, b) = crate::plot_backend::map_percentiles(); [a, b] }).map_err(|e| format!("{e:?}"))?;
            (p[0], p[1])
        }
        _ => {
            let p = np_percentile_linear(&sel, &{ let (a, b) = crate::plot_backend::map_percentiles(); [a, b] }).map_err(|e| format!("{e:?}"))?;
            (p[0], p[1])
        }
    };
    let rows: Vec<Vec<f64>> = (0..ny)
        .map(|j| (0..nx).map(|i| { let x = v[j * nx + i]; if x.is_nan() { x } else { x.clamp(vmin, vmax) } }).collect())
        .collect();
    // Match kuva's `origin='lower'`: Rizzma's imshow receives rows in reverse row order.
    let image: Vec<f64> = rows.iter().rev().flatten().copied().collect();
    // kuva 0.6 never labels a heatmap's colour bar, so the unit (matplotlib's `cb.set_label`) goes in the title
    let title = if unit.is_empty() { desc.to_string() } else { format!("{desc} [{unit}]") };
    let title = wrap_title(&title, 55);
    let mut figure = Figure::new(10.0, 6.5);
    let ax = figure.add_axes(0.12, 0.12, 0.78, 0.78);
    ax.set_title(title.as_str());
    ax.set_xlim(0.0, nx as f64);
    ax.set_ylim(0.0, ny as f64);
    ax.imshow(&image, ny, nx).cmap("viridis").vmin(vmin).vmax(vmax);
    ax.set_aspect_equal();
    let _ = ax.colorbar(Mappable::Image(0));
    Ok(Some(crate::plot_backend::rizzma_svg(&figure)))
}

/// `_plot_SSP_maps`: (file stem, SVG) per non-empty map, in the order of `planes`.
pub fn plot_ssp_maps(name: &str, planes: &[(String, Pixels)], units: &[(String, String)], desc: &[(String, String)],
                     nx: usize, ny: usize) -> Result<Vec<(String, String)>, String> {
    plot_packed_maps(name, "SSP", planes, units, desc, nx, ny)
}

/// `_plot_ELINES_maps`: the same panels as `_plot_SSP_maps` for the ELINES maps (`{name}_ELINES_{k}`).
pub fn plot_elines_maps(name: &str, planes: &[(String, Pixels)], units: &[(String, String)], desc: &[(String, String)],
                        nx: usize, ny: usize) -> Result<Vec<(String, String)>, String> {
    plot_packed_maps(name, "ELINES", planes, units, desc, nx, ny)
}

/// Presentation only (owner request, 24 Dec 2026): pyPipe3D stores log10 maps (`log_age_yr...`) with the linear unit
/// (`yr`) and a description without "log", so the label states it: "... log(age) ... [log10(yr)]".
fn log_label(k: &str, unit: String, desc: String) -> (String, String) {
    if !k.starts_with("log_") || unit.starts_with("log") {
        return (unit, desc);
    }
    let desc = if k.starts_with("log_age") && desc.contains(" age") { desc.replacen(" age", " log(age)", 1) } else { format!("log10 of {desc}") };
    (if unit.is_empty() { unit } else { format!("log10({unit})") }, desc)
}

fn plot_packed_maps(name: &str, kind: &str, planes: &[(String, Pixels)], units: &[(String, String)], desc: &[(String, String)],
                    nx: usize, ny: usize) -> Result<Vec<(String, String)>, String> {
    let get = |t: &[(String, String)], k: &str| t.iter().find(|(a, _)| a == k).map(|(_, b)| b.clone())
        .ok_or_else(|| format!("KeyError: {k:?}"));
    let mut out = Vec::new();
    for (k, v) in planes {
        let vals = values(v)?;
        if !vals.iter().any(|x| *x != 0.0 && x.is_finite()) { continue; }
        // unit and desc are looked up after the selection (KeyError order as in Python)
        let (unit, d) = (get(units, k)?, get(desc, k)?);
        let (unit, d) = log_label(k, unit, d);
        out.push((format!("{name}_{kind}_{k}"), map_svg(v, nx, ny, &unit, &d)?.expect("selected pixels")));
    }
    Ok(out)
}

/// `_plot_indices_maps`: title `k`, no colour-bar label (the Python sets none), file `{name}_indices_{k}`.
pub fn plot_indices_maps(name: &str, planes: &[(String, Pixels)], nx: usize, ny: usize) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for (k, v) in planes {
        if let Some(svg) = map_svg(v, nx, ny, "", k)? { out.push((format!("{name}_indices_{k}"), svg)); }
    }
    Ok(out)
}

/// `str(k)` of a flux_elines wavelength key.
fn wl_str(k: &crate::fit3d_cube_readers::WlKey) -> String {
    match k { crate::fit3d_cube_readers::WlKey::F(x) => crate::npcompat::py_repr_f64(*x), crate::fit3d_cube_readers::WlKey::S(s) => s.clone() }
}

/// `_plot_flux_elines_maps`: per wavelength `k` and property `k2`, title `f'{desc} {k2}'` (`None` when the
/// description is missing), unit `units[k][k2]`, file `{name}_flux_elines_{k}_{k2}`. The planes are the reader's
/// float64 values (a float32 product's 2/98 percentiles are then computed in float64: colour limits only).
pub fn plot_flux_elines_maps(name: &str, fe: &crate::fit3d_cube_readers::FluxElines, nx: usize, ny: usize)
                             -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    let find = |t: &[(crate::fit3d_cube_readers::WlKey, Vec<(String, Option<String>)>)], k: &str, k2: &str| -> Result<Option<String>, String> {
        let row = t.iter().find(|(a, _)| wl_str(a) == k).ok_or_else(|| format!("KeyError: {k}"))?;
        row.1.iter().find(|(a, _)| a == k2).map(|(_, b)| b.clone()).ok_or_else(|| format!("KeyError: {k2:?}"))
    };
    for (k, props) in &fe.flux {
        let ks = wl_str(k);
        for (k2, v2) in props {
            if !v2.iter().any(|x| *x != 0.0 && x.is_finite()) { continue; }
            let unit = find(&fe.units, &ks, k2)?;
            let desc = find(&fe.desc, &ks, k2)?;
            let title = format!("{} {k2}", desc.as_deref().unwrap_or("None"));
            let svg = map_svg(&Pixels::F64(v2.clone()), nx, ny, unit.as_deref().unwrap_or(""), &title)?.expect("selected pixels");
            out.push((format!("{name}_flux_elines_{ks}_{k2}"), svg));
        }
    }
    Ok(out)
}

/// One `imshow` figure of `ReadDatacubes.plot_maps`, as handed to matplotlib (Python's own title and colour-bar
/// label; the SVG functions above add the owner's presentation changes).
#[derive(Clone, Debug, PartialEq)]
pub struct ImshowMap {
    /// `f'{self.name}_..._{k}.pdf'`.
    pub file: String,
    /// `ax.set_title(...)` text (`None` is drawn as '').
    pub title: String,
    /// `cb.set_label(unit, fontsize=10, labelpad=10)`: None when the method sets no label (`_plot_indices_maps`).
    pub cbar_label: Option<String>,
    pub vmin: f64,
    pub vmax: f64,
    /// The image in C order as float64 (float32 maps converted exactly), `origin='lower'`, as `AxesImage.set_data`
    /// holds it: `cbook.safe_masked_invalid` masks every non-finite pixel (NaN of any sign or payload, and ±inf),
    /// given here as the canonical NaN (`filled(np.nan)`).
    pub data: Vec<f64>,
    pub ny: usize,
    pub nx: usize,
}

/// `sel = (v != 0) & isfinite(v)`; when any, `np.percentile(v[sel], [2, 98])` in the map's dtype.
fn imshow_limits(v: &[f64], f32src: bool) -> Result<Option<(f64, f64)>, String> {
    let sel: Vec<f64> = v.iter().copied().filter(|x| *x != 0.0 && x.is_finite()).collect();
    if sel.is_empty() { return Ok(None); }
    let p = if f32src {
        np_percentile_linear(&sel.iter().map(|&x| x as f32).collect::<Vec<f32>>(), &{ let (a, b) = crate::plot_backend::map_percentiles(); [a, b] })
    } else {
        np_percentile_linear(&sel, &{ let (a, b) = crate::plot_backend::map_percentiles(); [a, b] })
    }.map_err(|e| format!("{e:?}"))?;
    Ok(Some((p[0], p[1])))
}

/// `ReadDatacubes.plot_maps(datacube)`: the figures saved, in order, and the exception that stopped it (figures
/// saved before an exception are kept, as in Python).
///
/// Replicated: `datacube=None` runs `_plot_all_maps` (SSP, SFH, ELINES, indices, flux_elines); otherwise
/// `getattr(self, f'_plot_{datacube}_maps')()` (AttributeError text for unknown names, `all` included). Per method,
/// in dictionary order, the map is skipped when no pixel is `!= 0` and finite; `vmin, vmax = np.percentile(v[sel],
/// [2, 98])` (float32 for float32 SSP/ELINES pixels and for flux_elines products with BITPIX -32, whose planes keep
/// the file dtype; SFH planes are float64 copies); file names `{name}_SSP_{k}`, `{name}_SFH_models_{i}` /
/// `_age_{i}` / `_met_{i}` (desc and unit looked up before the selection), `{name}_ELINES_{k}`,
/// `{name}_indices_{k}` (title `k`, no colour-bar label), `{name}_flux_elines_{k}_{k2}` (title `f'{desc} {k2}'`,
/// unit None drawn as ''). An absent product raises `TypeError: 'NoneType' object is not subscriptable` (SFH) or
/// `AttributeError: 'NoneType' object has no attribute 'items'` (ELINES, indices, flux_elines).
pub fn cube_map_figures(r: &crate::fit3d_readdatacubes::ReadDatacubes, datacube: Option<&str>) -> (Vec<ImshowMap>, Option<String>) {
    let mut out = Vec::new();
    let methods: Vec<&str> = match datacube {
        None => vec!["SSP", "SFH", "ELINES", "indices", "flux_elines"],
        Some(d) if ["SSP", "SFH", "ELINES", "indices", "flux_elines"].contains(&d) => vec![d],
        Some("all") => vec!["SSP", "SFH", "ELINES", "indices", "flux_elines"],
        Some(d) => return (out, Some(format!("AttributeError: 'ReadDatacubes' object has no attribute '_plot_{d}_maps'"))),
    };
    let (ny, nx) = (r.ny, r.nx);
    for m in methods {
        if let Err(e) = plot_method(r, m, ny, nx, &mut out) { return (out, Some(e)); }
    }
    (out, None)
}

fn plot_method(r: &crate::fit3d_readdatacubes::ReadDatacubes, m: &str, ny: usize, nx: usize, out: &mut Vec<ImshowMap>) -> Result<(), String> {
    let none_items = || "AttributeError: 'NoneType' object has no attribute 'items'".to_string();
    let get = |t: &[(String, String)], k: &str| t.iter().find(|(a, _)| a == k).map(|(_, b)| b.clone()).ok_or_else(|| format!("KeyError: {k:?}"));
    let mut push = |file: String, title: String, cbar_label: Option<String>, v: Vec<f64>, f32src: bool| -> Result<(), String> {
        if v.len() != nx * ny { return Err(format!("Unsupported: map of {} pixels for a {ny}x{nx} image", v.len())); }
        if let Some((vmin, vmax)) = imshow_limits(&v, f32src)? {
            let data = v.into_iter().map(|x| if x.is_finite() { x } else { f64::NAN }).collect();
            out.push(ImshowMap { file, title, cbar_label, vmin, vmax, data, ny, nx });
        }
        Ok(())
    };
    match m {
        "SSP" | "ELINES" => {
            let p = if m == "SSP" { &r.ssp } else { r.elines.as_ref().ok_or_else(none_items)? };
            for (k, v) in &p.planes {
                let vals = values(v)?;
                if !vals.iter().any(|x| *x != 0.0 && x.is_finite()) { continue; }
                let (unit, desc) = (get(&p.units, k)?, get(&p.desc, k)?);
                push(format!("{}_{m}_{k}.pdf", r.name), desc, Some(unit), vals, matches!(v, Pixels::F32(_)))?;
            }
        }
        "SFH" => {
            let s = r.sfh.as_ref().ok_or("TypeError: 'NoneType' object is not subscriptable")?;
            for (j, (kind, planes)) in [("models", &s.models), ("age", &s.age), ("met", &s.met)].into_iter().enumerate() {
                for (i, v) in planes.iter().enumerate() {
                    let desc = s.desc[j].get(i).ok_or("IndexError: list index out of range")?.clone().unwrap_or_default();
                    let unit = s.units[j].get(i).ok_or("IndexError: list index out of range")?.clone();
                    push(format!("{}_SFH_{kind}_{i}.pdf", r.name), desc, Some(unit), v.clone(), false)?;
                }
            }
        }
        "indices" => {
            let (planes, _, _, _) = r.indices.as_ref().ok_or_else(none_items)?;
            for (k, v) in planes {
                push(format!("{}_indices_{k}.pdf", r.name), k.clone(), None, values(v)?, matches!(v, Pixels::F32(_)))?;
            }
        }
        _ => {
            let fe = r.flux_elines.as_ref().ok_or_else(none_items)?;
            let f32src = match fe.header.get("BITPIX") {
                Some(crate::pyfits::Value::Int(-32)) => true,
                Some(crate::pyfits::Value::Int(-64)) => false,
                other => return Err(format!("Unsupported: flux_elines BITPIX {other:?}")),
            };
            let find = |t: &[(crate::fit3d_cube_readers::WlKey, Vec<(String, Option<String>)>)], k: &str, k2: &str| -> Result<Option<String>, String> {
                let row = t.iter().find(|(a, _)| wl_str(a) == k).ok_or_else(|| format!("KeyError: {k}"))?;
                row.1.iter().find(|(a, _)| a == k2).map(|(_, b)| b.clone()).ok_or_else(|| format!("KeyError: {k2:?}"))
            };
            for (k, props) in &fe.flux {
                let ks = wl_str(k);
                for (k2, v2) in props {
                    if !v2.iter().any(|x| *x != 0.0 && x.is_finite()) { continue; }
                    let unit = find(&fe.units, &ks, k2)?;
                    let desc = find(&fe.desc, &ks, k2)?;
                    let title = format!("{} {k2}", desc.as_deref().unwrap_or("None"));
                    push(format!("{}_flux_elines_{ks}_{k2}.pdf", r.name), title, Some(unit.unwrap_or_default()), v2.clone(), f32src)?;
                }
            }
        }
    }
    Ok(())
}
