//! The celestial part of a cube header as astropy's `WCS(header).celestial` sees it (WCSLIB bundled with astropy 7.2):
//! axis detection, the WCSLIB linear form (PC, else CD with `cdfix`, else CROTA, else CDELT), the `wcssub` coupling
//! error, PV renumbering, and the probed tables WCSLIB `wcshdo` uses for card comments. Shared by
//! `cube_io.load_3dcubegen_cube` (input to fits-well) and `cube_io.write_dap_parameter_cubes` (header cards).
//!
//! Rules probed on astropy 7.2 (scratch probes recorded in port/discrepancies.md):
//! * PCi_j present anywhere: PC form (missing elements identity, CDELT default 1); CD and CROTA ignored;
//! * else CDi_j present: CD form, missing elements 0, then `cdfix` sets CDi_i = 1 when row i and column i are all
//!   zero; CDELT becomes 1 (a cube with only CD3_3 gets 1 deg/pixel celestial axes, CDELT1/2 ignored);
//! * else CROTA of the latitude axis: PC from cos/sin of CROTA*D2R, CROTA of the longitude axis ignored;
//! * `wcssub(WCSSUB_CELESTIAL)` keeps the two axes in header order and fails (status 13) on a non-zero matrix element
//!   linking a kept axis with a dropped one.
use crate::pyfits::{Header, Value};

/// Projections with theta0 = 90 (the zenithal ones and XPH): the celestial pole latitude is CRVAL of the latitude
/// axis and LONPOLE defaults to 180 (0 at CRVAL = 90).
pub const ZENITHAL: [&str; 10] = ["AZP", "SZP", "TAN", "STG", "SIN", "ARC", "ZPN", "ZEA", "AIR", "XPH"];

/// WCSLIB projection names (`prj.name`, astropy 7.2).
pub fn projection_name(code: &str) -> Option<&'static str> {
    Some(match code {
        "AZP" => "zenithal/azimuthal perspective", "SZP" => "slant zenithal perspective", "TAN" => "gnomonic",
        "STG" => "stereographic", "SIN" => "orthographic/synthesis", "ARC" => "zenithal/azimuthal equidistant",
        "ZPN" => "zenithal/azimuthal polynomial", "ZEA" => "zenithal/azimuthal equal area", "AIR" => "Airy's zenithal",
        "CYP" => "cylindrical perspective", "CEA" => "cylindrical equal area", "CAR" => "plate caree",
        "MER" => "Mercator's", "SFL" => "Sanson-Flamsteed", "PAR" => "parabolic", "MOL" => "Mollweide's",
        "AIT" => "Hammer-Aitoff", "COP" => "conic perspective", "COE" => "conic equal area", "COD" => "conic equidistant",
        "COO" => "conic orthomorphic", "BON" => "Bonne's", "PCO" => "polyconic", "TSC" => "tangential spherical cube",
        "CSC" => "COBE quadrilateralized spherical cube", "QSC" => "quadrilateralized spherical cube",
        "HPX" => "HEALPix", "XPH" => "butterfly",
        _ => return None,
    })
}

/// The `wcshdo` CTYPE comment, cut to the 47 characters left after the value field.
pub fn ctype_comment(head: &str, lat: bool, code: &str) -> Result<String, String> {
    let prj = projection_name(code).ok_or_else(|| format!("Unsupported: projection {code:?}"))?;
    let axis = match (head, lat) {
        ("RA", false) => "Right ascension", ("DEC", true) => "Declination",
        ("GLON", false) => "Galactic longitude", ("GLAT", true) => "Galactic latitude",
        ("ELON", false) => "Ecliptic longitude", ("ELAT", true) => "Ecliptic latitude",
        ("HLON", false) => "Helioecliptic longitude", ("HLAT", true) => "Helioecliptic latitude",
        ("SLON", false) => "Supergalactic longitude", ("SLAT", true) => "Supergalactic latitude",
        (h, false) if h.len() == 4 && h.ends_with("LON") => "Longitude",
        (h, true) if h.len() == 4 && h.ends_with("LAT") => "Latitude",
        // yzLN / yzLT: WCSLIB writes the axis label without the separator
        (h, _) if h.len() == 4 && (h.ends_with("LN") || h.ends_with("LT")) => {
            return Ok(cut(&format!("Coordinate type code{prj} projection")));
        }
        _ => return Err(format!("Unsupported: celestial axis {head:?}")),
    };
    Ok(cut(&format!("{axis}, {prj} projection")))
}

fn cut(s: &str) -> String { s.chars().take(47).collect() }

fn int_header(h: &Header, k: &str) -> Option<i64> {
    match h.get(k) { Some(Value::Int(v) | Value::NpInt(v)) => Some(*v), _ => None }
}

fn num(h: &Header, k: &str) -> Result<Option<f64>, String> {
    match h.get(k) {
        None | Some(Value::Undefined) => Ok(None),
        Some(Value::Int(v) | Value::NpInt(v)) => Ok(Some(*v as f64)),
        Some(Value::Float(v) | Value::NpFloat(v)) => Ok(Some(*v)),
        Some(_) => Err(format!("Unsupported: non-numeric WCS card {k}")),
    }
}

fn text(h: &Header, k: &str) -> Option<String> {
    match h.get(k) { Some(Value::Str(v)) => Some(v.trim_end_matches(' ').to_string()), _ => None }
}

/// `WCS(header).has_celestial`: a longitude and a latitude axis of one celestial pair with the same projection code.
/// Returns the 1-based (longitude, latitude) axis numbers. The `wcs_types` errors of WCSLIB 8.x as astropy 7.2
/// reports them (probed): the first celestial axis fixes its expected partner (RA <-> DEC, xLON <-> xLAT,
/// xyLN <-> xyLT, same projection), a later celestial CTYPE that differs gives "Inconsistent projection types", and
/// a lone celestial axis gives "Unmatched celestial axes.". More than two celestial axes are refused.
pub fn celestial_axes(h: &Header, naxis: usize) -> Result<Option<(usize, usize)>, String> {
    // (axis, CTYPE, head, projection, is longitude)
    let mut cel: Vec<(usize, String, String, String, bool)> = Vec::new();
    for i in 1..=naxis.max(int_header(h, "WCSAXES").unwrap_or(0) as usize) {
        let Some(Value::Str(c)) = h.get(&format!("CTYPE{i}")) else { continue };
        let c = c.trim_end();
        let b = c.as_bytes();
        if b.len() == 8 && b[4] == b'-' && b[5..].iter().all(|x| x.is_ascii_uppercase() || x.is_ascii_digit()) {
            let (head, proj) = (&c[..4], &c[5..]);
            let lng = match head {
                "RA--" => Some(true), "DEC-" => Some(false),
                _ if head.ends_with("LON") || head.ends_with("LN") => Some(true),
                _ if head.ends_with("LAT") || head.ends_with("LT") => Some(false),
                _ => None,
            };
            if let Some(l) = lng { cel.push((i, c.to_string(), head.to_string(), proj.to_string(), l)); }
        } else if ["RA", "DEC"].contains(&c) || c.starts_with("RA-") || c.starts_with("DEC") || c.contains("LON") || c.contains("LAT") {
            return Err(format!("Unsupported: CTYPE{i} = {c:?} (WCSLIB celestial parsing not ported)"));
        }
    }
    if cel.len() > 2 { return Err("Unsupported: more than two celestial axes".into()); }
    let Some(first) = cel.first() else { return Ok(None) };
    let partner_head = match first.2.as_str() {
        "RA--" => "DEC-".to_string(), "DEC-" => "RA--".to_string(),
        h if h.ends_with("LON") => format!("{}LAT", &h[..1]), h if h.ends_with("LAT") => format!("{}LON", &h[..1]),
        h if h.ends_with("LN") => format!("{}LT", &h[..2]), h => format!("{}LN", &h[..2]),
    };
    let expected = format!("{partner_head}-{}", first.3);
    let Some(second) = cel.get(1) else {
        return Err("InconsistentAxisTypesError: ERROR 4 in wcs_types() at line 3205 of file cextern/wcslib/C/wcs.c:\nUnmatched celestial axes.\n".into());
    };
    if second.1 != expected {
        return Err(format!("InconsistentAxisTypesError: ERROR 4 in wcs_types() at line 3190 of file cextern/wcslib/C/wcs.c:\n\
                            Inconsistent projection types (expected {expected}, got {} in CTYPE{}).\n", second.1, second.0));
    }
    Ok(Some(if first.4 { (first.0, second.0) } else { (second.0, first.0) }))
}

/// The `celset` latp failure as astropy 7.2 reports it from `wcsset` (InvalidTransformError).
const LATP_ERROR: &str = "InvalidTransformError: ERROR 7 in wcsset() at line 2740 of file cextern/wcslib/C/wcs.c:\n\
    Ill-conditioned coordinate transformation parameter.\n\
    ERROR 4 in celset() at line 461 of file cextern/wcslib/C/cel.c:\n\
    Ill-conditioned coordinate transformation parameters\n\
    No valid solution for latp for these values of phip, phi0, and theta0.\n";

/// D2R as WCSLIB defines it (PI/180).
const D2R: f64 = std::f64::consts::PI / 180.0;

/// The celestial sub-WCS (axes renumbered 1, 2 in header order).
#[derive(Clone, Debug)]
pub struct CelSub {
    /// 1-based original axis numbers, header order.
    pub ax: [usize; 2],
    /// The longitude axis is the first one.
    pub lng_first: bool,
    pub ctype: [String; 2],
    pub cunit: [Option<String>; 2],
    pub crval: [f64; 2],
    pub crpix: [f64; 2],
    /// CDELT as WCSLIB holds it after `wcsset` (1 in CD form).
    pub cdelt: [f64; 2],
    /// The resolved linear matrix (PC, CD after `cdfix`, or from CROTA).
    pub pc: [[f64; 2]; 2],
    /// PV cards (new axis number, m, value) in header order.
    pub pv: Vec<(usize, usize, f64)>,
    pub lonpole: Option<f64>,
    pub latpole: Option<f64>,
    pub radesys: Option<String>,
    pub equinox: Option<f64>,
}

impl CelSub {
    /// The 4-character axis head (e.g. "RA", "GLON") and projection code of axis `n` (0 or 1).
    pub fn head_code(&self, n: usize) -> (String, String) {
        let c = &self.ctype[n];
        (c[..4].trim_end_matches('-').to_string(), c[5..].to_string())
    }
}

/// `WCS(h).celestial` for the axes found by [`celestial_axes`].
pub fn celestial_sub(h: &Header, axes: (usize, usize)) -> Result<CelSub, String> {
    let ax = [axes.0.min(axes.1), axes.0.max(axes.1)];
    let nall = 3usize.max(int_header(h, "WCSAXES").unwrap_or(0) as usize).max(int_header(h, "NAXIS").unwrap_or(0) as usize);
    let present = |p: &str| (1..=nall).any(|i| (1..=nall).any(|j| h.get(&format!("{p}{i}_{j}")).is_some()));
    let (has_pc, has_cd) = (present("PC"), present("CD"));
    // the full matrix M[i][j] (0-based) as WCSLIB resolves it
    let mut m = vec![vec![0.0; nall]; nall];
    let mut cdelt_all = vec![1.0; nall];
    if has_pc || !has_cd {
        for i in 0..nall {
            m[i][i] = 1.0;
            cdelt_all[i] = num(h, &format!("CDELT{}", i + 1))?.unwrap_or(1.0);
        }
    }
    if has_pc {
        for i in 0..nall { for j in 0..nall {
            if let Some(v) = num(h, &format!("PC{}_{}", i + 1, j + 1))? { m[i][j] = v; }
        } }
    } else if has_cd {
        for i in 0..nall { for j in 0..nall {
            if let Some(v) = num(h, &format!("CD{}_{}", i + 1, j + 1))? { m[i][j] = v; }
        } }
        // cdfix: a zero row and column gets a unit diagonal
        for i in 0..nall {
            if (0..nall).all(|j| m[i][j] == 0.0 && m[j][i] == 0.0) { m[i][i] = 1.0; }
        }
    } else {
        let lat = axes.1 - 1;
        let lng = axes.0 - 1;
        if let Some(rho) = num(h, &format!("CROTA{}", axes.1))? {
            if cdelt_all[lat] == 0.0 {
                return Err(format!("Unsupported: CROTA with CDELT{} = 0 (WCSLIB singular-matrix text not ported)", axes.1));
            }
            let lambda = cdelt_all[lng] / cdelt_all[lat];
            // plain cos/sin of rho*D2R (probed: CROTA2 = 90 gives PC1_1 = 6.1232339957368E-17)
            let (c, sn) = ((rho * D2R).cos(), (rho * D2R).sin());
            m[lng][lng] = c;
            m[lat][lat] = c;
            m[lng][lat] = -sn / lambda;
            m[lat][lng] = sn * lambda;
        }
    }
    for &i in &ax {
        for j in (1..=nall).filter(|j| !ax.contains(j)) {
            if m[i - 1][j - 1] != 0.0 || m[j - 1][i - 1] != 0.0 {
                return Err("NonseparableSubimageCoordinateSystemError: ERROR 13 in wcssub() at line 955 of file cextern/wcslib/C/wcs.c:\n\
                            Non-zero off-diagonal matrix elements excluded from the subimage.\n".into());
            }
        }
    }
    let ctype = [text(h, &format!("CTYPE{}", ax[0])).unwrap_or_default(), text(h, &format!("CTYPE{}", ax[1])).unwrap_or_default()];
    let mut pv = Vec::new();
    for c in &h.cards {
        let k = c.keyword.as_str();
        let Some(rest) = k.strip_prefix("PV") else { continue };
        let Some((i, mm)) = rest.split_once('_') else { continue };
        let (Ok(i), Ok(mm)) = (i.parse::<usize>(), mm.parse::<usize>()) else { continue };
        if let Some(n) = ax.iter().position(|&a| a == i) {
            let v = num(h, k)?.unwrap_or(0.0);
            pv.push((n + 1, mm, v));
        }
    }
    let rd = |k: &str| -> Result<f64, String> { Ok(num(h, k)?.unwrap_or(0.0)) };
    Ok(CelSub {
        ax,
        lng_first: axes.0 < axes.1,
        ctype,
        cunit: [text(h, &format!("CUNIT{}", ax[0])), text(h, &format!("CUNIT{}", ax[1]))],
        crval: [rd(&format!("CRVAL{}", ax[0]))?, rd(&format!("CRVAL{}", ax[1]))?],
        crpix: [rd(&format!("CRPIX{}", ax[0]))?, rd(&format!("CRPIX{}", ax[1]))?],
        cdelt: [cdelt_all[ax[0] - 1], cdelt_all[ax[1] - 1]],
        pc: [[m[ax[0] - 1][ax[0] - 1], m[ax[0] - 1][ax[1] - 1]], [m[ax[1] - 1][ax[0] - 1], m[ax[1] - 1][ax[1] - 1]]],
        pv,
        lonpole: num(h, "LONPOLE")?,
        latpole: num(h, "LATPOLE")?,
        radesys: text(h, "RADESYS"),
        equinox: num(h, "EQUINOX")?,
    })
}

/// The sub-WCS as a fits-well transform (primary form: PC and CDELT as WCSLIB resolved them). `celset` finding no
/// pole latitude maps to astropy's InvalidTransformError text (raised by `WCS(header)`); other fits-well errors are
/// refusals.
#[cfg(feature = "wcs")]
pub fn fits_well_wcs(s: &CelSub) -> Result<fits_well::wcs::Wcs, String> {
    let e = |e: fits_well::FitsError| format!("Unsupported: fits-well WCS: {e}");
    let mut w = fits_well::header::Header::new();
    w.set("WCSAXES", 2i64).map_err(e)?;
    for n in 0..2 {
        let k = n + 1;
        w.set(&format!("CTYPE{k}"), s.ctype[n].as_str()).map_err(e)?;
        if let Some(u) = &s.cunit[n] { w.set(&format!("CUNIT{k}"), u.as_str()).map_err(e)?; }
        w.set(&format!("CRVAL{k}"), s.crval[n]).map_err(e)?;
        w.set(&format!("CRPIX{k}"), s.crpix[n]).map_err(e)?;
        w.set(&format!("CDELT{k}"), s.cdelt[n]).map_err(e)?;
        for j in 0..2 { w.set(&format!("PC{k}_{}", j + 1), s.pc[n][j]).map_err(e)?; }
    }
    for &(n, m, v) in &s.pv { w.set(&format!("PV{n}_{m}"), v).map_err(e)?; }
    if let Some(v) = s.lonpole { w.set("LONPOLE", v).map_err(e)?; }
    if let Some(v) = s.latpole { w.set("LATPOLE", v).map_err(e)?; }
    if let Some(v) = &s.radesys { w.set("RADESYS", v.as_str()).map_err(e)?; }
    if let Some(v) = s.equinox { w.set("EQUINOX", v).map_err(e)?; }
    fits_well::wcs::Wcs::from_header(&w, None).map_err(|x| match x {
        fits_well::FitsError::WcsInvalidPole { defect: fits_well::error::PoleDefect::NoLatitude } => LATP_ERROR.to_string(),
        other => e(other),
    })
}

/// (LONPOLE, LATPOLE) as `wcshdo` writes them: the native longitude of the celestial pole and the celestial latitude
/// of the native pole after `celset`. Zenithal projections: LONPOLE given, else 180 (0 when CRVAL = 90); LATPOLE =
/// CRVAL of the latitude axis. Other projections: fits-well's `celset` port.
pub fn poles(s: &CelSub) -> Result<(f64, f64), String> {
    let lat = if s.lng_first { 1 } else { 0 };
    let (_, code) = s.head_code(lat);
    let d0 = s.crval[lat];
    if d0.abs() > 90.0 {
        // probed: theta0 = 90 projections fail in celset with this text whatever LATPOLE is; the others accept the
        // header in astropy, a case fits-well's pole has not been compared on
        if ZENITHAL.contains(&code.as_str()) { return Err(LATP_ERROR.to_string()); }
        return Err(format!("Unsupported: |CRVAL| > 90 on the latitude axis of a {code} projection"));
    }
    if ZENITHAL.contains(&code.as_str()) {
        return Ok((s.lonpole.unwrap_or(if d0 >= 90.0 { 0.0 } else { 180.0 }), d0));
    }
    #[cfg(feature = "wcs")]
    {
        let w = fits_well_wcs(s)?;
        let p = w.description().celestial_projection.ok_or("Unsupported: fits-well found no celestial projection")?;
        Ok((p.pole.lonpole, p.pole.dec))
    }
    #[cfg(not(feature = "wcs"))]
    Err(format!("Unsupported: pole of the {code} projection needs the wcs feature (fits-well)"))
}

/// WCSLIB `datfix`: the MJD of an ISO-8601 DATE-OBS (integer Julian-day-number formula with C division, then
/// `(hour + (minute + sec/60)/60)/24`). Validated against astropy on 1500 random dates (identical `%.14G` text).
pub fn date_to_mjd(s: &str) -> Result<f64, String> {
    let b = s.as_bytes();
    let bad = || format!("Unsupported: DATE-OBS {s:?} (datfix parsing not ported for this form)");
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' { return Err(bad()); }
    let int = |a: usize, z: usize| s.get(a..z).and_then(|t| t.parse::<i64>().ok()).ok_or_else(bad);
    let (y, m, d) = (int(0, 4)?, int(5, 7)?, int(8, 10)?);
    let c = |a: i64, q: i64| a / q; // C integer division truncates toward zero, as Rust's
    let mut mjd = (c(1461 * (y + 4800 + c(m - 14, 12)), 4) + c(367 * (m - 2 - 12 * c(m - 14, 12)), 12)
        - c(3 * c(y + 4900 + c(m - 14, 12), 100), 4) + d - 2432076) as f64;
    if b.len() > 10 {
        if b[10] != b'T' || b.len() < 17 || b[13] != b':' || b[16] != b':' { return Err(bad()); }
        let (hh, mi) = (int(11, 13)? as f64, int(14, 16)? as f64);
        let ss: f64 = s[17..].parse().map_err(|_| bad())?;
        mjd += (hh + (mi + ss / 60.0) / 60.0) / 24.0;
    }
    Ok(mjd)
}

/// WCSLIB `datfix`: DATE-OBS from MJD-OBS (date only for an integral MJD; otherwise seconds rounded to the
/// millisecond, written without decimals when whole, with the carry stopping at the hour, so 24:00:00 can appear).
/// Validated against astropy on 4505 random MJDs.
pub fn mjd_to_date(mjd: f64) -> String {
    let jd = 2400001 + mjd.trunc() as i64;
    let n4 = 4 * (jd + ((2 * ((4 * jd - 17918) / 146097) * 3) / 4 + 1) / 2 - 37);
    let dd = 10 * (((n4 - 237) % 1461) / 4) + 5;
    let (year, month, day) = (n4 / 1461 - 4712, (2 + dd / 306) % 12 + 1, (dd % 306) / 10 + 1);
    let mut out = format!("{year:04}-{month:02}-{day:02}");
    let mut t = mjd - mjd.trunc();
    if t > 0.0 {
        t *= 24.0;
        let mut hour = t as i64;
        t = 60.0 * (t - hour as f64);
        let mut minute = t as i64;
        let sec = 60.0 * (t - minute as f64);
        let mut ms = (sec * 1000.0 + 0.5).floor() as i64;
        if ms >= 60000 { ms -= 60000; minute += 1; }
        if minute >= 60 { minute -= 60; hour += 1; }
        if ms % 1000 == 0 {
            out += &format!("T{hour:02}:{minute:02}:{:02}", ms / 1000);
        } else {
            out += &format!("T{hour:02}:{minute:02}:{:06.3}", ms as f64 / 1000.0);
        }
    }
    out
}
