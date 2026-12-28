//! Replay driver for Rust/Python comparisons. Writes little-endian arrays and meta.json.
//! lvmdap-trace load-lvm-rss|load-lvm-rss-old FITS OUTDIR [--m2a X] [--flux-scale X] [--ny LO:HI] [--nx LO:HI]
//!                                    [--sky-hack 0|1] [--get-lsf 0|1] [--get-mask 0|1]
use lvmdap_rs::readers::{load_in_rss, load_lvm_rss, read_pt, Arr, LoadOptions};
use std::{env, error::Error, fs, path::Path};

fn range(s: &str) -> Result<(i64, i64), Box<dyn Error>> {
    let (a, b) = s.split_once(':').ok_or("range must be LO:HI")?;
    Ok((a.parse()?, b.parse()?))
}

fn put(dir: &Path, name: &str, a: &Arr, shape: &[usize], meta: &mut Vec<String>) -> Result<(), Box<dyn Error>> {
    fs::write(dir.join(format!("{name}.bin")), a.le_bytes())?;
    let sh: Vec<String> = shape.iter().map(|x| x.to_string()).collect();
    meta.push(format!("\"{name}\": {{\"dtype\": \"{}\", \"shape\": [{}]}}", a.dtype(), sh.join(", ")));
    Ok(())
}

fn jstr(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('\r', "\\r").replace('\t', "\\t").replace('\n', "\\n"))
}

fn main() -> Result<(), Box<dyn Error>> {
    lvmdap_rs::version::exit_if_requested();
    let a: Vec<String> = env::args().skip(1).collect();
    if a.len() == 5 && a[0] == "npcheck" {
        return npcheck(&a);
    }
    if a.len() == 5 && a[0] == "ufunc" {
        // lvmdap-trace ufunc exp|hypot|sqrt A.bin B.bin OUT.bin  (float64; B ignored unless hypot)
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let (x, y) = (rd(&a[2])?, rd(&a[3])?);
        let out: Vec<f64> = match a[1].as_str() {
            "exp" => x.iter().map(|v| v.exp()).collect(),
            "sqrt" => x.iter().map(|v| v.sqrt()).collect(),
            "hypot" => x.iter().zip(&y).map(|(p, q)| p.hypot(*q)).collect(),
            o => return Err(format!("ufunc {o}").into()),
        };
        fs::write(&a[4], out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    if a.len() == 6 && a[0] == "gemv" {
        // lvmdap-trace gemv A.bin K:M v.bin TAIL OUT.bin
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let (k, m) = a[2].split_once(':').ok_or("K:M")?;
        // TAIL: "c" = C-ordered operand (dgemv_t); "f0".."f2" = F-ordered operand (dgemv_n, tail variant)
        let (k, m): (usize, usize) = (k.parse()?, m.parse()?);
        let y = if a[4] == "2" || a[4] == "c" {
            lvmdap_rs::npcompat::dgemv_t_haswell(&rd(&a[1])?, k, m, &rd(&a[3])?)
        } else {
            let rm = rd(&a[1])?; // row-major (k, m) values; reorder to column-major
            let cm: Vec<f64> = (0..m).flat_map(|c| (0..k).map(move |r| (r, c))).map(|(r, c)| rm[r * m + c]).collect();
            if k == 1 { vec![lvmdap_rs::npcompat::ddot_haswell(&rm, &rd(&a[3])?)] }
            else { lvmdap_rs::npcompat::dgemv_n_haswell_variant(&cm, k, m, &rd(&a[3])?, a[4][1..].parse()?) }
        };
        fs::write(&a[5], y.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    if a.len() >= 3 && a[0] == "general-mask" {
        return general_mask_cmd(&a);
    }
    if a.len() == 9 && a[0] == "decompose" {
        // lvmdap-trace decompose WL.bin FLUX.bin N_NARROW N_MEDIUM N_BROAD N_ITER OUTDIR  (float64 inputs)
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let r = lvmdap_rs::decompose::decompose_spectrum(&rd(&a[1])?, &rd(&a[2])?, a[3].parse()?, a[4].parse()?,
                                                         a[5].parse()?, a[6].parse()?)?;
        let dir = Path::new(&a[8]);
        fs::create_dir_all(dir)?;
        for (n, v) in [("trend_cw", &r.trend_cw), ("trend_cw_broad", &r.trend_cw_broad), ("eline_only", &r.eline_only),
                       ("st_flux_cw", &r.st_flux_cw), ("pos_abs_flux_cw", &r.pos_abs_flux_cw), ("bg_spec", &r.bg_spec),
                       ("res_bg_spec", &r.res_bg_spec)] {
            fs::write(dir.join(format!("{n}.bin")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        fs::write(dir.join("warnings.txt"), r.warnings.join("\n"))?;
        let _ = &a[7];
        return Ok(());
    }
    if a.len() == 13 && (a[0] == "masked-decompose" || a[0] == "interp-lines") {
        // lvmdap-trace masked-decompose|interp-lines WL FLUX LSF BAD|none CMASK|none REST|none Z NSIG NNARROW,NMEDIUM,NBROAD NITER OUTDIR -
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let rb = |p: &str| -> Result<Option<Vec<bool>>, Box<dyn Error>> {
            if p == "none" { Ok(None) } else { Ok(Some(fs::read(p)?.iter().map(|&b| b != 0).collect())) }
        };
        let (wl, fl, lsf) = (rd(&a[1])?, rd(&a[2])?, rd(&a[3])?);
        let (bad, cm) = (rb(&a[4])?, rb(&a[5])?);
        let rest = if a[6] == "none" { None } else { Some(rd(&a[6])?) };
        let (z, ns): (f64, f64) = (a[7].parse()?, a[8].parse()?);
        let sc: Vec<f64> = a[9].split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let dir = Path::new(&a[11]);
        fs::create_dir_all(dir)?;
        let w = |n: &str, v: &[f64]| fs::write(dir.join(format!("{n}.bin")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let wb = |n: &str, v: &[bool]| fs::write(dir.join(format!("{n}.bin")), v.iter().map(|&b| b as u8).collect::<Vec<u8>>());
        if a[0] == "interp-lines" {
            let (c, m) = lvmdap_rs::decompose::interpolate_emission_line_regions(&wl, &fl, &lsf, rest.as_deref().unwrap_or(&[]), z, ns,
                                                                                 bad.as_deref(), cm.as_deref())?;
            w("cleaned", &c)?;
            wb("line_mask", &m)?;
        } else {
            let r = lvmdap_rs::decompose::decompose_spectrum_masked_iterative(&wl, &fl, sc[0], sc[1], sc[2], rest.as_deref(), z, ns, &lsf,
                                                                              bad.as_deref(), cm.as_deref(), a[10].parse()?)?;
            for (n, v) in [("trend_cw", &r.trend_cw), ("trend_cw_broad", &r.trend_cw_broad), ("eline_only", &r.eline_only),
                           ("st_flux_cw", &r.st_flux_cw), ("pos_abs_flux_cw", &r.pos_abs_flux_cw), ("bg_spec", &r.bg_spec),
                           ("res_bg_spec", &r.res_bg_spec), ("stellar_interpolated", &r.stellar_interpolated),
                           ("eline_residual", &r.eline_residual)] {
                w(n, v)?;
            }
            wb("line_mask", &r.line_mask)?;
        }
        return Ok(());
    }
    if a.len() == 12 && a[0] == "process-elines" {
        // lvmdap-trace process-elines WL FLUX EFLUX ELINE LSF REST BAD|none Z PT,NCUT,SMOOTH,VTOL VERBOSE,INTERP OUTDIR
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let bad: Option<Vec<bool>> = if a[7] == "none" { None } else { Some(fs::read(&a[7])?.iter().map(|&b| b != 0).collect()) };
        let pr: Vec<f64> = a[9].split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let fl: Vec<bool> = a[10].split(',').map(|x| x == "1").collect();
        let mut log = Vec::new();
        let r = lvmdap_rs::elines::process_elines_spec(&rd(&a[1])?, &rd(&a[2])?, &rd(&a[3])?, &rd(&a[4])?, &rd(&a[5])?, &rd(&a[6])?,
                                                       a[8].parse()?, pr[0], pr[1], pr[2] as i64, pr[3], fl[0], bad.as_deref(), fl[1], &mut log)?;
        let dir = Path::new(&a[11]);
        fs::create_dir_all(dir)?;
        let w = |n: &str, v: &[f64]| fs::write(dir.join(format!("{n}.bin")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let wb = |n: &str, v: &[bool]| fs::write(dir.join(format!("{n}.bin")), v.iter().map(|&b| b as u8).collect::<Vec<u8>>());
        w("emission_model", &r.emission_model)?; w("stellar_spectrum", &r.stellar_spectrum)?; w("w_peaks", &r.w_peaks)?;
        w("f_peaks", &r.f_peaks)?; w("noise", &r.noise)?; wb("stellar_line_mask", &r.stellar_line_mask)?;
        wb("mask_good_peaks", &r.mask_good_peaks)?; wb("mask_matched_peaks", &r.mask_matched_peaks)?;
        fs::write(dir.join("log.txt"), log.iter().map(|l| format!("{l}\n")).collect::<String>())?;
        return Ok(());
    }
    if a.len() == 7 && a[0] == "gas-prims" {
        // lvmdap-trace gas-prims W.bin F.bin E.bin PARS(9,comma) POLY(comma) OUTDIR
        use lvmdap_rs::fit3d_gas::*;
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let (w, f, e) = (rd(&a[1])?, rd(&a[2])?, rd(&a[3])?);
        let pars: Vec<f64> = a[4].split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let poly: Vec<f64> = a[5].split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let dir = Path::new(&a[6]);
        fs::create_dir_all(dir)?;
        let wr = |n: &str, v: &[f64]| fs::write(dir.join(format!("{n}.bin")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        wr("stats", &pdl_stats(&f))?;
        let em = eline_model(&pars, &w, false);
        let en = eline_model(&pars, &w, true);
        let pm = poly1d_model(&poly, &w);
        let (c0, n0) = calc_chi_sq(&f, &em, &e, 0);
        let (c3, n3) = calc_chi_sq(&f, &pm, &e, 3);
        wr("eline", &em)?; wr("eline_normed", &en)?; wr("poly", &pm)?;
        wr("chi", &[c0, n0 as f64, c3, n3 as f64])?;
        return Ok(());
    }
    if a.len() == 4 && a[0] == "run-seed" {
        // lvmdap-trace run-seed BASE OPS OUT.bin: dap.py 361-362 (run seed, np.random.seed(resolve(None))), then
        // OPS: R (resolve, output the seed), F<stage>:<fiber> (enter fiber_random_state), X (exit), rN, gN
        use lvmdap_rs::rng::*;
        let mut run = RunSeed(Some((a[1].parse()?, 0)));
        let mut rng = LegacyRandomState::new(run.resolve(None).unwrap() as u32);
        let mut stack = Vec::new();
        let mut out: Vec<f64> = Vec::new();
        for op in a[2].split(',') {
            let (k, n) = op.split_at(1);
            match k {
                "R" => out.push(run.resolve(None).unwrap() as f64),
                "F" => { let (st, fi) = n.split_once(':').ok_or("F<stage>:<fiber>")?; stack.push(run.enter_fiber(st.parse()?, fi.parse()?, &mut rng)); }
                "X" => { let s = stack.pop().ok_or("unbalanced X")?; run.exit_fiber(s, &mut rng); }
                "r" => out.extend(rng.rand(n.parse()?)),
                "g" => out.extend(rng.randn(n.parse()?)),
                _ => return Err(format!("bad op {op}").into()),
            }
        }
        fs::write(&a[3], out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    if a.len() == 4 && a[0] == "legacy-rng" {
        // lvmdap-trace legacy-rng SEED OPS OUT.bin ; OPS = comma list of rN (rand N), gN (randn N), sS (reseed S)
        let mut r = lvmdap_rs::rng::LegacyRandomState::new(a[1].parse()?);
        let mut out: Vec<f64> = Vec::new();
        for op in a[2].split(',') {
            let (k, n) = op.split_at(1);
            match k {
                "r" => out.extend(r.rand(n.parse()?)),
                "g" => out.extend(r.randn(n.parse()?)),
                "s" => r.seed(n.parse()?),
                _ => return Err(format!("bad op {op}").into()),
            }
        }
        fs::write(&a[3], out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    if a.len() == 6 && a[0] == "median-fit" {
        // lvmdap-trace median-fit WL.bin SPEC.bin DW K OUT.bin
        let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
            Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let y = lvmdap_rs::decompose::median_fit_spectrum_spline(&rd(&a[1])?, &rd(&a[2])?, a[3].parse()?, a[4].parse()?, 1)?;
        fs::write(&a[5], y.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    if a.len() >= 3 && a[0] == "integrated" {
        return integrated_cmd(&a);
    }
    if a.len() >= 3 && a[0] == "make-masks" {
        return make_masks_cmd(&a);
    }
    if a.len() >= 3 && a[0] == "prepare-fit-inputs" {
        return prepare_cmd(&a);
    }
    if a.len() >= 3 && a[0] == "load-input-data" {
        return load_input_data_cmd(&a);
    }
    if a.len() >= 3 && a[0] == "read-pt" {
        return read_pt_cmd(&a);
    }
    let in_rss = a.first().map(|x| x == "load-in-rss").unwrap_or(false);
    let old = a.first().map(|x| x == "load-lvm-rss-old").unwrap_or(false);
    if a.len() < 3 || !(a[0] == "load-lvm-rss" || in_rss || old) {
        return Err("usage: lvmdap-trace load-lvm-rss|load-lvm-rss-old|load-in-rss|read-pt FITS OUTDIR [options]".into());
    }
    let mut o = LoadOptions::default();
    let mut n_hdu = 0usize;
    let mut i = 3;
    while i + 1 < a.len() + 1 && i < a.len() {
        let v = a.get(i + 1).ok_or("missing option value")?;
        match a[i].as_str() {
            "--m2a" => o.m2a = v.parse()?,
            "--flux-scale" => o.flux_scale = v.parse()?,
            "--ny" => o.ny_range = Some(range(v)?),
            "--nx" => o.nx_range = Some(range(v)?),
            "--sky-hack" => o.sky_hack = v == "1",
            "--get-lsf" => o.get_lsf = v == "1",
            "--get-mask" => o.get_mask = v == "1",
            "--nhdu" => n_hdu = v.parse()?,
            x => return Err(format!("unknown option {x}").into()),
        }
        i += 2;
    }
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let r = if in_rss {
        load_in_rss(&a[1], n_hdu, &o)?
    } else if old {
        lvmdap_rs::readers::load_lvm_rss_old(&a[1], &o)?
    } else {
        load_lvm_rss(&a[1], &o)?
    };
    let mut meta = Vec::new();
    put(dir, "wl", &Arr::F64(r.wl.clone()), &[r.wl.len()], &mut meta)?;
    put(dir, "flux", &r.flux, &[r.nrow, r.ncol], &mut meta)?;
    put(dir, "eflux", &r.eflux, &[r.nrow, r.ncol], &mut meta)?;
    if let Some(l) = &r.lsf {
        put(dir, "lsf", l, &[r.nrow, r.ncol], &mut meta)?;
    }
    if let Some(m) = &r.mask {
        put(dir, "mask", m, &[r.nrow, r.ncol], &mut meta)?;
    }
    let h = &r.hdr;
    let log: Vec<String> = r.log.iter().map(|s| jstr(s)).collect();
    let text = format!(
        "{{\"arrays\": {{{}}}, \"header\": {{\"CRVAL1\": {:?}, \"CDELT1\": {:?}, \"NAXIS1\": {}, \"NAXIS2\": {}, \"from_primary\": {}}}, \"log\": [{}]}}\n",
        meta.join(", "), h.crval1, h.cdelt1, h.naxis1, h.naxis2, h.from_primary, log.join(", "));
    fs::write(dir.join("meta.json"), text)?;
    Ok(())
}

/// lvmdap-trace read-pt FITS OUTDIR [--agcam PATH] [--nobad 0|1] [--ny LO:HI]
fn read_pt_cmd(a: &[String]) -> Result<(), Box<dyn Error>> {
    let (mut agcam, mut nobad, mut ny) = ("none".to_string(), false, None);
    let mut i = 3;
    while i < a.len() {
        let v = a.get(i + 1).ok_or("missing option value")?;
        match a[i].as_str() {
            "--agcam" => agcam = v.clone(),
            "--nobad" => nobad = v == "1",
            "--ny" => ny = Some(range(v)?),
            x => return Err(format!("unknown option {x}").into()),
        }
        i += 2;
    }
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let t = read_pt(&a[1], &agcam, nobad, ny)?;
    let n = t.id.len();
    let mut meta = Vec::new();
    put(dir, "ra", &Arr::F64(t.ra.clone()), &[n], &mut meta)?;
    put(dir, "dec", &Arr::F64(t.dec.clone()), &[n], &mut meta)?;
    put(dir, "mask", &Arr::U8(t.mask.iter().map(|&b| b as u8).collect()), &[n], &mut meta)?;
    put(dir, "fiberid", &Arr::I64(t.fiberid.clone()), &[n], &mut meta)?;
    put(dir, "exposure", &Arr::I64(t.exposure.clone()), &[n], &mut meta)?;
    let ids: Vec<String> = t.id.iter().map(|s| jstr(s)).collect();
    let w = t.id_width;
    fs::write(dir.join("meta.json"), format!(
        "{{\"arrays\": {{{}}}, \"header\": {{\"colnames\": [\"id\", \"ra\", \"dec\", \"mask\", \"fiberid\", \"exposure\"], \"id_dtype\": \"<U{w}\", \"mask_dtype\": \"bool\"}}, \"log\": [{}]}}\n",
        meta.join(", "), ids.join(", ")))?;
    Ok(())
}

/// lvmdap-trace npcheck IN.bin DTYPE NROW:NCOL OUTDIR -> sum.bin (row sums), nanstd.bin, medfilt.bin (k=51)
fn npcheck(a: &[String]) -> Result<(), Box<dyn Error>> {
    use lvmdap_rs::npcompat::{median_filter_rows, nanstd_rows, np_sum};
    let raw = fs::read(&a[1])?;
    let (r, c) = a[3].split_once(':').ok_or("NROW:NCOL")?;
    let (_nrow, ncol): (usize, usize) = (r.parse()?, c.parse()?);
    let dir = Path::new(&a[4]);
    fs::create_dir_all(dir)?;
    macro_rules! run {
        ($t:ty, $n:expr) => {{
            let v: Vec<$t> = raw.chunks_exact($n).map(|b| <$t>::from_le_bytes(b.try_into().unwrap())).collect();
            let sums: Vec<$t> = v.chunks_exact(ncol).map(|row| np_sum(row)).collect();
            let wr = |name: &str, x: &[$t]| fs::write(dir.join(name), x.iter().flat_map(|y| y.to_le_bytes()).collect::<Vec<u8>>());
            wr("sum.bin", &sums)?;
            wr("nanstd.bin", &nanstd_rows(&v, ncol))?;
            wr("medfilt.bin", &median_filter_rows(&v, ncol, 51))?;
        }};
    }
    match a[2].as_str() {
        "float64" => run!(f64, 8),
        "float32" => run!(f32, 4),
        d => return Err(format!("dtype {d}").into()),
    }
    Ok(())
}

/// lvmdap-trace load-input-data FITS OUTDIR [--ny LO:HI] [--nx LO:HI] [--sky-hack 0|1] [--mask-to-val 0|1]
///                                          [--flux-scale X] [--sigma-gas X]
fn load_input_data_cmd(a: &[String]) -> Result<(), Box<dyn Error>> {
    use lvmdap_rs::input::{load_input_data, InputArgs};
    let (mut ny, mut nx, mut sky, mut mtv, mut fs_, mut sg) = (None, None, false, true, 1e16, 1.0);
    let mut i = 3;
    while i < a.len() {
        let v = a.get(i + 1).ok_or("missing option value")?;
        match a[i].as_str() {
            "--ny" => ny = Some(range(v)?),
            "--nx" => nx = Some(range(v)?),
            "--sky-hack" => sky = v == "1",
            "--mask-to-val" => mtv = v == "1",
            "--flux-scale" => fs_ = v.parse()?,
            "--sigma-gas" => sg = v.parse()?,
            x => return Err(format!("unknown option {x}").into()),
        }
        i += 2;
    }
    let args = InputArgs { lvm_file: a[1].clone(), in_cube: false, lvmsim: false, in_rss: false, remask: false, sigma_gas: sg };
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let d = load_input_data(&args, ny, nx, sky, mtv, fs_)?;
    let (r, c) = (d.nrow, d.ncol);
    let n = d.tab_pt.id.len();
    let mut meta = Vec::new();
    put(dir, "wl", &Arr::F64(d.wl.clone()), &[d.wl.len()], &mut meta)?;
    put(dir, "flux", &d.flux, &[r, c], &mut meta)?;
    put(dir, "eflux", &d.eflux, &[r, c], &mut meta)?;
    put(dir, "lsf", &d.lsf, &[r, c], &mut meta)?;
    put(dir, "lsf_mean", &d.lsf_mean, &[d.lsf_mean.len()], &mut meta)?;
    put(dir, "input_mask", &d.input_mask, &[r, c], &mut meta)?;
    put(dir, "bad_pixels", &Arr::U8(d.bad_pixels.iter().map(|&b| b as u8).collect()), &[r, c], &mut meta)?;
    let t = &d.tab_pt;
    put(dir, "pt_ra", &Arr::F64(t.ra.clone()), &[n], &mut meta)?;
    put(dir, "pt_dec", &Arr::F64(t.dec.clone()), &[n], &mut meta)?;
    put(dir, "pt_mask", &Arr::U8(t.mask.iter().map(|&b| b as u8).collect()), &[n], &mut meta)?;
    put(dir, "pt_fiberid", &Arr::I64(t.fiberid.clone()), &[n], &mut meta)?;
    put(dir, "pt_exposure", &Arr::I64(t.exposure.clone()), &[n], &mut meta)?;
    let mut log: Vec<String> = d.log.iter().map(|s| jstr(s)).collect();
    log.extend(t.id.iter().map(|s| jstr(&format!("id {s}"))));
    let h = &d.hdr;
    fs::write(dir.join("meta.json"), format!(
        "{{\"arrays\": {{{}}}, \"header\": {{\"CRVAL1\": {:?}, \"CDELT1\": {:?}, \"NAXIS1\": {}, \"NAXIS2\": {}, \"bad_dtype\": \"bool\", \"pt_colnames\": [\"id\", \"ra\", \"dec\", \"mask\", \"fiberid\", \"exposure\"], \"pt_id_dtype\": \"<U{}\", \"pt_mask_dtype\": \"bool\"}}, \"log\": [{}]}}\n",
        meta.join(", "), h.crval1, h.cdelt1, h.naxis1, h.naxis2, t.id_width, log.join(", ")))?;
    Ok(())
}

/// lvmdap-trace prepare-fit-inputs FITS OUTDIR --el-file F --el-long F --mask-file F|none --sky-file F|none
///     [--sigma-gas X] [--max-span X] [--max-adj X] [--mask-to-val 0|1] [--sky-half X]
type Opts = std::collections::HashMap<String, String>;

fn prepare_from_args(a: &[String]) -> Result<(lvmdap_rs::input::Prepared, Opts), Box<dyn Error>> {
    use lvmdap_rs::input::{load_input_data, prepare_fit_inputs, InputArgs, PrepConfig};
    let mut o = Opts::new();
    let mut i = 3;
    while i < a.len() {
        o.insert(a[i].clone(), a.get(i + 1).ok_or("missing option value")?.clone());
        i += 2;
    }
    let get = |k: &str, d: &str| o.get(k).cloned().unwrap_or(d.to_string());
    let opt = |k: &str| o.get(k).filter(|v| v.as_str() != "none").cloned();
    let sigma_gas: f64 = get("--sigma-gas", "0.8").parse()?;
    let mtv = get("--mask-to-val", "1") == "1";
    let cfg = PrepConfig {
        emission_lines_file: o.get("--el-file").ok_or("--el-file")?.clone(),
        emission_lines_file_long: o.get("--el-long").ok_or("--el-long")?.clone(),
        mask_file: opt("--mask-file"), sky_lines_file: opt("--sky-file"),
        sky_half_width: o.get("--sky-half").map(|v| v.parse()).transpose()?, sky_lsf_factor: 1.0, sigma_gas,
        max_cluster_span: get("--max-span", "300").parse()?, max_adjacent_distance: get("--max-adj", "100").parse()?,
    };
    let args = InputArgs { lvm_file: a[1].clone(), in_cube: false, lvmsim: false, in_rss: false, remask: false, sigma_gas };
    let d = load_input_data(&args, None, None, false, mtv, 1e16)?;
    Ok((prepare_fit_inputs(d, &cfg, mtv)?, o))
}

fn prepare_cmd(a: &[String]) -> Result<(), Box<dyn Error>> {
    use lvmdap_rs::lines::ElRow;
    let (p, _) = prepare_from_args(a)?;
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let d = &p.data;
    let (r, c) = (d.nrow, d.ncol);
    let mut meta = Vec::new();
    let b2u = |v: &[bool]| Arr::U8(v.iter().map(|&b| b as u8).collect());
    put(dir, "rss_flux", &d.flux, &[r, c], &mut meta)?;
    put(dir, "rss_eflux", &d.eflux, &[r, c], &mut meta)?;
    put(dir, "LSF_rss", &d.lsf, &[r, c], &mut meta)?;
    put(dir, "input_mask", &d.input_mask, &[r, c], &mut meta)?;
    put(dir, "bad_pixels", &b2u(&d.bad_pixels), &[r, c], &mut meta)?;
    put(dir, "general_wave_mask", &b2u(&p.general_wave_mask), &[c], &mut meta)?;
    let t = &d.tab_pt;
    let n = t.id.len();
    put(dir, "pt_ra", &Arr::F64(t.ra.clone()), &[n], &mut meta)?;
    put(dir, "pt_dec", &Arr::F64(t.dec.clone()), &[n], &mut meta)?;
    put(dir, "pt_mask", &b2u(&t.mask), &[n], &mut meta)?;
    put(dir, "pt_fiberid", &Arr::I64(t.fiberid.clone()), &[n], &mut meta)?;
    put(dir, "pt_exposure", &Arr::I64(t.exposure.clone()), &[n], &mut meta)?;
    let te = &p.tab_el;
    let wl = |v: &[ElRow]| Arr::F32(v.iter().map(|x| x.wl).collect());
    put(dir, "el_wl", &wl(te), &[te.len()], &mut meta)?;
    put(dir, "el_blended", &Arr::I64(te.iter().map(|x| x.blended).collect()), &[te.len()], &mut meta)?;
    put(dir, "el_lsf", &Arr::F32(te.iter().map(|x| x.lsf).collect()), &[te.len()], &mut meta)?;
    put(dir, "el_cluster_id", &Arr::I64(p.el_cluster_id.clone()), &[te.len()], &mut meta)?;
    put(dir, "strong_wl", &wl(&p.tab_el_strong), &[p.tab_el_strong.len()], &mut meta)?;
    let flat = |cl: &[Vec<ElRow>], pre: &str, meta: &mut Vec<String>| -> Result<Vec<String>, Box<dyn Error>> {
        let cat: Vec<ElRow> = cl.iter().flatten().cloned().collect();
        put(dir, &format!("{pre}_sizes"), &Arr::I64(cl.iter().map(|x| x.len() as i64).collect()), &[cl.len()], meta)?;
        if !cat.is_empty() {
            put(dir, &format!("{pre}_wl"), &wl(&cat), &[cat.len()], meta)?;
            put(dir, &format!("{pre}_blended"), &Arr::I64(cat.iter().map(|x| x.blended).collect()), &[cat.len()], meta)?;
            put(dir, &format!("{pre}_lsf"), &Arr::F32(cat.iter().map(|x| x.lsf).collect()), &[cat.len()], meta)?;
        }
        Ok(cat.iter().map(|x| x.id.clone()).collect())
    };
    let ids_cl = flat(&p.el_clusters, "cl", &mut meta)?;
    let ids_pm = flat(&p.pm_strong_clusters, "pm", &mut meta)?;
    let integ: Vec<ElRow> = p.pm_strong_clusters.iter().flatten().cloned().collect();
    put(dir, "integrated_wl", &wl(&integ), &[integ.len()], &mut meta)?;
    let mut log: Vec<String> = d.log.iter().map(|s| jstr(s)).collect();
    log.extend(t.id.iter().map(|s| jstr(&format!("pt {s}"))));
    log.extend(te.iter().map(|x| jstr(&format!("el {}", x.id))));
    log.extend(p.tab_el_strong.iter().map(|x| jstr(&format!("strong {}", x.id))));
    log.extend(ids_cl.iter().map(|s| jstr(&format!("cl {s}"))));
    log.extend(ids_pm.iter().map(|s| jstr(&format!("pm {s}"))));
    fs::write(dir.join("meta.json"), format!(
        "{{\"arrays\": {{{}}}, \"header\": {{\"NAXIS2\": {}, \"pt_id_dtype\": \"<U{}\", \"el_colnames\": [\"id\", \"wl\", \"blended\", \"lsf\"], \"el_id_dtype\": \"<U{}\"}}, \"log\": [{}]}}\n",
        meta.join(", "), d.hdr.naxis2, t.id_width, lvmdap_rs::lines::el_id_width(te), log.join(", ")))?;
    Ok(())
}

/// lvmdap-trace general-mask WL.bin OUTDIR [--lsf LSF.bin] [--mask-file F] [--sky-file F] [--sky-half X] [--factor X]
fn general_mask_cmd(a: &[String]) -> Result<(), Box<dyn Error>> {
    let rd = |p: &str| -> Result<Vec<f64>, Box<dyn Error>> {
        Ok(fs::read(p)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let wl = rd(&a[1])?;
    let mut o = std::collections::HashMap::new();
    let mut i = 3;
    while i < a.len() {
        o.insert(a[i].clone(), a.get(i + 1).ok_or("missing option value")?.clone());
        i += 2;
    }
    let lsf = o.get("--lsf").map(|p| rd(p)).transpose()?;
    let factor: f64 = o.get("--factor").map(|v| v.parse()).transpose()?.unwrap_or(1.0);
    let m = lvmdap_rs::lines::load_general_wavelength_mask(&wl, &o.get("--mask-file").cloned(), &o.get("--sky-file").cloned(),
        o.get("--sky-half").map(|v| v.parse()).transpose()?, lsf.as_deref(), factor)?;
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let mut meta = Vec::new();
    put(dir, "mask", &Arr::U8(m.iter().map(|&b| b as u8).collect()), &[m.len()], &mut meta)?;
    fs::write(dir.join("meta.json"), format!("{{\"arrays\": {{{}}}, \"header\": {{}}, \"log\": []}}\n", meta.join(", ")))?;
    Ok(())
}

/// lvmdap-trace make-masks FITS OUTDIR <prepare options> [--stellar-z X] [--gas-z X|same|none]
///   [--cloud SOURCE:MIN:MAX:HALF|none] [--scan-half X] [--sn-cut X] [--peak-nsigma X] [--mask-nsigma X]
///   [--sigma-int X] [--stage1 0|1]
/// dap.py lines 520-548 after the stage up to line 509.
fn make_masks_cmd(a: &[String]) -> Result<(), Box<dyn Error>> {
    use lvmdap_rs::multicomp::*;
    let (p, o) = prepare_from_args(a)?;
    let get = |k: &str, d: &str| o.get(k).cloned().unwrap_or(d.to_string());
    let d = &p.data;
    let (nrow, ncol) = (d.nrow, d.ncol);
    // hdr_0.get('LVMCUBE', False): only the non-cube branch is translated
    if lvmdap_rs::readers::primary_flag(&a[1], "LVMCUBE")? {
        return Err("LVMCUBE primary header branch not yet replicated".into());
    }
    let lsf32 = match &d.lsf { Arr::F32(v) => v.clone(), _ => return Err("LSF_rss dtype not yet replicated".into()) };
    let lsf_mean = lsf_mean_f32(&lsf32, ncol);
    let stellar_z: f64 = get("--stellar-z", "0.0009375640589717304").parse()?;
    let gz = get("--gas-z", "same");
    let gas_z: Option<f64> = match gz.as_str() { "none" => None, "same" => Some(stellar_z), v => Some(v.parse()?) };
    let s = MaskSettings {
        scan_half_range_kms: get("--scan-half", "400").parse()?, scan_sn_cut: get("--sn-cut", "5").parse()?,
        peak_nsigma: get("--peak-nsigma", "3").parse()?, mask_nsigma: get("--mask-nsigma", "3").parse()?,
        sigma_int_kms: get("--sigma-int", "30").parse()?,
    };
    let windows = match get("--cloud", "none").as_str() {
        "none" => None,
        c => {
            let f: Vec<&str> = c.split(':').collect();
            let gzv = gas_z.ok_or("AttributeError: 'Namespace' object has no attribute 'gas_prior_redshift'")?;
            cloud_scan_windows(Some(f[0]), Some(f[1].parse()?), Some(f[2].parse()?), gzv, f[3].parse()?)?
        }
    };
    let stage1 = get("--stage1", "1") == "1";
    let mask_lsf: Vec<f64> = mask_lsf_f32(&lsf32, &lsf_mean).iter().map(|&x| x as f64).collect();
    let flux = match &d.flux { Arr::F64(v) => v.clone(), _ => return Err("rss_flux dtype not yet replicated".into()) };
    let eflux = match &d.eflux { Arr::F64(v) => v.clone(), _ => return Err("rss_eflux dtype not yet replicated".into()) };
    let strong: Vec<f32> = p.tab_el_strong.iter().map(|x| x.wl).collect();
    let mut out = Stdout::default();
    let m = make_masks(&d.wl, &flux, &eflux, &d.bad_pixels, &mask_lsf, &strong, &strong, stellar_z, gas_z, &s, windows, &mut out)?;
    let count: Vec<i64> = (0..nrow).map(|i| m.components[i * 3..i * 3 + 3].iter().filter(|x| x.is_finite()).count() as i64).collect();
    let ge1 = count.iter().filter(|&&c| c >= 1).count();
    let ge2 = count.iter().filter(|&&c| c >= 2).count();
    out.0.push_str(&format!("# Component scan: {ge2} of {nrow} fibers have multiple velocity candidates\n"));
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let mut meta = Vec::new();
    let b2u = |v: &[bool]| Arr::U8(v.iter().map(|&b| b as u8).collect());
    put(dir, "lsf_mean", &Arr::F32(lsf_mean), &[ncol], &mut meta)?;
    put(dir, "multicomp_masks", &b2u(&m.masks), &[nrow, ncol], &mut meta)?;
    put(dir, "reference_mask", &b2u(&m.reference), &[nrow, ncol], &mut meta)?;
    put(dir, "multicomp_velocities", &Arr::F64(m.components.clone()), &[nrow, 3], &mut meta)?;
    if stage1 {
        put(dir, "multicomp_kinds", &b2u(&m.kinds), &[nrow, 3], &mut meta)?;
        put(dir, "multicomp_scores", &Arr::F64(m.ranks.clone()), &[nrow, 3], &mut meta)?;
    }
    put(dir, "pt_ncomp_scan", &Arr::I64(count), &[nrow], &mut meta)?;
    for j in 0..3 {
        let v: Vec<f64> = (0..nrow).map(|i| m.components[i * 3 + j]).collect();
        put(dir, &format!("pt_vcomp_scan_{}", j + 1), &Arr::F64(v), &[nrow], &mut meta)?;
    }
    let log: Vec<String> = out.0.split('\n').map(jstr).collect();
    let cw = match windows {
        None => "null".to_string(),
        Some(((a0, a1), (b0, b1))) => format!("[[{}, {}], [{}, {}]]", pyf(a0), pyf(a1), pyf(b0), pyf(b1)),
    };
    fs::write(dir.join("meta.json"), format!(
        "{{\"arrays\": {{{}}}, \"header\": {{\"bad_pixels_dtype\": \"bool\", \"LVMCUBE\": false, \"ge1\": {ge1}, \"ge2\": {ge2}, \"units\": [\"km / s\", \"km / s\", \"km / s\"], \"pt_colnames\": [\"id\", \"ra\", \"dec\", \"mask\", \"fiberid\", \"exposure\", \"ncomp_scan\", \"vcomp_scan_1\", \"vcomp_scan_2\", \"vcomp_scan_3\"], \"cloud_windows\": {cw}}}, \"log\": [{}]}}\n",
        meta.join(", "), log.join(", ")))?;
    Ok(())
}

/// JSON float as Python's json module writes it (repr).
fn pyf(x: f64) -> String {
    lvmdap_rs::npcompat::py_repr_f64(x)
}

/// lvmdap-trace integrated FITS OUTDIR <prepare options> [--z X] [--auto-z-min X] [--auto-z-max X]
///   [--sn-cut TOKEN] [--integrated-fiberids a,b,...|none] [--flux-scale-org A:B]
/// dap.py lines 550-614 after the stage up to line 509.
fn integrated_cmd(a: &[String]) -> Result<(), Box<dyn Error>> {
    use lvmdap_rs::integrated::*;
    use lvmdap_rs::npcompat::{np_median, py_repr_f64};
    let (p, o) = prepare_from_args(a)?;
    let get = |k: &str, d: &str| o.get(k).cloned().unwrap_or(d.to_string());
    let d = &p.data;
    let (nrow, ncol) = (d.nrow, d.ncol);
    let lsf32 = match &d.lsf { Arr::F32(v) => v.clone(), _ => return Err("LSF_rss dtype not yet replicated".into()) };
    let mut flux = match &d.flux { Arr::F64(v) => v.clone(), _ => return Err("rss_flux dtype not yet replicated".into()) };
    let eflux = match &d.eflux { Arr::F64(v) => v.clone(), _ => return Err("rss_eflux dtype not yet replicated".into()) };
    for opt in ["--negate-band", "--nan-band"] {
        if let Some(b) = o.get(opt) {
            let (lo, hi) = b.split_once(':').ok_or("LO:HI")?;
            let (lo, hi): (f64, f64) = (lo.parse()?, hi.parse()?);
            for r in 0..nrow {
                for c in 0..ncol {
                    if d.wl[c] >= lo && d.wl[c] <= hi {
                        let v = &mut flux[r * ncol + c];
                        *v = if opt == "--negate-band" { -v.abs() } else { f64::NAN };
                    }
                }
            }
        }
    }
    let num = |t: &str| -> Result<PyNum, Box<dyn Error>> {
        Ok(if t.trim_start_matches('-').chars().all(|c| c.is_ascii_digit()) { PyNum::Int(t.parse()?) } else { PyNum::Float(t.parse()?) })
    };
    let z: f64 = get("--z", "0.0009375640589717304").parse()?;
    let zmin: f64 = get("--auto-z-min", "0.0006039994541790742").parse()?;
    let zmax: f64 = get("--auto-z-max", "0.0012711286637643866").parse()?;
    let sn = num(&get("--sn-cut", "5"))?;
    let mut log = Vec::new();
    let mut integ = create_integrated_spectra(&d.wl, &flux, &eflux, &lsf32, zmin, zmax, sn, (6400.0, 6500.0),
                                              &d.bad_pixels, z, 100.0, &mut log)?;
    let mut int_bad: Vec<bool> = d.bad_pixels.clone();
    let mut int_nrow = nrow;
    let fids = get("--integrated-fiberids", "none");
    if fids != "none" && !fids.is_empty() {
        let list: Vec<i64> = fids.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let rows: Vec<usize> = (0..nrow).filter(|&r| list.contains(&d.tab_pt.fiberid[r])).collect();
        if !rows.is_empty() {
            let take = |v: &[f64]| -> Vec<f64> { rows.iter().flat_map(|&r| v[r * ncol..(r + 1) * ncol].iter().copied()).collect() };
            let l2: Vec<f32> = rows.iter().flat_map(|&r| lsf32[r * ncol..(r + 1) * ncol].iter().copied()).collect();
            let b2: Vec<bool> = rows.iter().flat_map(|&r| d.bad_pixels[r * ncol..(r + 1) * ncol].iter().copied()).collect();
            let g = create_integrated_spectra(&d.wl, &take(&flux), &take(&eflux), &l2, zmin, zmax, sn, (6400.0, 6500.0),
                                              &b2, z, 100.0, &mut log)?;
            // keys starting with 'int_' or 'rat_flux_cw' are replaced
            integ = Integrated { sn_map: integ.sn_map, high_sn_mask: integ.high_sn_mask, we: integ.we, cw: integ.cw, ..g };
            int_bad = b2;
            int_nrow = rows.len();
            log.push(format!("# Integrated spectrum from {} galaxy fibers (LV foreground classification)", rows.len()));
        } else {
            log.push("# Integrated spectrum: no listed galaxy fiber found; using all fibers".into());
        }
    }
    let ie = &integ.int_eflux_mean;
    let bad_integrated: Vec<bool> = (0..ncol)
        .map(|c| (0..int_nrow).all(|r| int_bad[r * ncol + c]) || !integ.int_flux_mean[c].is_finite() || !ie[c].is_finite() || ie[c] <= 0.0)
        .collect();
    let (fit_f, fit_e) = lvmdap_rs::input::repair_masked_rss_spectra(&Arr::F64(integ.int_flux_mean.clone()), &Arr::F64(ie.clone()),
                                                                     &bad_integrated, ncol, 1e6)?;
    log.push(format!("# Integrated fit: {} wavelength samples repaired with inflated errors", bad_integrated.iter().filter(|&&b| b).count()));
    let pi = prepare_integrated_spectrum(&integ.int_flux_mean, ie, 51, &mut log);
    let (fa, fb) = get("--flux-scale-org", "-1:1").split_once(':').map(|(x, y)| (x.to_string(), y.to_string())).ok_or("A:B")?;
    let (fa, fb) = (num(&fa)?, num(&fb)?);
    let mut fs = [fa.value(), fb.value()];
    if fs[0] == -1.0 && fs[1] == 1.0 {
        let med = np_median(&pi.m_flux);
        fs[0] = -0.1 * med.abs();
        fs[1] = 3.0 * med.abs() + 10.0 * np_std(&pi.m_flux);
    }
    let fs_types = if fa.value() == -1.0 && fb.value() == 1.0 { ["float64".to_string(), "float64".to_string()] } else {
        [fa, fb].map(|x| match x { PyNum::Int(_) => "int".to_string(), PyNum::Float(_) => "float".to_string() })
    };
    let dir = Path::new(&a[2]);
    fs::create_dir_all(dir)?;
    let mut meta = Vec::new();
    let b2u = |v: &[bool]| Arr::U8(v.iter().map(|&b| b as u8).collect());
    let f = |v: &Vec<f64>| Arr::F64(v.clone());
    let i = &integ;
    for (k, v, n) in [("I_SN_map", f(&i.sn_map), nrow), ("I_cw", f(&i.cw), nrow), ("I_high_SN_mask", b2u(&i.high_sn_mask), nrow),
                      ("I_int_eflux", f(&i.int_eflux), ncol), ("I_int_eflux_cw", f(&i.int_eflux_cw), ncol),
                      ("I_int_eflux_mean", f(&i.int_eflux_mean), ncol), ("I_int_eflux_we", f(&i.int_eflux_we), ncol),
                      ("I_int_flux", f(&i.int_flux), ncol), ("I_int_flux_cw", f(&i.int_flux_cw), ncol),
                      ("I_int_flux_mean", f(&i.int_flux_mean), ncol), ("I_int_flux_w_ce", f(&i.int_flux_w_ce), ncol),
                      ("I_int_flux_we", f(&i.int_flux_we), ncol), ("I_int_lsf", f(&i.int_lsf), ncol),
                      ("I_int_nvalid", Arr::I64(i.int_nvalid.clone()), ncol), ("I_rat_flux_cw", f(&i.rat_flux_cw), ncol),
                      ("I_we", f(&i.we), nrow), ("bad_integrated", b2u(&bad_integrated), ncol),
                      ("int_fit_flux", f(&fit_f), ncol), ("int_fit_eflux", f(&fit_e), ncol), ("m_flux", f(&pi.m_flux), ncol),
                      ("e_flux", f(&pi.e_flux), ncol), ("s_flux", f(&pi.s_flux), ncol)] {
        put(dir, k, &v, &[n], &mut meta)?;
    }
    put(dir, "m_flux_rss", &Arr::F64(pi.m_flux.clone()), &[1, ncol], &mut meta)?;
    let rep = |x: f64| jstr(&py_repr_f64(x));
    let mut extra = String::new();
    let mut rz_err: Option<String> = None;
    if get("--redshift", "0") == "1" {
        use lvmdap_rs::redshift::*;
        let rz: Vec<f64> = get("--rz-params", "5,15,21,5,2,1,150,3").split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let zr: Vec<f64> = get("--zr", "0.00016678230239632811,-0.002398081988954832,0.004273210106898293")
            .split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
        let mut redshift = vec![z];
        redshift.extend(zr);
        if let Some(gp) = o.get("--gas-prior-z") {
            redshift[0] = gp.parse()?; // gas_args.redshift[0] = args.gas_prior_redshift
        }
        let mut ra = RedshiftArgs { n_narrow: rz[0] as i64, n_medium: rz[1] as i64, n_broad: rz[2] as i64, n_iter: rz[3] as i64,
            peak_threshold: rz[4], n_cut_peaks: rz[5], velocity_tolerance: rz[6], min_matches: rz[7] as i64,
            auto_redshift: get("--rz-auto", "1") == "1", z_min: zmin, z_max: zmax, verbose: get("--rz-verbose", "0") == "1",
            redshift_is_np: vec![false; redshift.len()], redshift, w_range_nl_str: "[3750, 4200]".into() };
        let mask = if get("--rz-mask", "general") == "general" { Some(&p.general_wave_mask[..]) } else { None };
        match estimate_integrated_redshift(&d.wl, &integ.int_flux_we, &integ.int_eflux_we, &mut ra, true, mask, &mut log) {
            Err(e) => rz_err = Some(e),
            Ok(r) => {
                log.push(format!("# Integrated gas redshift: {}", lvmdap_rs::npcompat::py_fixed(r.z_guess, 8)));
                let dd = &r.decomposition;
                for (k, v) in [("D_trend_cw", &dd.trend_cw), ("D_trend_cw_broad", &dd.trend_cw_broad), ("D_eline_only", &dd.eline_only),
                               ("D_st_flux_cw", &dd.st_flux_cw), ("D_pos_abs_flux_cw", &dd.pos_abs_flux_cw), ("D_bg_spec", &dd.bg_spec),
                               ("D_res_bg_spec", &dd.res_bg_spec)] {
                    put(dir, k, &Arr::F64(v.clone()), &[ncol], &mut meta)?;
                }
                let sol = |s: &Solution| -> String {
                    [py_repr_f64(s.z), py_repr_f64(s.velocity_kms), s.n_matches.to_string(), py_repr_f64(s.score),
                     py_repr_f64(s.rms_velocity_kms), s.matches.iter().map(|m| m.name).collect::<Vec<_>>().join(","),
                     py_repr_f64(s.matched_weight), py_repr_f64(s.group_bonus), s.detected_groups.join(","),
                     py_repr_f64(s.residual_penalty)].join("|")
                };
                let tn = |b: bool| jstr(if b { "float64" } else { "float" });
                let zg_is_np = !r.solutions.is_empty() || ra.redshift_is_np[0];
                extra = format!(", \"z_guess\": {}, \"z_guess_type\": {}, \"gas_redshift\": [{}], \"gas_redshift_types\": [{}], \"args_redshift\": [{}], \"solutions\": [{}]",
                    rep(r.z_guess), tn(zg_is_np), ra.redshift.iter().map(|&x| rep(x)).collect::<Vec<_>>().join(", "),
                    ra.redshift_is_np.iter().map(|&b| tn(b)).collect::<Vec<_>>().join(", "),
                    std::iter::once(z).chain(get("--zr", "0.00016678230239632811,-0.002398081988954832,0.004273210106898293")
                        .split(',').map(|x| x.parse::<f64>().unwrap())).map(rep).collect::<Vec<_>>().join(", "),
                    r.solutions.iter().map(|s| jstr(&sol(s))).collect::<Vec<_>>().join(", "));
            }
        }
    }
    let mut tail = String::new();
    let mut mm_err: Option<String> = None;
    if rz_err.is_none() && get("--int-masks", "0") == "1" {
        // dap.py 520 (lsf_mean), 525 (gas_prior_z), 694-705 (integrated make_masks; stellar z = args.redshift[0])
        use lvmdap_rs::multicomp::*;
        if lvmdap_rs::readers::primary_flag(&a[1], "LVMCUBE")? {
            return Err("LVMCUBE primary header branch not yet replicated".into());
        }
        let lsf_mean = lsf_mean_f32(&lsf32, ncol);
        let gas_z: Option<f64> = match o.get("--gas-prior-z") { Some(v) => Some(v.parse()?), None => None };
        let st = MaskSettings {
            scan_half_range_kms: get("--scan-half", "400").parse()?, scan_sn_cut: get("--mm-sn-cut", "5").parse()?,
            peak_nsigma: get("--peak-nsigma", "3").parse()?, mask_nsigma: get("--mask-nsigma", "3").parse()?,
            sigma_int_kms: get("--sigma-int", "30").parse()?,
        };
        let mut windows = None;
        let mut werr = None;
        if let Some(c) = o.get("--cloud").filter(|c| c.as_str() != "none") {
            let f: Vec<&str> = c.split(':').collect();
            match gas_z {
                None => werr = Some("AttributeError: 'Namespace' object has no attribute 'gas_prior_redshift'".to_string()),
                Some(gzv) => match cloud_scan_windows(Some(f[0]), Some(f[1].parse()?), Some(f[2].parse()?), gzv, f[3].parse()?) {
                    Ok(w) => windows = w,
                    Err(e) => werr = Some(e),
                },
            }
        }
        if let Some(e) = werr {
            mm_err = Some(e);
        } else {
            let strong: Vec<f32> = p.tab_el_strong.iter().map(|x| x.wl).collect();
            let lsf64: Vec<f64> = lsf_mean.iter().map(|&x| x as f64).collect();
            let mut out = Stdout::default();
            match make_masks(&d.wl, &fit_f, &fit_e, &bad_integrated, &lsf64, &strong, &strong, z, gas_z, &st, windows, &mut out) {
                Err(e) => mm_err = Some(e),
                Ok(m) => {
                    put(dir, "M_lsf_mean", &Arr::F32(lsf_mean.clone()), &[ncol], &mut meta)?;
                    put(dir, "M_integrated_continuum_mask", &b2u(&m.masks), &[ncol], &mut meta)?;
                    put(dir, "M_masks", &b2u(&m.masks), &[1, ncol], &mut meta)?;
                    put(dir, "M_velocities", &Arr::F64(m.components.clone()), &[1, 3], &mut meta)?;
                    put(dir, "M_kinds", &b2u(&m.kinds), &[1, 3], &mut meta)?;
                    put(dir, "M_scores", &Arr::F64(m.ranks.clone()), &[1, 3], &mut meta)?;
                }
            }
            tail = out.0;
        }
    }
    let mut text = log.join("\n");
    text.push('\n');
    text.push_str(&tail);
    let jl: Vec<String> = text.split('\n').map(jstr).collect();
    fs::write(dir.join("meta.json"), format!(
        "{{\"arrays\": {{{}}}, \"header\": {{\"int_cw_fallback\": {}, \"m_flux_SN\": {}, \"flux_scale\": [{}, {}], \"flux_scale_types\": [{}, {}]{}}}, \"log\": [{}]}}\n",
        meta.join(", "), integ.int_cw_fallback, rep(pi.m_flux_sn), rep(fs[0]), rep(fs[1]), jstr(&fs_types[0]), jstr(&fs_types[1]), extra, jl.join(", ")))?;
    if let Some(e) = rz_err.or(mm_err) {
        return Err(e.into());
    }
    Ok(())
}
