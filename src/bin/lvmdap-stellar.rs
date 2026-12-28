//! Experimental standalone driver for pre-masked primary RSS images.
use lvmdap_rs::{fits::Rss, stellar::*, C};
use std::{env, error::Error};
fn main() -> Result<(), Box<dyn Error>> {
    lvmdap_rs::version::exit_if_requested();
    let a: Vec<_> = env::args().skip(1).collect();
    let usage="lvmdap-stellar nnls|grid|grid2|ccf FLUX.fits ERR.fits BASIS.fits WMIN WMAX VMIN VMAX SMAX AV LSF_A STEP_KMS\nUse aligned, pre-masked flux/error RSS. Grid takes the first template. CCF uses constant LSF, seed 216 and 500 km/s half-range.";
    if a.is_empty() || a[0] == "--help" {
        println!("{usage}");
        return Ok(());
    }
    if a.len() != 12 || !matches!(a[0].as_str(), "grid" | "grid2" | "nnls" | "ccf") {
        return Err(usage.into());
    }
    let flux = Rss::read(&a[1])?;
    let err = Rss::read(&a[2])?;
    let basis = Rss::read(&a[3])?;
    if !flux.aligned(&err) {
        return Err("unaligned error RSS".into());
    }
    let mut v = [0.; 8];
    for (dest, arg) in v.iter_mut().zip(&a[4..]) {
        *dest = arg.parse::<f64>()?
    }
    let [lo, hi, vmin, vmax, smax, av, lsf, step] = v;
    if v.iter().any(|a| !a.is_finite())
        || lo >= hi
        || vmin > vmax
        || smax < 0.
        || step <= 0.
        || lsf <= 0.
    {
        return Err("invalid ranges".into());
    }
    let s = Search {
        window: (lo, hi),
        z0: (vmin + vmax) / (2. * C),
        redshifts: (vmin / C, vmax / C),
        dispersions: (0., smax),
        av,
        step_kms: step,
    };
    let wave = flux.wavelengths();
    let mut tw = basis.wavelengths();
    let a0 = tw.partition_point(|&l| l <= lo - 200.);
    let end = tw.partition_point(|&l| l < hi + 200.);
    tw = tw[a0..end].to_vec();
    let templates: Vec<Vec<_>> = basis
        .flux
        .chunks_exact(basis.columns)
        .map(|r| r[a0..end].to_vec())
        .collect();
    let lsf = vec![lsf; wave.len()];
    let mask = vec![false; wave.len()];
    if a[0] == "ccf" {
        println!("row,ccf_vel,e_ccf_vel,ccf_disp,e_ccf_disp,ccf_peak,ccf_valid")
    } else {
        println!("row,z,e_z,sigma_kms,e_sigma_kms,chi2,n_pixels,z_edge,sigma_edge");
    }
    for (row, (f, e)) in flux
        .flux
        .chunks_exact(flux.columns)
        .zip(err.flux.chunks_exact(err.columns))
        .enumerate()
    {
        let o = Observation {
            wave: &wave,
            flux: f,
            error: e,
            bad: &mask,
            lsf: &lsf,
        };
        if a[0] == "ccf" {
            if let Some(r) = lvmdap_rs::ccf::measure_stellar_ccf(
                o,
                &tw,
                &templates[0],
                s.z0,
                s.redshifts,
                s.window,
                5.,
                216,
                500.,
            ) {
                println!(
                    "{row},{},{},{},{},{},{}",
                    r.velocity, r.error_v, r.sigma, r.error_s, r.peak, r.valid
                );
            } else {
                println!("{row},NaN,NaN,NaN,NaN,NaN,NaN")
            }
            continue;
        }
        if a[0] == "grid" || a[0] == "grid2" {
            // Exact port of lvmdap.stellar_grid.fit_stellar_kinematics_grid (D2); grid2 is the two-pass variant
            // with refine_bad = the (empty) pre-mask, reporting the second pass.
            let refine = if a[0] == "grid2" { Some(mask.as_slice()) } else { None };
            let g = lvmdap_rs::stellar_grid::fit_stellar_kinematics_grid(
                &wave, f, e, &lsf, &mask, Some((&tw, &templates[0])), s.window, s.z0, s.redshifts, s.dispersions,
                s.av, s.step_kms, 5., refine, lvmdap_rs::stellar_grid::DETECT_NSIGMA,
            )?;
            println!("{row},{},{},{},{},{},{},{},{}", g.z, g.e_z, g.sigma, g.e_sigma, g.chi2, g.n_pixels,
                     g.z_at_edge, g.sigma_at_edge);
            continue;
        }
        let r = fit_stellar_kinematics_nnls(o, &tw, &templates, s, step, None)?;
        println!(
            "{row},{},{},{},{},{},{},{},{}",
            r.z.value,
            r.z.error,
            r.sigma.value,
            r.sigma.error,
            r.chi2,
            r.pixels,
            r.z.edge,
            r.sigma.edge
        );
    }
    Ok(())
}
