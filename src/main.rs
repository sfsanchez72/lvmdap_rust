use lvmdap_rs::{catalogue::*, fits::Rss, moments::*, rng::Generator};
use std::{env, error::Error};
fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = env::args().skip(1).collect();
    let usage="lvmdap-rs moments|catalogue GAS.fits ERR.fits VELOCITY_KMS SIGMA_A SEED N_MC REST_A...\nUse pre-subtracted, aligned primary RSS images. Output is CSV. Catalogue mode enables template fallback. Suffix both nearby wavelengths with b to mark a blend.";
    if a.is_empty() || a[0] == "--help" {
        println!("{usage}");
        return Ok(());
    }
    if !matches!(a[0].as_str(), "moments" | "catalogue") || a.len() < 8 {
        return Err(usage.into());
    }
    let gas = Rss::read(&a[1])?;
    let err = Rss::read(&a[2])?;
    if !gas.aligned(&err) {
        return Err("RSS grids differ".into());
    }
    let vel: f64 = a[3].parse()?;
    let width: f64 = a[4].parse()?;
    let mut rng = Generator::new(a[5].parse()?);
    let opt = Settings {
        width_fwhm: 2.,
        draws: a[6].parse()?,
        ..Default::default()
    };
    let catalogue = a[0] == "catalogue";
    let transitions = a[7..]
        .iter()
        .map(|s| {
            let blended = catalogue && s.ends_with('b');
            let value = if blended { &s[..s.len() - 1] } else { s };
            value.parse::<f64>().map(|rest| Transition {
                rest,
                blended,
                mc: true,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if transitions
        .iter()
        .any(|t| !t.rest.is_finite() || t.rest <= 0.)
        || width <= 0.
        || !width.is_finite()
        || !vel.is_finite()
        || !(2..=100000).contains(&opt.draws)
    {
        return Err("invalid measurement parameters".into());
    }
    let mut lines: Vec<_> = transitions.iter().map(|t| t.rest).collect();
    lines.sort_by(f64::total_cmp);
    println!("row,rest_A,flux,velocity_kms,disp_A,e_flux,e_velocity_kms,e_disp_A,status");
    for (row, (g, e)) in gas
        .flux
        .chunks_exact(gas.columns)
        .zip(err.flux.chunks_exact(gas.columns))
        .enumerate()
    {
        let mask: Vec<_> = g
            .iter()
            .zip(e)
            .map(|(f, s)| !f.is_finite() || !s.is_finite() || *s <= 0.)
            .collect();
        let spec = Spectrum {
            gas: g,
            errors: Some(e),
            crval: gas.start,
            cdelt: gas.step,
            mask: Some(&mask),
            continuum: None,
            continuum_error: None,
        };
        if catalogue {
            let cfg = Config {
                velocity: vel,
                sigma: width,
                velocity_range: 60.,
                fixed: false,
                refit: false,
                options: opt,
            };
            for (t, r) in
                transitions
                    .iter()
                    .zip(measure_catalogue(spec, &transitions, cfg, &mut rng)?)
            {
                let [f, v, d, _, ef, ev, ed, _] = r.data;
                println!("{row},{},{f},{v},{d},{ef},{ev},{ed},{:?}", t.rest, r.method);
            }
            continue;
        }
        for &rest in &lines {
            let center = rest * (1. + vel / lvmdap_rs::C);
            let half = opt.width_fwhm * width * lvmdap_rs::FWHM;
            if center - half < gas.start
                || center + half > gas.start + (gas.columns - 1) as f64 * gas.step
            {
                println!("{row},{rest},NaN,NaN,NaN,NaN,NaN,NaN,outside");
                continue;
            }
            let m = momana_spec_wave_corrected(spec, rest, vel, width, opt, &mut rng)?;
            let status = if m.needs_template(rest, width) {
                "needs_template"
            } else {
                "moment"
            };
            let [f, v, d, _, ef, ev, ed, _] = m.catalogue(rest);
            println!("{row},{rest},{f},{v},{d},{ef},{ev},{ed},{status}");
        }
    }
    Ok(())
}
