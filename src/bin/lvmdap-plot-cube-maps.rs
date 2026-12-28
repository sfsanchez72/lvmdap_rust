//! `ReadDatacubes(name, input_dir)._plot_{SSP,ELINES,indices,flux_elines}_maps()` with kuva: reads the pyPipe3D
//! products with the Rust reader (src/fit3d_readdatacubes.rs) and writes one SVG per non-empty map to OUT_DIR.
//!
//! usage: lvmdap-plot-cube-maps KIND NAME INPUT_DIR OUT_DIR [KEY ...]
//!   KIND: ssp | elines | indices | flux_elines;  KEY: only these maps (for flux_elines: `{wavelength}_{property}`)
use lvmdap_rs::fit3d_readdatacubes::ReadDatacubes;
use lvmdap_rs::plot_cube_maps::{plot_elines_maps, plot_flux_elines_maps, plot_indices_maps, plot_ssp_maps};

fn main() {
    lvmdap_rs::version::exit_if_requested();
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: lvmdap-plot-cube-maps KIND NAME INPUT_DIR OUT_DIR [KEY ...]");
        std::process::exit(2);
    }
    let r = ReadDatacubes::new(&a[2], Some(&a[3]), None, None, None, None, None, None).expect("ReadDatacubes");
    let keep = &a[5..];
    let sel = |p: &[(String, lvmdap_rs::pyfits::Pixels)]| -> Vec<(String, lvmdap_rs::pyfits::Pixels)> {
        p.iter().filter(|(k, _)| keep.is_empty() || keep.contains(k)).cloned().collect()
    };
    let figs = match a[1].as_str() {
        "ssp" => plot_ssp_maps(&r.name, &sel(&r.ssp.planes), &r.ssp.units, &r.ssp.desc, r.nx, r.ny),
        "elines" => { let e = r.elines.as_ref().expect("no ELINES product"); plot_elines_maps(&r.name, &sel(&e.planes), &e.units, &e.desc, r.nx, r.ny) }
        "indices" => plot_indices_maps(&r.name, &sel(&r.indices.as_ref().expect("no indices product").0), r.nx, r.ny),
        "flux_elines" => plot_flux_elines_maps(&r.name, r.flux_elines.as_ref().expect("no flux_elines product"), r.nx, r.ny),
        k => { eprintln!("unknown KIND {k}"); std::process::exit(2); }
    }.expect("plot");
    let pre = format!("{}_flux_elines_", r.name);
    for (stem, svg) in figs {
        if a[1] == "flux_elines" && !keep.is_empty() && !keep.iter().any(|k| stem.strip_prefix(&pre) == Some(k.as_str())) { continue; }
        let path = format!("{}/{stem}.svg", a[4]);
        std::fs::write(&path, svg).expect("write svg");
        println!("{path}");
    }
}
