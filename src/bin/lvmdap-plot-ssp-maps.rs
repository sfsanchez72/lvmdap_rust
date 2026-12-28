//! `ReadDatacubes(name, input_dir)._plot_SSP_maps()` with kuva: reads the pyPipe3D products with the Rust reader
//! (src/fit3d_readdatacubes.rs) and writes `{OUT_DIR}/{name}_SSP_{k}.svg` for every non-empty SSP map.
//!
//! usage: lvmdap-plot-ssp-maps NAME INPUT_DIR OUT_DIR [KEY ...]   (KEY: only these maps)
use lvmdap_rs::fit3d_readdatacubes::ReadDatacubes;
use lvmdap_rs::plot_cube_maps::plot_ssp_maps;

fn main() {
    lvmdap_rs::version::exit_if_requested();
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: lvmdap-plot-ssp-maps NAME INPUT_DIR OUT_DIR [KEY ...]");
        std::process::exit(2);
    }
    let r = ReadDatacubes::new(&a[1], Some(&a[2]), None, None, None, None, None, None).expect("ReadDatacubes");
    let keep = &a[4..];
    let planes: Vec<_> = r.ssp.planes.iter().filter(|(k, _)| keep.is_empty() || keep.contains(k)).cloned().collect();
    for (stem, svg) in plot_ssp_maps(&r.name, &planes, &r.ssp.units, &r.ssp.desc, r.nx, r.ny).expect("plot") {
        let path = format!("{}/{stem}.svg", a[3]);
        std::fs::write(&path, svg).expect("write svg");
        println!("{path}");
    }
}
