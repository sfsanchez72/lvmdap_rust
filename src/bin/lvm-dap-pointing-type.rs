//! `lvm-dap-pointing-type` = `lvmdap._cmdline.pointing_type:main` (LVM-DAP 2.1.6), ported in
//! `lvmdap_rs::pointing_type::pointing_type_main` with the live SIMBAD/NED clients of `lvmdap_rs::simbad_ned`.
//! `LEGACY` (Python: `Path(pointing_type.__file__).resolve().parents[2] / '_legacy'`) is `LVMDAP_SOURCE_ROOT/_legacy`,
//! as for `lvm-dap-run`; without it the crate's own tree is used. The program name is the basename of argv[0].
//! Console-script behaviour: an uncaught exception is reported as its final `Type: message` line on stderr, status 1.
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use lvmdap_rs::local_runner::MainResult;

fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let mut args = std::env::args_os();
    let argv0 = args.next().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    let prog = argv0.rsplit('/').next().unwrap_or("lvm-dap-pointing-type").to_string();
    let argv: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let root: PathBuf = std::env::var_os("LVMDAP_SOURCE_ROOT").map(Into::into).unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
    let environ: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned())).collect();
    let mut services = |p: (f64, f64), r: f64, z: f64| lvmdap_rs::simbad_ned::live_services(p, r, z);
    let r = lvmdap_rs::pointing_type::pointing_type_main(&prog, &argv, &root.join("_legacy"), &environ, &mut services);
    let _ = std::io::stdout().flush();
    match r {
        MainResult::Return(c) => ExitCode::from(c as u8),
        MainResult::Exit(c, o, e) => { print!("{o}"); eprint!("{e}"); let _ = std::io::stdout().flush(); ExitCode::from(c as u8) }
        MainResult::Exception(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
