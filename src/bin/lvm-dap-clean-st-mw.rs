//! `lvm-dap-clean-st-mw` = `lvmdap._cmdline.dap_clean_st_mw:main` (LVM-DAP 2.1.6), ported in
//! `lvmdap_rs::clean_st_mw_main::clean_st_mw_main`. `root` (the tree holding `_legacy` and `lvmdap/etc`) is
//! `LVMDAP_SOURCE_ROOT`, as for `lvm-dap-run`; without it the crate's own tree is used. The refit runs the
//! `lvm-dap-conf` found on `PATH`, as `subprocess.run(['lvm-dap-conf', ...])` does.
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use lvmdap_rs::clean_st_mw_main::{clean_st_mw_main, Env, Outcome};

fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let mut args = std::env::args_os();
    let argv0 = args.next().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    let prog = argv0.rsplit('/').next().unwrap_or("lvm-dap-clean-st-mw").to_string();
    let argv: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let root: PathBuf = std::env::var_os("LVMDAP_SOURCE_ROOT").map(Into::into).unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
    let environ: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned())).collect();
    let columns = std::env::var("COLUMNS").ok().and_then(|c| c.parse().ok()).unwrap_or(80usize);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let r = clean_st_mw_main(&prog, &argv, &Env { root: &root, environ: &environ, now, columns });
    let _ = std::io::stdout().flush();
    match r {
        Outcome::Return(c) => ExitCode::from(c as u8),
        Outcome::Exit(c, o, e) => { print!("{o}"); eprint!("{e}"); let _ = std::io::stdout().flush(); ExitCode::from(c as u8) }
        Outcome::Exception(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
