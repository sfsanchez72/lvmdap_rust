//! `lvm-dap-run` = `lvmdap._cmdline.local_runner:main` (LVM-DAP 2.1.6), ported in
//! `lvmdap_rs::local_runner::local_runner_main`; the program name is the basename of argv[0], as `argparse` takes it.
//!
//! `root` (Python: `Path(local_runner.__file__).resolve().parents[2]`, the tree holding `_legacy`) is
//! `LVMDAP_SOURCE_ROOT`, as for `lvm-dap-conf`; without it the crate's own tree is used. `bin_dir`
//! (Python: `Path(sys.executable).parent`) is the directory of this executable, so the subcommands
//! (`lvm-dap-yaml-set-z`, `lvm-dap-pointing-type`, `lvm-dap-conf`, `lvm-dap-clean-st-mw`) are the Rust ones next to it.
//! Console-script behaviour: the return value is the exit status; an uncaught exception is reported as its final
//! `Type: message` line on stderr with status 1.
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use lvmdap_rs::local_runner::{local_runner_main, MainResult};

fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    let mut args = std::env::args_os();
    let argv0 = args.next().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    let prog = argv0.rsplit('/').next().unwrap_or("lvm-dap-run").to_string();
    let argv: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let root: PathBuf = std::env::var_os("LVMDAP_SOURCE_ROOT").map(Into::into).unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
    let bin_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_else(|| ".".into());
    let environ: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned())).collect();
    let seed_catalog = root.join("_legacy").join("lvm_LV_galaxies.csv");
    let r = local_runner_main(&prog, &argv, &root, &bin_dir, &environ, &seed_catalog);
    let _ = std::io::stdout().flush();
    match r {
        MainResult::Return(c) => ExitCode::from(c as u8),
        MainResult::Exit(c, o, e) => {
            print!("{o}");
            eprint!("{e}");
            let _ = std::io::stdout().flush();
            ExitCode::from(c as u8)
        }
        MainResult::Exception(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
