//! `lvm-dap-conf` = `lvmdap._cmdline.dap:_dap_yaml` (LVM-DAP 2.1.6), ported in `lvmdap_rs::dap_conf`.
//!
//! Environment: `LVMDAP_SOURCE_ROOT` names the DAP source tree whose git SHA is recorded (`DAP_SHA`); without it the
//! crate's own tree is used, and `LVMDAP_BUILD_SHA` is the `_build_info.DAP_GIT_SHA` fallback.
//! `LVMDAP_CONF_CHECKPOINTS` writes the stage checkpoints used by the Python comparison. An uncaught Python
//! exception is reported as its `Type: message` line with exit status 1.
use std::io::Write;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut argv = std::env::args_os().map(|a| a.to_string_lossy().into_owned());
    let argv0 = argv.next().unwrap_or_default();
    let args: Vec<String> = argv.collect();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let env = lvmdap_rs::dap_conf::Env {
        prog: argv0.rsplit('/').next().unwrap_or("lvm-dap-conf").to_string(),
        now,
        slurm_cpus: std::env::var("SLURM_CPUS_PER_TASK").ok(),
        source_root: std::env::var_os("LVMDAP_SOURCE_ROOT").map(Into::into).unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into()),
        build_info: std::env::var("LVMDAP_BUILD_SHA").ok(),
        package_file: std::env::current_exe().map(|p| p.display().to_string()).unwrap_or(argv0.clone()),
        checkpoint_dir: std::env::var_os("LVMDAP_CONF_CHECKPOINTS").map(Into::into),
    };
    let r = lvmdap_rs::dap_conf::dap_yaml(&args, &env);
    let _ = std::io::stdout().flush();
    match r {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
