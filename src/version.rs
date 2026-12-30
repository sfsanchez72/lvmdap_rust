//! Program version of the Rust port, from Cargo.toml.
//!
//! It is written where Python 2.1.6 writes `lvmdap.__version__` (the `lvm-dap --version` text, the DAP_VER /
//! dap_ver header cards, the Gaia cache CODEVER card and `code_version` strings), so these values differ from the
//! Python products as an expected difference. The product format version (PRODVER, `production_products`) stays
//! 2.1.6: the format is unchanged and readers rely on it.

/// The port version (`CARGO_PKG_VERSION`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Release date of this version. Written where Python writes `dap_date`
/// ('2026-12-16' in 2.1.6): the dap_date / DAP_DATE header cards. An expected difference from Python, like VERSION.
pub const RELEASE_DATE: &str = "2026-12-30";

/// `--version` as the only argument: print `<program> <VERSION>` and exit with status 0. Added to every Rust
/// command (only `lvm-dap` had `--version` in Python, where it prints `lvm-dap <version> (<package path>)`;
/// lvm-dap-conf keeps that form). Any other argument list is left to the command's own parser.
pub fn exit_if_requested() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.len() == 2 && args[1] == "--version" {
        let prog = args[0].to_string_lossy().rsplit('/').next().unwrap_or("").to_string();
        println!("{prog} {VERSION}");
        std::process::exit(0);
    }
}
