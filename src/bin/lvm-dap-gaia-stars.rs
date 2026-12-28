//! `lvm-dap-gaia-stars` = `lvmdap._cmdline.gaia_stars:main` (port in `lvmdap_rs::gaia_stars_cmd`).
//! - The program name is the basename of argv[0], as argparse takes it. The help is wrapped at `$COLUMNS`, else
//!   at 80 columns (Python's fallback when stdout is not a terminal).
//! - `perf_counter` is a monotonic clock, `sleep` sleeps, `datetime.now(timezone.utc).isoformat()` is the UTC wall
//!   clock (microseconds omitted when zero, as `isoformat` does), and `uuid4().hex` reads /dev/urandom.
//! - The live Gaia TAP query is `lvmdap_rs::gaia_tap::tap` (feature `tap`, required by this binary): the POST to
//!   `{archive}/sync`, VOTable parsing and lower-cased column names; `retry` sleeps 1 s and 2 s between attempts.
//! - The worker's `warnings.warn` messages go to stderr as `UserWarning: message` (Python prints the warning
//!   location as well). An uncaught exception exits with status 1 and prints its final `Type: message`
//!   traceback line to stderr.
use std::io::Write;
use std::process::ExitCode;

fn now_iso() -> String { lvmdap_rs::gaia_live::utc_now_isoformat() }

fn uuid4_hex() -> String {
    use std::io::Read;
    let mut b = [0u8; 16];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).expect("urandom");
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() -> ExitCode {
    lvmdap_rs::version::exit_if_requested();
    use lvmdap_rs::gaia_live::{GCol, QueryIo};
    use lvmdap_rs::gaia_stars_cmd::{gaia_stars_main, Outcome, ParentIo};
    let mut args = std::env::args_os();
    let argv0 = args.next().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default();
    let prog = argv0.rsplit('/').next().unwrap_or("").to_string();
    let argv: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();
    let columns = std::env::var("COLUMNS").ok().and_then(|c| c.trim().parse::<usize>().ok()).filter(|&c| c > 0).unwrap_or(80);
    let home = std::env::var("HOME").ok();
    let t0 = std::time::Instant::now();
    let clock = || t0.elapsed().as_secs_f64();
    let mut ppc = clock;
    let mut psleep = |s: f64| std::thread::sleep(std::time::Duration::from_secs_f64(s.max(0.0)));
    let mut parent = ParentIo { perf_counter: &mut ppc, sleep: &mut psleep };
    let mut tap = |a: &str, q: &str, t: f64| -> Result<Vec<GCol>, String> { lvmdap_rs::gaia_tap::tap(a, q, t) };
    let mut wsleep = |s: f64| std::thread::sleep(std::time::Duration::from_secs_f64(s.max(0.0)));
    let mut wpc = clock;
    let mut now = now_iso;
    let mut uuid = uuid4_hex;
    let mut io = QueryIo { tap: &mut tap, sleep: &mut wsleep, perf_counter: &mut wpc, now_iso: &mut now, uuid_hex: &mut uuid,
                           code_version: lvmdap_rs::version::VERSION.into() };
    let r = gaia_stars_main(&prog, &argv, columns, home.as_deref(), &mut parent, &mut io);
    print!("{}", r.stdout);
    let _ = std::io::stdout().flush();
    eprint!("{}", r.stderr);
    for w in &r.warnings { eprintln!("UserWarning: {w}"); }
    match r.outcome {
        Outcome::Exit(c) => ExitCode::from(c as u8),
        Outcome::Exception(e) => { eprintln!("{e}"); ExitCode::FAILURE }
    }
}
