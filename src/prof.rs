//! Diagnostic step timers (not part of the reference algorithm). Enabled only when the environment variable
//! `LVMDAP_PROF` is set; otherwise every timer is a no-op. Timers never touch the data, so results are unchanged.
//!
//! `let _t = crate::prof::scope("name");` adds the wall time, the thread CPU time and one call to `name` when the
//! guard is dropped (nested scopes are inclusive, like cProfile `cumtime`). `report(label)` prints the table to
//! stderr, sorted by wall time, and clears it.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

#[repr(C)]
struct Timespec { tv_sec: i64, tv_nsec: i64 }
extern "C" { fn clock_gettime(clk: i32, ts: *mut Timespec) -> i32; }
const CLOCK_THREAD_CPUTIME_ID: i32 = 3;

fn thread_cpu() -> f64 {
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: ts is a valid out pointer for clock_gettime.
    unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

fn enabled() -> bool { *ENABLED.get_or_init(|| std::env::var_os("LVMDAP_PROF").is_some()) }
static ENABLED: OnceLock<bool> = OnceLock::new();
static TABLE: Mutex<Option<HashMap<&'static str, (u64, f64, f64)>>> = Mutex::new(None);

pub struct Scope { name: &'static str, wall: Instant, cpu: f64, on: bool }

/// Start a timer for `name` (no-op unless `LVMDAP_PROF` is set).
pub fn scope(name: &'static str) -> Scope {
    let on = enabled();
    Scope { name, wall: Instant::now(), cpu: if on { thread_cpu() } else { 0.0 }, on }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.on { return; }
        let (w, c) = (self.wall.elapsed().as_secs_f64(), thread_cpu() - self.cpu);
        let mut t = TABLE.lock().unwrap();
        let e = t.get_or_insert_with(HashMap::new).entry(self.name).or_insert((0, 0.0, 0.0));
        e.0 += 1; e.1 += w; e.2 += c;
    }
}

/// Print and clear the accumulated timers.
pub fn report(label: &str) {
    if !enabled() { return; }
    let mut t = TABLE.lock().unwrap();
    let mut rows: Vec<(&'static str, (u64, f64, f64))> = t.take().unwrap_or_default().into_iter().collect();
    rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    eprintln!("# PROF {label}: name\tcalls\twall_s\tcpu_s");
    for (n, (c, w, cpu)) in rows { eprintln!("# PROF {label}: {n}\t{c}\t{w:.3}\t{cpu:.3}"); }
}

/// True when the timers are enabled (`LVMDAP_PROF` set).
pub fn on() -> bool { enabled() }

static KEYS: Mutex<Option<HashMap<(&'static str, u64), u64>>> = Mutex::new(None);

/// Count a call key (diagnostic: how often a step repeats with identical inputs); reported as `<name>#repeat`.
pub fn key_seen(name: &'static str, key: u64) {
    if !enabled() { return; }
    let mut k = KEYS.lock().unwrap();
    let n = k.get_or_insert_with(HashMap::new).entry((name, key)).or_insert(0);
    *n += 1;
    if *n > 1 {
        let mut t = TABLE.lock().unwrap();
        let e = t.get_or_insert_with(HashMap::new).entry(if name == "to_observed" { "to_observed#repeat" } else { "repeat" }).or_insert((0, 0.0, 0.0));
        e.0 += 1;
    }
}
