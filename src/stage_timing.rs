//! `stage_times` of `lvm-dap-conf` (dap.py `stage_times = defaultdict(float)`, written to `<label>.stage1-timing.tsv`)
//! and the per-fibre `timing` dictionaries of `run_two_component` (two_component.py), merged into it in fibre order.
//!
//! Keys keep their first-insertion order, like a Python `defaultdict`: `d[k] += x` inserts a missing key, `d[k] = x`
//! inserts or replaces in place. Wall-clock values are run-dependent; only the keys and their order are reproduced.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

thread_local! {
    /// `timing = defaultdict(float)` of the fibre being fitted on this thread.
    static FIBER: RefCell<Vec<(&'static str, f64)>> = const { RefCell::new(Vec::new()) };
}

/// `stage_times`; `None` when the run does not time its stages (`stage1` false).
static STAGE_TIMES: Mutex<Option<Vec<(String, f64)>>> = Mutex::new(None);
/// True while `run_two_component` is called with `elapsed=stage_times` (dap.py 2109); the integrated call
/// (dap.py 1025) passes no `elapsed` and its timings are discarded.
static TWO_COMPONENT: AtomicBool = AtomicBool::new(false);

fn bump(v: &mut Vec<(String, f64)>, key: &str, secs: f64, replace: bool) {
    match v.iter_mut().find(|(k, _)| k == key) {
        Some(e) => if replace { e.1 = secs } else { e.1 += secs },
        None => v.push((key.to_string(), secs)),
    }
}

/// Named `perf_counter()` marks (`pipeline_start`, `rss_start`, ...) for timers that span driver stages.
static MARKS: Mutex<Vec<(&'static str, Instant)>> = Mutex::new(Vec::new());

/// `stage_times = defaultdict(float)`; `pipeline_start = perf_counter()` (dap.py 282-283).
pub fn start() {
    *STAGE_TIMES.lock().unwrap() = Some(Vec::new());
    mark("pipeline_start");
}

/// `name = perf_counter()`.
pub fn mark(name: &'static str) {
    let mut m = MARKS.lock().unwrap();
    m.retain(|(k, _)| *k != name);
    m.push((name, Instant::now()));
}

fn marked(name: &str) -> Option<Instant> { MARKS.lock().unwrap().iter().find(|(k, _)| *k == name).map(|x| x.1) }

/// `stage_times[key] += perf_counter() - name`.
pub fn add_since(key: &str, name: &str) { if let Some(t) = marked(name) { add(key, t); } }

/// `stage_times[key] = perf_counter() - name`.
pub fn set_since(key: &str, name: &str) { if let Some(t) = marked(name) { set(key, t); } }

/// `stage_times[key] += perf_counter() - started`.
pub fn add(key: &str, started: Instant) {
    let secs = started.elapsed().as_secs_f64();
    if let Some(v) = STAGE_TIMES.lock().unwrap().as_mut() { bump(v, key, secs, false); }
}

/// `stage_times[key] = perf_counter() - started`.
pub fn set(key: &str, started: Instant) {
    let secs = started.elapsed().as_secs_f64();
    if let Some(v) = STAGE_TIMES.lock().unwrap().as_mut() { bump(v, key, secs, true); }
}

/// The keys and values in insertion order (`None` when not timing).
pub fn snapshot() -> Option<Vec<(String, f64)>> { STAGE_TIMES.lock().unwrap().clone() }

/// Route the following `run_two_component` fibre timings into `stage_times` (`true`) or discard them (`false`).
pub fn two_component_elapsed(on: bool) { TWO_COMPONENT.store(on, Ordering::SeqCst); }

/// `timing[key] += perf_counter() - started` inside one fibre's fit.
pub fn fiber_add(key: &'static str, started: Instant) {
    let secs = started.elapsed().as_secs_f64();
    FIBER.with(|f| {
        let mut f = f.borrow_mut();
        match f.iter_mut().find(|(k, _)| *k == key) { Some(e) => e.1 += secs, None => f.push((key, secs)) }
    });
}

/// Start a fibre (`timing = defaultdict(float)`).
pub fn fiber_begin() { FIBER.with(|f| f.borrow_mut().clear()); }

/// The `timing` dictionary of the fibre just finished on this thread (cleared).
pub fn fiber_take() -> Vec<(&'static str, f64)> { FIBER.with(|f| std::mem::take(&mut *f.borrow_mut())) }

/// `for stage, seconds in timing.items(): elapsed[stage] += seconds` for the fibre just finished.
pub fn fiber_merge() { fiber_merge_from(fiber_take()); }

/// `for stage, seconds in timing.items(): elapsed[stage] += seconds` for a fibre's returned `timing`.
pub fn fiber_merge_from(t: Vec<(&'static str, f64)>) {
    if !TWO_COMPONENT.load(Ordering::SeqCst) { return; }
    if let Some(v) = STAGE_TIMES.lock().unwrap().as_mut() {
        for (k, s) in t { bump(v, k, s, false); }
    }
}
