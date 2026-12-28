"""Replay of Claude's port of lvmdap.memory_diagnostics enabled()/every() (import-time environment settings).

The pinned module is executed afresh for each LVMDAP_MEM_PROFILE / LVMDAP_MEM_EVERY value (unset, case and
whitespace variants, Python-only whitespace U+001C..U+001F and U+3000, signs, underscores, zero/negative,
non-numeric text). enabled() and every() compared exactly. Configuration only; no observational data involved."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref = sys.argv[1]
    from check_wls import native_driver
    src = (Path(ref) / "lvmdap/memory_diagnostics.py").read_text()
    profiles = [None, "", "1", "true", "TRUE", " Yes ", "on\n", "\x1con\x1f", "\u3000true", "0", "false", "no", "off", "y", "onn", "2"]
    everies = [None, "25", "1", "0", "-5", "+7", " 12 ", "1_000", "1__0", "_1", "3.5", "abc", "", "\x1d40\x1e", "\u300033"]
    stream, want = [], []
    keep = dict(os.environ)
    for p, e in [(p, None) for p in profiles] + [(None, e) for e in everies]:
        for k, v in (("LVMDAP_MEM_PROFILE", p), ("LVMDAP_MEM_EVERY", e)):
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        g = {"__name__": "memdiag"}
        exec(compile(src, "memory_diagnostics.py", "exec"), g)
        want += [float(g["enabled"]()), float(g["every"]())]
        for v in (p, e):
            if v is None: stream += [-1.0]
            else: b = v.encode(); stream += [len(b), *b]
        os.environ.clear(); os.environ.update(keep)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        k = np.flatnonzero(got != want) if got.size == want.size else []; print("mismatch", got.size, want.size, [(int(i), got[i], want[i]) for i in k]); sys.exit(1)
    print(f"memory_diagnostics: enabled/every {len(want) // 2} environments exact")


DRIVER = r"""
use lvmdap_rs::memory_diagnostics::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let mut get = |i: &mut usize| -> Option<String> {
        let n = v[*i]; *i += 1;
        if n < 0.0 { return None; }
        let n = n as usize; let bytes: Vec<u8> = v[*i..*i + n].iter().map(|&x| x as u8).collect(); *i += n;
        Some(String::from_utf8(bytes).unwrap())
    };
    while i < v.len() {
        let p = get(&mut i); let e = get(&mut i);
        o.push(enabled(p.as_deref()) as i32 as f64);
        o.push(every(e.as_deref()).unwrap() as f64);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
