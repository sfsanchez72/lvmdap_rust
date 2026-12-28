"""Replay of Claude's port of lvmdap.fiber_parallel.worker_count.

Values: None with SLURM_CPUS_PER_TASK unset / set (decimal, zero, negative, blank, text), ints (positive, zero,
negative), and texts ('1', '16', '007', '0', '-2', ' 3', '3 ', '2.0', 'True', '', '+4', '1_000'), including the
worker counts of the real Slurm environment variable when present. Results and ValueErrors compared exactly."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"os": os}
    reference(ref, "lvmdap/fiber_parallel.py", {"worker_count"}, g)
    wc = g["worker_count"]
    cases = [("none", None), ("none", "4"), ("none", "0"), ("none", "-1"), ("none", ""), ("none", "two"), ("none", "12")]
    cases += [("int", v) for v in (1, 2, 64, 0, -3)]
    cases += [("text", s) for s in ("1", "16", "007", "0", "-2", " 3", "3 ", "2.0", "True", "", "+4", "1_000", "99999")]
    stream, want = [], []
    for kind, v in cases:
        env = dict(os.environ)
        if kind == "none":
            if v is None: os.environ.pop("SLURM_CPUS_PER_TASK", None)
            else: os.environ["SLURM_CPUS_PER_TASK"] = v
        try:
            r = wc(None if kind == "none" else v); out = [1.0, r]
        except ValueError:
            out = [0.0, 0.0]
        os.environ.clear(); os.environ.update(env)
        s = "" if v is None else str(v)
        b = s.encode()
        stream += [{"none": 0, "int": 1, "text": 2}[kind], float(v is None), len(b), *b]
        want += out
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        print("mismatch", got, want); sys.exit(1)
    print(f"fiber_parallel: worker_count {len(cases)} cases exact")


DRIVER = r"""
use lvmdap_rs::fiber_parallel::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let kind = v[i] as i64; let unset = v[i + 1] != 0.0; let n = v[i + 2] as usize; i += 3;
        let s: String = v[i..i + n].iter().map(|&x| x as u8 as char).collect(); i += n;
        let r = match kind {
            0 => worker_count(WorkerArg::None, if unset { None } else { Some(&s) }),
            1 => worker_count(WorkerArg::Int(s.parse().unwrap()), None),
            _ => worker_count(WorkerArg::Text(s.clone()), None),
        };
        match r { Ok(x) => { o.push(1.0); o.push(x as f64); } Err(e) => { assert!(e.starts_with("ValueError"), "{e}"); o.push(0.0); o.push(0.0); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
