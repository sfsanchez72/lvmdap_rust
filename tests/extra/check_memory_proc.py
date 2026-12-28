"""Replay of memory_diagnostics._status_kib / _uss_kib / _cgroup_mib (src/memory_diagnostics.rs) against the pinned
Python. The pinned functions run with `open` and `os.path.isfile` redirected from /proc/self/{status,smaps_rollup,
cgroup} and /sys/fs/cgroup onto per-case directories holding the real files of this process (captured once) and
perturbations: repeated/missing keys, bad or empty integers, underscores and signs, CRLF and lone-CR line ends, long
padding pushing lines across the 8192-byte decode chunk, non-ASCII bytes before/after a chunk boundary, missing files,
directories in place of files, cgroup v1 lines, several or empty unified paths, memory.max 'max'/missing/bad,
unparsable memory.current falling back to the next root, and a non-ASCII /proc/self/cgroup (uncaught
UnicodeDecodeError)."""
import os, random, shutil, sys, tempfile, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    rng = random.Random(4387)
    real = {n: Path(f"/proc/self/{n}").read_bytes() for n in ("status", "smaps_rollup", "cgroup")}
    tmp = Path(tempfile.mkdtemp(prefix="memproc-", dir=os.environ.get("TMPDIR")))
    cases = []

    def mutate_lines(data, keys):
        lines = data.split(b"\n")
        k = rng.randrange(12)
        if k == 0: lines = [l for l in lines if not any(l.startswith(x) for x in keys[:2])]
        if k == 1: lines.insert(rng.randrange(len(lines) + 1), keys[0] + b":\t  77 kB")
        if k == 2: lines.insert(rng.randrange(len(lines) + 1), keys[rng.randrange(len(keys))] + rng.choice([b": abc kB", b":", b":   ", b": 1_0 kB", b": -5 kB", b": +7", b": 1__0", b": 0x10", b": 12.5 kB", b": _1"]))
        if k == 3: lines = [b"Pad" + b"x" * rng.randrange(100, 900) + b": 1" for _ in range(rng.randrange(5, 20))] + lines
        if k == 4: lines.insert(rng.randrange(len(lines) + 1), b" " + keys[0] + b": 5 kB")
        sep = [b"\n", b"\r\n", b"\r"][rng.randrange(3)] if rng.random() < 0.3 else b"\n"
        out = sep.join(lines)
        if k in (5, 6, 7):
            pos = rng.choice([rng.randrange(max(1, len(out))), 8191, 8192, 8193, 16383]) if len(out) > 8200 else rng.randrange(max(1, len(out)))
            pos = min(pos, len(out)); out = out[:pos] + rng.choice([b"\xc3\xa9", b"\xff", b"\x80"]) + out[pos:]
        if k == 8: out = out.rstrip(b"\n")
        if k == 9 and len(out) > 8192:
            out = out[:8191] + b"\r" + b"\n" + out[8191:]
        return out

    for i in range(360):
        d = tmp / f"c{i}"; (d / "proc").mkdir(parents=True); sysr = d / "sys"; sysr.mkdir()
        for name, keys in (("status", [b"VmRSS", b"VmHWM", b"VmSize", b"RssAnon", b"RssFile"]), ("smaps_rollup", [b"Private_Clean", b"Private_Dirty", b"Rss"])):
            r = rng.random()
            if r < 0.05: continue
            if r < 0.08: (d / "proc" / name).mkdir(); continue
            data = real[name] if r < 0.25 else mutate_lines(real[name], keys)
            if i % 9 == 4 and name == "status": data = b"\n".join([b"Filler: " + b"y" * 200] * 45) + b"\n" + data
            (d / "proc" / name).write_bytes(data)
        cg_lines = real["cgroup"].decode().splitlines()
        k = rng.randrange(8)
        paths = ["user.slice/a.scope", "b/c", "x"]
        if k == 1: cg_lines = ["3:memory:/legacy", "0::/" + paths[1]] + cg_lines
        if k == 2: cg_lines = ["0::/", "0::"] + [l for l in cg_lines if not l.startswith("0::")]
        if k == 3: cg_lines = ["0::/" + paths[0], "0::/" + paths[2]]
        if k == 4: cg_lines = [" 0::/" + paths[1] + "  ", "1:name=systemd:/z"]
        if k == 5: cg_lines = ["0:://" + paths[2]]
        cg = ("\n".join(cg_lines) + "\n").encode()
        if i % 23 == 7: cg = cg[: len(cg) // 2] + b"\xe2\x82\xac" + cg[len(cg) // 2:]
        if i % 17 != 3: (d / "proc" / "cgroup").write_bytes(cg)
        cand = [""] + [p for p in paths] + [l.split(":", 2)[2].lstrip("/") for l in real["cgroup"].decode().splitlines() if l.startswith("0::")]
        for rel in cand:
            if rng.random() < 0.55:
                base = sysr / rel if rel else sysr; base.mkdir(parents=True, exist_ok=True)
                kc = rng.randrange(10)
                if kc == 0: (base / "memory.current").mkdir(exist_ok=True)
                else: (base / "memory.current").write_text(rng.choice([f"{rng.randrange(10**4, 10**12)}\n", "123\n", "  4567  ", "bad\n", "", "1_048_576\n", "-1048576", "9\r\n"]))
                km = rng.randrange(6)
                if km == 0: (base / "memory.max").write_text("max\n")
                elif km == 1: (base / "memory.max").write_text(f"{rng.randrange(10**6, 10**11)}\n")
                elif km == 2: (base / "memory.max").write_text("unlimited\n")
                elif km == 3: (base / "memory.max").write_bytes(b"\xff12\n")
        cases.append(d)

    def run_python(d):
        def remap(p):
            p = str(p)
            if p.startswith("/proc/self/"): return str(d / "proc" / p[len("/proc/self/"):])
            if p.startswith("/sys/fs/cgroup"): return str(d / "sys") + p[len("/sys/fs/cgroup"):]
            raise AssertionError(p)
        shim = types.SimpleNamespace(path=types.SimpleNamespace(join=os.path.join, isfile=lambda p: os.path.isfile(remap(p))))
        g = {"os": shim, "sys": sys, "open": lambda p, *a, **k: open(remap(p), *a, **k)}
        reference(ref, "lvmdap/memory_diagnostics.py", {"_status_kib", "_uss_kib", "_cgroup_mib"}, g)
        st = g["_status_kib"](); us = g["_uss_kib"]()
        try: cg = g["_cgroup_mib"](); cgo = [1] + [x for v in cg for x in ((0,) if v is None else (1, v))]
        except UnicodeDecodeError: cgo = [2]
        return [len(st)] + [x for k, v in st.items() for x in (*text(k), v)] + ([0] if us is None else [1, us]) + cgo

    want, stream = [], []
    for d in cases:
        want += run_python(d); stream += text(str(d))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); bad = np.flatnonzero(got[:n] != want[:n]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"memory_diagnostics /proc readers: {len(cases)} cases (_status_kib, _uss_kib, _cgroup_mib) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use std::path::Path;
use lvmdap_rs::memory_diagnostics::{status_kib_at, uss_kib_at, cgroup_mib_at};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let d = rd(&v, &mut i); let d = Path::new(&d);
        let st = status_kib_at(&d.join("proc/status")).unwrap();
        o.push(st.len() as f64); for (k, x) in &st { txt(&mut o, k); o.push(*x as f64); }
        match uss_kib_at(&d.join("proc/smaps_rollup")).unwrap() { None => o.push(0.0), Some(x) => o.extend([1.0, x as f64]) }
        match cgroup_mib_at(&d.join("proc/cgroup"), &d.join("sys")) {
            Ok((c, m)) => { o.push(1.0); for x in [c, m] { match x { None => o.push(0.0), Some(y) => o.extend([1.0, y]) } } }
            Err(e) => { assert_eq!(e, "UnicodeDecodeError"); o.push(2.0) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
