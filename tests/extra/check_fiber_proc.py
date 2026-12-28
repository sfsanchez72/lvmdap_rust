"""Replay of fiber_parallel._pss_kib / _worker_pids (src/fiber_parallel.rs, src/py_textio.rs) against the pinned
Python, whose `open` (locale UTF-8, strict) and `os.getpid` are redirected onto per-case files: the real
smaps_rollup and task children of this process (captured once) and perturbations — Pss lines moved/duplicated/
missing, 'Pss:' alone (IndexError), bad/underscored/signed/long integers (ValueError text with the %.200R repr),
CRLF and lone CR, padding that pushes the Pss line across the 8192-byte chunk, multibyte UTF-8 split across the
chunk boundary, truncated sequences at EOF, invalid start/continuation bytes before and after the Pss line
(UnicodeDecodeError text with chunk-relative positions), missing files and directories; plus a deterministic sweep of
every junk sequence at offsets 8186-8193 (CPython holds a trailing 0xED+continuation for the next chunk)."""
import os, random, shutil, sys, tempfile, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    rng = random.Random(150175)
    smaps = Path("/proc/self/smaps_rollup").read_bytes()
    pid = os.getpid()
    tmp = Path(tempfile.mkdtemp(prefix="fiberproc-", dir=os.environ.get("TMPDIR")))
    junk = [b"\xc3\xa9", b"\xe2\x82\xac", b"\xf0\x9f\x98\x80", b"\xff", b"\x80", b"\xc3", b"\xe2\x82", b"\xf0\x9f\x98", b"\xed\xa0\x80", b"\xe0\x80", b"\xf4\x90\x80\x80", b"\xc0\xaf", b"\xe2A"]
    cases = []
    for i in range(500):
        d = tmp / f"c{i}"; d.mkdir()
        lines = smaps.split(b"\n")
        k = rng.randrange(14)
        if k == 0: lines = [l for l in lines if not l.startswith(b"Pss:")]
        if k == 1: lines.insert(rng.randrange(len(lines) + 1), b"Pss:")
        if k == 2: lines.insert(0, b"Pss: " + rng.choice([b"abc", b"1_0", b"-3", b"+4", b"1__2", b"x" * 250, b"12kB", b"0", b"007", b"'q\"", b"1e3"]) + b" kB")
        if k == 3: lines = [b"Pad: " + b"z" * rng.randrange(500, 3000) for _ in range(rng.randrange(3, 12))] + lines
        if k == 4: lines.insert(0, b"Pss_Anon: 5 kB")
        if k == 5: lines.insert(0, b"Pss:\xc2\xa0 99 kB")
        if k == 6: lines.insert(0, b"Pss: 7 kB \xe2\x82\xac")
        data = (b"\r\n" if k == 7 else b"\r" if k == 8 else b"\n").join(lines)
        if k in (9, 10, 11, 12, 13):
            if rng.random() < 0.6: data = b"Pad: " + b"w" * rng.randrange(8000, 8400) + b"\n" + data
            j = rng.choice(junk)
            pos = rng.choice([0, len(data), rng.randrange(len(data) + 1), 8190, 8191, 8192, 8193]); pos = min(pos, len(data))
            data = data[:pos] + j + data[pos:]
        if k == 13: data = data.rstrip(b"\n") + rng.choice(junk[5:8])
        r = rng.random()
        if r < 0.04: pass
        elif r < 0.07: (d / "smaps_rollup").mkdir()
        else: (d / "smaps_rollup").write_bytes(data)
        kc = rng.randrange(9)
        pids = [rng.randrange(2, 4 * 10**6) for _ in range(rng.randrange(0, 9))]
        ch = b" ".join(str(x).encode() for x in pids) + rng.choice([b" ", b"", b"\n"])
        if kc == 1: ch = ch + b" " + str(pids[0] if pids else 7).encode()
        if kc == 2: ch = b"12 x 4"
        if kc == 3: ch = b"5\r\n6\r7\x1c8\x0b9"
        if kc == 4: ch = ch + rng.choice(junk)
        if kc == 5: ch = b"1_000 +5 -2 0"
        if kc == 6: ch = b"\xc2\xa012\xe2\x80\x83"
        if kc == 7: ch = b"3 " + b"9" * 18
        if kc != 8: (d / "children").write_bytes(ch)
        cases.append(d)

    for n in range(8186, 8194):  # deterministic sweep of every junk sequence across the first chunk boundary
        for jj, j in enumerate(junk):
            for before in (False, True):
                d = tmp / f"s{n}_{jj}_{int(before)}"; d.mkdir()
                head = b"Pss: 11 kB\n" if before else b""
                body = head + b"w" * (n - len(head)) + j + b"www\n" + (b"" if before else b"Pss: 5 kB\n")
                (d / "smaps_rollup").write_bytes(body); (d / "children").write_bytes(b"w" * (n - 8180) + j)
                cases.append(d)

    def run_python(d):
        def remap(p, *a, **kw):
            if p == f"/proc/{pid}/smaps_rollup": return open(d / "smaps_rollup", *a, **kw)
            if p == f"/proc/{pid}/task/{pid}/children": return open(d / "children", *a, **kw)
            raise AssertionError(p)
        g = {"os": types.SimpleNamespace(getpid=lambda: pid), "open": remap}
        reference(ref, "lvmdap/fiber_parallel.py", {"_pss_kib", "_worker_pids"}, g)
        out = []
        for f in ("_pss_kib", "_worker_pids"):
            try:
                v = g[f](pid) if f == "_pss_kib" else sorted(g[f]())
                out += [1] + ([v] if f == "_pss_kib" else [len(v)] + v)
            except Exception as e:
                out += [2] + text(f"{type(e).__name__}: {e}")
        return out

    want, stream = [], []
    for d in cases:
        want += run_python(d); stream += text(str(d))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if os.environ.get("FIBERPROC_DEBUG") and (got.size != want.size or not np.array_equal(got, want)):
        with native_driver(None, DRIVER) as run:
            for d in cases:
                w = run_python(d); g2 = np.frombuffer(run(np.asarray(text(str(d)), float).tobytes()), float)
                if not np.array_equal(np.asarray(w, float).view(np.uint64), g2.view(np.uint64)):
                    dec = lambda a: "".join(chr(int(x)) if 9 <= x < 0x110000 and float(x).is_integer() else f"[{x}]" for x in a)
                    print(d, "\nPY:", dec(np.asarray(w, float)), "\nRS:", dec(g2))
                    for f in ("smaps_rollup", "children"):
                        q = d / f
                        if q.is_file(): b = q.read_bytes(); print(f, len(b), [hex(i) + ":" + repr(b[max(0, i - 3):i + 4]) for i, c in enumerate(b) if c >= 0x80][:6])
                    break
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        n = min(got.size, want.size); bad = np.flatnonzero(got[:n] != want[:n]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"fiber_parallel /proc readers: {len(cases)} cases (_pss_kib, _worker_pids) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use std::path::Path;
use lvmdap_rs::fiber_parallel::{pss_kib_at, worker_pids_at};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn rd(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let d = rd(&v, &mut i); let d = Path::new(&d);
        match pss_kib_at(&d.join("smaps_rollup")) { Ok(x) => o.extend([1.0, x as f64]), Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) } }
        match worker_pids_at(&d.join("children")) {
            Ok(p) => { o.extend([1.0, p.len() as f64]); o.extend(p.iter().map(|&x| x as f64)); }
            Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
