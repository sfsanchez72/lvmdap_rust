"""Replay of gaia_live.retry and atomic_write (src/gaia_live.rs) against the pinned Python.

retry: functions failing on the first k = 0..4 attempts, timeouts (None, 0.5, 300) and previous default socket
timeouts; compared: result or the propagated (third) error, the number of calls, the sleep sequence (time.sleep
replaced by a recorder in both), the default timeout seen inside each call and the restored value afterwards.
atomic_write: writers that succeed (writing real SFrame bytes), raise before writing, raise after a partial write, or
write nothing (replace fails); compared: success/error, final target bytes, and that no '.<uuid4 hex>.<name>'
temporary file is left (and the temporary name pattern)."""
import os, re, socket, sys, tempfile, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    from uuid import uuid4
    slept = []
    g = {"np": np, "socket": socket, "sleep": slept.append, "uuid4": uuid4}
    reference(str(ref), "lvmdap/gaia_live.py", {"retry", "atomic_write"}, g)
    want, stream = [], []
    for k in range(5):
        for timeout in (None, 0.5, 300.0):
            for prev in (None, 7.0):
                socket.setdefaulttimeout(prev); slept.clear(); seen = []
                def func():
                    seen.append(socket.getdefaulttimeout())
                    if len(seen) <= k: raise RuntimeError(f"fail {len(seen)}")
                    return 40 + len(seen)
                try: r = [1, g["retry"](func, timeout)]
                except RuntimeError as e: r = [2, int(str(e).split()[1])]
                after = socket.getdefaulttimeout()
                want += r + [len(seen), *[-1 if s is None else s for s in seen], len(slept), *slept, -1 if after is None else after]
                stream += [k, -1 if timeout is None else timeout, -1 if prev is None else prev]
    socket.setdefaulttimeout(None)
    frame = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))[0]
    data = Path(frame).read_bytes()[:20000]
    pat = re.compile(r"\.[0-9a-f]{32}\.target\.bin")
    outcomes = []
    with tempfile.TemporaryDirectory() as d:
        for mode in range(4):
            p = Path(d) / "target.bin"; p.write_bytes(b"old")
            names = []
            def write(tmp):
                names.append(tmp.name)
                if mode == 1: raise OSError("before")
                if mode == 0: tmp.write_bytes(data)
                if mode == 2: tmp.write_bytes(data[:100]); raise OSError("after")
            try: g["atomic_write"](p, write); ok = 1
            except OSError: ok = 0
            left = sorted(x.name for x in Path(d).iterdir() if x.name != "target.bin")
            outcomes.append((ok, p.read_bytes() == data, p.read_bytes() == b"old", len(left), bool(pat.fullmatch(names[0]))))
    for o in outcomes: want += list(o)
    stream += [-9]
    with native_driver(None, DRIVER.replace("@FRAME@", frame)) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"gaia_live.retry (30 call patterns) and atomic_write (4 writer outcomes) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::gaia_live::{retry_with, atomic_write, default_timeout, set_default_timeout};
fn opt(x: f64) -> Option<f64> { if x == -1.0 { None } else { Some(x) } }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while v[i] != -9.0 {
        let (k, timeout, prev) = (v[i] as usize, opt(v[i + 1]), opt(v[i + 2])); i += 3;
        set_default_timeout(prev);
        let mut seen: Vec<Option<f64>> = vec![]; let mut slept: Vec<f64> = vec![];
        let r = retry_with(|| { seen.push(default_timeout()); if seen.len() <= k { Err(seen.len()) } else { Ok(40 + seen.len()) } }, timeout, |s| slept.push(s));
        match r { Ok(x) => o.extend([1.0, x as f64]), Err(n) => o.extend([2.0, n as f64]) }
        o.push(seen.len() as f64); o.extend(seen.iter().map(|s| s.unwrap_or(-1.0)));
        o.push(slept.len() as f64); o.extend(&slept); o.push(default_timeout().unwrap_or(-1.0));
    }
    let data: Vec<u8> = std::fs::read("@FRAME@").unwrap()[..20000].to_vec();
    let d = std::env::temp_dir().join(format!("aw{}", std::process::id())); std::fs::create_dir_all(&d).unwrap();
    for mode in 0..4 {
        let p = d.join("target.bin"); std::fs::write(&p, b"old").unwrap();
        let mut name = String::new();
        let r = atomic_write(&p, |tmp: &std::path::Path| -> Result<(), std::io::Error> {
            name = tmp.file_name().unwrap().to_string_lossy().into_owned();
            if mode == 1 { return Err(std::io::Error::other("before")); }
            if mode == 0 { std::fs::write(tmp, &data)?; }
            if mode == 2 { std::fs::write(tmp, &data[..100])?; return Err(std::io::Error::other("after")); }
            Ok(())
        });
        let cur = std::fs::read(&p).unwrap();
        let left = std::fs::read_dir(&d).unwrap().filter(|e| e.as_ref().unwrap().file_name() != "target.bin").count();
        let pat = name.len() == 1 + 32 + 1 + 10 && name.starts_with('.') && name[1..33].bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) && &name[33..] == ".target.bin";
        o.extend([r.is_ok() as i64 as f64, (cur == data) as i64 as f64, (cur == b"old") as i64 as f64, left as f64, pat as i64 as f64]);
    }
    std::fs::remove_dir_all(&d).unwrap();
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
