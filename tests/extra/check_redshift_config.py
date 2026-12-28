"""Replay of Claude's port of pyFIT3D tools.redshift_config.

Inputs: every pinned *.config file in _legacy (auto_ssp configs with system blocks, and emission-line configs whose
layout makes the parser raise), plus synthetic variants (CRLF, missing lines, non-integer fields, Unicode digits,
underscores). Redshifts: the real LV-galaxy catalogue values plus 0, negative, large, NaN and inf. Both modes are
covered (stdout, output file). Compared: stdout text, file text and error type, exactly."""
import contextlib
import csv
import io
import math
import sys
import tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = {"np": np, "sys": sys}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"redshift_config"}, g)
    cfgs = sorted(p for p in (Path(ref) / "_legacy").glob("*.config"))
    texts = [p.read_bytes().decode() for p in cfgs]
    base = texts[[p.name for p in cfgs].index("auto_ssp_LVM.config")]
    texts += [base.replace("\n", "\r\n"), "\n".join(base.split("\n")[:6]), base.replace("6510 6620", "6510.5 6620"),
              base.replace("6510 6620", "٦٥١٠ 6_620"), base.replace("\n9\n", "\n 9 \n"), base.replace("\n9\n", "\n-1\n"), "a\nb\nc\n", ""]
    zs = []
    for r in list(csv.DictReader(open(Path(ref) / "_legacy/lvm_LV_galaxies.csv")))[:25]:
        try:
            zs.append(float(r["redshift"]))
        except ValueError:
            pass
    zs += [0.0, -0.0005, 0.25, 1e20, math.nan, math.inf]
    tmp = Path(tempfile.mkdtemp(prefix="zcfg-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    want, stream, n = [], [], 0
    for ti, t in enumerate(texts):
        src = tmp / f"c{ti}.config"; src.write_bytes(t.encode())
        for z in zs:
            for to_file in (False, True):
                out = tmp / f"o{n}.txt"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    try:
                        g["redshift_config"](str(src), z, str(out) if to_file else None); err = "ok"
                    except (ValueError, OverflowError, IndexError) as e:
                        err = type(e).__name__
                import gc; gc.collect()
                ftxt = out.read_text() if (to_file and out.exists()) else ""
                want.append(f"{err}\x01{buf.getvalue()}\x01{ftxt}")
                b = t.encode(); stream += [len(b), *b, z, float(to_file)]
                n += 1
    with native_driver(None, DRIVER) as run:
        got = run(np.array(stream, float).tobytes()).decode().split("\x02")[:-1]
    bad = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
    if len(got) != len(want) or bad:
        i = bad[0] if bad else None
        print("mismatch", len(got), len(want), i, repr(got[i][:300]) if i is not None else "", repr(want[i][:300]) if i is not None else ""); sys.exit(1)
    nerr = sum(not w.startswith("ok") for w in want)
    print(f"redshift_config: {len(texts)} config texts ({len(cfgs)} pinned) x {len(zs)} redshifts x 2 modes = {n} runs matched exactly "
          f"(stdout, file and error type; {nerr} raising)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::redshift_config; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize; let mut out = std::io::stdout().lock();
    while i < v.len() {
        let n = v[i] as usize; i += 1; let t = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n;
        let z = v[i]; let tf = v[i + 1] != 0.0; i += 2;
        let (so, fo, r) = redshift_config(&t, z, tf);
        let e = match r { Ok(()) => "ok".to_string(), Err(e) => e.split(':').next().unwrap().to_string() };
        write!(out, "{e}\x01{so}\x01{fo}\x02").unwrap();
    }
}
"""

if __name__ == "__main__":
    main()
