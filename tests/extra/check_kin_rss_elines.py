"""Replay gas_tools.kin_rss_elines (RSS file driver) against the pinned reference.

The pinned body reads the local `sigma_val` before assigning it, so every call raises UnboundLocalError. The replay
runs it in its own working directory with a pinned clock and the run-seed context, covering:
- explicit seed, run-level seed, clock seed and an out-of-range seed;
- an existing or missing out_file, and the default out_file derived from sys.argv[0].
It compares stdout (print_time lines), the exception, whether out_file was removed, and the next legacy RNG draws.

Usage: python3 check_kin_rss_elines.py <pinned reference checkout>
"""
import contextlib
import io
import itertools
import os
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path

import numpy as np

from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference

sys.path.insert(0, sys.argv[1])
from lvmdap import random_seed as rsm  # noqa: E402

CASES = [  # (seed, run state, out_file, create out_file)
    (12345, None, "kin.out", True),
    (None, (777, 3), "kin.out", True),
    (None, None, None, True),
    (None, None, "missing.out", False),
    (2**32, None, "kin.out", True),
    (0, (5, 0), None, False),
]


def rlit(seed):
    return "None" if seed is None else f"Some({seed})"


def main():
    ref = sys.argv[1]
    g = namespace(ref)
    clock = types.SimpleNamespace(n=0)

    def tick():
        clock.n += 1
        return 1766400000.0 + 1.5 * clock.n

    class _Sys:
        argv = ["/opt/bin/kin_rss_elines.py"]

        @property
        def stdout(self):
            return sys.stdout
    g.update({"io": io, "itertools": itertools, "os": os, "basename": os.path.basename, "isfile": os.path.isfile,
              "sys": _Sys(), "datetime": datetime, "time": types.SimpleNamespace(time=tick),
              "resolve_random_seed": rsm.resolve_random_seed})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_time", "remove_isfile"}, g)
    reference(ref, TOOLS, {"kin_rss_elines"}, g)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        want = []
        for i, (seed, run, out, create) in enumerate(CASES):
            d = tmp / f"py{i}"
            d.mkdir()
            target = d / (out or "kin_rss_elines.out")
            if create:
                target.write_text("old\n")
            clock.n = 0
            buf = io.StringIO()
            cwd = os.getcwd()
            os.chdir(d)
            token = rsm.run_random_seed.set(run)
            try:
                with contextlib.redirect_stdout(buf):
                    g["kin_rss_elines"]("spec.fits", "cfg", 6500, 6700, out_file=out, seed=seed)
                exc = None
            except Exception as e:  # noqa: BLE001
                exc = f"{type(e).__name__}: {e}"
            finally:
                rsm.run_random_seed.reset(token)
                os.chdir(cwd)
            draws = [np.random.rand(), np.random.randn()]
            want.append((buf.getvalue(), exc, target.exists(), np.array(draws).view("u8").tolist()))
            np.random.seed(5)
        code = ["use lvmdap_rs::{kin_elines::*, rng::*}; use std::path::Path; use std::io::Write;",
                "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
                "let mut rng=LegacyRandomState::new(5);"]
        for i, (seed, run, out, create) in enumerate(CASES):
            dd = f"rs{i}"
            code.append(f'{{let c=d.join("{dd}"); std::fs::create_dir(&c).unwrap();')
            if create:
                code.append(f'std::fs::write(c.join("{out or "kin_rss_elines.out"}"),"old\\n").unwrap();')
            code.append("std::env::set_current_dir(&c).unwrap();")
            code.append("let mut n=0u32; let mut tick=move || {n+=1; 1766400000.0 + 1.5*n as f64};")
            runlit = "RunSeed(None)" if run is None else f"RunSeed(Some(({run[0]},{run[1]})))"
            outlit = "None" if out is None else f'Some("{out}")'
            code.append(f'let mut run={runlit}; println!("@@CASE {i}");')
            code.append(f'let r=kin_rss_elines({outlit},{rlit(seed)},"/opt/bin/kin_rss_elines.py",&mut run,&mut rng,&mut tick);')
            code.append('std::io::stdout().flush().unwrap(); println!("@@END {:?}", r.err());')
            code.append(f'let exists=c.join("{out or "kin_rss_elines.out"}").exists(); println!("@@EXISTS {{exists}}");')
            code.append('let mut b:Vec<u8>=Vec::new(); for v in [rng.random_sample(),rng.gauss()] {b.extend_from_slice(&v.to_ne_bytes());}')
            code.append('println!("@@DRAWS {:?}", b.chunks(8).map(|c| u64::from_ne_bytes(c.try_into().unwrap())).collect::<Vec<_>>());')
            code.append("std::env::set_current_dir(&d).unwrap(); rng.seed(5);}")
        code.append("}")
        with native_driver(None, "\n".join(code)) as run:
            out = run(f"{tmp}\n".encode()).decode()
    blocks = out.split("@@CASE ")[1:]
    expect = {"Seed": "ValueError", "UnboundSigmaVal": "UnboundLocalError"}
    bad = 0
    for i, (blk, (stdout, exc, exists, draws)) in enumerate(zip(blocks, want)):
        lines = blk.split("\n", 1)[1]
        rs_stdout, rest = lines.split("@@END ", 1)
        err = rest.split("\n", 1)[0]
        rs_exists = "@@EXISTS true" in rest
        rs_draws = eval(rest.split("@@DRAWS ", 1)[1].split("\n", 1)[0])
        kind = err.removeprefix("Some(").removesuffix(")")
        ok_exc = exc is not None and exc.split(":")[0] == expect.get(kind)
        if exc and exc.startswith("UnboundLocalError"):
            ok_exc &= "sigma_val" in exc
        ok = rs_stdout == stdout and ok_exc and rs_exists == exists and rs_draws == draws
        bad += not ok
        print(f"case {i} {CASES[i]}: {'ok' if ok else 'MISMATCH'} exc={exc!r} removed={not exists}")
        if not ok:
            print("  py stdout", repr(stdout), "\n  rs stdout", repr(rs_stdout), "\n  rs err", err, draws, rs_draws)
    print(f"gas_tools.kin_rss_elines: {len(CASES)} cases (explicit/run/clock/out-of-range seeds, existing/missing/"
          f"default out_file); stdout, UnboundLocalError/ValueError, out_file removal and next legacy RNG draws "
          f"identical; mismatches {bad}")
    sys.exit(1 if bad or len(blocks) != len(CASES) else 0)


if __name__ == "__main__":
    main()
