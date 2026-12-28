"""Replay lvmdap.random_seed (resolve_random_seed, fiber_random_state) with the legacy NumPy RNG.

Run bases 0, 7, 2**32-1, 2**32+5 and 2**40+3 (multi-word SeedSequence entropy), explicit seeds,
no run seed, nested fiber contexts with draws inside and after each context.
"""
import sys
from pathlib import Path

import numpy as np

from check_wls import native_driver

sys.path.insert(0, sys.argv[1])
from lvmdap import random_seed as rsm  # noqa: E402


def main():
    bases = [None, 0, 7, 2**32 - 1, 2**32 + 5, 2**40 + 3]
    want, code = [], ["use lvmdap_rs::rng::*; use std::io::Write;",
                      "fn main(){let mut out=std::io::stdout().lock(); let mut put=|v:f64|{out.write_all(&v.to_ne_bytes()).unwrap();};",
                      "let mut rng=LegacyRandomState::new(99);"]
    np.random.seed(99)
    for b in bases:
        tok = rsm.run_random_seed.set(None if b is None else (b, 0))
        code.append(f"let mut run=RunSeed({'None' if b is None else f'Some(({b},0))'});")
        for explicit in (None, 12345, None):
            r = rsm.resolve_random_seed(explicit)
            want.append(-1.0 if r is None else float(r))
            code.append(f"put(run.resolve({'None' if explicit is None else f'Some({explicit})'}).map_or(-1.0,|v| v as f64));")
        for stage, fiber in ((1, 0), (2, 17), (4, 3)):
            with rsm.fiber_random_state(stage, fiber):
                want += [np.random.rand(), np.random.randn()]
                code.append(f"let sv=run.enter_fiber({stage},{fiber},&mut rng); put(rng.random_sample()); put(rng.gauss());")
                with rsm.fiber_random_state(3, fiber + 1):
                    want.append(np.random.rand())
                    code.append(f"let sv2=run.enter_fiber(3,{fiber + 1},&mut rng); put(rng.random_sample()); run.exit_fiber(sv2,&mut rng);")
                want.append(np.random.rand())
                code.append("put(rng.random_sample()); run.exit_fiber(sv,&mut rng);")
            want.append(np.random.rand())
            code.append("put(rng.random_sample());")
            r = rsm.resolve_random_seed(None)
            want.append(-1.0 if r is None else float(r))
            code.append("put(run.resolve(None).map_or(-1.0,|v| v as f64));")
        rsm.run_random_seed.reset(tok)
    code.append("}")
    with native_driver(None, "\n".join(code)) as run:
        got = np.frombuffer(run(b""), dtype=float)
    want = np.array(want, dtype=float)
    assert got.size == want.size and np.array_equal(got.view("u8"), want.view("u8")), np.flatnonzero(got != want)[:5]
    print(f"random_seed: {len(bases)} run states, {want.size} seeds/draws bit-exact (nested fiber contexts, multi-word bases)")


if __name__ == "__main__":
    main()
