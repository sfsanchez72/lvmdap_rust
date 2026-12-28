"""Independent replay of the node C candidate for step3_refine.joint_flux_calibration (Claude audit).

Inputs: absent attributes (defaults), every numeric value found in the pinned DAP YAML configurations, and a grid of
edge values (0, negative, tiny, NaN, +-inf). Python receives an argparse-like namespace. Outputs and ValueError status
are compared bit for bit."""
import itertools
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/step3_refine.py", {"joint_flux_calibration"}, g)
    vals = set()
    for y in (Path(ref) / "_legacy").glob("*.yaml"):
        for m in re.finditer(r":\s*(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*$", y.read_text(), re.M):
            vals.add(float(m.group(1)))
    grid = sorted(vals)[:80] + [0.0, -0.0, -1.0, 5e-324, 1e308, math.nan, math.inf, -math.inf]
    opts = [None] + grid
    want, stream = [], []
    for s, y in itertools.product(opts, opts):
        ns = SimpleNamespace(**{k: v for k, v in (("joint_flux_error_scale", s), ("joint_flux_error_systematic", y)) if v is not None})
        try:
            r = g["joint_flux_calibration"](ns); want += [1.0, r["joint_flux_error_scale"], r["joint_flux_error_systematic"]]
        except ValueError:
            want.append(0.0)
        stream += [0.0 if s is None else 1.0, 0.0 if s is None else s, 0.0 if y is None else 1.0, 0.0 if y is None else y]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        print("mismatch"); sys.exit(1)
    n = len(stream) // 4
    print(f"joint_flux_calibration candidate: {n} calls (defaults, {len(vals)} numeric values from the pinned YAML configs, edge values) "
          f"matched bit-exactly ({n - int((want == 1.0).sum())} raising ValueError in both)")


DRIVER = r"""
use lvmdap_rs::local_candidates::joint_flux_calibration::joint_flux_calibration; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock();
    for t in v.chunks(4) {
        let s = if t[0] != 0.0 { Some(t[1]) } else { None }; let y = if t[2] != 0.0 { Some(t[3]) } else { None };
        match joint_flux_calibration(s, y) {
            Some((a, c)) => for x in [1.0, a, c] { out.write_all(&x.to_ne_bytes()).unwrap(); },
            None => out.write_all(&0f64.to_ne_bytes()).unwrap(),
        }
    }
}
"""

if __name__ == "__main__":
    main()
