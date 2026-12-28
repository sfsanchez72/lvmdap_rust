"""Independent replay of the node B candidate for spatial_gas_seed.joint_spatial_settings (Claude audit).

Each of the five attributes ranges over absent, the gas_map_spatial values in the pinned YAML configs, and edge values
(0, negative, fractional, NaN, +-inf, 2**53). Python receives an argparse-like namespace. Python int results beyond
i64 cannot occur in this grid; that domain limit is recorded in port/discrepancies.md."""
import itertools
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

KEYS = ("gas_map_spatial_n_sigma", "gas_map_spatial_velocity_n_sigma", "gas_map_spatial_flux_n_sigma",
        "gas_map_spatial_neighbors", "gas_map_spatial_iterations")


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/spatial_gas_seed.py", {"joint_spatial_settings"}, g)
    yaml = set()
    for y in (Path(ref) / "_legacy").glob("*.yaml"):
        for m in re.finditer(r"^gas_map_spatial_\w+:\s*(-?\d+(?:\.\d*)?)\s*$", y.read_text(), re.M):
            yaml.add(float(m.group(1)))
    opts = [None] + sorted(yaml) + [0.0, -1.0, 2.5, math.nan, math.inf, -math.inf, 2.0 ** 53]
    want, stream, n = [], [], 0
    for combo in itertools.product(opts, repeat=5):
        if n and hash(combo) % 7:   # deterministic thinning of the 5-D grid
            continue
        n += 1
        ns = SimpleNamespace(**{k: v for k, v in zip(KEYS, combo) if v is not None})
        try:
            r = g["joint_spatial_settings"](ns)
            want += [2.0] if r is None else [1.0, float(r["neighbors"]), r["velocity_n_sigma"], r["flux_n_sigma"], float(r["iterations"])]
        except ValueError:
            want.append(0.0)
        for v in combo:
            stream += [0.0, 0.0] if v is None else [1.0, v]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        print("mismatch"); sys.exit(1)
    print(f"joint_spatial_settings candidate: {n} calls (5-D grid over absent, pinned YAML values {sorted(yaml)} and edge values) "
          f"matched bit-exactly ({int((want == 0.0).sum())} ValueError, {int((want == 2.0).sum())} None in both)")


DRIVER = r"""
use lvmdap_rs::local_candidates::joint_spatial_settings::joint_spatial_settings; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock();
    for t in v.chunks(10) {
        let o = |i: usize| if t[2 * i] != 0.0 { Some(t[2 * i + 1]) } else { None };
        let w: Vec<f64> = match joint_spatial_settings(o(0), o(1), o(2), o(3), o(4)) {
            None => vec![0.0],
            Some((0, ..)) => vec![2.0],
            Some((_, n, vel, fl, it)) => vec![1.0, n as f64, vel, fl, it as f64],
        };
        for x in w { out.write_all(&x.to_ne_bytes()).unwrap(); }
    }
}
"""

if __name__ == "__main__":
    main()
