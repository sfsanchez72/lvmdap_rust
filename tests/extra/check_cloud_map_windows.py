"""Independent replay of the DeepSeek candidate for set_dap_redshift.cloud_map_windows (Claude audit).

Velocities are the real LV-galaxy catalogue redshifts times c (km/s) and the real heliocentric correction range;
dispersions run over 0..80 km/s around the clip limits (20 and 50 km/s), plus non-finite and negative inputs
(ValueError -> None). Outputs and error status are compared bit for bit."""
import csv
import itertools
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/_cmdline/set_dap_redshift.py", {"cloud_map_windows"}, g)
    vel = []
    for r in csv.DictReader(open(Path(ref) / "_legacy/lvm_LV_galaxies.csv")):
        try:
            vel.append(float(r["redshift"]) * 299792.458)
        except ValueError:
            pass
    vel = sorted(set(vel))[:60] + [math.nan, math.inf, -math.inf]
    sig = [0.0, 5.0, 19.999999999999996, 20.0, 20.000000000000004, 33.3, 49.99999999999999, 50.0, 50.00000000000001, 80.0, -1e-300, -0.0, math.nan]
    cor = [-29.87, -12.5, 0.0, 7.75, 29.9, math.nan]
    want, stream = [], []
    for v, s, c in itertools.product(vel, sig, cor):
        try:
            out = g["cloud_map_windows"](v, s, c); want += [1.0, *map(float, out)]
        except ValueError:
            want.append(0.0)
        stream += [v, s, c]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream).tobytes()), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        print("mismatch"); sys.exit(1)
    n = len(stream) // 3
    print(f"cloud_map_windows candidate: {n} calls (real catalogue velocities, clip-edge dispersions, non-finite/negative inputs) "
          f"matched bit-exactly ({int(n - (want == 1.0).sum())} raising ValueError in both)")


DRIVER = r"""
use lvmdap_rs::local_candidates::cloud_map_windows::cloud_map_windows; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut out = std::io::stdout().lock();
    for t in v.chunks(3) {
        match cloud_map_windows(t[0], t[1], t[2]) {
            Some((a, b2, c, d)) => for x in [1.0, a, b2, c, d] { out.write_all(&x.to_ne_bytes()).unwrap(); },
            None => out.write_all(&0f64.to_ne_bytes()).unwrap(),
        }
    }
}
"""

if __name__ == "__main__":
    main()
