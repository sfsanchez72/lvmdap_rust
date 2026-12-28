"""Replay of Claude's port of lvmdap.bin_frame.hexdist/assign.

Axial coordinates: from the real bin_frame.axial on the SLITMAP xpmm/ypmm of the LVM SFrames where they form one
hexagonal lattice (binned handoff frames are refused by axial; unbinned real lvmSFrames passed as extra arguments,
read-only, provide the real lattices), and full hexagonal lattices of 24 rings (1801 positions, the LVM science IFU shape), shifted
and with random subsets removed. Radii 1-4 and the radius-0 error. Aperture indices, centres and error messages
compared exactly."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "DEFAULT_HEX_RADIUS": 2}
    reference(ref, "lvmdap/bin_frame.py", {"axial", "hexdist", "assign"}, g)
    gen = np.random.default_rng(2312)
    sets, real = [], 0
    for f in list(map(str, frames(root))) + sys.argv[3:]:
        sm = Table(fits.getdata(f, "SLITMAP"))
        sm = sm[np.char.strip(np.asarray(sm["telescope"]).astype(str)) == "Sci"] if "telescope" in sm.colnames else sm
        xy = np.column_stack((sm["xpmm"], sm["ypmm"])).astype(float)
        try:
            qr = g["axial"](xy)[0]
            sets.append(qr); real += 1
        except (ValueError, np.linalg.LinAlgError) as e:
            print(f"{Path(f).name}: axial refuses ({e})")
    R = 24
    full = np.array([(q, r) for q in range(-R, R + 1) for r in range(-R, R + 1) if abs(q + r) <= R])
    sets += [full, full + [7, -3], full[gen.random(len(full)) < 0.7], full[gen.random(len(full)) < 0.2] - [11, 5]]
    stream, want, n = [], [], 0
    for qr in sets:
        for radius in (1, 2, 3, 4, 0):
            stream += [radius, len(qr), *np.asarray(qr, float).ravel()]
            try:
                best, centres = g["assign"](qr, radius=radius)
                want += [0.0, len(centres), *best.astype(float), *np.asarray(centres, float).ravel()]
            except ValueError as e:
                b = f"ValueError: {e}".encode(); want += [1.0, len(b), *b]
            n += 1
    for dq, dr in gen.integers(-50, 50, (500, 2)):
        stream += [-1, dq, dr]; want += [float(g["hexdist"](dq, dr))]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"bin_frame: assign {n} calls ({real} real SLITMAP lattices, 4 full 24-ring lattices) + 500 hexdist: {want.size} values exact")


DRIVER = r"""
use lvmdap_rs::bin_frame::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let radius = v[i] as i64;
        if radius == -1 { o.push(hexdist(v[i + 1] as i64, v[i + 2] as i64) as f64); i += 3; continue; }
        let n = v[i + 1] as usize; i += 2;
        let qr: Vec<[i64; 2]> = (0..n).map(|k| [v[i + 2 * k] as i64, v[i + 2 * k + 1] as i64]).collect(); i += 2 * n;
        match assign(&qr, radius) {
            Ok((best, centres)) => { o.push(0.0); o.push(centres.len() as f64); o.extend(best.iter().map(|&x| x as f64));
                for c in centres { o.extend([c[0] as f64, c[1] as f64]); } }
            Err(e) => { o.extend([1.0, e.len() as f64]); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
