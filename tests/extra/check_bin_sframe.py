"""Replay of Claude's port of lvmdap.bin_frame.bin_sframe (end to end, byte level).

Inputs: unbinned real lvmSFrames passed as arguments (read-only) with hex radii 1-3, the radius-0 error, and the
binned handoff SFrames (aperture_layout refuses them). Python and Rust each write lvmSFrame-bin-<expnum>.fits into
separate temporary directories; the written files are compared byte for byte, together with the printed summary
(or error message)."""
import contextlib, io, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from check_wls import native_driver
    from check_batch8_audit import frames
    from lvmdap.bin_frame import bin_sframe
    cases = [(f, r) for f in sys.argv[3:] for r in ((1, 2, 3, 0) if f == sys.argv[3] else (2,))]
    cases += [(str(f), 2) for f in frames(root)][:2]
    n_files = 0
    with tempfile.TemporaryDirectory() as tmp, native_driver(None, DRIVER) as run:
        for k, (src, radius) in enumerate(cases):
            py, rs = Path(tmp) / f"py{k}", Path(tmp) / f"rs{k}"
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    bin_sframe(src, py, hex_radius=radius)
                want = buf.getvalue().replace(str(py), "<OUT>")
            except ValueError as e:
                want = f"ERR ValueError: {e}\n"
            got = run(f"{src}\t{rs}\t{radius}\n".encode()).decode().replace(str(rs), "<OUT>")
            if got != want:
                print("printed mismatch", src, radius, repr(got), repr(want)); sys.exit(1)
            pf, rf = sorted(py.glob("*.fits")), sorted(rs.glob("*.fits"))
            if [p.name for p in pf] != [r.name for r in rf]:
                print("file set mismatch", pf, rf); sys.exit(1)
            for p, r in zip(pf, rf):
                a, b = p.read_bytes(), r.read_bytes()
                if a != b:
                    i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                    print("byte mismatch", src, radius, len(a), len(b), "first diff at", i, a[i - 40:i + 40], b[i - 40:i + 40]); sys.exit(1)
                n_files += 1
                p.unlink(); r.unlink()
            print(f"  {Path(src).name} r={radius}: {want.strip()[:110]}")
    print(f"bin_frame: bin_sframe {len(cases)} real runs, {n_files} written FITS files byte-identical")


DRIVER = r"""
use std::io::Read;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    let a: Vec<&str> = s.trim_end_matches('\n').split('\t').collect();
    match lvmdap_rs::bin_frame::bin_sframe(std::path::Path::new(a[0]), std::path::Path::new(a[1]), a[2].parse().unwrap()) {
        Ok(t) => print!("{t}"),
        Err(e) => println!("ERR {e}"),
    }
}
"""

if __name__ == "__main__":
    main()
