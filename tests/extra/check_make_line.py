"""Replay of Claude's port of dap_tools.make_line on real LVM binned SFrames.

r1 is the real FLUX array, float32 as stored (native byte order), plus a float64 copy, with the real WAVE vector. sci is the real science
fibre selection from SLITMAP (fibstatus == 0 and targettype 'science' when present, else all fibres) and also random
index subsets including negative indices. Velocity shifts include 0 and the catalogue range. All ten keys plus an
unknown key (None) are covered. Outputs, dtype and None/IndexError status are compared bit for bit."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

KEYS = ("ha", "ha_sub", "sii", "sii_ratio", "siii", "oiii", "oii", "oiii4363", "nii5755", "r_cont", "bogus")


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"make_line"}, g)
    rng = np.random.default_rng(2312)
    stream, want, ncalls = [], [], 0
    paths = sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))
    if not paths:
        raise SystemExit(f"FAIL: no lvmSFrame-bin-*.fits under {root}; an empty replay compares nothing")
    for path in paths:
        with fits.open(path) as h:
            flux = h["FLUX"].data.astype(np.float32); wave = np.asarray(h["WAVE"].data, dtype=np.float64)
            st = h["SLITMAP"].data
            names = st.columns.names
            sel = np.ones(len(st), bool)
            if "fibstatus" in names: sel &= st["fibstatus"] == 0
            if "targettype" in names: sel &= np.char.strip(np.asarray(st["targettype"]).astype(str)) == "science"
        sci_real = np.flatnonzero(sel[:flux.shape[0]])
        flux1 = flux[:1]
        for r1 in (flux, flux.astype(np.float64), flux1, flux1.astype(np.float64)):
            for vel in (0.0, 271.25, -230.0):
                for k, key in enumerate(KEYS):
                    sci = (sci_real if r1.shape[0] > 1 else np.array([0, -1, 0])) if k % 2 == 0 else rng.integers(-r1.shape[0], r1.shape[0], 25)
                    try:
                        out = g["make_line"](wave, r1, sci, vel, key)
                        want.append(("none",) if out is None else ("ok", str(out.dtype), out.tobytes()))
                    except IndexError:
                        want.append(("err",))
                    stream.append((wave, r1, sci, vel, key)); ncalls += 1
    # encode: per call a header then arrays
    buf = bytearray()
    for wave, r1, sci, vel, key in stream:
        kb = key.encode()
        hdr = np.array([wave.size, r1.shape[0], 1 if r1.dtype == np.float32 else 2, sci.size, vel, len(kb)], float)
        buf += hdr.tobytes() + wave.tobytes() + np.ascontiguousarray(r1).tobytes() + sci.astype(np.int64).tobytes() + kb
    with native_driver(None, DRIVER) as run:
        raw = run(bytes(buf))
    pos, bad = 0, 0
    for w in want:
        tag = raw[pos]; pos += 1
        if tag == 0:
            got = ("none",)
        elif tag == 2:
            got = ("err",)
        else:
            dt = "float32" if raw[pos] == 1 else "float64"; pos += 1
            n = int.from_bytes(raw[pos:pos + 8], "little"); pos += 8
            got = ("ok", dt, raw[pos:pos + n]); pos += n
        bad += got != w
    if bad:
        print("mismatch", bad, "of", ncalls); sys.exit(1)
    vals = sum(len(w[2]) // (4 if w[1] == "float32" else 8) for w in want if w[0] == "ok")
    print(f"make_line: {ncalls} calls on 4 real SFrames (float32 as stored and float64; real science selections and random/negative "
          f"indices; 3 velocity shifts; 10 keys + unknown) matched bit-exactly, single-fibre (pairwise) arrays included ({vals} values; "
          f"{sum(w[0] == 'none' for w in want)} None, {sum(w[0] == 'err' for w in want)} IndexError)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::make_line; use std::io::{Read, Write};
fn f64s(b: &[u8]) -> Vec<f64> { b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect() }
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let mut out = std::io::stdout().lock();
    let mut p = 0usize;
    while p < b.len() {
        let h = f64s(&b[p..p + 48]); p += 48;
        let (nw, nf, dt, ns, vel, kl) = (h[0] as usize, h[1] as usize, h[2] as i32, h[3] as usize, h[4], h[5] as usize);
        let wave = f64s(&b[p..p + 8 * nw]); p += 8 * nw;
        let es = if dt == 1 { 4 } else { 8 };
        let rb = &b[p..p + es * nw * nf]; p += es * nw * nf;
        let sci: Vec<i64> = b[p..p + 8 * ns].chunks(8).map(|c| i64::from_ne_bytes(c.try_into().unwrap())).collect(); p += 8 * ns;
        let key = std::str::from_utf8(&b[p..p + kl]).unwrap().to_string(); p += kl;
        if dt == 1 {
            let r1: Vec<f32> = rb.chunks(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect();
            match make_line(&wave, &r1, &sci, vel, &key) {
                Ok(Some(v)) => { out.write_all(&[1u8, 1u8]).unwrap(); out.write_all(&((v.len() * 4) as u64).to_le_bytes()).unwrap(); for x in v { out.write_all(&x.to_ne_bytes()).unwrap(); } }
                Ok(None) => out.write_all(&[0u8]).unwrap(),
                Err(_) => out.write_all(&[2u8]).unwrap(),
            }
        } else {
            let r1 = f64s(rb);
            match make_line(&wave, &r1, &sci, vel, &key) {
                Ok(Some(v)) => { out.write_all(&[1u8, 2u8]).unwrap(); out.write_all(&((v.len() * 8) as u64).to_le_bytes()).unwrap(); for x in v { out.write_all(&x.to_ne_bytes()).unwrap(); } }
                Ok(None) => out.write_all(&[0u8]).unwrap(),
                Err(_) => out.write_all(&[2u8]).unwrap(),
            }
        }
    }
}
"""

if __name__ == "__main__":
    main()
