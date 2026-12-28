#!/usr/bin/env python3
"""Replay of lvmdap.dap_tools._map_marker_diameter against dap_misc::map_marker_diameter.

Inputs: SLITMAP ra/dec of the four binned lvmSFrames (all fibres, science fibres, every other science fibre, the
first 7 science fibres, one fibre, duplicated fibres, an empty selection), with bin_size in {0.5, 1, 1.0001, 2, 3, 4.0,
16} and sf in {1, 0.85, 2.5}. The axes object records the corners passed to `ax.update_datalim`.
Compared bit for bit: the returned diameter, the two corners (or their absence) and the exception class.

usage: python3 check_map_marker_diameter.py REF BIN_ROOT
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mpl_stub  # noqa: E402
from check_wls import native_driver  # noqa: E402

FRAMES = ["00003489", "00006101", "00006109", "00009379"]

DRIVER = r"""
use lvmdap_rs::dap_misc::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let (n, bs, sf) = (v[i] as usize, v[i + 1], v[i + 2]); i += 3;
        let ra = v[i..i + n].to_vec(); i += n;
        let dec = v[i..i + n].to_vec(); i += n;
        match map_marker_diameter(&ra, &dec, bs, sf) {
            Ok(m) => { o.push(0.0); o.push(m.diameter);
                match m.datalim { None => o.push(0.0),
                    Some(c) => { o.push(1.0); o.extend([c[0][0], c[0][1], c[1][0], c[1][1]]); } } }
            Err(e) if e.starts_with("ValueError") => o.push(1.0),
            Err(e) if e.starts_with("Unsupported") => o.push(9.0),
            Err(e) => panic!("{e}"),
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""


class Ax:
    def __init__(self):
        self.lim = None

    def update_datalim(self, xys):
        assert self.lim is None
        self.lim = [float(x) for p in xys for x in p]


def main():
    ref, root = sys.argv[1], Path(sys.argv[2])
    mpl_stub.install()
    sys.path.insert(0, ref)
    from astropy.io import fits
    import lvmdap.dap_tools as dt
    sels = []
    for fr in FRAMES:
        f, = root.rglob(f"lvmSFrame-bin-{fr}.fits")
        with fits.open(f) as h:
            s = h["SLITMAP"].data
            ra, dec = np.array(s["ra"], dtype=np.float64), np.array(s["dec"], dtype=np.float64)
            sci = np.array(s["targettype"]) == "science"
        ok = np.isfinite(ra) & np.isfinite(dec)
        sels += [(fr + " all", ra[ok], dec[ok]), (fr + " science", ra[sci & ok], dec[sci & ok]),
                 (fr + " half", ra[sci & ok][::2], dec[sci & ok][::2]), (fr + " first7", ra[sci & ok][:7], dec[sci & ok][:7])]
    r0, d0 = sels[1][1], sels[1][2]
    sels += [("one", r0[:1], d0[:1]), ("dup", np.r_[r0[:3], r0[:3]], np.r_[d0[:3], d0[:3]]),
             ("same", np.repeat(r0[:1], 4), np.repeat(d0[:1], 4)), ("empty", r0[:0], d0[:0])]
    cases, stdin = [], b""
    for name, ra, dec in sels:
        mpl_stub.arm()
        for bs in (0.5, 1, 1.0001, 2, 3, 4.0, 16):
            for sf in (1, 0.85, 2.5):
                ax = Ax()
                try:
                    d = dt._map_marker_diameter(ax, ra, dec, bs, sf)
                    want = [0.0, float(d)] + ([0.0] if ax.lim is None else [1.0] + ax.lim)
                except ValueError:
                    want = [1.0]
                cases.append((name, bs, sf, want))
                stdin += struct.pack(f"=3d{2 * len(ra)}d", len(ra), bs, sf, *ra, *dec)
    assert not mpl_stub.USED, mpl_stub.USED
    with native_driver(None, DRIVER) as run:
        out = run(stdin)
    got = list(struct.unpack(f"={len(out) // 8}d", out))
    bad, i, kinds = 0, 0, {}
    for name, bs, sf, want in cases:
        k = got[i]
        n = 1 if k != 0.0 else (3 if got[i + 2] == 0.0 else 7)
        g = got[i:i + n]
        i += n
        kinds[want[0]] = kinds.get(want[0], 0) + 1
        if k == 9.0:
            bad += 1
            print(f"{name} bin_size={bs} sf={sf}: refused by Rust")
        elif [struct.pack("=d", x) for x in g] != [struct.pack("=d", x) for x in want]:
            bad += 1
            print(f"{name} bin_size={bs} sf={sf}: MISMATCH py {want} rs {g}")
    assert i == len(got)
    print(f"_map_marker_diameter: {len(cases)} cases (returned {kinds.get(0.0, 0)}, ValueError {kinds.get(1.0, 0)}); "
          f"diameter and update_datalim corners {'bit-identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
