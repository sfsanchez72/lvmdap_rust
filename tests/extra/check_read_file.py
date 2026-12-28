#!/usr/bin/env python3
"""Replay of lvmdap.dap_tools.read_file (diagnostic helper, unreachable from the 2.1.6 entry points) against
src/read_file.rs.

Inputs are built from the four binned lvmSFrames:
- the SFrame layout as is: HDU 6 is the SKY image, so `Table(...)['targettype']` raises KeyError;
- a CFrame layout: SLITMAP moved to HDU 6, which gives the make_radec path (xpmm/ypmm with POSCIRA/POSCIDE/POSCIPA:
  undefined in 3489, 358.011 in 9379);
- with float64 and float32 fib_ra/fib_dec columns added (the fib_ra path);
- POSCIPA removed (the bare except), a float64 WAVE, and a file with fewer HDUs (IndexError).
Each layout runs with whichone 'ha', 'ha_sub', 'sii', 'sii_ratio', 'siii', 'oiii', 'oii', 'oiii4363', 'nii5755',
'r_cont' and an unknown key, wl_shift_vel 0, 300 and -1500, and nobad False/True. DIR_redux and DIR_agcam are
module globals that lvmdap never defines: both NameError paths and a missing file are included.
The functions read_file, make_radec, rotate and make_line run from the pinned source (hash-checked).
Compared: ra/dec (dtype and values) and line_flux (dtype and values), bit for bit, or the exception text.

usage: python3 check_read_file.py REF BIN_ROOT
"""
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver, reference  # noqa: E402

FRAMES = ["00003489", "00006101", "00006109", "00009379"]
KEYS = ["ha", "ha_sub", "sii", "sii_ratio", "siii", "oiii", "oii", "oiii4363", "nii5755", "r_cont", "xx"]

DRIVER = r"""
use lvmdap_rs::read_file::*; use std::io::Read;
fn h64(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).unwrap();
    for line in s.lines() {
        let p: Vec<&str> = line.split('\t').collect();
        let opt = |x: &str| if x == "-" { None } else { Some(x.to_string()) };
        let (redux, agcam) = (opt(p[0]), opt(p[1]));
        let r = read_file(redux.as_deref(), agcam.as_deref(), p[2], p[3], p[4], p[5].parse().unwrap(), p[6] == "1");
        match r {
            Err(e) => println!("ERR {e}"),
            Ok(o) => {
                let lf = match o.line_flux {
                    None => "None".to_string(),
                    Some(Plane::F64(v)) => format!("float64 {}", h64(&v)),
                    Some(Plane::F32(v)) => format!("float32 {}", v.iter().map(|x| format!("{:08x}", x.to_bits())).collect::<Vec<_>>().join(",")),
                };
                println!("OK {} {} {} {}", o.coord_dtype, h64(&o.ra), h64(&o.dec), lf);
            }
        }
    }
}
"""


def enc(a):
    a = np.asarray(a)
    if a.dtype == np.float32:
        return "float32 " + ",".join(f"{struct.unpack('=I', struct.pack('=f', x))[0]:08x}" for x in a)
    return "float64 " + ",".join(f"{struct.unpack('=Q', struct.pack('=d', x))[0]:016x}" for x in a)


def main():
    ref, root = sys.argv[1], Path(sys.argv[2])
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        redux, agcam = tmp / "redux", tmp / "agcam"
        layouts = []
        for fr in FRAMES:
            src, = root.rglob(f"lvmSFrame-bin-{fr}.fits")
            with fits.open(src) as h:
                hd = [x.copy() for x in h]
            mjd = str(hd[0].header["MJD"])
            d = redux / mjd
            d.mkdir(parents=True, exist_ok=True)
            (agcam / mjd).mkdir(parents=True, exist_ok=True)

            def save(tag, hdus):
                fits.HDUList(hdus).writeto(d / f"lvmCFrame-{fr}{tag}.fits", overwrite=True)
                layouts.append((fr + tag, mjd))

            save("", hd)                                                        # SFrame layout: HDU 6 = SKY
            cf = [hd[0], hd[1], hd[2], hd[3], hd[4], hd[5], hd[7]]
            save("c", cf)                                                       # CFrame layout: SLITMAP at 6
            if fr in ("00006109", "00009379"):
                t = Table(hd[7].data)
                t["fib_ra"], t["fib_dec"] = t["ra"], t["dec"]
                save("f64", cf[:6] + [fits.BinTableHDU(t, name="SLITMAP")])
                t32 = Table(hd[7].data)
                t32["fib_ra"], t32["fib_dec"] = t32["ra"].astype(np.float32), t32["dec"].astype(np.float32)
                save("f32", cf[:6] + [fits.BinTableHDU(t32, name="SLITMAP")])
                p0 = hd[0].copy()
                p0.header.remove("POSCIPA", ignore_missing=True)
                save("nopa", [p0] + cf[1:])
                w64 = fits.ImageHDU(hd[4].data.astype(np.float64), header=hd[4].header, name="WAVE")
                save("w64", cf[:4] + [w64] + cf[5:])
                save("short", cf[:5])
        g = {"np": np, "fits": fits, "Table": Table, "WCS": WCS, "os": os}
        reference(ref, "lvmdap/dap_tools.py", {"read_file", "make_radec", "rotate", "make_line"}, g)
        cases = []
        for lay, mjd in layouts:
            keys = KEYS if lay.endswith("c") else ["ha", "sii", "xx"]
            for k in keys:
                for v in (0.0, 300.0, -1500.0) if lay.endswith("c") else (0.0,):
                    for nb in (False, True):
                        cases.append((str(redux) + "/", str(agcam) + "/", lay, mjd, k, v, nb))
        lay0, mjd0 = layouts[1]
        cases += [(None, str(agcam) + "/", lay0, mjd0, "ha", 0.0, False), (str(redux) + "/", None, lay0, mjd0, "ha", 0.0, False),
                  (str(redux) + "/", str(agcam) + "/", "99999999", mjd0, "ha", 0.0, False),
                  (str(redux) + "/", str(agcam) + "/", lay0, "60000", "ha", 0.0, False)]
        want, stdin = [], []
        for rd, ag, fid, mjd, k, v, nb in cases:
            for name, val in (("DIR_redux", rd), ("DIR_agcam", ag)):
                g.pop(name, None)
                if val is not None:
                    g[name] = val
            try:
                with np.errstate(all="ignore"):
                    ra, dec, lf = g["read_file"](fid, mjd, whichone=k, wl_shift_vel=v, nobad=nb)
                ra, dec = np.asarray(ra), np.asarray(dec)
                assert ra.dtype == dec.dtype
                w = f"OK {ra.dtype.name} {enc(ra.astype(np.float64))[8:]} {enc(dec.astype(np.float64))[8:]} {'None' if lf is None else enc(lf)}"
            except Exception as exc:  # noqa: BLE001
                msg = str(exc) if not isinstance(exc, KeyError) else repr(exc.args[0])
                w = f"ERR {type(exc).__name__}: {msg}"
            want.append(w)
            stdin.append("\t".join([rd or "-", ag or "-", fid, mjd, k, repr(v), "1" if nb else "0"]))
        with native_driver(None, DRIVER) as run:
            got = run(("\n".join(stdin) + "\n").encode()).decode().splitlines()
    bad, kinds = 0, {}
    for c, w, gv in zip(cases, want, got):
        tag = w.split(" ")[0] if w.startswith("OK") else w.split(":")[0]
        kinds[tag] = kinds.get(tag, 0) + 1
        if gv.startswith("ERR Unsupported"):
            bad += 1
            print(f"{c[2:]}: refused by Rust ({gv[:160]})")
        elif gv != w:
            bad += 1
            print(f"{c[2:]}: MISMATCH\n  py {w[:240]}\n  rs {gv[:240]}")
    assert len(got) == len(want) and want
    print(f"read_file: {len(want)} cases ({kinds}); ra/dec, line_flux and exceptions "
          f"{'bit-identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
