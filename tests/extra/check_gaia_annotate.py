#!/usr/bin/env python3
"""Replay of gaia_live.annotate (src/gaia_live.rs::annotate) against the pinned Python.

Inputs, per binned SFrame (four real exposures):
- pt: the science apertures of SLITMAP (`id` 'expnum.fiberid', int64 `fiberid`, `ra`, `dec`, plus an unused
  bool column);
- wave, flux, error = 1/sqrt(ivar) (NaN where ivar <= 0), bad = MASK > 0, and stellar = 0.9 * flux (or None);
- the real Gaia DR4 cache entries of these exposures (copied from the shared cache into per-side directories).
  3489 and 6109 hit. The 6101 and 9379 entries were written for another query, so those exposures run every case
  with gaia_offline (the RuntimeError failure path);
- a DESI RSP library, and the package's Gaia passbands and extinction curve.
The pinned module runs as shipped. Its sockets are blocked, so a cache miss cannot reach the archive.
`perf_counter` is stubbed on both sides.
Cases:
- cache hits with and without a stellar model, at two flux scalings;
- footprint from the same frame (accepted) and from another exposure (ValueError path);
- refresh+offline conflict, an offline cache miss (RuntimeError path), a NaN magnitude limit, and a row cap
  below the cached catalogue size (truncation warning).
Compared:
- flags (int8 bytes and gaia_frac bits), info (keys in order, Python type and value; floats bitwise);
- stdout, warnings;
- both HDUs as written bytes (GAIA_STARS via BinTableHDU, GAIA_FIBER via status_table).

usage: python3 check_gaia_annotate.py REF
"""
import contextlib
import io
import os
import shutil
import socket
import struct
import sys
import tempfile
import warnings
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_gaia_stars_prefetch import ROOT  # noqa: E402
from check_wls import native_driver  # noqa: E402

CACHE = Path("/storage/LVM/lvmdap/gaia_cache")
RSP = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits"


class NetworkBlocked(BaseException):
    pass


def _blocked(*a, **k):
    raise NetworkBlocked("network access blocked by the test")


def ser_info(info):
    out = []
    for k, v in info.items():
        if isinstance(v, (bool, np.bool_)):
            out.append(f"{k}=B{int(bool(v))}")
        elif isinstance(v, (int, np.integer)):
            out.append(f"{k}=I{int(v)}")
        elif isinstance(v, (float, np.floating)):
            out.append(f"{k}=F{struct.unpack('<Q', struct.pack('<d', float(v)))[0]:016x}")
        else:
            out.append(f"{k}=S{str(v).encode().hex()}")
    return "\n".join(out)


def hdu_bytes(hdu):
    from astropy.io import fits
    b = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(b)
    return b.getvalue()[2880:]


DRIVER = r"""
use lvmdap_rs::gaia_live::*; use lvmdap_rs::gaia_stars::MCol; use lvmdap_rs::pyyaml_dump::PyVal; use std::io::{Read, Write};
fn hstr(s: &str) -> String { let b: Vec<u8> = (1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect(); String::from_utf8(b).unwrap() }
fn f64s(p: &str) -> Vec<f64> { std::fs::read(p).unwrap().chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect() }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    let mut out = std::io::stdout();
    for line in inp.lines() {
        // lvm_file footprint cache gmax nmax refresh offline seeing dominated flux_scaling stellar(0/1) dir etc rsp
        let p: Vec<&str> = line.split(' ').collect();
        let f = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let dir = hstr(p[11]);
        let wave = f64s(&format!("{dir}/wave"));
        let flux = f64s(&format!("{dir}/flux"));
        let error = f64s(&format!("{dir}/error"));
        let bad: Vec<bool> = std::fs::read(format!("{dir}/bad")).unwrap().iter().map(|&b| b != 0).collect();
        let stellar = if p[10] == "1" { Some(f64s(&format!("{dir}/stellar"))) } else { None };
        let fid: Vec<i64> = std::fs::read(format!("{dir}/fiberid")).unwrap().chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        let ids: Vec<String> = std::fs::read_to_string(format!("{dir}/ids")).unwrap().lines().map(|s| s.to_string()).collect();
        let idw: usize = std::fs::read_to_string(format!("{dir}/idw")).unwrap().trim().parse().unwrap();
        let pt = vec![("id".to_string(), MCol::U(ids, idw)), ("fiberid".to_string(), MCol::I64(fid.clone())),
                      ("ra".to_string(), MCol::F64(f64s(&format!("{dir}/ra")))), ("dec".to_string(), MCol::F64(f64s(&format!("{dir}/dec")))),
                      ("unused".to_string(), MCol::Bool(fid.iter().map(|x| x % 2 == 0).collect()))];
        let g = AcquireArgs { gaia_star_gmax: f(p[3]), gaia_star_nmax: p[4].parse().unwrap(), gaia_radius: RADIUS_DEG, gaia_refresh: p[5] == "1",
                              gaia_offline: p[6] == "1", gaia_cache_dir: PyVal::Str(hstr(p[2])), gaia_tap_url: ARCHIVE.to_string(), gaia_timeout: 300.0 };
        let a = AnnotateArgs { gaia: &g, lvm_file: hstr(p[0]), gaia_footprint: if p[1] == "-" { None } else { Some(hstr(p[1])) },
                               gaia_star_seeing_arcsec: f(p[7]), gaia_frac_dominated: f(p[8]) };
        let mut k = 0u32;
        let mut perf = || { k += 1; if k == 1 { 100.0 } else { 103.456789 } };
        println!("@@CASE");
        let r = annotate(&a, &pt, &wave, &flux, &error, &bad, f(p[9]), "2.1.6", stellar.as_deref(), &hstr(p[13]), std::path::Path::new(&hstr(p[12])),
                         None, None, &mut perf);
        let mut s = String::new();
        match r {
            Err(e) => s.push_str(&format!("ERR {e}\n")),
            Ok(an) => {
                for (k, v) in &an.flags_i8 { s.push_str(&format!("FLAG {k} {}\n", v.iter().map(|x| format!("{:02x}", *x as u8)).collect::<String>())); }
                s.push_str(&format!("FRAC {}\n", an.gaia_frac.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",")));
                let info: Vec<String> = an.info.iter().map(|(k, v)| match v {
                    InfoVal::Bool(b) => format!("{k}=B{}", *b as i32), InfoVal::Int(i) => format!("{k}=I{i}"),
                    InfoVal::Float(x) => format!("{k}=F{:016x}", x.to_bits()),
                    InfoVal::Str(t) => format!("{k}=S{}", t.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }).collect();
                s.push_str(&format!("INFO\n{}\n", info.join("\n")));
                for w in &an.warnings { s.push_str(&format!("WARN {w}\n")); }
                for (h, d) in &an.hdus {
                    let b = lvmdap_rs::fits_table::hdu_bytes(h, d).unwrap();
                    s.push_str(&format!("HDU {}\n", b.iter().map(|x| format!("{x:02x}")).collect::<String>()));
                }
            }
        }
        print!("@@RESULT\n{s}");
        out.flush().unwrap();
    }
}
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    socket.socket.connect = _blocked
    socket.create_connection = _blocked
    socket.getaddrinfo = _blocked
    from astropy.io import fits
    from astropy.table import Table
    import lvmdap.gaia_live as gl
    tmp = Path(tempfile.mkdtemp(prefix="gaia_annot_", dir=os.environ.get("TMPDIR")))
    frames = sorted(str(p) for p in ROOT.glob("*/*/*/lvmSFrame-bin-*.fits"))
    etc = str(Path(ref) / "lvmdap/etc")
    caches = {s: tmp / f"cache_{s}" for s in ("py", "rs")}
    for d in caches.values():
        d.mkdir()
        for f in frames:
            e = fits.getheader(f)["EXPOSURE"]
            for c in CACHE.glob(f"{e:08d}_g16.0_r0.2683333333_n20000_gaiadr4_gaia.ecsv"):
                shutil.copy(c, d / c.name)
    want, stdin, names = [], [], []
    for gi, frame in enumerate(frames):
        d = tmp / f"in{gi}"; d.mkdir()
        with fits.open(frame) as h:
            slit = h["SLITMAP"].data
            sci = np.flatnonzero(np.char.strip(np.asarray(slit["targettype"], str)) == "science")
            expnum = h[0].header["EXPOSURE"]
            wave = np.asarray(h["WAVE"].data, float)
            flux = np.asarray(h["FLUX"].data[sci], float)
            ivar = np.asarray(h["IVAR"].data[sci], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                error = np.where(ivar > 0, 1 / np.sqrt(ivar), np.nan)
            bad = np.asarray(h["MASK"].data[sci]) > 0
            fid = np.asarray(slit["fiberid"][sci]).astype(np.int64)
            ra, dec = np.asarray(slit["ra"][sci], float), np.asarray(slit["dec"][sci], float)
        stellar = 0.9 * flux
        ids = np.array([f"{expnum}.{k}" for k in fid])
        pt = Table({"id": ids, "fiberid": fid, "ra": ra, "dec": dec, "unused": fid % 2 == 0})
        for name, arr in (("wave", wave), ("flux", flux), ("error", error), ("stellar", stellar), ("ra", ra), ("dec", dec)):
            (d / name).write_bytes(np.ascontiguousarray(arr, "<f8").tobytes())
        (d / "bad").write_bytes(bad.astype("u1").tobytes())
        (d / "fiberid").write_bytes(fid.astype("<i8").tobytes())
        (d / "ids").write_text("\n".join(ids.tolist()) + "\n")
        (d / "idw").write_text(str(ids.dtype.itemsize // 4))
        other = frames[(gi + 1) % 4]
        # exposures whose real cache entry is no hit (written for another query) run offline: they must not
        # need the archive
        e_, ra_, dec_, _ = gl.exposure_geometry(frame)
        hit = gl.cache_hit(caches["py"], e_, ra_, dec_, 16.0, gl.SETTINGS["gaia_radius"], 20000) is not None
        cases = [("hit", dict(), 1.0, True), ("hit_nostellar", dict(), 1e-3, False),
                 ("footprint_other", dict(gaia_footprint=other), 1.0, True),
                 ("conflict", dict(gaia_refresh=True, gaia_offline=True), 1.0, True),
                 ("offline_miss", dict(gaia_offline=True, gaia_star_gmax=17.0), 1.0, True),
                 ("nan_gmax", dict(gaia_star_gmax=float("nan")), 1.0, True),
                 ("capped", dict(gaia_star_nmax=40), 1.0, False)]
        if gi == 0:
            cases.append(("footprint_same", dict(gaia_footprint=frame), 0.5, True))
        for cname, over, scaling, use_st in cases:
            for side in ("py", "rs"):
                a = dict(gaia_star_gmax=16.0, gaia_star_nmax=20000, gaia_radius=gl.SETTINGS["gaia_radius"], gaia_refresh=False,
                         gaia_offline=False, gaia_cache_dir=str(caches[side]), gaia_tap_url=gl.ARCHIVE, gaia_timeout=300.0,
                         lvm_file=frame, gaia_footprint=None, gaia_star_seeing_arcsec=2.0, gaia_frac_dominated=0.5)
                a.update(over)
                if not hit:
                    a["gaia_offline"] = True
                if side == "py":
                    ticks = iter([100.0, 103.456789])
                    gl.perf_counter = lambda: next(ticks)
                    buf = io.StringIO()
                    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf):
                        warnings.simplefilter("always")
                        try:
                            flags, hdus, info = gl.annotate(Namespace(**a), pt, wave, flux, error, bad, scaling, "2.1.6",
                                                            stellar=stellar if use_st else None, rsp_file=RSP)
                            s = "".join(f"FLAG {k} {np.asarray(flags[k], np.int8).tobytes().hex()}\n" for k in gl.FLAGS)
                            s += "FRAC " + ",".join(f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016x}" for x in flags["gaia_frac"]) + "\n"
                            s += "INFO\n" + ser_info(info) + "\n"
                            s += "".join(f"WARN {x.message}\n" for x in w)
                            s += "".join(f"HDU {hdu_bytes(h).hex()}\n" for h in hdus)
                        except NetworkBlocked:
                            print(f"{Path(frame).stem[-8:]} {cname}: the Python reference tried to reach the network", file=sys.__stdout__)
                            sys.exit(1)
                        except Exception as e:  # noqa: BLE001
                            s = f"ERR {type(e).__name__}: {e}\n"
                    want.append((buf.getvalue() + s).replace(str(caches["py"]), "<C>"))
                    names.append(f"{Path(frame).stem[-8:]} {cname}")
                else:
                    hx = lambda t: "x" + t.encode().hex()  # noqa: E731
                    fb = lambda v: f"{struct.unpack('<Q', struct.pack('<d', float(v)))[0]:016x}"  # noqa: E731
                    stdin.append(" ".join([hx(frame), "-" if not a["gaia_footprint"] else hx(a["gaia_footprint"]), hx(a["gaia_cache_dir"]),
                                           fb(a["gaia_star_gmax"]), str(a["gaia_star_nmax"]), str(int(a["gaia_refresh"])),
                                           str(int(a["gaia_offline"])), fb(a["gaia_star_seeing_arcsec"]), fb(a["gaia_frac_dominated"]),
                                           fb(scaling), str(int(use_st)), hx(str(d)), hx(etc), hx(RSP)]))
    with native_driver(None, DRIVER) as run:
        raw = run(("\n".join(stdin) + "\n").encode()).decode()
    got = []
    for chunk in raw.split("@@CASE\n")[1:]:
        o, r = chunk.split("@@RESULT\n", 1)
        got.append((o + r).replace(str(caches["rs"]), "<C>"))
    assert len(got) == len(want), (len(got), len(want))
    bad_n = 0
    for n, g, w in zip(names, got, want):
        if g.startswith("ERR Unsupported") or "\nERR Unsupported" in g:
            bad_n += 1; print(f"{n}: refused by Rust: {g[:300]}"); continue
        if g != w:
            bad_n += 1
            gl_, wl = g.splitlines(), w.splitlines()
            i = next((i for i, (x, y) in enumerate(zip(wl, gl_)) if x != y), min(len(wl), len(gl_)))
            print(f"{n}: MISMATCH at line {i}\n  py {wl[i][:400] if i < len(wl) else None}\n  rs {gl_[i][:400] if i < len(gl_) else None}")
        else:
            st = next((x for x in w.splitlines() if x.startswith("gaia_status=")), "")
            print(f"{n}: identical (status {bytes.fromhex(st[13:]).decode() if st else '-'}, {len(w)} chars)")
    shutil.rmtree(tmp)
    print(f"gaia_live.annotate: {len(want)} cases over {len(frames)} real exposures with the real Gaia DR4 cache; "
          f"{'identical' if bad_n == 0 else 'DIFFER'}; {bad_n} mismatches")
    sys.exit(1 if bad_n else 0)


if __name__ == "__main__":
    main()
