"""Replay of the Rust port of lvmdap.cube_io.load_3dcubegen_cube against the pinned reference.

Inputs: LVMCUBE cubes reconstructed by the pinned `lvm-dap-3dcube-gen` (cube_gen.main) from the binned SFrames, plus
wavelength-cropped variants written to a scratch directory. Variants cover ROIs, cube_input_scale, cube_lsf_sigma,
injected NaN/IVAR<=0/MASK samples (spaxels dropped from the footprint), CD3_3 instead of CDELT3, EXPNUM/EXPOSURE,
missing CRVAL1/CRVAL2 (median default), and the error paths (ROI, scale, sigma, CRVAL3, CDELT3, BUNIT, WAVE mismatch,
nonlinear WAVE, IVAR/LSF shape, SLITMAP coordinates and duplicates, SPECSYS, empty footprint). Listed refusals:
none (any Unsupported fails the replay). CUNIT3/BUNIT spellings: Angstrom, nm, um, mm, the WCSLIB
errors for AA/micron/Hz on a WAVE axis, unchecked AA/Hz without CTYPE3.
Plain (non-LVMCUBE) cubes `plainw_*`: FLUX with its 3-axis header as the primary HDU and 1/sqrt(IVAR) as HDU 1, in 12
celestial WCS forms (TAN, CD and PC rotations, CROTA2, SIN, ZEA with LONPOLE, CAR, AIT, GLON/GLAT, DEC on axis 1,
SIN beyond the sphere, a PC term coupling RA to the spectral axis). Their PT ra/dec come from
`wcs.celestial.all_pix2world`, which the port evaluates with fits-well (owner decision of 24 Dec 2026): compared
within 1e-8 arcsec (NaN where Python gives NaN); every other output bit for bit.

Compared bit for bit: wave, rss_flux, rss_error (float64), lsf (float32), input_mask (uint8), every PT column (name,
order, dtype, values), rss_header and primary header card images (Header.tostring), the printed lines, and the
exception class and message.

usage: python3 check_load_3dcubegen_cube.py REF BIN_ROOT
"""
import contextlib
import glob
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

TOL_ARCSEC = 1e-8
WCS_MAX = [0.0]

DRIVER = r'''
use std::io::{BufRead, Write};
use lvmdap_rs::cube_load::{load_3dcubegen_cube, CubeOptions, PtCol};
fn opt_f(s: &str) -> Option<f64> { if s == "-" { None } else { Some(s.parse().unwrap()) } }
fn opt_r(s: &str) -> Option<Vec<i64>> { if s == "-" { None } else { Some(s.split(',').map(|x| x.parse().unwrap()).collect()) } }
fn dump<T: Copy>(path: &str, v: &[T]) {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    std::fs::write(path, b).unwrap();
}
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let mut o = CubeOptions::defaults();
        o.cube_input_scale = opt_f(a[2]); o.cube_lsf_sigma = opt_f(a[3]); o.cube_x_range = opt_r(a[4]); o.cube_y_range = opt_r(a[5]);
        o.create_cube_mask = a[6] == "1";
        let out = a[1];
        match load_3dcubegen_cube(std::path::Path::new(a[0]), &o) {
            Ok(r) => {
                dump(&format!("{out}.wave"), &r.wave); dump(&format!("{out}.flux"), &r.rss_flux);
                dump(&format!("{out}.err"), &r.rss_error); dump(&format!("{out}.lsf"), &r.lsf); dump(&format!("{out}.mask"), &r.input_mask);
                let mut cols = Vec::new();
                for (n, c) in &r.pt {
                    let (dt, p) = (match c { PtCol::I64(_) => "int64", PtCol::I32(_) => "int32", PtCol::F64(_) => "float64", PtCol::Bool(_) => "bool" },
                                   format!("{out}.pt.{n}"));
                    match c { PtCol::I64(v) => dump(&p, v), PtCol::I32(v) => dump(&p, v), PtCol::F64(v) => dump(&p, v),
                              PtCol::Bool(v) => dump(&p, &v.iter().map(|&b| b as u8).collect::<Vec<_>>()) }
                    cols.push(format!("{n}:{dt}"));
                }
                std::fs::write(format!("{out}.rh"), r.rss_header.tostring().unwrap()).unwrap();
                std::fs::write(format!("{out}.ph"), r.primary.tostring().unwrap()).unwrap();
                std::fs::write(format!("{out}.log"), r.log.join("\n")).unwrap();
                println!("OK\t{}", cols.join(","));
            }
            Err(e) => println!("ERR\t{}", e.replace('\n', " ")),
        }
        std::io::stdout().flush().unwrap();
    }
}
'''


def make_cube(ref, frame, out):
    sys.path.insert(0, str(ref))
    from lvmdap._cmdline.cube_gen import main
    with contextlib.redirect_stdout(io.StringIO()):
        main([str(frame), "--output", str(out)])


def crop(src, dst, nwave, edit=None):
    with fits.open(src) as h:
        hdus = [fits.PrimaryHDU(header=h[0].header.copy())]
        for x in h[1:]:
            if x.name == "SLITMAP":
                hdus.append(fits.BinTableHDU(Table(x.data), header=x.header.copy(), name="SLITMAP"))
            elif x.data is not None and x.data.ndim == 3:
                hdus.append(fits.ImageHDU(np.array(x.data[:nwave]), header=x.header.copy(), name=x.name))
            elif x.name == "WAVE":
                hdus.append(fits.ImageHDU(np.array(x.data[:nwave]), header=x.header.copy(), name="WAVE"))
            else:
                hdus.append(x.copy())
    hl = fits.HDUList(hdus)
    if edit:
        edit(hl)
    hl.writeto(dst, overwrite=True)


def plain(src, dst, edit=None):
    """A plain cube: FLUX (with its WCS header) as the primary HDU, the 1-sigma error 1/sqrt(IVAR) as HDU 1."""
    with fits.open(src) as h:
        hdr = h["FLUX"].header.copy()
        for k in ("XTENSION", "PCOUNT", "GCOUNT", "EXTNAME"):
            hdr.remove(k, ignore_missing=True)
        flux = np.array(h["FLUX"].data)
        iv = np.array(h["IVAR"].data, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.where(iv > 0, 1.0 / np.sqrt(iv), np.nan).astype(np.float32)
    hl = fits.HDUList([fits.PrimaryHDU(flux, header=hdr), fits.ImageHDU(err, name="ERROR")])
    if edit:
        edit(hl[0].header)
    hl.writeto(dst, overwrite=True)


def plain_edits():
    c, t = 0.013174991881493, np.radians(30.0)
    def rot_cd(h):
        cd1, cd2 = h["CDELT1"], h["CDELT2"]
        h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = cd1 * np.cos(t), -cd2 * np.sin(t), cd1 * np.sin(t), cd2 * np.cos(t)
        del h["CDELT1"], h["CDELT2"]
    def rot_pc(h):
        h["PC1_1"], h["PC1_2"], h["PC2_1"], h["PC2_2"] = np.cos(t), -np.sin(t), np.sin(t), np.cos(t)
    def proj(p, **kw):
        def e(h):
            h["CTYPE1"], h["CTYPE2"] = f"RA---{p}", f"DEC--{p}"
            for k, v in kw.items():
                h[k] = v
        return e
    def gal(h):
        h["CTYPE1"], h["CTYPE2"], h["CRVAL1"], h["CRVAL2"] = "GLON-TAN", "GLAT-TAN", 210.3, -1.2
        h.remove("RADESYS", ignore_missing=True)
    def swap(h):
        h["CTYPE1"], h["CTYPE2"] = "DEC--TAN", "RA---TAN"
        h["CRVAL1"], h["CRVAL2"] = h["CRVAL2"], h["CRVAL1"]
    return dict(tan=None, cd=rot_cd, pc=rot_pc, crota=lambda h: h.__setitem__("CROTA2", 25.0), sin=proj("SIN"),
                zea=proj("ZEA", LONPOLE=170.0), car=proj("CAR"), ait=proj("AIT"), gal=gal, swap=swap,
                bigsin=proj("SIN", CDELT1=-3.0, CDELT2=3.0), couple=lambda h: h.__setitem__("PC1_3", 0.1),
                nm=lambda h: (h.__setitem__("CUNIT3", "nm"), h.__setitem__("CRVAL3", h["CRVAL3"] / 10),
                              h.__setitem__("CDELT3", h["CDELT3"] / 10)),
                mm_noctype=lambda h: (h.remove("CTYPE3"), h.__setitem__("CUNIT3", "mm"), h.__setitem__("CRVAL3", h["CRVAL3"] / 1e7),
                                      h.__setitem__("CDELT3", h["CDELT3"] / 1e7)))


def reference(ref, path, scale, sigma, xr, yr, mask):
    sys.path.insert(0, str(ref))
    from lvmdap.cube_io import load_3dcubegen_cube
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            r = load_3dcubegen_cube(path, cube_input_scale=scale, cube_lsf_sigma=sigma, cube_x_range=xr, cube_y_range=yr,
                                    create_cube_mask=mask)
    except Exception as exc:  # noqa: BLE001
        return "ERR", f"{type(exc).__name__}: {exc}", buf.getvalue()
    return "OK", r, buf.getvalue()


def main():
    ref, root = Path(sys.argv[1]), Path(sys.argv[2])
    frames = sorted(glob.glob(str(root / "*/*/*/lvmSFrame-bin-*.fits")))
    want = [f for f in frames if any(n in Path(f).name for n in ("3489", "6109"))]
    if len(want) < 2:
        raise SystemExit(f"FAIL: binned SFrames 3489 and 6109 not found under {root}")
    stats = dict(identical=0, refused=0, values=0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cases = []
        for f in want:
            n = "3489" if "3489" in Path(f).name else "6109"
            full = tmp / f"cube_{n}.fits"
            make_cube(ref, f, full)
            cases.append((full, None, None, None, None, True))
            small = tmp / f"small_{n}.fits"
            crop(full, small, 400)
            cases += [(small, None, None, None, None, True), (small, None, None, [3, 20], [5, 30], True), (small, 1.0, None, None, None, True),
                      (small, 2.5, 1.2, [0, 39], [0, 41], False), (small, None, None, [0, 0], None, True), (small, None, None, [-1, 3], None, True),
                      (small, None, None, None, [2, 99], True), (small, None, None, [4], None, True), (small, -1.0, None, None, None, True),
                      (small, float("nan"), None, None, None, True), (small, None, -1.0, None, None, True), (small, None, 0.0, None, None, True)]
            rng = np.random.default_rng(int(n))

            def inject(hl):
                f_, iv, mk = hl["FLUX"].data, hl["IVAR"].data, hl["MASK"].data
                sel = rng.random(f_.shape) < 0.02
                f_[sel] = np.nan
                iv[rng.random(iv.shape) < 0.02] = 0.0
                iv[rng.random(iv.shape) < 0.01] = -1.0
                mk[rng.random(mk.shape) < 0.03] = 1
                mk[:, 7, :] = 1        # a fully masked spaxel row leaves the footprint
                f_[:, :, 11] = np.inf
            def edits():
                def hdr(ext, **kw):
                    def e(hl):
                        for k, v in kw.items():
                            if v is None:
                                del hl[ext].header[k]
                            else:
                                hl[ext].header[k] = v
                    return e
                def cd(hl):
                    hl["FLUX"].header["CD3_3"] = hl["FLUX"].header["CDELT3"]
                    del hl["FLUX"].header["CDELT3"]
                def nodelt(hl):
                    del hl["FLUX"].header["CDELT3"]
                def wave_off(hl):
                    hl["WAVE"].data = hl["WAVE"].data + 2e-5
                def wave_small(hl):
                    hl["WAVE"].data = hl["WAVE"].data + 9e-6
                def nonlinear(hl):
                    w = hl["WAVE"].data.copy(); hl["FLUX"].header["CDELT3"] = 0.5
                    hl["WAVE"].data = w
                    hl["FLUX"].header["CRVAL3"] = float(w[0])
                def ivar_shape(hl):
                    hl["IVAR"].data = hl["IVAR"].data[:, :, :-1].copy()
                def lsf_shape(hl):
                    hl["LSF"].data = hl["LSF"].data[:-1].copy()
                def slit_dup(hl):
                    t = Table(hl["SLITMAP"].data); t["xpix"][1] = t["xpix"][0]; t["ypix"][1] = t["ypix"][0]
                    hl["SLITMAP"] = fits.BinTableHDU(t, name="SLITMAP")
                def slit_out(hl):
                    t = Table(hl["SLITMAP"].data); t["xpix"][3] = 39
                    hl["SLITMAP"] = fits.BinTableHDU(t, name="SLITMAP")
                def slit_perm(hl):
                    t = Table(hl["SLITMAP"].data)[::-1]
                    hl["SLITMAP"] = fits.BinTableHDU(t, name="SLITMAP")
                def all_bad(hl):
                    hl["MASK"].data[:] = 1
                def noivar(hl):
                    del hl["IVAR"]
                return dict(inject=inject, cd=cd, nodelt=nodelt, nocrval3=hdr("FLUX", CRVAL3=None), bunit_bad=hdr("FLUX", BUNIT="counts"),
                            bunit_1e16=hdr("FLUX", BUNIT="10^-16 erg/s/cm2/A"), cunit_nm=hdr("FLUX", CUNIT3="nm"),
                            cunit_aa=hdr("FLUX", CUNIT3="AA"), cunit_empty=hdr("FLUX", CUNIT3=""),
                            cunit_micron=hdr("FLUX", CUNIT3="micron"), cunit_hz=hdr("FLUX", CUNIT3="Hz"),
                            cunit_nm_ok=lambda hl: (hdr("FLUX", CUNIT3="nm", CRVAL3=hl["FLUX"].header["CRVAL3"] / 10,
                                                        CDELT3=hl["FLUX"].header["CDELT3"] / 10)(hl)),
                            cunit_um_wave=lambda hl: (hdr("FLUX", CUNIT3="um", CRVAL3=hl["FLUX"].header["CRVAL3"] / 1e4,
                                                          CDELT3=hl["FLUX"].header["CDELT3"] / 1e4)(hl),
                                                      hdr("WAVE", BUNIT=None)(hl),
                                                      hl["WAVE"].__setattr__("data", hl["WAVE"].data / 1e4)),
                            wave_bunit_nm=lambda hl: (hdr("WAVE", BUNIT="nm")(hl), hl["WAVE"].__setattr__("data", hl["WAVE"].data / 10)),
                            noctype3_aa=lambda hl: (hdr("FLUX", CTYPE3=None, CUNIT3="AA")(hl)),
                            noctype3_hz=lambda hl: (hdr("FLUX", CTYPE3=None, CUNIT3="Hz")(hl)), wave_off=wave_off, wave_small=wave_small,
                            nonlinear=nonlinear, ivar_shape=ivar_shape, lsf_shape=lsf_shape, slit_dup=slit_dup, slit_out=slit_out,
                            slit_perm=slit_perm, all_bad=all_bad, noivar=noivar, nospecsys=hdr("FLUX", SPECSYS=None),
                            nocrval12=lambda hl: (hdr("FLUX", CRVAL1=None)(hl), hdr("FLUX", CRVAL2=None)(hl)),
                            expnum=hdr("PRIMARY", EXPNUM=777), noexp=hdr("PRIMARY", EXPOSURE=None),
                            expfloat=hdr("PRIMARY", EXPOSURE=12.9), crval3_int=hdr("FLUX", CRVAL3=3600, CRPIX3=1),
                            crpix_frac=lambda hl: (hdr("FLUX", CRPIX3=1.5)(hl), hl["WAVE"].data.__iadd__(-0.25)),
                            cubemode=hdr("PRIMARY", CUBEMODE=False), plain=hdr("PRIMARY", LVMCUBE=False),
                            lvmcube_str=hdr("PRIMARY", LVMCUBE="F"))
            for name, e in plain_edits().items():
                p = tmp / f"plainw_{name}_{n}.fits"
                plain(small, p, e)
                cases += [(p, None, None, None, None, True), (p, None, None, None, None, False)]
                if name in ("tan", "cd"):
                    cases.append((p, 2.0, 1.1, [3, 20], [5, 30], False))
            for name, e in edits().items():
                p = tmp / f"{name}_{n}.fits"
                crop(full, p, 300, e)
                cases.append((p, None, None, None, None, True))
                if name == "inject":
                    cases.append((p, None, None, [1, 30], [2, 38], True))
            # run this frame's cases now, then delete the full cube to bound disk use
            stats = run(ref, cases, tmp, stats)
            full.unlink()
            cases = []
    print(f"load_3dcubegen_cube: {stats['identical']} identical, {stats['refused']} listed refusals, {stats['values']} values compared; "
          f"plain-cube ra/dec (fits-well) max difference {WCS_MAX[0]:.3e} arcsec (tolerance {TOL_ARCSEC})")
    if stats["identical"] + stats["refused"] == 0 or stats["values"] == 0:
        raise SystemExit("FAIL: empty replay")


def run(ref, cases, tmp, stats):
    lines = []
    for i, (p, s, sg, xr, yr, m) in enumerate(cases):
        f = lambda v: "-" if v is None else repr(float(v))
        r = lambda v: "-" if v is None else ",".join(map(str, v))
        lines.append("\t".join([str(p), str(tmp / f"out{i}"), f(s), f(sg), r(xr), r(yr), "1" if m else "0"]))
    with native_driver(None, DRIVER, features="openblas64 qhull tap wcs") as drv:
        outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
    assert len(outs) == len(cases)
    for i, (case, line) in enumerate(zip(cases, outs)):
        p, s, sg, xr, yr, m = case
        label = f"{p.name} scale={s} sigma={sg} x={xr} y={yr} mask={m}"
        kind, res, printed = reference(ref, p, s, sg, xr, yr, m)
        tag, _, rest = line.partition("\t")
        if tag == "ERR" and rest.startswith("Unsupported"):
            listed = False
            if not listed:
                raise SystemExit(f"FAIL {label}: unlisted refusal {rest}")
            stats["refused"] += 1
            print(f"refused  {label}: {rest}  (Python: {kind})")
            continue
        if kind == "ERR":
            res = res.replace("\n", " ")
            if tag != "ERR" or rest != res:
                raise SystemExit(f"FAIL {label}: Python {res!r}, Rust {line!r}")
            stats["identical"] += 1
            print(f"same-err {label}: {res}")
            continue
        if tag != "OK":
            raise SystemExit(f"FAIL {label}: Python OK, Rust {rest}")
        wave, flux, err, rh, ph, lsf, pt, mask = res
        o = tmp / f"out{i}"
        def same(arr, path, dt):
            a = np.ascontiguousarray(np.asarray(arr))
            # byte order is representation only (FITS columns keep '>'); kind and size must match
            if a.dtype.newbyteorder("=") != np.dtype(dt):
                raise SystemExit(f"FAIL {label}: {path} dtype {a.dtype} vs {dt}")
            b = np.fromfile(path, dtype=a.dtype.newbyteorder("<"))
            if b.size != a.size or a.astype(a.dtype.newbyteorder("<")).tobytes() != b.tobytes():
                raise SystemExit(f"FAIL {label}: {path} differs")
            stats["values"] += a.size
        same(wave, f"{o}.wave", "float64"); same(flux, f"{o}.flux", "float64"); same(err, f"{o}.err", "float64")
        same(lsf, f"{o}.lsf", "float32"); same(mask, f"{o}.mask", "uint8")
        cols = rest.split(",")
        if [c.split(":")[0] for c in cols] != pt.colnames:
            raise SystemExit(f"FAIL {label}: PT columns {pt.colnames} vs {cols}")
        for c in cols:
            name, dt = c.split(":")
            if p.name.startswith("plainw_") and name in ("ra", "dec"):
                a = np.asarray(pt[name], dtype=float)
                b = np.fromfile(f"{o}.pt.{name}", dtype="<f8")
                if b.size != a.size or not np.array_equal(np.isnan(a), np.isnan(b)):
                    raise SystemExit(f"FAIL {label}: PT {name} size or NaN pattern differs")
                d = np.abs(a - b)[~np.isnan(a)] * 3600.0
                m = float(d.max()) if d.size else 0.0
                WCS_MAX[0] = max(WCS_MAX[0], m)
                if m > TOL_ARCSEC:
                    raise SystemExit(f"FAIL {label}: PT {name} differs by {m:.3e} arcsec")
                stats["values"] += a.size
                continue
            same(np.asarray(pt[name]).astype(np.uint8) if dt == "bool" else np.asarray(pt[name]), f"{o}.pt.{name}",
                 "uint8" if dt == "bool" else dt)
            if dt != "bool" and np.asarray(pt[name]).dtype.newbyteorder("=") != np.dtype(dt):
                raise SystemExit(f"FAIL {label}: PT {name} dtype")
            if dt == "bool" and np.asarray(pt[name]).dtype != bool:
                raise SystemExit(f"FAIL {label}: PT {name} dtype")
        for h, suf in ((rh, "rh"), (ph, "ph")):
            if h.tostring() != Path(f"{o}.{suf}").read_text():
                raise SystemExit(f"FAIL {label}: header {suf} differs")
        if printed.rstrip("\n") != Path(f"{o}.log").read_text():
            raise SystemExit(f"FAIL {label}: printed lines differ\n{printed!r}\n{Path(f'{o}.log').read_text()!r}")
        stats["identical"] += 1
        print(f"same     {label}: {len(pt)} spaxels")
        for q in Path(tmp).glob(f"out{i}.*"):
            q.unlink()
    return stats


if __name__ == "__main__":
    main()
