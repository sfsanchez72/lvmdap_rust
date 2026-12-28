"""Replay of the Rust port of lvmdap.dap_tools.read_LVMSIM_PT against the pinned reference.

Inputs are FIBERID tables built from a real binned SFrame. The SLITMAP science fibres give x/y offsets in arcsec
from the frame's pointing (POSCIRA/POSCIDE), and the header carries that pointing as RA/DEC. Each case writes the
same file for Python and Rust. Variants:
- column formats E/D/J/I/B/K/L for x, y and id; float, integer and logical RA/DEC headers;
- a lower-case EXTNAME;
- ny_range slices (positive, negative, empty) and exposures 666, the frame's EXPNUM and -1;
- errors: a missing file, a missing extension, missing RA/DEC keywords and x/y/id columns, and a text x column.
Text id columns and empty tables are refused by the port (listed refusals).
Compared: id strings and the '<U' width, ra/dec bit patterns and dtypes, mask, fiberid values and dtype, the
exposure column and dtype, and the exception class.

usage: python3 check_read_lvmsim_pt.py REF BINNED_SFRAME.fits
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference  # noqa: E402

DRIVER = r'''
use std::io::BufRead;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let ny = if a[2] == "-" { None } else { Some((a[2].parse().unwrap(), a[3].parse().unwrap())) };
        match lvmdap_rs::lvmsim_pt::read_lvmsim_pt(std::path::Path::new(a[0]), a[1].parse().unwrap(), ny) {
            Ok(r) => {
                let t = &r.table;
                let hx = |v: &[f64], f32: bool| v.iter().map(|x| if f32 { format!("{:08x}", (*x as f32).to_bits()) } else { format!("{:016x}", x.to_bits()) }).collect::<Vec<_>>().join(",");
                println!("OK\t{}\t<U{}\t{}\tfloat64\t{}\t{}\t{}\t{}\t{}\t{}\tint64",
                    t.id.join(","), t.id_width, hx(&t.ra, false), hx(&t.dec, r.dec_f32), if r.dec_f32 { "float32" } else { "float64" },
                    t.mask.iter().map(|m| if *m { "1" } else { "0" }).collect::<String>(),
                    t.fiberid.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","), r.fiberid_dtype,
                    t.exposure.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            }
            Err(e) => println!("ERR\t{}", e.split(':').next().unwrap()),
        }
    }
}
'''


def summarise(tab):
    def hx(col):
        a = np.asarray(col)
        return ",".join(f"{v:08x}" if a.dtype == np.float32 else f"{v:016x}"
                        for v in a.view(np.uint32 if a.dtype == np.float32 else np.uint64))
    return "\t".join(["OK", ",".join(tab["id"]), str(tab["id"].dtype).replace("<", "<"), hx(tab["ra"]), str(tab["ra"].dtype),
                      hx(tab["dec"]), str(tab["dec"].dtype), "".join("1" if m else "0" for m in tab["mask"]),
                      ",".join(str(int(x)) for x in tab["fiberid"]), str(tab["fiberid"].dtype),
                      ",".join(str(int(x)) for x in tab["exposure"]), str(tab["exposure"].dtype)])


def main():
    ref, frame = sys.argv[1], sys.argv[2]
    ns = reference(ref, "lvmdap/dap_tools.py", {"read_LVMSIM_PT"}, {"np": np, "fits": fits, "Table": Table})
    with fits.open(frame) as h:
        hdr0 = h[0].header
        ra0, dec0 = float(hdr0["POSCIRA"]), float(hdr0["POSCIDE"])
        expnum = int(hdr0["EXPOSURE"])
        sm = Table(h["SLITMAP"].data)
    sci = np.asarray(sm["targettype"]) == "science"
    ra, dec = np.asarray(sm["ra"], float)[sci], np.asarray(sm["dec"], float)[sci]
    x_as = (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
    y_as = (dec0 - dec) * 3600.0
    fid = np.asarray(sm["fiberid"])[sci].astype(np.int64)
    n = len(fid)
    print(f"frame {Path(frame).name}: {n} science fibres, RA {ra0} DEC {dec0}, EXPNUM {expnum}")

    def cols(xf="E", yf="E", idf="K", xdata=None):
        conv = {"E": np.float32, "D": np.float64, "J": np.int32, "I": np.int16, "B": np.uint8, "K": np.int64, "L": bool}
        xv = x_as if xdata is None else xdata
        return [fits.Column("x", format=xf, array=(np.round(xv) if xf in "JIBK" else xv).astype(conv[xf]) if xf != "L" else (xv > 0)),
                fits.Column("y", format=yf, array=(np.round(y_as) if yf in "JIBK" else y_as).astype(conv[yf]) if yf != "L" else (y_as > 0)),
                fits.Column("id", format=idf, array=fid.astype(conv[idf]))]

    with tempfile.TemporaryDirectory() as tmp:
        def make(name, columns, extname="FIBERID", hdr=None, drop=()):
            p = Path(tmp) / f"{name}.fits"
            h0 = fits.Header()
            h0["RA"], h0["DEC"] = ra0, dec0
            for k, v in (hdr or {}).items():
                h0[k] = v
            for k in drop:
                del h0[k]
            hdus = [fits.PrimaryHDU(header=h0)]
            if columns is not None:
                hdus.append(fits.BinTableHDU.from_columns(columns, name=extname))
            fits.HDUList(hdus).writeto(p)
            return str(p)

        files = {
            "E_E_K": make("E_E_K", cols()), "D_D_J": make("D_D_J", cols("D", "D", "J")),
            "E_D_I": make("E_D_I", cols("E", "D", "I")), "J_E_B": make("J_E_B", cols("J", "E", "B")),
            "K_J_K": make("K_J_K", cols("K", "J", "K")), "L_L_K": make("L_L_K", cols("L", "L", "K")),
            "D_E_K": make("D_E_K", cols("D", "E", "K")),
            "intdec": make("intdec", cols(), hdr={"RA": int(round(ra0)), "DEC": int(round(dec0))}),
            "booldec": make("booldec", cols(), hdr={"DEC": True}),
            "lower": make("lower", cols(), extname="fiberid"),
            "noext": make("noext", None), "nora": make("nora", cols(), drop=("RA",)),
            "nodec": make("nodec", cols(), drop=("DEC",)),
            "nox": make("nox", cols()[1:]), "noy": make("noy", [cols()[0], cols()[2]]), "noid": make("noid", cols()[:2]),
            "textx": make("textx", [fits.Column("x", format="8A", array=np.array(["a"] * n)), *cols()[1:]]),
            "textid": make("textid", [*cols()[:2], fits.Column("id", format="8A", array=np.array([str(i) for i in fid]))]),
            "empty": make("empty", [fits.Column(c, format="E", array=np.zeros(0, np.float32)) for c in "xy"] +
                          [fits.Column("id", format="K", array=np.zeros(0, np.int64))]),
            "missing": str(Path(tmp) / "missing.fits"),
        }
        refusals = {"textid", "empty"}
        cases = []
        for name in files:
            cases.append((name, 666, None))
        for ny in ((0, 10), (-5, 200), (50, 10), (3, -3), (-200, 7)):
            cases.append(("E_E_K", 666, ny))
            cases.append(("D_D_J", expnum, ny))
        cases += [("E_E_K", expnum, None), ("E_E_K", -1, None), ("J_E_B", 123456789, (0, 5))]
        want = []
        for name, expo, ny in cases:
            try:
                want.append(summarise(ns["read_LVMSIM_PT"](files[name], None, ny_range=list(ny) if ny else None, exposure=expo)))
            except Exception as e:  # noqa: BLE001
                want.append(f"ERR\t{type(e).__name__}")
        lines = [f"{files[nm]}\t{ex}\t{'-' if ny is None else ny[0]}\t{'-' if ny is None else ny[1]}" for nm, ex, ny in cases]
        with native_driver(None, DRIVER) as run:
            got = run(("\n".join(lines) + "\n").encode()).decode().split("\n")[:-1]
    bad = refused = 0
    for (name, expo, ny), w, g in zip(cases, want, got):
        if g != w and name in refusals and g == "ERR\tUnsupported":
            refused += 1
            print(f"  {name} exp={expo} ny={ny}: listed refusal (Python: {w.split(chr(9))[0]} {w.split(chr(9))[-1] if w.startswith('ERR') else ''})")
            continue
        ok = g == w
        bad += not ok
        f = w.split("\t")
        desc = f[1] if f[0] == "ERR" else f"{len(f[1].split(','))} rows ra {f[4]} dec {f[6]} fiberid {f[9]}"
        print(f"  {name} exp={expo} ny={ny}: {'ok' if ok else 'MISMATCH'} {desc}")
        if not ok:
            print("    py", w[:300], "\n    rs", g[:300])
    print(f"read_LVMSIM_PT: {len(cases)} cases on {n} real fibre offsets; ids, dtypes and ra/dec bit patterns identical "
          f"except {refused} listed refusals; mismatches {bad}")
    sys.exit(1 if bad or len(got) != len(cases) else 0)


if __name__ == "__main__":
    main()
