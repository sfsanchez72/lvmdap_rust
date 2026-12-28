"""Replay of Claude's port of cube_gen.read_frame (src/cube_frame.rs) on the four binned SFrames and on cropped
(600-column) real copies, each altered to reach one check:
- missing HDU, unequal image shapes, SLITMAP row mismatch, no usable fibres;
- WAVE length and value, CRVAL1 only in the primary header, CRVAL1 absent, decreasing grid;
- CTYPE1 AWAV/FREQ, SPECSYS HELIOCEN, correction under HELIORV_SCI / HVCOR / as text / absent / non-finite /
  below -c;
- BUNIT absent;
- negative and >= 360 RA values (the Longitude wrap);
- refused units (CUNIT1 nm, another BUNIT).
Compared: the Frame fields (rows, RA/Dec bits, wave bits, shift bits, str(flux_unit), wave_type, header keywords)
or the exception text (Unsupported = documented refusal).
"""
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference

DRIVER = r"""
use std::io::{Read, Write};
fn hx(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut out = std::io::stdout().lock();
    for p in s.lines() {
        match lvmdap_rs::cube_frame::read_frame(std::path::Path::new(p)) {
            Ok(f) => {
                let rows: Vec<String> = f.rows.iter().map(|r| r.to_string()).collect();
                // astropy folds CONTINUE cards into the preceding long string card; pyfits keeps them as cards
                let mut keys: Vec<String> = Vec::new();
                let mut long = false;
                for c in &f.header.cards {
                    let s = match &c.value { lvmdap_rs::pyfits::Value::Str(s) => Some(s.trim_end().to_string()), _ => None };
                    if c.keyword == "CONTINUE" && long { long = c.image().map_or(false, |v| v.contains("&'")); continue; }
                    long = s.map_or(false, |v| v.ends_with('&'));
                    keys.push(c.keyword.clone());
                }
                writeln!(out, "OK\t{}\t{}\t{}\t{}\t{:016x}\t{}\t{}\t{}", rows.join(","), hx(&f.ra), hx(&f.dec), hx(&f.wave),
                         f.shift.to_bits(), f.flux_unit, f.wave_type, keys.join("|")).unwrap();
            }
            Err(e) => writeln!(out, "ERR {}", e.replace('\n', " ")).unwrap(),
        }
    }
}
"""


def hx(a):
    return ",".join(f"{b:016x}" for b in np.asarray(a, "<f8").view("<u8"))


def py_result(g, path):
    try:
        f = g["read_frame"](Path(path))
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}: {e}".replace("\n", " ")
    keys = [k if k else "" for k in f.header.keys()]
    return "\t".join(["OK", ",".join(map(str, f.rows)), hx(f.positions.ra.deg), hx(f.positions.dec.deg), hx(f.wave),
                      f"{np.float64(f.shift).view(np.uint64):016x}", str(f.flux_unit), f.wave_type, "|".join(keys)])


def variants(src, tmp):
    out = []
    with fits.open(src) as h:
        base = fits.HDUList([hdu.copy() for hdu in h])
    for hdu in base[1:]:
        if hdu.name in ("FLUX", "IVAR", "MASK", "LSF", "SKY"):
            hdu.data = hdu.data[:, :600]
        if hdu.name == "WAVE":
            hdu.data = hdu.data[:600]
    def save(name, edit):
        hl = fits.HDUList([hdu.copy() for hdu in base])
        edit(hl)
        p = tmp / f"{src.stem}-{name}.fits"
        hl.writeto(p, overwrite=True)
        out.append(p)
    def setp(**kv):
        return lambda hl: [hl[0].header.__setitem__(k, v) for k, v in kv.items()]
    def setf(**kv):
        return lambda hl: [hl["FLUX"].header.__setitem__(k, v) for k, v in kv.items()]
    def delf(*ks):
        return lambda hl: [hl["FLUX"].header.remove(k, ignore_missing=True) for k in ks]
    def delp(*ks):
        return lambda hl: [hl[0].header.remove(k, ignore_missing=True) for k in ks]
    save("crop", lambda hl: None)
    save("nosky", lambda hl: hl.pop(hl.index_of("SKY")))
    save("lsfshape", lambda hl: setattr(hl["LSF"], "data", hl["LSF"].data[:, :599]))
    save("slitrows", lambda hl: hl.__setitem__(hl.index_of("SLITMAP"), fits.BinTableHDU(hl["SLITMAP"].data[:-1], name="SLITMAP")))
    def nofib(hl):
        d = hl["SLITMAP"].data; d["fibstatus"][:] = 1
    save("nofibers", nofib)
    def ra_wrap(hl, delta):
        d = hl["SLITMAP"].data; d["ra"][: len(d) // 2] = d["ra"][: len(d) // 2] + delta
    save("raneg", lambda hl: ra_wrap(hl, -400.0))
    save("ra360", lambda hl: ra_wrap(hl, 360.0))
    save("wavelen", lambda hl: setattr(hl["WAVE"], "data", hl["WAVE"].data[:599]))
    def wavepert(hl):
        w = np.array(hl["WAVE"].data); w[10] = np.nextafter(np.nextafter(w[10], np.float32(1e9)), np.float32(1e9)); hl["WAVE"].data = w
    save("wavepert", wavepert)
    def wave64(hl):
        hl["WAVE"].data = (3600.0 + 0.5 * np.arange(600)).astype(">f8")
    save("wave64", wave64)
    def crval_primary(hl):
        for k in ("CRVAL1", "CDELT1", "CRPIX1", "CUNIT1"):
            if k in hl["FLUX"].header:
                hl[0].header[k] = hl["FLUX"].header[k]; del hl["FLUX"].header[k]
    save("crvalprimary", crval_primary)
    save("nocrval", delf("CRVAL1"))
    save("cdeltneg", setf(CDELT1=-0.5))
    save("awav", setf(CTYPE1=" awav "))
    save("freq", setf(CTYPE1="FREQ"))
    save("heliocen", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setf(SPECSYS="heliocen")(hl)))
    save("heliorv", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setp(HELIORV_SCI=-12.25)(hl)))
    save("hvcor", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setp(HVCOR=3)(hl)))
    save("hvtext", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setp(HVCOR=" 4.5 ")(hl)))
    save("hvbad", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setp(HVCOR="fast")(hl)))
    save("nohelio", delp("WAVE HELIORV_SCI"))
    save("hvneg", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setp(HVCOR=-400000.0)(hl)))
    save("nobunit", delf("BUNIT"))
    save("cunitnm", setf(CUNIT1="nm"))
    save("bunitjy", setf(BUNIT="Jy"))
    save("primspecsys", lambda hl: (delp("WAVE HELIORV_SCI")(hl), setp(SPECSYS="HELIOCEN")(hl)))
    return out


def main():
    ref, root = sys.argv[1], sys.argv[2]
    g = {"np": np, "u": u, "SkyCoord": SkyCoord, "fits": fits, "Path": Path, "dataclass": dataclass,
         "SPECTRAL_IMAGES": ("FLUX", "IVAR", "MASK", "LSF", "SKY"), "C_KMS": 299792.458}
    reference(ref, "lvmdap/_cmdline/cube_gen.py", {"Frame", "read_frame"}, g)
    srcs = sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits"))
    tmp = Path(tempfile.mkdtemp(prefix="readframe-"))
    paths = list(srcs)
    for k, s in enumerate(srcs):
        paths += variants(s, tmp) if k < 2 else variants(s, tmp)[:3]
    paths.append(tmp / "missing.fits")
    exp = [py_result(g, p) for p in paths]
    with native_driver(None, DRIVER) as run:
        got = run("\n".join(map(str, paths)).encode()).decode().splitlines()
    assert len(got) == len(paths)
    bad = refused = 0
    for p, e, r in zip(paths, exp, got):
        tag = Path(p).stem.split("-")[-1]
        if r.startswith("ERR Unsupported"):
            refused += 1
            print(f"{tag}: refused ({r[4:90]}); Python: {e[:90]}")
            continue
        same = e == r
        bad += not same
        print(f"{tag}: {'same' if same else 'MISMATCH'} {e[:100] if e.startswith('ERR') else 'Frame'}")
        if not same:
            for a, b in zip(e.split("\t"), r.split("\t")):
                if a != b:
                    if "|" in a:
                        pa, pb = a.split("|"), b.split("|")
                        i = next((i for i, (x, y) in enumerate(zip(pa, pb)) if x != y), min(len(pa), len(pb)))
                        print(f"    header keys differ at {i}: Python {pa[i-1:i+3]} ({len(pa)}) Rust {pb[i-1:i+3]} ({len(pb)})")
                    else:
                        print(f"    Python {a[:160]!r}\n    Rust   {b[:160]!r}")
    print(f"cube_gen.read_frame: {len(paths)} files, {len(paths) - bad - refused} identical, {refused} documented refusals; mismatches {bad}")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
