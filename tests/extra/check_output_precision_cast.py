"""Replay of Claude's port of output_precision.cast_output_table and write_dap_tables (written bytes).

The input file is made from real LVM SFrame values. It holds:
- a primary HDU and an image;
- tables with float64 scalar and vector columns (TDIM), some named so keep_double protects them (ra, dec, wl,
  mjd, redshift, _z), and float32, int (TNULL), bool and text columns;
- NaN, +/-inf and values beyond float32 range;
- a table without float64 columns, and an empty table.

For precision 32 and 64, Python writes each cast_output_table result and the write_dap_tables output. Rust
processes the same file and the bytes are compared."""
import io, sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver
    from check_batch8_audit import frames
    g = {}
    exec(compile((Path(ref) / "lvmdap/output_precision.py").read_text(), "output_precision.py", "exec"), g)
    cast, write = g["cast_output_table"], g["write_dap_tables"]
    f = list(map(str, frames(root)))[0]
    with fits.open(f) as hd: flux = np.asarray(hd["FLUX"].data[:40, 1000:1100], float); hdr = hd[0].header.copy()
    gen = np.random.default_rng(77)
    v = flux[:, 3].copy(); v[[1, 5]] = np.nan; v[2] = np.inf; v[3] = -np.inf; v[4] = 1e300; v[6] = -5e-320; v[7] = 3.4028235677973366e38
    t1 = Table({"id": np.array([f"6109.{i}" for i in range(40)]), "flux": v, "ra": flux[:, 4], "dec": flux[:, 5], "wl_6563": flux[:, 6],
                "mjd_obs": flux[:, 7], "redshift_gal": flux[:, 8], "vel_z": flux[:, 9], "zebra_z": flux[:, 10], "z_x": flux[:, 11], "e_flux": flux[:, 12].astype(np.float32),
                "n": MaskedColumn(gen.integers(0, 9, 40), mask=gen.random(40) < 0.2), "ok": gen.random(40) < 0.5, "spec": flux[:, 20:24],
                "cube": flux[:, 30:36].reshape(40, 2, 3)})
    t1["flux"].unit = "1e-17 erg/s/cm2"; t1["spec"].unit = "km/s"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.fits"
        h1 = fits.BinTableHDU(t1, name="TAB_D"); h1.header["COMMENT"] = "float64 table"; h1.header["TDISP2"] = "F10.3"
        hl = fits.HDUList([fits.PrimaryHDU(header=fits.Header([c for c in hdr.cards if c.keyword not in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND")])), h1,
                           fits.BinTableHDU(Table({"k": np.arange(5), "e": flux[:5, 1].astype(np.float32)}), name="NO_D"),
                           fits.BinTableHDU(t1[:0], name="EMPTY_D"), fits.ImageHDU(flux, name="IMG"),
                           fits.BinTableHDU(Table({"lambda": flux[:3, 2], "x": flux[:3, 3]}), name="MIXED")])
        hl.writeto(src)
        want = []
        for prec in (32, 64):
            with fits.open(src) as hs:
                for h in hs:
                    o = cast(h, prec); b = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), o] if not isinstance(o, fits.PrimaryHDU) else [o]).writeto(b)
                    raw = b.getvalue()
                    if not isinstance(o, fits.PrimaryHDU): raw = raw[2880:]
                    want += [len(raw), *raw]
                out = Path(tmp) / f"py{prec}.fits"; write(hs, out, prec); raw = out.read_bytes(); want += [len(raw), *raw]
        p = str(src).encode(); stream = [len(p), *p]
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        n = min(got.size, want.size); k = np.flatnonzero(got[:n] != want[:n])
        def segs(a):
            out, pos = [], 0
            while pos < a.size: L = int(a[pos]); out.append(bytes(a[pos + 1:pos + 1 + L].astype(np.uint8))); pos += 1 + L
            return out
        for i, (x, y) in enumerate(zip(segs(got), segs(want))):
            if x != y:
                j = next((q for q in range(min(len(x), len(y))) if x[q] != y[q]), min(len(x), len(y)))
                print("segment", i, len(x), len(y), j, x[max(0, j - 160):j + 80], y[max(0, j - 160):j + 80]); break
        print("mismatch", got.size, want.size, k[:5]); sys.exit(1)
    print(f"output_precision: cast_output_table on 6 HDUs and write_dap_tables at 32/64 bits: written bytes identical ({want.size} bytes)")


DRIVER = r"""
use lvmdap_rs::output_precision::*; use lvmdap_rs::pyfits::read_hdus_raw; use lvmdap_rs::fits_table::hdu_bytes; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let n = v[0] as usize; let p = String::from_utf8(v[1..1 + n].iter().map(|&x| x as u8).collect()).unwrap();
    let hdus = read_hdus_raw(std::path::Path::new(&p)).unwrap();
    let mut o: Vec<f64> = Vec::new();
    for prec in [32i64, 64] {
        for h in &hdus { let (hh, d) = cast_output_table(h, prec).unwrap(); let bytes = hdu_bytes(&hh, &d).unwrap(); o.push(bytes.len() as f64); o.extend(bytes.iter().map(|&x| x as f64)); }
        let out = std::path::Path::new(&p).with_file_name(format!("rs{prec}.fits"));
        write_dap_tables(&hdus, &out, prec).unwrap(); let bytes = std::fs::read(&out).unwrap();
        o.push(bytes.len() as f64); o.extend(bytes.iter().map(|&x| x as f64));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
