"""Replay of gaia_stars.values (src/gaia_stars.rs) against the pinned Python on astropy Tables built from every
numeric SLITMAP column of the four real SFrames (int64/float64/float32/bool/uint8/int16/int32 after casts), plain and
MaskedColumn with random masks (none, some, all), large int64 values beyond 2**53, NaN/inf entries, and absent columns.
Compared: the float64 result bitwise."""
import glob, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
CODES = {"bool": 0, "uint8": 1, "int16": 2, "int32": 3, "int64": 4, "float32": 5, "float64": 6}


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"np": np}; reference(ref, "lvmdap/gaia_stars.py", {"values"}, g)
    rng = np.random.default_rng(246)
    want, stream, n = [], [], 0
    for p in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            sm = Table(h["SLITMAP"].data)
        num = [c for c in sm.colnames if sm[c].dtype.kind in "biuf"]
        for c in num:
            base = np.asarray(sm[c])
            for dt in CODES:
                x = base.astype(dt) if not (dt == "bool") else (base != 0)
                if dt == "int64" and rng.random() < 0.5: x = x + np.int64(2**60 + 12345)
                for mk in range(3):
                    mask = None if mk == 0 else (rng.random(len(x)) < 0.3 if mk == 1 else np.ones(len(x), bool))
                    t = Table({c: MaskedColumn(x, mask=mask) if mask is not None else x})
                    for col in (c, "absent"):
                        r = g["values"](t, col)
                        want += [len(r)] + list(np.asarray(r, float))
                        present = col == c
                        stream += [int(present), len(x)]
                        if present:
                            stream += [CODES[dt]] + (list(x.astype(np.int64).view(np.float64)) if dt in ("uint8", "int16", "int32", "int64") else list(np.asarray(x, np.float64)))
                            stream += [0] if mask is None else [1] + list(mask.astype(float))
                        n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"gaia_stars.values: {n} calls on real SLITMAP columns (7 dtypes, masked/unmasked, absent) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pyfits::Column;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let present = v[i] != 0.0; let n = v[i + 1] as usize; i += 2;
        let r = if present {
            let code = v[i] as i64; i += 1; let raw = &v[i..i + n]; i += n;
            let ints = || raw.iter().map(|x| x.to_bits() as i64);
            let col = match code {
                0 => Column::Bool(raw.iter().map(|&x| x != 0.0).collect()), 1 => Column::U8(ints().map(|x| x as u8).collect()),
                2 => Column::I16(ints().map(|x| x as i16).collect()), 3 => Column::I32(ints().map(|x| x as i32).collect()),
                4 => Column::I64(ints().collect()), 5 => Column::F32(raw.iter().map(|&x| x as f32).collect()), _ => Column::F64(raw.to_vec()),
            };
            let has = v[i] != 0.0; i += 1;
            let mask: Option<Vec<bool>> = if has { let m = v[i..i + n].iter().map(|&x| x != 0.0).collect(); i += n; Some(m) } else { None };
            lvmdap_rs::gaia_stars::values(Some((&col, mask.as_deref())), n)
        } else { lvmdap_rs::gaia_stars::values(None, n) };
        o.push(r.len() as f64); o.extend(r);
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
