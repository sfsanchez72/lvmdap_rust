"""Replay of gaia_live.status_table (status_hdu with extra_signed=FLAGS; src/gaia_live.rs) on GAIA_FIBER-shaped tables.

Derived from check_status_hdu.py; the original description follows.

Tables built from real LVM fibres: fibre ids, real fluxes/velocities (float64/float32, masked and NaN), refined
and forced_status int8/int16/int64 columns covering -1..2 and wrap-around values, masked status columns, extra
signed columns (bool, int32, uint8, finite floats), absent status columns, duplicates in extra_signed, and the
EXTNAME. The HDU written by astropy (header and padded data) is compared byte for byte."""
import io, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))

CODES = {"U": 0, "b": 1, "i1": 2, "u1": 3, "i2": 4, "i4": 5, "i8": 6, "f4": 7, "f8": 8}


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_linked_lines import frames
    g = {"np": np}
    reference(ref, "lvmdap/step3_refine.py", {"status_hdu"}, g)
    import types, sys as _s
    mod = types.ModuleType("lvmdap.step3_refine"); mod.status_hdu = g["status_hdu"]; _s.modules["lvmdap.step3_refine"] = mod
    _s.modules.setdefault("lvmdap", types.ModuleType("lvmdap"))
    from check_local_batch12 import consts
    consts(ref, "lvmdap/gaia_live.py", {"FLAGS"}, g)
    reference(ref, "lvmdap/gaia_live.py", {"status_table"}, g)
    gen = np.random.default_rng(2312)
    stream, want, n_tables = [], [], 0
    for fi, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        for trial in range(8):
            n = int(gen.integers(1, 40))
            fibs = gen.choice(flux.shape[0], n)
            t = Table()
            t["id"] = np.array([f"{fi}.{k}" for k in fibs])
            t["flux"] = np.nanmax(flux[fibs], axis=1)
            t["e_flux"] = MaskedColumn(np.nanmedian(err[fibs], axis=1).astype(np.float32), mask=gen.random(n) < 0.3)
            st = [np.int8, np.int16, np.int64][trial % 3]
            if trial != 5:
                t["refined"] = gen.integers(-1, 3, n).astype(st)
                if trial == 4: t["refined"] = MaskedColumn(t["refined"], mask=gen.random(n) < 0.5)
            if trial % 2 == 0:
                vals = gen.integers(-1, 2, n)
                if trial == 6: vals = gen.choice([-300, 127, 128, -129, 255, 70000], n)
                t["forced_status"] = vals.astype(np.int64 if trial == 6 else np.int16)
            t["fiberid"] = fibs.astype(np.int64)
            t["gaia_frac"] = MaskedColumn(gen.uniform(0, 1, n), mask=gen.random(n) < 0.2) if trial % 3 == 0 else gen.uniform(0, 1, n)
            for key in ("n_gaia", "n_gaia_scat"): t[key] = gen.integers(-1, 6, n).astype(np.int64)
            if trial in (1, 3, 7): t["gaia_star"] = gen.integers(-1, 2, n).astype(np.int8); t["gaia_star_scat"] = gen.integers(-1, 2, n).astype(np.int8)
            if trial != 2: t["gaia_fg_dominated"] = gen.integers(-1, 2, n).astype([np.int8, np.int16, np.int64][trial % 3])
            if trial == 6: t["gaia_fg_dominated"] = gen.choice([-300, 127, 128, -129, 255, 70000], n).astype(np.int64)
            if trial == 4: t["gaia_star"] = MaskedColumn(gen.integers(-1, 2, n).astype(np.int8), mask=gen.random(n) < 0.5)
            t["continuum_6000_6800"] = np.nanmedian(flux[fibs][:, 1000:1400], axis=1)
            extra = ()
            hdu = g["status_table"](t, "GAIA_FIBER" if trial % 2 else "PT") if trial != 5 else g["status_table"](t)
            b = io.BytesIO(); fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(b)
            raw = b.getvalue()[2880:]
            stream += [len(t), len(t.colnames)]
            for c in t.colnames:
                col = t[c]; kind = "U" if col.dtype.kind == "U" else ("b" if col.dtype.kind == "b" else col.dtype.str[1:])
                bn = c.encode(); stream += [len(bn), *bn, CODES[kind]]
                m = np.ma.getmaskarray(col) if isinstance(col, MaskedColumn) else None
                stream += [0.0] if m is None else [1.0, *m.astype(float)]
                if kind == "U":
                    for s in np.asarray(col): e = str(s).encode(); stream += [len(e), *e]
                else:
                    stream += list(np.asarray(col).astype(float))
            nm = hdu.name.encode(); stream += [len(nm), *nm, len(extra)]
            for x in extra: e = x.encode(); stream += [len(e), *e]
            want += [len(raw), *raw]; n_tables += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        k = np.flatnonzero(got[:min(got.size, want.size)] != want[:min(got.size, want.size)])
        print("mismatch", got.size, want.size, k[:5]); sys.exit(1)
    print(f"gaia_live: status_table {n_tables} real-fibre tables: {int(want.size)} bytes identical")


DRIVER = r"""
use lvmdap_rs::gaia_live::status_table; use lvmdap_rs::fits_table::{OutCol, hdu_bytes}; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize; let mut o: Vec<f64> = Vec::new();
    fn s(v: &[f64], i: &mut usize) -> String { let n = v[*i] as usize; *i += 1; let r = v[*i..*i + n].iter().map(|&x| x as u8 as char).collect(); *i += n; r }
    while i < v.len() {
        let len = v[i] as usize; let nc = v[i + 1] as usize; i += 2;
        let mut cols = vec![];
        for _ in 0..nc {
            let name = s(&v, &mut i); let code = v[i] as usize; i += 1;
            let mask = if v[i] != 0.0 { i += 1; let m: Vec<bool> = v[i..i + len].iter().map(|&x| x != 0.0).collect(); i += len; Some(m) } else { i += 1; None };
            let col = if code == 0 { OutCol::Text((0..len).map(|_| s(&v, &mut i)).collect(), mask) } else {
                let d = v[i..i + len].to_vec(); i += len;
                match code {
                    1 => OutCol::Bool(d.iter().map(|&x| x != 0.0).collect(), mask),
                    2 => OutCol::I8(d.iter().map(|&x| x as i8).collect()),
                    3 => OutCol::U8(d.iter().map(|&x| x as u8).collect(), mask),
                    4 => OutCol::I16(d.iter().map(|&x| x as i16).collect(), mask),
                    5 => OutCol::I32(d.iter().map(|&x| x as i32).collect(), mask),
                    6 => OutCol::I64(d.iter().map(|&x| x as i64).collect(), mask),
                    7 => OutCol::F32(d.iter().map(|&x| x as f32).collect(), mask),
                    _ => OutCol::F64(d, mask),
                }
            };
            cols.push((name, col));
        }
        let name = s(&v, &mut i); let ne = v[i] as usize; i += 1;
        let extra: Vec<String> = (0..ne).map(|_| s(&v, &mut i)).collect();
        let er: Vec<&str> = extra.iter().map(|x| x.as_str()).collect();
        assert!(er.is_empty()); let (h, d) = status_table(&cols, &name).unwrap();
        let raw = hdu_bytes(&h, &d).unwrap();
        o.push(raw.len() as f64); o.extend(raw.iter().map(|&x| x as f64));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
