"""Replay of gaia_live.normalize and empty_rows (src/gaia_live.rs) against the pinned Python on Gaia-like astropy
Tables at the real fibre positions of the four SFrames (ra/dec from SLITMAP), with realistic magnitudes, parallaxes,
proper motions and astrophysical parameters; plain and Masked columns; float32/int/bool numeric types; upper-case and
mixed-case names (including rename collisions); has_xp_continuous as bool, int, float (NaN), bytes and unicode
spellings ('True', 't', '1', 'TRUE    x', 'false', 'yes', non-ASCII); flag columns as bytes/unicode, truncated to
S41/S16, with trailing NULs/spaces, non-ASCII text and masked numeric columns; source_id errors (masked, float, bool,
duplicates, zero/negative, uint8); missing columns. Compared: every output column (type, width, values) or the
exception type and message."""
import sys, types
from pathlib import Path
import glob
import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn, Column
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text
from check_local_batch12 import consts

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
NUM = {"bool": 0, "uint8": 1, "int16": 2, "int32": 3, "int64": 4, "float32": 5, "float64": 6}


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    gsn = {"np": np}
    consts(str(ref), "lvmdap/gaia_stars.py", {"SOURCE_COLUMNS", "PHYSICAL", "AP_COLUMNS"}, gsn)
    reference(str(ref), "lvmdap/gaia_stars.py", {"values"}, gsn)
    g = {"np": np, "Table": Table}
    g["gs"] = types.SimpleNamespace(**{k: gsn[k] for k in ("SOURCE_COLUMNS", "AP_COLUMNS", "values")})
    reference(str(ref), "lvmdap/gaia_live.py", {"normalize", "empty_rows", "validate_ids"}, g)
    keys = gsn["SOURCE_COLUMNS"] + gsn["AP_COLUMNS"]
    pos = []
    for p in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        with fits.open(p) as h:
            pos.append((np.asarray(h["SLITMAP"].data["ra"], float), np.asarray(h["SLITMAP"].data["dec"], float)))
    rng = np.random.default_rng(258)
    xp_text = ["True", "t", "1", "TRUE    x", "false", "yes", "T", "0", "", "tRuE", "1 ", " 1", "trueé"]
    want, stream, ncase, counts = [], [], 0, {"ok": 0, "err": 0}

    def put_col(name, c):
        nonlocal stream
        stream += text(name)
        m = np.asarray(c.mask, bool) if isinstance(c, MaskedColumn) else None
        a = np.asarray(c)
        if a.dtype.kind == "S":
            stream += [1, len(a)]
            for v in a: stream += [len(v), *v]
        elif a.dtype.kind == "U":
            stream += [2, len(a)]
            for v in a: stream += text(str(v))
        else:
            stream += [0, NUM[a.dtype.name], len(a), *a.astype(float)]
        stream += [0] if m is None else [1, *m.astype(float)]

    def case(t):
        nonlocal ncase
        try:
            r = g["normalize"](t)
            out = [1, len(r.colnames)]
            for k in r.colnames:
                a = np.asarray(r[k]); out += text(k)
                if a.dtype.kind == "S":
                    out += [3, a.dtype.itemsize, len(a)]
                    for v in a: out += [len(v), *v]
                else:
                    out += [{"i": 0, "f": 1, "b": 2}[a.dtype.kind], len(a), *a.astype(float)]
            counts["ok"] += 1
        except Exception as e:
            out = [2] + text(f"{type(e).__name__}: {e}"); counts["err"] += 1
        want.extend(out)
        stream.extend([len(t.colnames)])
        for k in t.colnames: put_col(k, t[k])
        ncase += 1

    for k in range(160):
        ra, dec = pos[k % len(pos)]
        n = int(rng.integers(0, 40)); idx = rng.integers(0, ra.size, n)
        cols = {}
        for key in keys:
            if key == "source_id": v = rng.choice(np.arange(1, 10**12, 7919), n, replace=False).astype(np.int64)
            elif key == "ra": v = ra[idx] + rng.normal(0, 0.01, n)
            elif key == "dec": v = dec[idx] + rng.normal(0, 0.01, n)
            elif key == "has_xp_continuous": v = rng.random(n) < 0.5
            elif key == "phot_variable_flag": v = np.array(rng.choice(["NOT_AVAILABLE", "VARIABLE", ""], n), dtype="U13")
            elif key == "flags_gspspec": v = np.array(["".join(rng.choice(list("0123 9"), 41)) for _ in range(n)], dtype="U41")
            elif key == "non_single_star": v = rng.integers(0, 2, n).astype(bool)
            else: v = rng.normal(10, 3, n)
            cols[key] = v
        t = Table(cols)
        kind = k % 16
        if kind == 1: t["parallax"] = MaskedColumn(t["parallax"], mask=rng.random(n) < 0.3)
        if kind == 2: t["phot_g_mean_mag"] = Column(np.asarray(t["phot_g_mean_mag"], np.float32))
        if kind == 3: t.rename_columns(t.colnames, [c.upper() if rng.random() < 0.5 else c for c in t.colnames])
        if kind == 4: t["has_xp_continuous"] = Column(np.array(rng.choice(xp_text[:-1], n), dtype="U16"))
        if kind == 5: t["has_xp_continuous"] = MaskedColumn(np.array(rng.choice(xp_text[:-1], n)).astype("S9"), mask=rng.random(n) < 0.3)
        if kind == 6: t["has_xp_continuous"] = Column(rng.choice([0.0, 1.0, np.nan, -2.5], n))
        if kind == 7: t["has_xp_continuous"] = MaskedColumn(rng.integers(0, 3, n), mask=rng.random(n) < 0.4)
        if kind == 8: t["flags_gspspec"] = Column(np.array([b"ab\x00c " + b"x" * int(rng.integers(0, 45)) for _ in range(n)], dtype="S60"))
        if kind == 9: t["phot_variable_flag"] = MaskedColumn(np.array(rng.choice(["VARIABLE", "NOT_AVAILABLE_LONGER_THAN_16"], n)), mask=rng.random(n) < 0.3)
        if kind == 10 and n: t["source_id"][rng.integers(0, n)] = [0, -5, t["source_id"][0]][k % 3] if n > 1 else 0
        if kind == 11: t["source_id"] = MaskedColumn(t["source_id"], mask=np.arange(n) == 0)
        if kind == 12: t.remove_columns(list(rng.choice([c for c in t.colnames if c != "source_id"], 3, replace=False)))
        if kind == 13: t["source_id"] = Column(np.asarray(t["source_id"], float)) if k % 2 else Column((np.arange(n) % 250 + 1).astype(np.uint8))
        if kind == 14: t["ruwe"] = MaskedColumn(rng.integers(-5, 5, n).astype(np.int16), mask=rng.random(n) < 0.2); t["bp_rp"] = Column(rng.random(n) < 0.5)
        if kind == 15: t["non_single_star"] = MaskedColumn(rng.random(n) < 0.5, mask=rng.random(n) < 0.5)
        case(t)
    # targeted error/edge tables
    base = Table({k: (np.array([5, 7], np.int64) if k == "source_id" else np.array(["x", "y"]) if k in ("flags_gspspec", "phot_variable_flag") else np.array([1.0, 2.0])) for k in keys})
    for mod in range(10):
        t = base.copy()
        if mod == 0: t["RA"] = t["ra"]                                   # rename collision
        if mod == 1: t["flags_gspspec"] = Column(np.array(["abcé", "b"]))
        if mod == 2: t["flags_gspspec"] = MaskedColumn(np.array([1.5, 2.0]), mask=[False, True])
        if mod == 3: t["has_xp_continuous"] = Column(np.array([b"True", b"\xff1"], dtype="S4"))
        if mod == 4: t["has_xp_continuous"] = MaskedColumn(np.array([b"True", b"\xff1"], dtype="S4"), mask=[False, True])
        if mod == 5: t["source_id"] = Column(np.array([True, False]))
        if mod == 6: t["phot_variable_flag"] = MaskedColumn(np.array([1, 2], np.int32), mask=[False, False])
        if mod == 7: t["flags_gspspec"] = Column(np.array(["x" * 41 + "é", "b"]))
        if mod == 8: t["has_xp_continuous"] = Column(np.array(["TRUEabcd\u00ff", "1"]))
        if mod == 9: t["has_xp_continuous"] = Column(np.array([b"truexxxx\xff", b"t"], dtype="S9"))
        case(t)
    # empty_rows
    r = g["empty_rows"](); want.extend([3, len(r.colnames)])
    for k in r.colnames:
        a = np.asarray(r[k]); want.extend(text(k) + [{"i": 0, "f": 1, "b": 2, "S": 3}[a.dtype.kind], a.dtype.itemsize, len(a)])
    stream.append(-1)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"gaia_live.normalize/empty_rows: {ncase} tables ({counts['ok']} normalised, {counts['err']} errors) + empty_rows identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::gaia_live::{normalize, empty_rows, GCol, GData, NCol};
use lvmdap_rs::pyfits::Column;
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let rd_b = |i: &mut usize| -> Vec<u8> { let n = v[*i] as usize; let s = v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect(); *i += 1 + n; s };
    loop {
        if v[i] == -1.0 {
            let r = empty_rows(); o.extend([3.0, r.len() as f64]);
            for (k, c) in &r { txt(&mut o, k); match c { NCol::I64(x) => o.extend([0.0, 8.0, x.len() as f64]), NCol::F64(x) => o.extend([1.0, 8.0, x.len() as f64]),
                NCol::Bool(x) => o.extend([2.0, 1.0, x.len() as f64]), NCol::S(x, w) => o.extend([3.0, *w as f64, x.len() as f64]) } }
            break;
        }
        let nc = v[i] as usize; i += 1;
        let mut cols = vec![];
        for _ in 0..nc {
            let name = String::from_utf8(rd_b(&mut i)).unwrap();
            let kind = v[i] as i64; i += 1;
            let data = match kind {
                0 => { let t = v[i] as i64; let n = v[i + 1] as usize; let x = &v[i + 2..i + 2 + n]; i += 2 + n;
                       GData::Num(match t { 0 => Column::Bool(x.iter().map(|&a| a != 0.0).collect()), 1 => Column::U8(x.iter().map(|&a| a as u8).collect()),
                         2 => Column::I16(x.iter().map(|&a| a as i16).collect()), 3 => Column::I32(x.iter().map(|&a| a as i32).collect()),
                         4 => Column::I64(x.iter().map(|&a| a as i64).collect()), 5 => Column::F32(x.iter().map(|&a| a as f32).collect()), _ => Column::F64(x.to_vec()) }) }
                1 => { let n = v[i] as usize; i += 1; GData::Bytes((0..n).map(|_| rd_b(&mut i)).collect()) }
                _ => { let n = v[i] as usize; i += 1; GData::Text((0..n).map(|_| String::from_utf8(rd_b(&mut i)).unwrap()).collect()) }
            };
            let n = match &data { GData::Bytes(x) => x.len(), GData::Text(x) => x.len(), GData::Num(c) => match c { Column::Bool(x) => x.len(), Column::U8(x) => x.len(), Column::I16(x) => x.len(), Column::I32(x) => x.len(), Column::I64(x) => x.len(), Column::F32(x) => x.len(), Column::F64(x) => x.len() } };
            let mask = if v[i] != 0.0 { let m = v[i + 1..i + 1 + n].iter().map(|&a| a != 0.0).collect(); i += 1 + n; Some(m) } else { i += 1; None };
            cols.push(GCol { name, data, mask, description: None });
        }
        match normalize(&cols) {
            Ok(r) => { o.extend([1.0, r.len() as f64]);
                for (k, c) in &r { txt(&mut o, k); match c {
                    NCol::I64(x) => { o.extend([0.0, x.len() as f64]); o.extend(x.iter().map(|&a| a as f64)) }
                    NCol::F64(x) => { o.extend([1.0, x.len() as f64]); o.extend(x) }
                    NCol::Bool(x) => { o.extend([2.0, x.len() as f64]); o.extend(x.iter().map(|&a| a as i64 as f64)) }
                    NCol::S(x, w) => { o.extend([3.0, *w as f64, x.len() as f64]); for s in x { o.push(s.len() as f64); o.extend(s.iter().map(|&c| c as f64)) } }
                } } }
            Err(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
