"""Replay of gaia_stars.match (src/gaia_stars.rs::match_stars) against the pinned Python.
Fibres: the science fibres of the four real binned SFrames (SLITMAP ra/dec, fiberid, real `fiber_radii`, U ids);
stars: a full `gaia_live.normalize` schema (int64 source_id, float64 photometry/astrometry/AP columns, S41/S16
flags, bool has_xp_continuous) at the other frames' fibre centres plus seeded positions, values seeded with NaNs.
The injected `predict_pairs` is a deterministic product `base[si] * scale[fi]` (with NaN bands) and method
strings, evaluated identically on both sides. Cases cover the Cloud classification (stars near the LMC/SMC and an
explicit `member_class` column), NaN stat/scat, the empty catalogue (`empty_rows()` failure path) and the
broadcast errors without `predict_pairs`. Every output column of both tables is compared by name, order, dtype and
value (floats bitwise)."""
import ast, glob, struct, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.stats import ncx2
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
METHODS = ["RSP template", "mean line-free spectrum", "missing_a0", "invalid_synthetic_bp_rp"]


def load(ref):
    src = (ref / "lvmdap/gaia_stars.py").read_text()
    g = {"np": np, "ncx2": ncx2, "RegularGridInterpolator": RegularGridInterpolator, "lru_cache": lru_cache,
         "fits": fits, "cKDTree": cKDTree, "Table": Table, "__name__": "gaia_stars"}
    exec(compile(src, "gaia_stars", "exec"), g)
    return g


def enc_arr(a): a = np.asarray(a, "<f8"); return struct.pack("<Q", a.size) + a.tobytes()


def enc_table(t):
    out = struct.pack("<I", len(t.colnames))
    for k in t.colnames:
        a = np.asarray(t[k]); nb = k.encode(); out += struct.pack("<I", len(nb)) + nb
        if a.dtype.kind == "i": out += b"I" + struct.pack("<Q", a.size) + a.astype("<i8").tobytes()
        elif a.dtype.kind == "f": out += b"F" + struct.pack("<Q", a.size) + a.astype("<f8").tobytes()
        elif a.dtype.kind == "b": out += b"B" + struct.pack("<Q", a.size) + a.astype("u1").tobytes()
        elif a.dtype.kind == "S": out += b"S" + struct.pack("<QI", a.size, a.dtype.itemsize) + a.tobytes()
        elif a.dtype.kind == "U":
            out += b"U" + struct.pack("<QI", a.size, a.dtype.itemsize // 4)
            for s in a.tolist(): b = s.encode(); out += struct.pack("<I", len(b)) + b
        else: raise TypeError(a.dtype)
    return out


class Rd:
    def __init__(s, b): s.b, s.p = b, 0
    def take(s, n): v = s.b[s.p:s.p + n]; s.p += n; return v
    def u(s, f): v = struct.unpack_from(f, s.b, s.p); s.p += struct.calcsize(f); return v


def dec_table(r):
    (nc,) = r.u("<I"); cols = []
    for _ in range(nc):
        (ln,) = r.u("<I"); name = r.take(ln).decode(); t = r.take(1); (n,) = r.u("<Q")
        if t == b"I": a = np.frombuffer(r.take(8 * n), "<i8")
        elif t == b"F": a = np.frombuffer(r.take(8 * n), "<f8")
        elif t == b"B": a = np.frombuffer(r.take(n), "u1").astype(bool)
        elif t == b"S": (w,) = r.u("<I"); a = np.frombuffer(r.take(n * w), f"S{w}") if w else np.zeros(n, "S1")[:0]
        else:
            (w,) = r.u("<I"); items = []
            for _ in range(n): (l,) = r.u("<I"); items.append(r.take(l).decode())
            a = np.array(items, f"<U{w}")
        cols.append((name, a))
    return cols


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind != b.dtype.kind or (a.dtype.kind in "SU" and a.dtype.itemsize != b.dtype.itemsize) or a.shape != b.shape:
        return False
    if a.dtype.kind == "f": return np.array_equal(a.astype("<f8").view("<u8"), b.astype("<f8").view("<u8"))
    return np.array_equal(a, b)


def main():
    ref = Path(sys.argv[1]); g = load(ref)
    from check_wls import native_driver
    sys.path.insert(0, str(ref)); import lvmdap.gaia_live as gl
    rng = np.random.default_rng(20261223)
    frames = []
    for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        slit = fits.getdata(f, "SLITMAP")
        sci = np.flatnonzero(np.char.strip(np.asarray(slit["targettype"], str)) == "science")
        fid = np.asarray(slit["fiberid"])[sci].astype(np.int64)
        fibers = Table({"id": np.array([f"{Path(f).stem[-8:]}.{k}" for k in fid]), "fiberid": fid,
                        "ra": np.asarray(slit["ra"][sci], float), "dec": np.asarray(slit["dec"][sci], float)})
        frames.append((fibers, np.asarray(g["fiber_radii"](f, fid), float)))

    def make_stars(ra, dec, shift=None):
        n = ra.size; cols = {}
        for k in g["SOURCE_COLUMNS"] + g["AP_COLUMNS"]:
            if k == "source_id": cols[k] = np.arange(1, n + 1, dtype=np.int64) * 7919 + 4_000_000_000_000_000
            elif k == "ra": cols[k] = ra
            elif k == "dec": cols[k] = dec
            elif k == "flags_gspspec": cols[k] = np.array([("0" * 13 if i % 3 else "1" + "0" * 12) + " " * (i % 5) for i in range(n)], "S41")
            elif k == "phot_variable_flag": cols[k] = np.array([b"VARIABLE" if i % 4 == 0 else b"NOT_AVAILABLE" for i in range(n)], "S16")
            elif k == "has_xp_continuous": cols[k] = rng.random(n) < 0.5
            else:
                v = rng.normal(5.0, 3.0, n)
                if k == "distance_gspphot": v = rng.normal(2000, 1500, n)
                if k == "parallax": v = rng.normal(0.02, 0.05, n)
                if k == "parallax_error": v = np.abs(rng.normal(0.05, 0.03, n))
                if k in ("pmra", "pmdec"): v = rng.normal(1.0, 0.5, n)
                v[rng.random(n) < 0.15] = np.nan
                cols[k] = v
        return gl.normalize(Table(cols))

    cases = []
    for k, (fibers, rad) in enumerate(frames):
        other = frames[(k + 1) % 4][0]
        mra, mdec = np.median(fibers["ra"]), np.median(fibers["dec"])
        sra = np.concatenate([np.asarray(other["ra"]), mra + rng.uniform(-0.25, 0.25, 1500) / np.cos(np.deg2rad(mdec))])
        sdec = np.concatenate([np.asarray(other["dec"]), mdec + rng.uniform(-0.25, 0.25, 1500)])
        stars = make_stars(sra, sdec)
        nf, ns = len(fibers), len(stars)
        base = rng.lognormal(0, 1.5, (ns, 4)); base[rng.random((ns, 4)) < 0.05] = np.nan; base[rng.random(ns) < 0.03, 2] = -1.0
        scale = rng.lognormal(0, 0.5, nf)
        continuum = rng.lognormal(1, 1, nf); continuum[rng.random(nf) < 0.1] = np.nan; continuum[:3] = 0.0
        for stat, scat, seeing, dom, radius in ((0.05, 0.5, 1.6, 0.5, rad), (0.5, 2.0, 2.9, 0.3, rad), (np.nan, np.nan, 2.0, 0.5, np.array([17.65])),
                                                (0.0, 0.1, 0.9, 0.8, rad)):
            cases.append((fibers, stars, continuum, stat, scat, radius, seeing, dom, base, scale))
        st2 = stars.copy(); st2["member_class"] = np.array(["MW", "unknown", "LMC", "SMC", "MW-ish!x"] * (ns // 5) + ["MW"] * (ns % 5))
        cases.append((fibers, st2, continuum, 0.05, 0.5, rad, 1.6, 0.5, base, scale))
    # fibres moved onto the Magellanic Clouds (cloud_members classification)
    fibers, rad = frames[0]
    for cra, cdec in ((80.894, -69.756), (13.187, -72.829)):
        fb = fibers.copy(); fb["ra"] = fb["ra"] - np.median(fibers["ra"]) + cra; fb["dec"] = fb["dec"] - np.median(fibers["dec"]) + cdec
        sra = cra + rng.uniform(-0.3, 0.3, 2500) / np.cos(np.deg2rad(cdec)); sdec = cdec + rng.uniform(-0.3, 0.3, 2500)
        stars = make_stars(sra, sdec); ns = len(stars)
        stars["pmra"][: ns // 2] = 1.85 + rng.normal(0, 0.05, ns // 2) if cra > 50 else 0.79 + rng.normal(0, 0.05, ns // 2)
        stars["pmdec"][: ns // 2] = 0.23 + rng.normal(0, 0.05, ns // 2) if cra > 50 else -1.21 + rng.normal(0, 0.05, ns // 2)
        stars["parallax"][: ns // 2] = rng.normal(0.0, 0.01, ns // 2)
        base = rng.lognormal(0, 1.5, (ns, 4)); scale = rng.lognormal(0, 0.5, len(fb)); cont = rng.lognormal(1, 1, len(fb))
        cases.append((fb, stars, cont, 0.05, 0.5, rad, 2.0, 0.5, base, scale))
    empty = gl.empty_rows(); nf = len(fibers)
    cases.append((fibers, empty, np.full(nf, np.nan), np.nan, np.nan, np.array([17.65]), 2.0, 0.5, None, None))
    st = make_stars(np.asarray(fibers["ra"][:1]), np.asarray(fibers["dec"][:1]))
    cases.append((fibers, st, np.full(nf, np.nan), np.nan, np.nan, np.array([17.65]), 2.0, 0.5, None, None))
    st = make_stars(np.asarray(fibers["ra"][:30]), np.asarray(fibers["dec"][:30]))
    cases.append((fibers, st, np.full(nf, np.nan), np.nan, np.nan, np.array([17.65]), 2.0, 0.5, None, None))
    cases.append((fibers, st, np.full(nf, np.nan), np.nan, np.nan, np.array([17.65]), -2.0, 0.5, None, None))

    want, blob = [], bytearray()
    for fibers, stars, cont, stat, scat, radius, seeing, dom, base, scale in cases:
        pp = None
        if base is not None:
            def pp(fi, si, base=base, scale=scale):
                return base[si] * scale[fi][:, None], np.array([METHODS[s % 4] for s in si], dtype="U24").reshape(-1)[:len(si)] if len(si) else np.empty(0, "U24")
        try:
            pt, ft = g["match"](fibers, stars, cont, stat, scat, radius=radius if radius.size > 1 else float(radius[0]),
                                seeing=seeing, dominated=dom, predict_pairs=pp)
            want.append(("ok", [(k, np.asarray(pt[k])) for k in pt.colnames], [(k, np.asarray(ft[k])) for k in ft.colnames]))
        except Exception as e:
            want.append(("err", f"{type(e).__name__}: {e}"))
        blob += struct.pack("<5d", stat, scat, seeing, dom, 0.0 if base is None else 1.0)
        blob += enc_arr(radius) + enc_arr(cont)
        blob += enc_arr(np.zeros((0, 4)) if base is None else base) + enc_arr(np.zeros(0) if scale is None else scale)
        blob += enc_table(fibers) + enc_table(stars)
    code = DRIVER
    with native_driver(None, code) as run:
        raw = run(bytes(blob))
    r = Rd(raw); nrows = 0
    for k, w in enumerate(want):
        tag = r.take(1)
        if tag == b"E":
            (ln,) = r.u("<Q"); e = r.take(ln).decode()
            if w[0] != "err" or e != w[1]:
                print("MISMATCH case", k, w if w[0] == "err" else "ok", "rust:", e); sys.exit(1)
            continue
        pt, ft = dec_table(r), dec_table(r)
        if w[0] != "ok":
            print("MISMATCH case", k, w, "rust ok"); sys.exit(1)
        for label, a, b in (("pairs", w[1], pt), ("fibers", w[2], ft)):
            if [x[0] for x in a] != [x[0] for x in b]:
                print("MISMATCH columns", k, label, [x[0] for x in a], [x[0] for x in b]); sys.exit(1)
            for (name, x), (_, y) in zip(a, b):
                if not same(x, y):
                    print("MISMATCH", k, label, name, x.dtype, y.dtype, x[:5], y[:5]); sys.exit(1)
        nrows += len(w[1][0][1])
    print(f"gaia_stars.match: {len(cases)} calls on the four real SFrames' fibres ({nrows} recorded pairs, "
          f"{len(want[0][1])}+{len(want[0][2])} columns), every column identical (floats bitwise)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::gaia_stars::{MCol, match_stars};
const METHODS: [&str; 4] = ["RSP template", "mean line-free spectrum", "missing_a0", "invalid_synthetic_bp_rp"];
struct R<'a> { b: &'a [u8], p: usize }
impl<'a> R<'a> {
 fn take(&mut self, n: usize) -> &'a [u8] { let v = &self.b[self.p..self.p+n]; self.p += n; v }
 fn u32(&mut self) -> usize { u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize }
 fn u64(&mut self) -> usize { u64::from_le_bytes(self.take(8).try_into().unwrap()) as usize }
 fn f64(&mut self) -> f64 { f64::from_le_bytes(self.take(8).try_into().unwrap()) }
 fn arr(&mut self) -> Vec<f64> { let n = self.u64(); (0..n).map(|_| self.f64()).collect() }
 fn table(&mut self) -> Vec<(String, MCol)> {
  let nc = self.u32(); let mut t = Vec::new();
  for _ in 0..nc { let l = self.u32(); let name = String::from_utf8(self.take(l).to_vec()).unwrap(); let ty = self.take(1)[0]; let n = self.u64();
   let c = match ty { b'I' => MCol::I64((0..n).map(|_| i64::from_le_bytes(self.take(8).try_into().unwrap())).collect()),
    b'F' => MCol::F64((0..n).map(|_| self.f64()).collect()), b'B' => MCol::Bool((0..n).map(|_| self.take(1)[0] != 0).collect()),
    b'S' => { let w = self.u32(); MCol::S((0..n).map(|_| self.take(w).to_vec()).collect(), w) }
    _ => { let w = self.u32(); MCol::U((0..n).map(|_| { let l = self.u32(); String::from_utf8(self.take(l).to_vec()).unwrap() }).collect(), w) } };
   t.push((name, c)); }
  t }
}
fn put(o: &mut Vec<u8>, t: &[(String, MCol)]) {
 o.extend((t.len() as u32).to_le_bytes());
 for (k, c) in t { o.extend((k.len() as u32).to_le_bytes()); o.extend(k.as_bytes());
  match c { MCol::I64(v) => { o.push(b'I'); o.extend((v.len() as u64).to_le_bytes()); for x in v { o.extend(x.to_le_bytes()); } }
   MCol::F64(v) => { o.push(b'F'); o.extend((v.len() as u64).to_le_bytes()); for x in v { o.extend(x.to_le_bytes()); } }
   MCol::Bool(v) => { o.push(b'B'); o.extend((v.len() as u64).to_le_bytes()); for &x in v { o.push(x as u8); } }
   MCol::S(v, w) => { o.push(b'S'); o.extend((v.len() as u64).to_le_bytes()); o.extend((*w as u32).to_le_bytes()); for x in v { o.extend(x); } }
   MCol::U(v, w) => { o.push(b'U'); o.extend((v.len() as u64).to_le_bytes()); o.extend((*w as u32).to_le_bytes()); for x in v { o.extend((x.len() as u32).to_le_bytes()); o.extend(x.as_bytes()); } } } }
}
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap(); let mut r = R { b: &b, p: 0 }; let mut o = Vec::new();
 while r.p < b.len() {
  let (stat, scat, seeing, dom, mode) = (r.f64(), r.f64(), r.f64(), r.f64(), r.f64());
  let radius = r.arr(); let cont = r.arr(); let base = r.arr(); let scale = r.arr();
  let fibers = r.table(); let stars = r.table();
  let mut pp = |fi: &[i64], si: &[i64]| -> Result<(Vec<[f64; 4]>, Vec<String>), String> {
   Ok((fi.iter().zip(si).map(|(&f, &s)| { let (s, f) = (s as usize, f as usize); [0, 1, 2, 3].map(|j| base[4*s + j] * scale[f]) }).collect(),
       si.iter().map(|&s| METHODS[(s % 4) as usize].to_string()).collect())) };
  let res = if mode == 1.0 { match_stars(&fibers, &stars, &cont, stat, scat, &radius, seeing, dom, Some(&mut pp)) }
            else { match_stars(&fibers, &stars, &cont, stat, scat, &radius, seeing, dom, None) };
  match res { Ok((p, f)) => { o.push(b'O'); put(&mut o, &p); put(&mut o, &f); }
   Err(e) => { o.push(b'E'); o.extend((e.len() as u64).to_le_bytes()); o.extend(e.as_bytes()); } } }
 std::io::stdout().write_all(&o).unwrap(); }
"""

if __name__ == "__main__":
    main()
