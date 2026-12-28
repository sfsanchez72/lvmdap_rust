"""Replay of Claude's port of pointing_type.in_table (and astropy SkyCoord.separation in degrees).

Rows: the pinned seed catalogue _legacy/lvm_LV_galaxies.csv (812 real LVM pointings), as read by csv.DictReader,
and a variant with an is_lv column ('false'/'False'/'true'/''). Pointings: the real frames' POSCIRA/POSCIDE, every
catalogue position jittered, RA outside [0, 360), and random sky points; several radii and z_max. The chosen
(name, redshift) and None results are compared exactly, and 20,000 separations bit for bit."""
import csv, math, sys
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy import units as u
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "math": math, "SkyCoord": SkyCoord, "u": u}
    reference(ref, "lvmdap/_cmdline/pointing_type.py", {"in_table", "number", "lv_result"}, g)
    it = g["in_table"]
    rows0 = list(csv.DictReader((Path(ref) / "_legacy/lvm_LV_galaxies.csv").open(newline="")))
    gen = np.random.default_rng(2312)
    rows1 = [dict(r, is_lv=str(gen.choice(["false", "False", "true", "", "TRUE"]))) for r in rows0]
    pts = []
    for f in map(str, frames(root)):
        h = fits.getheader(f)
        if "POSCIRA" in h: pts.append((float(h["POSCIRA"]), float(h["POSCIDE"])))
    for r in gen.choice(rows0, 120):
        ra, dec = float(r["ra"]), float(r["dec"])
        if abs(dec) <= 89: pts.append((ra + gen.normal(0, 0.5), dec + gen.normal(0, 0.5)))
    pts += [(-10.0, -30.0), (370.0, 5.0), (296.24044 + 360, -14.80348)]
    pts += [(gen.uniform(0, 360), np.degrees(np.arcsin(gen.uniform(-1, 1)))) for _ in range(30)]
    def enc_rows(rows):
        s = [len(rows), float("is_lv" in rows[0])]
        for r in rows:
            for k in ("ra", "dec", "redshift", "name") + (("is_lv",) if "is_lv" in r else ()):
                b = r[k].encode(); s += [len(b), *b]
        return s
    stream, want, n, found = [], [], 0, 0
    for rows, tag in ((rows0, 0), (rows1, 1)):
        stream += [0] + enc_rows(rows)
        for (ra, dec) in pts:
            for radius, zmax in ((0.2, 0.005), (1.0, 0.01), (3.0, 0.002)):
                m = it(rows, SkyCoord(ra, dec, unit=u.deg), radius, zmax)
                stream += [1, ra, dec, radius, zmax]
                if m is None: want += [0.0]
                else:
                    b = m["name"].encode(); want += [1.0, m["redshift"], len(b), *b]; found += 1
                    assert m["source"] == "table" and m["type"] == "lv"
                n += 1
    m = 20000
    r1 = gen.uniform(-20, 380, m); d1 = np.degrees(np.arcsin(gen.uniform(-1, 1, m)))
    r2 = r1 + gen.normal(0, 3, m); d2 = np.clip(d1 + gen.normal(0, 3, m), -90, 90)
    r2[:100] = r1[:100] + 180; d2[:100] = -d1[:100]
    sep = SkyCoord(r1, d1, unit=u.deg).separation(SkyCoord(r2, d2, unit=u.deg)).deg
    stream += [2, m, *r1, *d1, *r2, *d2]; want += list(sep)
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero(got[:k].view("u8") != want[:k].view("u8"))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw.size, [(int(i), got[i], want[i]) for i in badw[:5]]); sys.exit(1)
    print(f"pointing_type: in_table {n} calls ({found} matches) on the real seed catalogue + {m} separations: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::pointing_type::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let s = |v: &[f64], i: &mut usize| -> String { let n = v[*i] as usize; *i += 1; let r = String::from_utf8(v[*i..*i + n].iter().map(|&x| x as u8).collect()).unwrap(); *i += n; r };
    let mut rows: Vec<PointingRow> = vec![];
    while i < v.len() {
        let kind = v[i] as i64; i += 1;
        if kind == 0 {
            let n = v[i] as usize; let has = v[i + 1] != 0.0; i += 2;
            rows = (0..n).map(|_| { let ra = s(&v, &mut i); let dec = s(&v, &mut i); let redshift = s(&v, &mut i); let name = s(&v, &mut i);
                let is_lv = if has { Some(s(&v, &mut i)) } else { None }; PointingRow { ra, dec, redshift, name, is_lv } }).collect();
        } else if kind == 1 {
            let (ra, dec, radius, zmax) = (v[i], v[i + 1], v[i + 2], v[i + 3]); i += 4;
            match in_table(&rows, (ra, dec), radius, zmax) {
                None => o.push(0.0),
                Some((name, z)) => { o.extend([1.0, z, name.len() as f64]); o.extend(name.bytes().map(|x| x as f64)); }
            }
        } else {
            let m = v[i] as usize; i += 1;
            let (r1, d1, r2, d2) = (&v[i..i + m], &v[i + m..i + 2 * m], &v[i + 2 * m..i + 3 * m], &v[i + 3 * m..i + 4 * m]); i += 4 * m;
            for k in 0..m { o.push(separation_deg(r1[k], d1[k], r2[k], d2[k])); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
