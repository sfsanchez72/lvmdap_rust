"""Replay analysis/stats.py normalize_to_pdf, get_nth_moment, get_nth_percentile and weighted_pdf.

PDF shapes are real LVM spectral segments (|flux| of m_lvmSCFrame-00006109) on uniform and
non-uniform supports; weighted_pdf runs on astropy ImageHDUs with 3..200 templates. Results,
including error kinds and the exact ValueError text, are compared bit for bit.
"""
from copy import deepcopy
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference

ROOT = Path(__file__).resolve().parents[2]


def main():
    ref = sys.argv[1]
    g = {"np": np, "copy": deepcopy, "_trapezoid": np.trapezoid}
    reference(ref, "lvmdap/analysis/stats.py",
              {"normalize_to_pdf", "get_nth_moment", "get_nth_percentile", "weighted_pdf"}, g)
    with fits.open(ROOT / "tests/reference/_examples/data/m_lvmSCFrame-00006109.fits") as h:
        frame = np.asarray(h[0].data, dtype=np.float64)
    gen = np.random.default_rng(2212)
    stream, want, texts = [], [], []
    n = 0

    def err(e):
        if isinstance(e, ValueError):
            texts.append(str(e)); return [1.0]
        return [2.0]

    for trial in range(60):
        m = int(gen.choice([2, 3, 9, 40, 130, 400]))
        c0 = int(gen.integers(0, frame.shape[1] - m))
        pdf = np.abs(frame[trial % 2, c0:c0 + m])
        x = np.cumsum(gen.uniform(0.3, 1.7, m)) if trial % 3 else 4.0 + 0.37 * np.arange(m)
        if trial % 10 == 7: pdf[:] = 0
        if trial % 10 == 8: pdf[1] = np.nan
        npdf = g["normalize_to_pdf"](pdf, x)
        stream += [1, m, *x, *pdf]; want += [0.0] if np.isscalar(npdf) else [1.0, *npdf]; n += 1
        use = npdf if not np.isscalar(npdf) else pdf
        for nth, mu in ((1, None), (2, None), (3, None), (4, None), (1, x[m // 2]), (2, x[0] - 1.0), (3, x[-1]), (0, None), (-1, x[0])):
            try:
                with np.errstate(all="ignore"):
                    v = [0.0, float(g["get_nth_moment"](x, use, nth, mu))]
            except (ValueError, IndexError) as e:
                v = err(e)
            stream += [2, m, *x, *use, nth, 0.0 if mu is None else 1.0, 0.0 if mu is None else mu]
            want += v; n += 1
        for pct in ([50], [16, 84], [84, 16, 50], [0], [100], [5, 95, 99.9], [-1], [101]):
            try:
                with np.errstate(all="ignore"):
                    res = g["get_nth_percentile"](x, use, pct if len(pct) > 1 else pct[0])
                v = [0.0, len(res), *np.asarray(res, float)]
            except (ValueError, IndexError) as e:
                v = err(e)
            stream += [3, m, *x, *use, len(pct), *pct]
            want += v; n += 1

    for nz in (3, 8, 9, 17, 130, 200):
        n1, n2 = int(gen.integers(2, 9)), int(gen.integers(2, 7))
        data = np.abs(frame[0, :n1 * n2 * nz]).reshape(nz, n2, n1) * gen.uniform(0.5, 1.5, (nz, n2, n1))
        hdu = fits.ImageHDU(data)
        hdu.header["CRVAL1"], hdu.header["CDELT1"] = 0.1 * nz, 0.137
        hdu.header["CRVAL2"], hdu.header["CDELT2"] = -2.3, 0.0713
        coeffs = gen.uniform(0, 1, nz)
        w, xs, ys = g["weighted_pdf"]([hdu], 0, coeffs)
        stream += [4, n1, n2, nz, *hdu.data.ravel().astype(float), hdu.header["CRVAL1"], hdu.header["CRVAL2"],
                   hdu.header["CDELT1"], hdu.header["CDELT2"], *coeffs]
        want += [*np.ravel(w), *xs, *ys]; n += 1

    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    nb = int.from_bytes(raw[:8], "little")
    got_texts = raw[8:8 + nb].decode().split("\x00")[:-1] if nb else []
    got = np.frombuffer(raw[8 + nb:], dtype=float)
    want = np.array(want, float)
    assert got_texts == texts, (got_texts[:3], texts[:3])
    assert got.size == want.size, (got.size, want.size)
    bad = np.flatnonzero((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want)))
    if bad.size:
        print("mismatches", bad.size, "first at", bad[0], want[bad[0]], got[bad[0]]); sys.exit(1)
    print(f"{n} analysis.stats calls on real-spectrum PDFs matched bit-exactly "
          f"({want.size} values, {len(texts)} ValueError messages)")


DRIVER = r"""
use lvmdap_rs::analysis_stats::*; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o, mut t) = (0usize, Vec::<f64>::new(), String::new());
    let take = |n: usize, i: &mut usize| { let s = v[*i..*i + n].to_vec(); *i += n; s };
    let mut put_err = |e: StatsError, o: &mut Vec<f64>| match e {
        StatsError::Value(s) => { t.push_str(&s); t.push('\0'); o.push(1.0) }
        StatsError::Index => o.push(2.0) };
    while i < v.len() {
        let op = take(1, &mut i)[0] as i64;
        if op == 4 {
            let h = take(3, &mut i); let (n1, n2, nz) = (h[0] as usize, h[1] as usize, h[2] as usize);
            let d = take(n1 * n2 * nz, &mut i); let c = take(4, &mut i); let co = take(nz, &mut i);
            let (w, xs, ys) = weighted_pdf(&d, [n1, n2, nz], [c[0], c[1]], [c[2], c[3]], &co);
            o.extend(w); o.extend(xs); o.extend(ys); continue;
        }
        let m = take(1, &mut i)[0] as usize; let x = take(m, &mut i); let p = take(m, &mut i);
        match op {
            1 => match normalize_to_pdf(&p, &x) { None => o.push(0.0), Some(r) => { o.push(1.0); o.extend(r) } },
            2 => { let a = take(3, &mut i); let mu = if a[1] == 1.0 { Some(a[2]) } else { None };
                   match get_nth_moment(&x, &p, a[0] as i64, mu) { Ok(r) => { o.push(0.0); o.push(r) }, Err(e) => put_err(e, &mut o) } }
            3 => { let k = take(1, &mut i)[0] as usize; let pc = take(k, &mut i);
                   match get_nth_percentile(&x, &p, &pc) { Ok(r) => { o.push(0.0); o.push(r.len() as f64); o.extend(r) }, Err(e) => put_err(e, &mut o) } }
            _ => panic!(),
        }
    }
    let mut out = std::io::stdout().lock();
    out.write_all(&(t.len() as u64).to_le_bytes()).unwrap(); out.write_all(t.as_bytes()).unwrap();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
