"""Replay of scipy.fft rfft/irfft (pypocketfft, src/pocketfft.rs), next_fast_len(real=True), norm_fct (long double
1/N) and scipy.signal.correlate(method='fft', mode='full') for real float64 1-D inputs. Inputs: real flux rows of
the four binned SFrames (NaN-free segments), random normal/uniform/sparse data with huge dynamic range. Lengths:
every 5-smooth length up to 5000 plus random 5-smooth lengths up to 200000 (rfft and irfft, truncation and zero-padding),
correlate on random lengths 1..3000 and real-spectrum pairs. Bitwise comparison; lengths needing radix > 5 are
checked to be refused."""
import glob, struct, sys
from pathlib import Path
import numpy as np
import scipy.fft as sf
from scipy.signal import correlate
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"

DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::pocketfft::*;
fn main(){ let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
 let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
 let mut o = Vec::new(); let mut i = 0;
 let put = |o: &mut Vec<u8>, x: f64| o.extend(x.to_le_bytes());
 while i < v.len() { let op = v[i] as u64; let n = v[i+1] as usize; let m = v[i+2] as usize; let m2 = v[i+3] as usize; i += 4;
  match op {
   0 => { let x = &v[i..i+m]; i += m; match rfft(x, n) { Ok(r) => { put(&mut o, 0.0); put(&mut o, r.len() as f64); for (a, b2) in r { put(&mut o, a); put(&mut o, b2); } } Err(e) => { put(&mut o, if e.starts_with("Unsupported") { 2.0 } else { 1.0 }); put(&mut o, 0.0); } } }
   1 => { let c: Vec<(f64,f64)> = (0..m).map(|k| (v[i+2*k], v[i+2*k+1])).collect(); i += 2*m; match irfft(&c, n) { Ok(r) => { put(&mut o, 0.0); put(&mut o, r.len() as f64); for a in r { put(&mut o, a); } } Err(e) => { put(&mut o, if e.starts_with("Unsupported") { 2.0 } else { 1.0 }); put(&mut o, 0.0); } } }
   2 => { put(&mut o, 0.0); put(&mut o, 2.0); put(&mut o, next_fast_len_real(n) as f64); put(&mut o, norm_fct_inv(n)); }
   _ => { let a = &v[i..i+m]; i += m; let c = &v[i..i+m2]; i += m2; let r = correlate_full_fft(a, c).unwrap(); put(&mut o, 0.0); put(&mut o, r.len() as f64); for x in r { put(&mut o, x); } }
  } }
 std::io::stdout().write_all(&o).unwrap(); }
"""


def smooth(n):
    for p in (2, 3, 5):
        while n % p == 0: n //= p
    return n == 1


def main():
    from check_wls import native_driver
    rng = np.random.default_rng(31415)
    real = []
    for f in sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))):
        flux = fits.getdata(f, "FLUX").astype(float)
        for r in rng.choice(flux.shape[0], 6, replace=False):
            row = flux[r]; row = row[np.isfinite(row)]
            if row.size > 100: real.append(row)
    def sample(m):
        k = rng.integers(0, 5)
        if k == 0 and real:
            src = real[rng.integers(len(real))]
            if src.size >= m:
                s = rng.integers(0, src.size - m + 1); return src[s:s + m].copy()
        if k == 1: return rng.normal(0, 1, m) * 10.0 ** rng.uniform(-30, 30, m)
        if k == 2: x = np.zeros(m); x[rng.integers(0, m, max(1, m // 50))] = rng.normal(0, 1, max(1, m // 50)); return x
        return rng.uniform(-1, 1, m) if k == 3 else rng.normal(5, 2, m)
    lens = [n for n in range(1, 5001) if smooth(n)] + [int(x) for x in rng.choice([n for n in range(5001, 200001) if smooth(n)], 30, replace=False)]
    blob = bytearray(); want = []
    def add(op, n, m, m2, payload):
        blob.extend(struct.pack("<4d", op, n, m, m2)); blob.extend(np.asarray(payload, "<f8").tobytes())
    for n in lens:
        m = int(n + rng.integers(-n // 3 if n > 3 else 0, n // 3 + 2)); m = max(m, 1)
        x = sample(m)
        add(0, n, m, 0, x); want.append(("rfft", sf.rfft(x, n)))
        c = sf.rfft(sample(n), n) if rng.random() < 0.5 else (rng.normal(0, 1, n // 2 + 1) + 1j * rng.normal(0, 1, n // 2 + 1))
        mc = int(max(1, len(c) + rng.integers(-2, 3))); c = np.resize(c, mc) if mc <= len(c) else np.concatenate([c, rng.normal(0, 1, mc - len(c)) + 0j])
        add(1, n, mc, 0, np.column_stack([c.real, c.imag]).ravel()); want.append(("irfft", sf.irfft(c, n)))
    for n in list(range(1, 3000)) + [int(x) for x in rng.integers(3000, 10**6, 300)]:
        add(2, n, 0, 0, []); want.append(("nfl", np.array([sf.next_fast_len(n, True), float(np.longdouble(1) / np.longdouble(n))])))
    for n in (7, 11, 13, 14, 49, 77, 98, 1001):
        add(0, n, n, 0, sample(n)); want.append(("refuse", None))
    for _ in range(400):
        a = sample(int(rng.integers(1, 3000))); b = sample(int(rng.integers(1, 3000)))
        add(3, 0, a.size, b.size, np.concatenate([a, b])); want.append(("corr", correlate(a, b, method="fft")))
    for _ in range(40):
        a = real[rng.integers(len(real))]; b = real[rng.integers(len(real))][: int(rng.integers(50, 2000))]
        w = np.hanning(a.size)
        add(3, 0, a.size, b.size, np.concatenate([a * w, b])); want.append(("corr", correlate(a * w, b, method="fft")))
    with native_driver(None, DRIVER) as run:
        raw = np.frombuffer(run(bytes(blob)), "<f8")
    p = 0; counts = {}
    for k, (kind, w) in enumerate(want):
        status, ln = raw[p], int(raw[p + 1]); p += 2
        if kind == "refuse":
            if status != 2: print("MISMATCH refuse", k); sys.exit(1)
            counts[kind] = counts.get(kind, 0) + 1; continue
        if status != 0: print("MISMATCH status", k, kind, status); sys.exit(1)
        if kind == "rfft":
            gg = raw[p:p + 2 * ln].reshape(-1, 2); p += 2 * ln; g = np.empty(ln, complex); g.real = gg[:, 0]; g.imag = gg[:, 1]
            ok = g.size == w.size and np.array_equal(g.real.view("u8"), w.real.view("u8")) and np.array_equal(g.imag.view("u8"), w.imag.view("u8"))
        else:
            g = raw[p:p + ln]; p += ln
            ok = g.size == w.size and np.array_equal(g.view("u8"), np.asarray(w, "<f8").view("u8"))
        if not ok and kind == "rfft":
            d = np.flatnonzero((g.real.view("u8") != w.real.view("u8")) | (g.imag.view("u8") != w.imag.view("u8")))
            print("MISMATCH rfft", k, d[:8], g[d][:4], w[d][:4]); np.save(Path(__import__("os").environ["TMPDIR"]) / "bad_x.npy", np.frombuffer(bytes(blob), "<f8")); sys.exit(1)
        if not ok:
            bad = np.flatnonzero(g.view("u8") != np.asarray(w).view("u8")) if g.size == np.asarray(w).size and kind != "rfft" else []
            print("MISMATCH", k, kind, g.size, np.asarray(w).size, bad[:5]); sys.exit(1)
        counts[kind] = counts.get(kind, 0) + 1
    print(f"pocketfft real transforms: {counts}, all bitwise identical ({len(lens)} 5-smooth lengths, max {max(lens)})")


if __name__ == "__main__":
    main()
