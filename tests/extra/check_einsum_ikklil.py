"""np.einsum('ik,kl,il->i', A, C, A) and NumPy matmul dispatch against src/linked_lines.rs.

The einsum summation order depends on NumPy's buffered nditer (axis ordering by operand strides, coalescing,
buffer core size and chunking, outstride0 vs generic kernels). Entries are taken from the real LVM frame
m_lvmSCFrame-00006109 (scaled), covariances are Gram matrices of real-spectrum blocks, and the C operand is
contiguous, a leading block or a trailing block of a larger matrix (row strides as in fit_linked_lines).
Shapes cover n, k = 1..12 plus larger sizes that cross the 8192-element buffer. matmul is checked for every
special-case branch (dot, no-BLAS, gemv both ways, gemm). All results are compared bit for bit.
"""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver

ROOT = Path(__file__).resolve().parents[2]


def main():
    F = np.asarray(fits.getdata(ROOT / "tests/reference/_examples/data/m_lvmSCFrame-00006109.fits"), float).ravel()
    F = F[np.isfinite(F)]
    gen = np.random.default_rng(2212)

    def block(r, c):
        s = int(gen.integers(0, F.size - r * c))
        return F[s:s + r * c].reshape(r, c) * gen.uniform(0.01, 3.0)

    shapes = [(n, k) for n in range(1, 13) for k in range(1, 13)] + [(40, 30), (3, 60), (9, 95), (100, 9), (1, 91), (91, 1)]
    stream, want, count = [], [], 0
    for n, k in shapes:
        for extra, pos in [(0, "full"), (2, "head"), (3, "tail")]:
            a = block(n, k)
            g = block(k + extra + 4, k + extra)
            big = g.T @ g
            c = big if pos == "full" else (big[:k, :k] if pos == "head" else big[extra:, extra:])
            off = 0 if pos != "tail" else extra * (k + extra) + extra
            want.extend(np.einsum("ik,kl,il->i", a, c, a))
            stream += [0, n, k, k + extra, off, *a.ravel(), *big.ravel()]
            count += 1
    mm = 0
    for m, k, n in [(1, 1, 1), (1, 5, 1), (1, 1, 4), (4, 1, 1), (3, 1, 5), (1, 6, 7), (8, 6, 1), (9, 7, 5), (2, 2, 2),
                    (0, 3, 2), (3, 0, 2), (60, 4, 3), (5, 40, 1), (1, 40, 30)]:
        a, b = block(m, k) if m * k else np.zeros((m, k)), block(k, n) if k * n else np.zeros((k, n))
        want.extend((a @ b).ravel())
        stream += [1, m, k, n, *a.ravel(), *b.ravel()]
        mm += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), float)
    want = np.array(want, float)
    if got.size != want.size or np.any(got.view("u8") != want.view("u8")):
        k = min(got.size, want.size)
        b = np.flatnonzero(got[:k].view("u8") != want[:k].view("u8"))
        print("size", got.size, want.size, "mismatches", b.size, b[:3]); sys.exit(1)
    print(f"{count} einsum('ik,kl,il->i') layouts and {mm} matmul shapes on real-spectrum values matched bit-exactly "
          f"({want.size} values)")


DRIVER = r"""
use lvmdap_rs::linked_lines::{einsum_ik_kl_il, matmul}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize; let mut o = vec![];
    while i < v.len() {
        if v[i] == 0.0 {
            let (n, k, ld, off) = (v[i + 1] as usize, v[i + 2] as usize, v[i + 3] as usize, v[i + 4] as usize); i += 5;
            let a = v[i..i + n * k].to_vec(); i += n * k;
            let big = v[i..i + ld * ld].to_vec(); i += ld * ld;
            o.extend(einsum_ik_kl_il(&a, n, k, k, &big, off, ld));
        } else {
            let (m, k, n) = (v[i + 1] as usize, v[i + 2] as usize, v[i + 3] as usize); i += 4;
            let a = v[i..i + m * k].to_vec(); i += m * k;
            let bb = v[i..i + k * n].to_vec(); i += k * n;
            o.extend(matmul(&a, m, k, &bb, n));
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
