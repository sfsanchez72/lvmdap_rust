"""Independent replay of gas_width.blend_groups (DeepSeek candidate) on real LVM line sets.

Centers are catalogue lines redshifted by random velocities; inst_sigma is the real per-fibre LSF (sigma) at
each center from binned SFrames; n_resolution spans 0.5-6. Repeated centres (catalogue duplicates, doublets at one centre, NaN) are
included: np.argsort tie order is replicated (D8; formerly avoided under D7).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_linked_lines import frames
from check_flux_elines import STRONG
from check_pm_reconstruct import WEAK


def main():
    ref, root = sys.argv[1], sys.argv[2]
    src = (Path(ref) / "lvmdap/gas_width.py").read_text()
    assert "FWHM_PER_SIGMA = 2.354" in src
    g = {"np": np, "FWHM_PER_SIGMA": 2.354}
    reference(ref, "lvmdap/gas_width.py", {"blend_groups"}, g)
    gen = np.random.default_rng(2217)
    rest_all = np.array(sorted({w for w, _ in STRONG + WEAK}))
    stream, want, n = [], [], 0
    ntie = [0]
    for name, wave, flux, err, lsf in frames(root):
        for _ in range(250):
            fib = int(gen.integers(lsf.shape[0]))
            k = int(gen.integers(0, len(rest_all) + 1))
            rest = gen.permutation(rest_all)[:k]
            centers = rest * (1 + gen.uniform(-300, 300) / 299792.458)
            if _ % 3 == 0 and k > 1:  # ties: duplicate a random subset of centres (and a NaN every 15th call)
                dup = gen.integers(0, k, int(gen.integers(1, k + 1)))
                centers = np.concatenate([centers, centers[dup]])[gen.permutation(k + dup.size)]
                if _ % 15 == 0:
                    centers[int(gen.integers(centers.size))] = np.nan
                k = centers.size
                ntie[0] += 1
            inst = np.interp(centers, wave, lsf[fib])
            nres = float(gen.uniform(0.5, 6.0))
            groups = g["blend_groups"](centers, inst, nres)
            stream += [k, *centers, *inst, nres]
            idx = np.concatenate(groups) if groups else np.zeros(0, int)
            want += [len(idx), *idx.astype(float), len(groups), *[float(len(x)) for x in groups]]
            n += 1
    with native_driver(None, DRIVER) as run:
        raw = run(np.array(stream, float).tobytes())
    got = np.frombuffer(raw, dtype=float)
    want = np.array(want, float)
    if got.size != want.size or np.any(got != want):
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"{n} blend_groups calls on real LVM LSFs matched exactly ({want.size} values; {ntie[0]} calls with repeated centres)")


DRIVER = r"""
use lvmdap_rs::local_candidates::blend_groups::blend_groups; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let k = v[i] as usize; i += 1;
        let c = v[i..i + k].to_vec(); i += k; let s = v[i..i + k].to_vec(); i += k; let nr = v[i]; i += 1;
        let (idx, len) = blend_groups(&c, &s, nr);
        o.push(idx.len() as f64); o.extend(idx.iter().map(|x| *x as f64)); o.push(len.len() as f64); o.extend(len.iter().map(|x| *x as f64));
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
