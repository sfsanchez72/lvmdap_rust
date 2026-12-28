"""Check EmissionLinesRND._WLS_models, mutated inputs and the following RNG draws."""
import sys
from types import SimpleNamespace

import numpy as np

from check_wls import native_driver, reference


DRIVER = r"""
use lvmdap_rs::{rng, emission_rnd};
use std::io::{Read, Write};
fn main() {
    let mut rng = rng::LegacyRandomState::new(2612202058);
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).unwrap();
    let mut v = data.chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap()));
    let mut out = std::io::stdout().lock();
    while let Some(m) = v.next() {
        let n = v.next().unwrap() as usize;
        let k = v.next().unwrap() as usize;
        let y: Vec<_> = v.by_ref().take(n).collect();
        let sigma: Vec<_> = v.by_ref().take(k).collect();
        let mut rows: Vec<Vec<_>> = (0..m as usize).map(|_| v.by_ref().take(n).collect()).collect();
        let (model, coeff) = emission_rnd::wls_models(&y, &sigma, &mut rows, &mut rng).unwrap();
        let next = [rng.gauss(), rng.random_sample()];
        for value in model.into_iter().chain(coeff).chain(rows.into_iter().flatten()).chain(next) {
            out.write_all(&value.to_ne_bytes()).unwrap();
        }
    }
}
"""


def cases():
    gen = np.random.default_rng(490)
    for n in (1, 2, 3, 17, 64, 129, 200, 203, 4487):
        for m in (1, 2, 3, 6):
            if m > n:
                continue
            for sigma in (np.zeros(n), gen.uniform(.1, 2., n), np.array([.5])):
                yield gen.normal(size=n), gen.normal(size=(m, n)), sigma
    for row in ([0., -0., 0.], [np.nan, np.inf, 1., 1e-320, -1.], [1., 1., 1.]):
        y = np.ones(len(row))
        y[-1] = np.inf
        yield y, np.array([row]), np.array([0.])
    yield np.ones(7), np.ones((3, 7)), np.array([1.])


def main():
    ns = reference(sys.argv[1], "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats", "WLS_invmat"},
                   {"np": np, "_STATS_POS": {"median": 2}})
    method = reference(sys.argv[1], "lvmdap/pyFIT3D/modelling/gas.py", {"_WLS_models"},
                       ns, "EmissionLinesRND")["_WLS_models"]
    np.random.seed(2612202058)
    inputs, expected = [], []
    with np.errstate(all="ignore"):
        for y, rows, sigma in cases():
            inputs.extend(([*rows.shape, sigma.size], y, sigma, rows.ravel().copy()))
            obj = SimpleNamespace(wavelength=np.arange(len(y)), flux_fit=y, sigma_flux=sigma)
            model, coeff = method(obj, list(rows))
            expected.append(np.r_[model, coeff, rows.ravel(), np.random.randn(), np.random.rand()])
    with native_driver(None, DRIVER) as run:
        result = np.frombuffer(run(np.concatenate(inputs).astype(float).tobytes()), dtype=float)
    for i, want in enumerate(expected):
        got, result = result[:want.size], result[want.size:]
        assert got.size == want.size
        finite = ~np.isnan(want)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_array_equal(got[finite].view("u8"), want[finite].view("u8"), err_msg=str(i))
    assert not result.size
    print(f"{len(expected)} random fits matched, including row mutations and subsequent Gaussian and uniform draws")


if __name__ == "__main__":
    main()
