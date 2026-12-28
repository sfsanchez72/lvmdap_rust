"""Bitwise WLS replay against the hash-checked 2.1.6 function and its BLAS."""
import ast
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def reference(directory, module, names, namespace, class_name=None):
    source = (Path(directory) / module).read_bytes()
    expected = next(r for r in (ROOT / "port/modules.tsv").read_text().splitlines()
                    if r.startswith(module + "\t"))
    if sha256(source).hexdigest() not in expected:
        # Owner decision D8 (25 Dec 2026): with LVMDAP_REF_PATCH=D8, a reference copy whose only change is the
        # documented get_ratio / SPS_subtract_continuum line (twice) is accepted: undoing exactly that change must
        # give the pinned hash.
        patched = b"ratio = np.divide(res_min, model, out=np.zeros_like(res_min), where=model>0) + 1"
        original = b"ratio = np.divide(res_min, model, where=model>0) + 1"
        assert (os.environ.get("LVMDAP_REF_PATCH") == "D8" and module == "lvmdap/modelling/synthesis.py"
                and source.count(patched) == 2 and source.count(original) == 0
                and sha256(source.replace(patched, original)).hexdigest() in expected), "reference source hash"
    body = ast.parse(source).body
    if class_name is not None:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == class_name)
    nodes = [node for node in body if getattr(node, "name", "") in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), module, "exec"), namespace)
    return namespace


@contextmanager
def native_driver(modules, code, features="openblas64"):
    # Link the same native library as NumPy, without loading Python in Rust.
    library, = (Path(np.__file__).resolve().parents[1] / "numpy.libs").glob("libscipy_openblas64_*.so")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "libscipy_openblas64_.so").symlink_to(library)
        # SciPy's own LP64 OpenBLAS/LAPACK (scipy.linalg); linked only if referenced.
        import scipy
        scipy_lib, = (Path(scipy.__file__).resolve().parents[1] / "scipy.libs").glob("libscipy_openblas-*.so")
        (Path(tmp) / "libscipy_openblas.so").symlink_to(scipy_lib)
        src = Path(tmp) / "main.rs"
        args = []
        if modules is None:
            target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve()
            messages = subprocess.check_output(
                ["cargo", "build", "--release", "--locked", "--offline", "--lib",
                 "--message-format=json", "--features", features, "--target-dir", target],
                cwd=ROOT, text=True)
            # Cargo layouts differ across releases. Use the actual artifact paths.
            deps = {Path(p).parent for line in messages.splitlines()
                    for p in json.loads(line).get("filenames", ()) if p.endswith((".rlib", ".so"))}
            for dep in sorted(deps):
                args.extend(["-L", f"dependency={dep}"])
            args.extend(["--extern", f"lvmdap_rs={target}/release/liblvmdap_rs.rlib"])
        src.write_text("".join(f'#[path="{ROOT}/src/{m}.rs"] mod {m};\n' for m in modules or ()) + code)
        exe = src.with_suffix("")
        # Vendored Qhull 8.0.2 (feature qhull, owner decision of 25 Dec 2026).
        qhull_lib = ROOT / "vendor" / "qhull-8.0.2" / "lib"
        subprocess.run(["rustc", "--edition=2021", "-Adead_code", "-O", "-L", f"native={tmp}",
                        "-L", f"native={qhull_lib}", *args, src, "-o", exe], check=True)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1",
                   LD_LIBRARY_PATH=f"{library.parent}:{scipy_lib.parent}:{qhull_lib}")
        yield lambda data, *extra_args: subprocess.check_output([exe, *extra_args], input=data, env=env)


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    assert_eq!(wls::wls_invmat(&[], &[], None).unwrap_err(), wls::Error::Shape);
    assert_eq!(wls::wls_invmat(&[1.,2.], &[1.], None).unwrap_err(), wls::Error::Shape);
    assert_eq!(wls::wls_invmat(&[1.], &[1.], Some(&[])).unwrap_err(), wls::Error::Shape);
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).unwrap();
    let mut v = data.chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap()));
    let mut out = std::io::stdout().lock();
    while let Some(m) = v.next() {
        let n = v.next().unwrap() as usize;
        let weighted = v.next().unwrap() == 1.;
        let y: Vec<_> = v.by_ref().take(n).collect();
        let a: Vec<_> = v.by_ref().take(m as usize*n).collect();
        let dy: Vec<_> = v.by_ref().take(if weighted {n} else {0}).collect();
        let fit = wls::wls_invmat(&y, &a, weighted.then_some(&dy)).unwrap();
        let flag = if fit.used_pinv {1.0} else {0.0};
        for value in [flag].into_iter().chain(fit.model).chain(fit.coeffs) {
            out.write_all(&value.to_ne_bytes()).unwrap();
        }
    }
}
"""


def cases():
    rng = np.random.default_rng(536)
    for m in (1, 2, 3, 4, 5, 9, 17):
        for n in (m, m + 1, 31, 64, 127, 128, 129, 257, 1025, 4487):
            a = rng.normal(size=(m, n))
            y = rng.normal(1, 0.3, n)
            for dy in (None, rng.uniform(0.1, 2, n)):
                yield y, a, dy
    # Duplicating a row need not produce a zero pivot in floating point.
    # The decision to use pinv must come from LAPACK's return code.
    for m in (2, 3, 5, 6, 8, 16):
        for n in (3, 43, 129):
            a = rng.normal(size=(m, n))
            a[-1] = a[0]
            y = rng.normal(size=n)
            for dy in (None, rng.uniform(-1., 2., n)):
                yield y, a, dy
    for a in ([[1, 2], [2, 4]], [[1, 2, 3], [4, 5, 6]],
              [[0, 0, 0], [0, 0, 0]], [[1, 1, 1], [1, 1, 1], [0, 0, 0]],
              [[1, 1, 1], [1, 1, 1.00001]], [[1], [0]], [[2]]):
        a = np.array(a, dtype=float)
        n = a.shape[1]
        for dy in (None, np.arange(1., n+1), np.zeros(n)):
            yield 3 * np.arange(1., n+1), a, dy
    wave = np.arange(3900., 4000., 0.5)
    a = np.array([np.exp(-0.5*((wave - center)/1.2)**2) for center in (3933.7, 3968.5)]
                 + [np.ones_like(wave)])
    for dy in (None, rng.uniform(0.1, 2, wave.size)):
        for y in (np.array([-1.7, -0.6, 5.0]) @ a, np.zeros_like(wave)):
            yield y, a, dy


def main():
    wls = reference(sys.argv[1], "lvmdap/pyFIT3D/common/stats.py", {"WLS_invmat"},
                    {"np": np})["WLS_invmat"]
    inputs, expected = [], []
    with np.errstate(all="ignore"):
        for y, a, dy in cases():
            with patch.object(np.linalg, "pinv", wraps=np.linalg.pinv) as pinv:
                model, coeffs = wls(y, a, dy)
            inputs.extend(([*a.shape, int(dy is not None)], y, a.ravel(), [] if dy is None else dy))
            expected.append(((a.shape, dy is not None), np.r_[pinv.call_count, model, coeffs]))
    with native_driver(("npcompat", "wls"), DRIVER) as run:
        actual = np.frombuffer(run(np.concatenate(inputs).astype(float).tobytes()), dtype=float)
    errors = []
    for label, want in expected:
        got, actual = actual[:want.size], actual[want.size:]
        assert got.size == want.size and got[0] == want[0], (label, got[:1], want[0])
        mismatch = (got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))
        if mismatch.any():
            i = mismatch.argmax()
            errors.append((label, int(i), float(want[i]), float(got[i])))
    assert actual.size == 0
    assert not errors, (len(errors), errors[:8])
    print(f"{len(expected)} WLS fits matched including {sum(int(x[0]) for _, x in expected)}"
          " pseudoinverses, finite bits and NaN positions")


if __name__ == "__main__":
    main()
