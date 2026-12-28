"""Replay the unchanged pinned analysis.stats.gaussian_kernel in isolation."""
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

root = Path(__file__).resolve().parents[2]
path = "lvmdap/analysis/stats.py"
source = (Path(sys.argv[1]) / path).read_bytes()
row = next(r.split("\t") for r in (root/"port/modules.tsv").read_text().splitlines() if r.startswith(path+"\t"))
assert hashlib.sha256(source).hexdigest() == row[-1]
node = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "gaussian_kernel")
exec(compile(ast.Module([node], []), path, "exec"))
cases = [(s, h) for s in (0., -0., np.nan, np.inf, -1., .001, .5, 1., 3.14159, 20., 1e200)
         for h in (-3, 0, 1, 5, 50, 64, 125)]
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)/"main.rs"
    p.write_text(f'#[path="{root}/src/npcompat.rs"] mod npcompat;\n#[path="{root}/src/analysis_stats.rs"] mod analysis_stats;\n'+
                 'fn main(){ use std::io::Write; let a:Vec<_>=std::env::args().collect(); for x in analysis_stats::gaussian_kernel(a[1].parse().unwrap(),a[2].parse().unwrap()){std::io::stdout().write_all(&x.to_le_bytes()).unwrap();}}')
    subprocess.run(["rustc","-Adead_code","--edition=2021",p,"-o",p.with_suffix("")],check=True)
    worst = 0.
    for sigma, width in cases:
        with np.errstate(all="ignore"):
            ref = gaussian_kernel(sigma, width)
        actual = np.frombuffer(subprocess.check_output([p.with_suffix(""), str(sigma), str(width)]), dtype="<f8")
        assert actual.shape == ref.shape
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(ref))
        np.testing.assert_allclose(actual, ref, rtol=2e-15, atol=0, equal_nan=True)
        finite = np.isfinite(ref)
        if finite.any():
            worst = max(worst, float(np.max(np.abs(actual[finite]-ref[finite]))))
print(f"{len(cases)} pinned cases passed; maximum absolute difference {worst:.4g}")
