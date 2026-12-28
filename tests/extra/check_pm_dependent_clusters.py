"""Replay of pek_tools_PM_dependent._clusters (code identical to pek_tools._clusters apart from the docstring)
against the verified Rust pek_tools::clusters, on the real strong+weak line catalogue (Table, float64 and float32
'wl' columns), random catalogue subsets in shuffled order and production-like span/gap limits. Repeated
wavelengths (catalogue duplicates and explicitly duplicated lines) are included: np.argsort tie order is replicated
(D8; formerly excluded under D7)."""
import ast
import sys
from pathlib import Path
import numpy as np
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_flux_elines import STRONG
from check_pm_reconstruct import WEAK


def main():
    ref = sys.argv[1]
    R = Path(ref) / "lvmdap"
    def code(f, line):
        n = next(n for n in ast.parse((R / f).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_clusters" and n.lineno == line)
        if ast.get_docstring(n): n.body = n.body[1:]
        return ast.dump(ast.Module(body=n.body, type_ignores=[])) + ast.dump(n.args)
    assert code("pek_tools.py", 168) == code("pek_tools_PM_dependent.py", 138)
    g = {"np": np}
    reference(ref, "lvmdap/pek_tools_PM_dependent.py", {"_clusters"}, g)
    lines = STRONG + WEAK
    gen = np.random.default_rng(2227)
    stream, want, n = [], [], 0
    ntie = 0
    for _ in range(400):
        k = int(gen.integers(1, len(lines) + 1))
        sub = [lines[i] for i in gen.permutation(len(lines))[:k]]
        wl = np.array([w for w, _ in sub], float)
        if _ % 2 == 0:  # duplicate some lines so that ties are frequent
            extra = [sub[i] for i in gen.integers(0, k, int(gen.integers(1, k + 1)))]
            sub = [sub[i] for i in gen.permutation(k)] + extra
            sub = [sub[i] for i in gen.permutation(len(sub))]
            wl = np.array([w for w, _ in sub], float)
        ntie += len(np.unique(wl)) != wl.size
        tab = Table({"id": [nm for _, nm in sub], "wl": wl.astype(np.float32) if gen.random() < 0.3 else wl})
        span, gap = float(gen.choice([20.0, 40.0, 80.0, 150.0])), float(gen.choice([5.0, 15.0, 30.0, 60.0]))
        groups = g["_clusters"](tab, span, gap)
        w64 = np.asarray(tab["wl"], dtype=float)
        stream += [w64.size, *w64, span, gap]
        want += [len(groups)] + [x for gr in groups for x in (len(gr), *gr)]
        n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want, float)
    if got.size != want.size or np.any(got != want):
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"{n} pek_tools_PM_dependent._clusters calls on the real catalogue matched exactly ({want.size} values; {ntie} with repeated wavelengths)")


DRIVER = r"""
use lvmdap_rs::pek_tools::clusters; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1; let w = v[i..i + n].to_vec(); i += n; let (s, g) = (v[i], v[i + 1]); i += 2;
        let gr = clusters(&w, s, g).unwrap();
        o.push(gr.len() as f64);
        for x in &gr { o.push(x.len() as f64); o.extend(x.iter().map(|y| *y as f64)); }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
