"""Replay the unchanged pinned _set_linkings body against the Rust implementation."""
import ast
from copy import deepcopy as copy
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parents[2]
module = "lvmdap/pyFIT3D/common/gas_tools.py"
source = (Path(sys.argv[1]) / module).read_bytes()
assert hashlib.sha256(source).hexdigest() in next(
    line for line in (root / "port/modules.tsv").read_text().splitlines() if line.startswith(module + "\t"))
cls = next(node for node in ast.parse(source).body if getattr(node, "name", "") == "ConfigEmissionModel")
method = next(node for node in cls.body if getattr(node, "name", "") == "_set_linkings")
exec(compile(ast.Module(body=[method], type_ignores=[]), module, "exec"))

def vec(rows, render):
    return "vec![" + ",".join("vec![" + ",".join(map(render, row)) + "]" for row in rows) + "]"

def bits(v):
    return f"f64::from_bits({v.view(np.uint64)}u64)"

cases = []
rng = np.random.default_rng(349)
for n in range(64):
    kinds = ["eline", "eline", "eline", "poly1d"]
    rows = rng.normal(size=(4, 9))
    rows[0, :3] = [-0., np.inf, np.nan]
    links = rng.integers(-1, 5, size=rows.shape)
    links[:, 3] = [2, 1, 2, 999]  # forward, backward, chained, ignored
    links[0, 4] = -2
    values = rng.normal(size=rows.shape)
    ops = rng.integers(0, 2, size=rows.shape).astype(float)
    ops[3] = 99.
    if n % 8 == 0:
        links[1, 1] = 5
    elif n % 8 == 1:
        links[0, 1] = 1
        ops[0, 1] = -3.
    obj = SimpleNamespace(guess=list(rows), n_models=len(kinds), model_types=kinds,
                          links=links, pars_0=values, pars_1=ops)
    args = ", ".join(["&input", '&["eline","eline","eline","poly1d"]',
                      "&" + vec(links, str), "&" + vec(values, bits), "&" + vec(ops, bits)])
    case = f"let input = {vec(rows, bits)}; let before = as_bits(&input); let result = set_linkings({args});"
    try:
        expected = _set_linkings(obj, list(rows) if n % 2 else None)
    except IndexError:
        case += "assert_eq!(result, Err(LinkError::Index));"
    except ValueError:
        case += "assert_eq!(result, Err(LinkError::UnsupportedOperator(-3.)));"
    else:
        output = vec(expected, lambda v: f"{v.view(np.uint64)}u64")
        case += f"assert_eq!(as_bits(&result.unwrap()), {output});"
    cases.append(f"fn case_{n}() {{ {case} assert_eq!(as_bits(&input), before); }}")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "replay.rs"
    path.write_text(f'#[path="{root}/src/emission_links.rs"] mod config;\n' + """
use config::{set_linkings, LinkError};
fn as_bits(rows: &[Vec<f64>]) -> Vec<Vec<u64>> {
    rows.iter().map(|r| r.iter().map(|x| x.to_bits()).collect()).collect()
}
""" + "\n".join(cases) + "\nfn main() {" + "".join(f"case_{n}();" for n in range(len(cases))) + "}")
    subprocess.run(["rustc", "--edition=2021", path, "-o", path.with_suffix("")], check=True)
    subprocess.run([path.with_suffix("")], check=True)
print(len(cases), "_set_linkings oracle cases passed")
