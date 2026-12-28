"""Replay the pinned get_tofit and vectorize_pars bodies against the Rust implementation."""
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
methods = [n for n in cls.body if getattr(n, "name", "") in ("get_tofit", "vectorize_pars", "list_pars")]
exec(compile(ast.Module(body=methods, type_ignores=[]), module, "exec"))

def vec(rows, render):
    return "vec![" + ",".join("vec![" + ",".join(map(render, row)) + "]" for row in rows) + "]"

def bits(v):
    return f"f64::from_bits({v.view(np.uint64)}u64)"

cases = []
rng = np.random.default_rng(392)
for n in range(40):
    rows = [np.array([-0., np.nan, np.inf, 3.]), rng.normal(size=n), np.array([])]
    masks = [rng.random(len(r)) < .5 for r in rows]
    links = [rng.integers(-1, 2, len(r)) for r in rows]
    masks[0] = np.array([True])
    links[0] = np.array([-1, -1, -1, 1])
    if n == 1:
        masks.pop()
    if n == 2:
        links[0] = np.array([1, 2])
    obj = SimpleNamespace(guess=rows, to_fit=masks, links=links)
    if n == 3:
        masks[:] = [np.zeros_like(m, dtype=bool) for m in masks]
    obj.get_tofit = get_tofit.__get__(obj)
    args = ", ".join("&" + vec(data, fmt) for data, fmt in
                     [(rows, bits), (masks, lambda x: str(x).lower()), (links, str)])
    for size in (0, 1, sum(map(len, rows)), sum(map(len, rows))+1):
        vector = np.arange(size, dtype=float)
        call = f"list_pars(&{vec([vector], bits)}[0], &{vec(masks, lambda x: str(x).lower())}, &{vec(links, str)})"
        try:
            expected = list_pars(obj, vector)
        except ValueError:
            cases.append(f"assert!({call}.is_err());")
        else:
            output = vec(expected, lambda v: f"{v.view(np.uint64)}u64")
            cases.append(f"assert_eq!(as_bits({call}.unwrap().into_iter().map(|r| r.to_vec()).collect()), {output});")
    for only in (True, False):
        call = f"vectorize_pars({args}, {str(only).lower()})"
        try:
            vector = vectorize_pars(obj, rows, only)
        except (IndexError, ValueError):
            cases.append(f"assert!({call}.is_err());")
        else:
            values = vec([vector], lambda v: f"{v.view(np.uint64)}u64")
            cases.append(f"assert_eq!(as_bits(vec![{call}.unwrap()]), {values});")
    try:
        expected = get_tofit(obj, rows if n % 2 else None)
    except (IndexError, ValueError):
        cases.append(f"assert!(get_tofit({args}).is_err());")
    else:
        output = vec(expected, lambda v: f"{v.view(np.uint64)}u64")
        cases.append(f"assert_eq!(as_bits(get_tofit({args}).unwrap()), {output});")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "replay.rs"
    path.write_text(f'#[path="{root}/src/emission_config.rs"] mod config;\n' + """
use config::{get_tofit, vectorize_pars, list_pars};
fn as_bits(rows: Vec<Vec<f64>>) -> Vec<Vec<u64>> {
    rows.iter().map(|r| r.iter().map(|x| x.to_bits()).collect()).collect()
}
fn main() {
    assert!(vectorize_pars(&[], &[], &[], false).is_err());
    assert!(vectorize_pars(&[], &[], &[], true).is_err());
""" + "\n".join(cases) + "}")
    subprocess.run(["rustc", "--edition=2021", path, "-o", path.with_suffix("")], check=True)
    subprocess.run([path.with_suffix("")], check=True)
print(len(cases), "parameter conversion oracle cases passed")
