"""Data parity of pyFIT3D tools.ReadDatacubes.plot_maps and its _plot_* methods (matplotlib) and
src/plot_cube_maps.rs::cube_map_figures (the kuva input).

Inputs (read-only): the real pyPipe3D products used by check_readdatacubes.py: NGC2916 (CALIFA: float32 SSP, float64
ELINES/SFH, flux_elines, indices) and the MUSE NGC4030/NGC2906 directories (SSP + flux_elines only, so the SFH step
raises). Cases: plot_maps() (all maps), each datacube by name, and an unknown name.
Matplotlib comes from a read-only conda environment (MPL_PY, default lvmdap-2.1.5); capture in
plot_capture_cube_maps.py.
Compared exactly, per saved figure in order: path, savefig kwargs (none), size (_figsize_default), two axes (map and
appended colour bar), title text and size 10, image dtype class, origin 'lower', shape, sha256 of the float64 bits,
norm limits (np.percentile 2/98 bits), colour-bar label text / size 10 / labelpad 10 (or no label), tick label
size 10 on both axes; and the exception text that stopped plot_maps.
Usage: check_cube_maps.py REF
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from check_wls import native_driver

MPL_PY = os.environ.get("MPL_PY", str(Path.home() / "miniconda3/envs/lvmdap-2.1.5/bin/python3"))
HERE = Path(__file__).resolve().parent
DIRS = [("NGC2916", os.path.expanduser("~") + "/sda2/code/python/py-pipe-4-u.251120/examples/IFS_analysis/out/NGC2916"),
        ("NGC4030", os.path.expanduser("~") + "/sda2/code/python/newHIIExplorer.200923/MUSE"),
        ("NGC2906", os.path.expanduser("~") + "/sda2/code/python/newHIIExplorer.200923/MUSE")]

RUST = r"""
use std::io::Read;
use lvmdap_rs::fit3d_readdatacubes::ReadDatacubes;
use lvmdap_rs::plot_cube_maps::cube_map_figures;
fn hx(s: &str) -> String { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
fn st(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn bits(v: &[f64]) -> String { v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",") }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    for l in inp.lines() {
        let p: Vec<&str> = l.split(' ').collect();
        let (name, dir) = (st(p[0]), st(p[1]));
        let dc = if p[2] == "N" { None } else { Some(st(p[2])) };
        let r = ReadDatacubes::new(&name, Some(&dir), None, None, None, None, None, None).unwrap();
        let (figs, err) = cube_map_figures(&r, dc.as_deref());
        println!("CASE {} {}", figs.len(), err.as_deref().map(hx).unwrap_or("N".into()));
        for f in &figs {
            println!("F {} {} {} {} {} {} {}", hx(&f.file), hx(&f.title), f.cbar_label.as_deref().map(hx).unwrap_or("N".into()),
                     bits(&[f.vmin, f.vmax]), f.ny, f.nx, bits(&f.data));
        }
    }
}
"""


def hb(v):
    return f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}"


def unhex(s):
    return bytes.fromhex(s[1:]).decode()


def main():
    ref = sys.argv[1]
    cases = [dict(name=n, dir=d, datacube=None) for n, d in DIRS]
    cases += [dict(name="NGC2916", dir=DIRS[0][1], datacube=k) for k in ("SSP", "SFH", "ELINES", "indices", "flux_elines", "all", "bogus")]
    cases += [dict(name="NGC4030", dir=DIRS[1][1], datacube="flux_elines")]
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    cj = tmp / "cases.json"; cj.write_text(json.dumps(cases))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["MPLBACKEND"] = "Agg"; env["MPLCONFIGDIR"] = str(tmp)
    py = json.loads(subprocess.check_output([MPL_PY, "-I", str(HERE / "plot_capture_cube_maps.py"), ref, str(cj)], env=env))
    h = lambda s: "x" + s.encode().hex()
    lines = [" ".join([h(c["name"]), h(c["dir"]), "N" if c["datacube"] is None else h(c["datacube"])]) for c in cases]
    with native_driver(None, RUST, features="openblas64 plots") as run:
        out = run(("\n".join(lines) + "\n").encode()).decode().splitlines()
    rs, q = [], 0
    while q < len(out):
        t = out[q].split(" "); q += 1
        n = int(t[1]); figs = []
        for _ in range(n):
            f = out[q].split(" "); q += 1
            figs.append({"path": unhex(f[1]), "title": unhex(f[2]), "cbar": None if f[3] == "N" else unhex(f[3]), "norm": f[4].split(","),
                         "shape": [int(f[5]), int(f[6])], "sha": hashlib.sha256(f[7].encode()).hexdigest()})
        rs.append({"figs": figs, "err": None if t[2] == "N" else unhex(t[2])})
    with open(os.devnull, "w"):
        pass
    sizes = json.loads(subprocess.check_output([MPL_PY, "-I", "-c",
        "import sys,json,struct;import numpy as np;import ast;from pathlib import Path;g={'np':np};"
        "t=ast.parse(Path(sys.argv[1],'lvmdap/pyFIT3D/common/constants.py').read_text());"
        "exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.Assign)],type_ignores=[]),'c','exec'),g);"
        "print(json.dumps([f\"{struct.unpack('=Q',struct.pack('=d',float(v)))[0]:016x}\" for v in g['_figsize_default']]))", ref], env=env))
    bad = nfig = 0
    for i, (p, r) in enumerate(zip(py, rs)):
        d = []
        if p["err"] != r["err"]: d.append(f"err py {p['err']} rs {r['err']}")
        if len(p["figs"]) != len(r["figs"]): d.append(f"nfigs {len(p['figs'])}/{len(r['figs'])}")
        for k, (a, e) in enumerate(zip(p["figs"], r["figs"])):
            nfig += 1
            exp = {"path": e["path"], "kw": [], "size": sizes, "naxes": 2, "title": [e["title"], 10.0], "origin": "lower", "shape": e["shape"],
                   "sha": e["sha"], "norm": e["norm"], "cbar": [e["cbar"] or "", 10.0, 10.0] if e["cbar"] is not None else ["", 10.0, 4.0],
                   "ticks": [10, 10, 10, 10]}
            for key, v in exp.items():
                if a[key] != v: d.append(f"fig{k} {a['path']} {key} {str(a[key])[:90]} {str(v)[:90]}")
        if d:
            bad += 1; print(f"case {i}: MISMATCH {d[:6]}")
        else:
            print(f"case {i}: identical ({len(p['figs'])} figures; {p['err'] or 'completed'})")
    print(f"ReadDatacubes.plot_maps (matplotlib vs kuva input): {len(cases)} cases, {nfig} figures; {len(cases) - bad} identical, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
