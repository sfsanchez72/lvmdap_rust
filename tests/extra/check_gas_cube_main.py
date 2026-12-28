"""Replay of Claude's port of gas_cube_extractor._main (src/gas_cube_main.rs), with py_help (textwrap and the
argparse HelpFormatter).

The pinned module cannot be imported (`from lvmdap._cmdline.dap import N_MC` fails, and matplotlib is absent).
So the pinned `_main`, `get_cs_map`, `get_gas_cube` and `get_slice` sources run with the module's constants,
`N_MC` = 20 and a recording excepthook sentinel. The Rust port gets the same CWD, N_MC and terminal width.

Workspace, made from real data:
- cubes and error cubes: binned SFrame fibres mapped onto a grid, 240 pixels around Halpha;
- output RSS headers;
- segmentation maps from the pinned cont_seg_all on the Halpha maps;
- the shipped emission-line list and edited copies.
Per-cube scenarios: complete inputs (end at the np.int AttributeError), missing segmentation map / RSS /
elines, all outputs present with and without --overwrite, a single-HDU cube, a 2-D error HDU, missing CRVAL3 and
CRVAL1, and a mismatched segmentation shape.
Arguments: help at 60/80/132 columns with several CWD strings, choice/int/nargs errors, unrecognized arguments,
debug, --pointing and --kind.
Compared: outcome (return, SystemExit code or exception text), stdout, stderr, and whether sys.excepthook
became _no_traceback.
"""
import ast
import contextlib
import copy
import gzip
import io
import itertools
import os
import shutil
import sys
import tempfile
import types
from hashlib import sha256
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, median_filter
import argparse
from pprint import pprint
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference, ROOT
from check_linked_lines import frames

DRIVER = r"""
use std::io::{Read, Write};
fn hex(s: &str) -> String { s.bytes().map(|b| format!("{b:02x}")).collect() }
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut lines = s.lines();
    std::env::set_current_dir(lines.next().unwrap()).unwrap();
    let mut out = std::io::stdout().lock();
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        let argv: Vec<String> = if f[3].is_empty() { vec![] } else { f[3].split('\x1f').map(String::from).collect() };
        let r = lvmdap_rs::gas_cube_main::gas_cube_extractor_main("lvm-dap-gas-cube-extractor", &argv, f[0], f[2].parse().unwrap(), f[1].parse().unwrap());
        let o = match r.outcome {
            lvmdap_rs::gas_cube_main::Outcome::Done => "RETURN None".to_string(),
            lvmdap_rs::gas_cube_main::Outcome::Exit(c) => format!("EXIT {c}"),
            lvmdap_rs::gas_cube_main::Outcome::Exception(e) => format!("ERR {e}"),
        };
        writeln!(out, "{}\t{}\t{}\t{}", hex(&o), hex(&r.stdout), hex(&r.stderr), r.hooked).unwrap();
    }
}
"""


def module_assigns(ref, module, names, g):
    source = (Path(ref) / module).read_bytes()
    expected = next(r for r in (ROOT / "port/modules.tsv").read_text().splitlines() if r.startswith(module + "\t"))
    assert sha256(source).hexdigest() in expected
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in names]
    assert len(nodes) == len(names), (module, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), module, "exec"), g)


def python_side(ref):
    import lvmdap.pyFIT3D.common.io as pio
    g = {"np": np, "os": os, "sys": sys, "argparse": argparse, "pprint": pprint, "griddata": griddata, "fits": fits,
         "gaussian_filter": gaussian_filter, "median_filter": median_filter, "copy": copy.deepcopy,
         "get_wave_from_header": pio.get_wave_from_header, "array_to_fits": pio.array_to_fits, "N_MC": 20}
    module_assigns(ref, "lvmdap/_cmdline/gas_cube_extractor.py",
                   {"KIND_CHOICES", "KIND_DEFAULT", "CWD", "SLICE_CONFIG_PATH", "EMISSION_LINES_LIST", "RGB_ELINES",
                    "HALPHA_WL", "CUBE_PATTERN"}, g)
    module_assigns(ref, "lvmdap/_cmdline/preprocess_manga.py", {"MANGA_SCALE", "MANGA_PSF"}, g)
    module_assigns(ref, "lvmdap/_cmdline/preprocess_muse.py", {"MUSE_SCALE", "MUSE_PSF"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"get_slice"}, g)
    reference(ref, "lvmdap/_cmdline/gas_cube_extractor.py", {"_main", "get_cs_map", "get_gas_cube"}, g)

    def _no_traceback(*a):  # sentinel
        pass
    g["_no_traceback"] = _no_traceback
    return g


def run_python(g, cwd_str, columns, argv):
    saved = (sys.excepthook, sys.argv[0], os.environ.get("COLUMNS"), g["CWD"])
    out, err = io.StringIO(), io.StringIO()
    try:
        sys.argv[0] = "/opt/bin/lvm-dap-gas-cube-extractor"
        os.environ["COLUMNS"] = str(columns)
        g["CWD"] = cwd_str
        # _main's argparse defaults and help read CWD at call time from the module globals.
        main = types.FunctionType(g["_main"].__code__, g, "_main", (list(argv),))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                res = f"RETURN {main()!r}"
            except SystemExit as exc:
                res = f"EXIT {exc.code}"
            except Exception as exc:  # noqa: BLE001
                res = f"ERR {type(exc).__name__}: {exc}"
        hooked = sys.excepthook is g["_no_traceback"]
    finally:
        sys.excepthook, sys.argv[0] = saved[0], saved[1]
        if saved[2] is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = saved[2]
        g["CWD"] = saved[3]
    return res, out.getvalue(), err.getvalue(), hooked


def seg_tools(ref):
    import lvmdap.pyFIT3D.common.io as pio
    st = ast.parse((Path(ref) / "lvmdap/pyFIT3D/common/stats.py").read_text())
    g = {"np": np, "itertools": itertools, "get_data_from_fits": pio.get_data_from_fits, "array_to_fits": pio.array_to_fits}
    g["_STATS_POS"] = ast.literal_eval(next(n for n in st.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_STATS_POS").value)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"check_max", "check_near", "nearest", "check_point", "proceed_loop", "cont_seg_all"}, g)
    return g


def gz_write(hdul, path):
    buf = io.BytesIO(); hdul.writeto(buf)
    with gzip.open(path, "wb") as f:
        f.write(buf.getvalue())


def build_workspace(ref, root, ws):
    seg = seg_tools(ref)
    xy = []
    for path in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")):
        with fits.open(path) as h:
            xy.append((np.asarray(h["SLITMAP"].data["xpmm"], float), np.asarray(h["SLITMAP"].data["ypmm"], float)))
    inp, dp, outp = ws / "in", ws / "dp", ws / "out"
    for d in (inp, dp, outp):
        d.mkdir()
    labels = []
    for k, (name, wave, flux, err, lsf) in enumerate(frames(root)):
        sel = np.flatnonzero((wave > 6450) & (wave < 6690))[:240]
        on = (wave > 6555) & (wave < 6572); off = (wave > 6600) & (wave < 6620)
        ha = np.nansum(flux[:, on], axis=1) - on.sum() * np.nanmedian(flux[:, off], axis=1)
        xp, yp = xy[k]
        m_ = min(len(ha), len(xp))
        ok = np.isfinite(xp[:m_]) & np.isfinite(yp[:m_])
        cell = 2.2
        ix = np.round((xp[:m_] - np.nanmin(xp[:m_])) / cell).astype(int); iy = np.round((yp[:m_] - np.nanmin(yp[:m_])) / cell).astype(int)
        nx, ny = ix[ok].max() + 3, iy[ok].max() + 3
        cube = np.zeros((len(sel), ny, nx), np.float32); ecube = np.full((len(sel), ny, nx), np.nan, np.float32)
        hmap = np.full((ny, nx), np.nan)
        for f_, a, b in zip(np.flatnonzero(ok), ix[ok] + 1, iy[ok] + 1):
            cube[:, b, a] = flux[f_, sel]; ecube[:, b, a] = err[f_, sel]; hmap[b, a] = ha[f_]
        pos = hmap[np.isfinite(hmap) & (hmap > 0)]
        lab = f"P{k}{name.split('-')[-1].split('.')[0][-4:]}"
        labels.append(lab)
        src = ws / f"ha_{lab}.fits"; fits.PrimaryHDU(hmap).writeto(src)
        segf = ws / f"seg_{lab}.fits"
        with contextlib.redirect_stdout(io.StringIO()):
            seg["cont_seg_all"](str(src), float(np.percentile(pos, 80)), 3.0, 0.1, float(np.percentile(pos, 30)), str(segf), str(ws / f"dm_{lab}.fits"))
        h0 = fits.Header(); h0["CRVAL3"] = float(wave[sel[0]]); h0["CDELT3"] = float(wave[sel[1]] - wave[sel[0]]); h0["CRPIX3"] = 1
        gz_write(fits.HDUList([fits.PrimaryHDU(cube, h0), fits.ImageHDU(ecube)]), inp / f"{lab}.cube.fits.gz")
        (dp / lab).mkdir()
        shutil.copy(segf, dp / lab / f"cont_seg.{lab}.fits.gz") if k % 2 else gz_write(fits.open(segf), dp / f"cont_seg.{lab}.fits.gz")
        h1 = fits.Header(); h1["CRVAL1"] = float(wave[sel[0]]); h1["CDELT1"] = float(wave[sel[1]] - wave[sel[0]]); h1["CRPIX1"] = 1
        gz_write(fits.HDUList([fits.PrimaryHDU(np.stack([flux[:5, sel]] * 3).astype(np.float32), h1)]), outp / f"output.{lab}.fits.gz")
        (outp / f"elines_{lab}").write_text("eline 6562.85 1 1 1\n")
    # scenario cubes (labels sort before the complete ones: A* < P*)
    base = fits.open(inp / f"{labels[0]}.cube.fits.gz")
    data, edata, hdr = base[0].data, base[1].data, base[0].header
    def scen(lab, hdul, cs=True, rss=True, el=True, cs_data=None, rss_hdr=None):
        gz_write(hdul, inp / f"{lab}.cube.fits.gz")
        if cs:
            gz_write(fits.HDUList([fits.PrimaryHDU(fits.getdata(dp / f"cont_seg.{labels[0]}.fits.gz") if cs_data is None else cs_data)]), dp / f"cont_seg.{lab}.fits.gz")
        if rss:
            h1 = fits.getheader(outp / f"output.{labels[0]}.fits.gz") if rss_hdr is None else rss_hdr
            gz_write(fits.HDUList([fits.PrimaryHDU(np.zeros((3, 5, 10), np.float32), h1)]), outp / f"output.{lab}.fits.gz")
        if el:
            (outp / f"elines_{lab}").write_text("x\n")
    full = lambda: fits.HDUList([fits.PrimaryHDU(data, hdr), fits.ImageHDU(edata)])
    scen("A1nocs", full(), cs=False)
    scen("A2norss", full(), rss=False)
    scen("A3noel", full(), el=False)
    scen("B1onehdu", fits.HDUList([fits.PrimaryHDU(data, hdr)]))
    scen("B2err2d", fits.HDUList([fits.PrimaryHDU(data, hdr), fits.ImageHDU(edata[0])]))
    h_no3 = hdr.copy(); del h_no3["CRVAL3"]
    scen("B3nocrval3", fits.HDUList([fits.PrimaryHDU(data, h_no3), fits.ImageHDU(edata)]))
    h_no1 = fits.Header(); h_no1["CDELT1"] = 1.0; h_no1["CRPIX1"] = 1
    scen("B4nocrval1", full(), rss_hdr=h_no1)
    scen("B5segshape", full(), cs_data=np.ones((data.shape[1] + 1, data.shape[2]), np.float32))
    scen("C1done", full())
    for s in ("-gas.cube.fits.gz", "-rsp.cube.fits.gz", "-moments.cube.fits.gz", "-dezonification.map.fits.gz"):
        (outp / f"C1done{s}").write_bytes(b"x")
    # emission-line lists
    shipped = Path(ref) / "_fitting-data/_configs/MaNGA/emission_lines_momana.txt"
    lists = ws / "lists"; lists.mkdir()
    text = shipped.read_text() if shipped.is_file() else "# wl name\n6562.85 Halpha\n6583.45 [NII]\n5006.84 [OIII]\n"
    (lists / "ok.txt").write_text(text)
    (lists / "crlf.txt").write_bytes(text.replace("\n", "\r\n").encode())
    (lists / "multi.txt").write_text("# c\n6562.85 H alpha line\n4861.3 Hbeta\n")
    (lists / "blank.txt").write_text("6562.85 Halpha\n\n")
    (lists / "single.txt").write_text("6562.85\n")
    (lists / "badfloat.txt").write_text("65x2 Halpha\n")
    (lists / "nan.txt").write_text(" nan  X\n+1_0 Y\n")
    (lists / "adir").mkdir()
    return labels, shipped.is_file()


def cases(ws, labels):
    L = "lists/ok.txt"
    io_ = ["-i", "in", "-p", "dp", "-o", "out", "--elines-list-file", L]
    cwd = str(ws)
    out = []
    for cols in (60, 80, 132):
        for c in (cwd, "/srv/data/lvm-dap/gas-cube_extractor--replay/x" * 2, "a" * 90, "/r/e-x-t--ra/mid-dle_w-o-r-d"):
            out.append((c, cols, ["-h"]))
    out += [(cwd, 80, a) for a in (
        ["--help"], ["--kind", "huge"], ["--kind=muse", "-i", "nowhere", "--elines-list-file", L], ["-n", "x"],
        ["-n", " 7 ", "-i", "nowhere", "--elines-list-file", L], ["--rgb-elines", "a", "b"], ["--no-such"], ["extra"],
        ["--over"], ["--pointing"], ["-d", "-i", "nowhere", "--elines-list-file", L],
        ["-d", "--rgb-elines", "a", "b", "c", "-n", "3", "-i", "nowhere", "--elines-list-file", L],
        ["-i", "nowhere"], ["-i", "nowhere", "--elines-list-file", "lists/adir"],
        *(["-i", "nowhere", "--elines-list-file", f"lists/{x}.txt"] for x in ("crlf", "multi", "blank", "single", "badfloat", "nan")),
        io_, io_ + ["--overwrite"], io_ + ["-d"], io_ + ["--kind", "muse"],
        io_ + ["--pointing", "A1"], io_ + ["--pointing", "A2norss"], io_ + ["--pointing", "C1done"], io_ + ["--pointing", "C1done", "--overwrite"],
        *(io_ + ["--pointing", p] for p in ("A3noel", "B1onehdu", "B2err2d", "B3nocrval3", "B4nocrval1", "B5segshape", labels[0], labels[1], "Z")),
        ["-i", "in/", "-p", "dp/", "-o", "out/", "--elines-list-file", L, "--pointing", labels[2]],
        ["-i", ".", "-p", "dp", "-o", "out", "--elines-list-file", L, "--pointing", labels[3]],
    )]
    return out


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    ws = Path(tempfile.mkdtemp(prefix="gas-cube-main-", dir=os.environ.get("TMPDIR", "/tmp")))
    labels, shipped = build_workspace(ref, root, ws)
    g = python_side(ref)
    cs = cases(ws, labels)
    here = os.getcwd()
    os.chdir(ws)
    try:
        exp = [run_python(g, *c) for c in cs]
    finally:
        os.chdir(here)
    lines = [str(ws)] + [f"{c}\t{cols}\t20\t{chr(31).join(a)}" for c, cols, a in cs]
    with native_driver(None, DRIVER) as run:
        got = run("\n".join(lines).encode()).decode().splitlines()
    assert len(got) == len(cs)
    bad = 0
    outcomes = {}
    for (c, cols, a), e, line in zip(cs, exp, got):
        o, so, se, hk = line.split("\t")
        r = (bytes.fromhex(o).decode(), bytes.fromhex(so).decode(), bytes.fromhex(se).decode(), hk == "true")
        key = e[0].split(":")[0][:40]
        print(f"case {' '.join(a)[-60:]!r} cols={cols}: {e[0][:70]!r} | last stdout line {e[1].rstrip().rsplit(chr(10), 1)[-1][-60:]!r}")
        outcomes[key] = outcomes.get(key, 0) + 1
        if r != e:
            bad += 1
            if bad <= 4:
                print(f"MISMATCH argv={a} cols={cols} cwd={c[:40]}")
                for what, x, y in zip(("outcome", "stdout", "stderr", "hooked"), e, r):
                    if x != y:
                        print(f"  {what}:\n    Python {x!r}\n    Rust   {y!r}")
    print(f"gas_cube_extractor._main: {len(cs)} argument vectors (shipped elines list: {shipped}); outcomes {outcomes}; mismatches {bad}")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
