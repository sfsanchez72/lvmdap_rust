"""Replay of dap.py `_resolve_multicomp_forced`, `_stamp_pilot_header` and `_main` (src/dap_cli.rs) against the pinned
Python: the resolver on namespaces with and without `multicomp_forced` (bool, accepted / rejected strings, None, ints,
floats); the header stamp on the primary headers of the four real binned SFrames and the real AMRITA frame (read-only),
fresh and with PILOTFIT / NPILOT already present, for bool / int / str `configured` and qa dicts with and without
`count` (int, np.int64); `_main`'s stdout. Header text compared exactly."""
import argparse, ast, contextlib, glob, io, sys, types
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"
AMRITA = Path.home() / "sda2/articulos/LVM/AMRITA/analysis/data/60179/lvmSFrame-00003595.fits"


def fn(path, name, g):
    src = Path(path).read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.get_source_segment(src, node), name, "exec"), g); return g[name]


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver
    g = {"argparse": argparse, "sys": sys}
    fn(ref / "lvmdap/dap_core.py", "str_to_bool", g)
    for n in ("_resolve_multicomp_forced", "_stamp_pilot_header", "_main"): fn(ref / "lvmdap/_cmdline/dap.py", n, g)
    def bool_rs(v):
        return f"BoolArg::Bool({str(v).lower()})" if isinstance(v, bool) else f"BoolArg::Text({str(v)!r})".replace("'", '"')
    code = ["use lvmdap_rs::dap_models::BoolArg; use lvmdap_rs::pyfits::{Value, read_hdus_raw}; use std::io::Write;",
            "fn main(){ let mut out = std::io::stdout().lock(); let mut put = |s: String| { out.write_all(s.as_bytes()).unwrap(); out.write_all(b\"\\x00\").unwrap(); };"]
    want = []
    values = [True, False, "yes", "Off", "TRUE", "1", "0", "2", None, 1, 0, 1.0, "on", "", "maybe"]
    for attr in [None] + values:
        for secondary in (True, False, "no", "x"):
            ns = argparse.Namespace() if attr is None else argparse.Namespace(multicomp_forced=attr)
            try: w = str(g["_resolve_multicomp_forced"](ns, secondary))
            except argparse.ArgumentTypeError as e: w = f"ArgumentTypeError: {e}"
            want.append(w)
            a_rs = "None" if attr is None else f"Some({bool_rs(attr)})"
            code.append(f"put(match lvmdap_rs::dap_cli::resolve_multicomp_forced({a_rs}, {bool_rs(secondary)}) {{ Ok(b) => if b {{ \"True\".into() }} else {{ \"False\".into() }}, Err(e) => format!(\"ArgumentTypeError: {{e}}\") }});")
    def val_rs(v):
        if isinstance(v, bool): return f"Value::Bool({str(v).lower()})"
        if isinstance(v, np.integer): return f"Value::NpInt({int(v)})"
        if isinstance(v, int): return f"Value::Int({v})"
        return f"Value::Str({v!r}.into())".replace("'", '"')
    files = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits"))) + [str(AMRITA)]
    for f in files:
        for configured, qa, pre in ((True, {"count": 12}, False), (False, {}, False), (7, {"count": np.int64(3)}, True), ("auto", {"other": 1}, True)):
            h = fits.getheader(f)
            if pre: h["PILOTFIT"] = (False, "old"); h["NPILOT"] = 99
            g["_stamp_pilot_header"](h, configured, qa)
            want.append(h.tostring())
            pre_rs = 'h.set("PILOTFIT", Some(Value::Bool(false)), Some("old"), None, None).unwrap(); h.set("NPILOT", Some(Value::Int(99)), None, None, None).unwrap();' if pre else ""
            q = f"Some(&{val_rs(qa['count'])})" if "count" in qa else "None"
            code.append(f"{{ let mut h = read_hdus_raw(std::path::Path::new({f!r})).unwrap().swap_remove(0).0; {pre_rs} lvmdap_rs::dap_cli::stamp_pilot_header(&mut h, &{val_rs(configured)}, {q}).unwrap(); put(h.tostring().unwrap()); }}".replace("'", '"'))
    s = io.StringIO()
    with contextlib.redirect_stdout(s): r = g["_main"]([])
    assert r is None
    want.append(s.getvalue()); code.append("put(lvmdap_rs::dap_cli::dap_main());")
    code.append("}")
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\x00")[:-1]
    bad = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
    if bad or len(got) != len(want):
        print("MISMATCH", len(got), len(want), bad[:3], [(want[i][-300:], got[i][-300:]) for i in bad[:1]]); sys.exit(1)
    print(f"dap._resolve_multicomp_forced: {len(values) * 4 + 4} calls; _stamp_pilot_header: {len(files) * 4} real primary headers (4 SFrames + AMRITA); _main stdout: identical")


if __name__ == "__main__":
    main()
