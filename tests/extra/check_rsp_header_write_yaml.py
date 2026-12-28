"""Replay of dap_tools.rsp_print_header (src/dap_tools_rsp.rs; path and stream forms, append mode, the NameError at
`self.filename`) and local_runner.write_yaml (src/yaml_edit.rs::local_runner_write_yaml) against the pinned Python.
write_yaml is fed every shipped YAML configuration of the reference (loaded with yaml.safe_load on both sides) plus
written documents (unicode, nested flow structures, special floats, non-dict top levels); error paths: missing
directory, directory target. Output bytes, exception texts and the stream text are compared exactly."""
import ast, glob, io, os, sys, tempfile, shutil
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent))


def fn(src_path, name, g):
    src = Path(src_path).read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.get_source_segment(src, node), f"{name}", "exec"), g); return g[name]


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver
    rsp_print_header = fn(ref / "lvmdap/dap_tools.py", "rsp_print_header", {"io": io})
    write_yaml = fn(ref / "lvmdap/_cmdline/local_runner.py", "write_yaml", {"yaml": yaml})
    tmp = Path(tempfile.mkdtemp())
    cases, want = [], []
    def py_exc(f, *a):
        try: f(*a); return ""
        except Exception as e: return f"{type(e).__name__}: {e}"
    # rsp_print_header: new file, existing file (append), missing directory, directory
    exist = tmp / "exist.txt"; exist.write_text("previous line\n")
    for target in (tmp / "new.txt", exist, tmp / "nodir" / "x.txt", tmp):
        e = py_exc(rsp_print_header, str(target), 5500.0)
        content = target.read_bytes() if target.is_file() else b""
        want.append(("rsp", str(target), e, content))
    sp = tmp / "stream.txt"
    with open(sp, "w") as s: e = py_exc(rsp_print_header, s, None)
    want.append(("rsps", str(sp), e, sp.read_bytes()))
    exist.write_text("previous line\n")
    for p in (tmp / "new.txt",):
        if p.exists(): p.unlink()
    # write_yaml on real configurations
    yamls = sorted(set(glob.glob(str(ref / "**/*.yaml"), recursive=True)))
    extra = {"u.yaml": "name: Ñandú – Ω\nlist: [1, 2.5, .inf, -.inf, .nan, null, true, 'x y']\nnested: {a: {b: [1, {c: 2}]}}\n",
             "top_list.yaml": "- 1\n- [2, 3]\n", "scalar.yaml": "42\n", "empty.yaml": ""}
    for k, v in extra.items(): (tmp / k).write_text(v, encoding="utf-8"); yamls.append(str(tmp / k))
    nyaml = 0
    for y in yamls:
        try: cfg = yaml.safe_load(open(y, encoding="utf-8"))
        except Exception: continue
        out = tmp / "out.yaml"
        if out.exists(): out.unlink()
        e = py_exc(write_yaml, out, cfg)
        want.append(("wy", y, str(out), e, out.read_bytes() if out.exists() else None)); nyaml += 1
    for bad in (tmp / "nodir" / "o.yaml", tmp):
        e = py_exc(write_yaml, bad, {"a": 1}); want.append(("wy", yamls[0], str(bad), e, None))
    # Rust
    def enc(b): return str(len(b)).encode() + b"\n" + b
    stream = enc(str(len(want)).encode())
    for w in want:
        stream += enc(w[0].encode()) + enc(w[1].encode())
        if w[0] == "wy": stream += enc(w[2].encode())
    with native_driver(None, DRIVER) as run:
        got = run(stream)
    pos = 0
    def dec():
        nonlocal pos
        nl = got.index(b"\n", pos); n = int(got[pos:nl]); b = got[nl + 1:nl + 1 + n]; pos = nl + 1 + n; return b
    bad = 0
    for w in want:
        e = dec().decode(); present = dec() == b"1"; content = dec()
        if w[0] in ("rsp", "rsps"):
            ok = (e, content) == (w[2], w[3])
        else:
            ok = (e, content if present else None) == (w[3], w[4])
        if not ok:
            bad += 1; print("MISMATCH", w[:3], repr(e), repr(content[:200]))
    shutil.rmtree(tmp)
    if bad: sys.exit(1)
    print(f"rsp_print_header: 5 calls (new/append/missing dir/directory/stream) identical; local_runner.write_yaml: {nyaml} shipped/written YAML documents + 2 error paths identical")


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut pos = 0usize;
    let mut dec = || -> String { let nl = pos + b[pos..].iter().position(|&c| c == b'\n').unwrap(); let n: usize = std::str::from_utf8(&b[pos..nl]).unwrap().parse().unwrap(); let r = b[nl + 1..nl + 1 + n].to_vec(); pos = nl + 1 + n; String::from_utf8(r).unwrap() };
    let n: usize = dec().parse().unwrap();
    let mut o: Vec<u8> = Vec::new();
    let enc = |o: &mut Vec<u8>, x: &[u8]| { o.extend(x.len().to_string().as_bytes()); o.push(b'\n'); o.extend(x); };
    let mut first_rsp = true;
    for _ in 0..n {
        let kind = dec(); let a = dec();
        match kind.as_str() {
            "rsp" => {
                if first_rsp { std::fs::write(std::path::Path::new(&a).parent().unwrap().join("exist.txt"), "previous line\n").unwrap(); first_rsp = false; }
                let e = lvmdap_rs::dap_tools_rsp::rsp_print_header(&a);
                enc(&mut o, e.as_bytes());
                match std::fs::metadata(&a) { Ok(m) if m.is_file() => { enc(&mut o, b"1"); enc(&mut o, &std::fs::read(&a).unwrap()); } _ => { enc(&mut o, b"0"); enc(&mut o, b""); } }
            }
            "rsps" => { let e = { let mut f = std::fs::File::create(&a).unwrap(); lvmdap_rs::dap_tools_rsp::rsp_print_header_stream(&mut f) }; enc(&mut o, e.as_bytes()); enc(&mut o, b"1"); enc(&mut o, &std::fs::read(&a).unwrap()); }
            _ => {
                let out = dec();
                let _ = std::fs::remove_file(&out);
                let cfg = lvmdap_rs::pyyaml_load::safe_load_file(&a).unwrap();
                let e = match lvmdap_rs::yaml_edit::local_runner_write_yaml(&out, &cfg) { Ok(()) => String::new(), Err(e) => e };
                enc(&mut o, e.as_bytes());
                match std::fs::metadata(&out) { Ok(m) if m.is_file() => { enc(&mut o, b"1"); enc(&mut o, &std::fs::read(&out).unwrap()); } _ => { enc(&mut o, b"0"); enc(&mut o, b""); } }
            }
        }
    }
    std::io::stdout().lock().write_all(&o).unwrap();
}
"""

if __name__ == "__main__":
    main()
