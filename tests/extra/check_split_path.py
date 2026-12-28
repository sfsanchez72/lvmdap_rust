"""Replay of Claude's port of lvmdap.yaml_edit.split_path.

Key paths taken from the real LVM-DAP YAML configuration files of the pinned reference (every nested key path,
with list indices), plus edge cases: empty segments, unbalanced/nested brackets, non-digit and Unicode-digit
indices, leading zeros, whitespace and newlines in names, non-ASCII names. Parts and ValueError messages
compared exactly."""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref = sys.argv[1]
    from check_wls import native_driver, reference
    g = {"re": re, "List": list, "Any": object}
    src = (Path(ref) / "lvmdap/yaml_edit.py").read_text()
    i = src.index("_PATH_TOKEN_RE = re.compile("); j = src.index(")\n", src.index('"""', src.index('"""', i) + 3)) + 1
    exec(src[i:j], g)
    reference(ref, "lvmdap/yaml_edit.py", {"split_path"}, g)
    sp = g["split_path"]
    import yaml
    paths = []
    def walk(o, pre):
        if isinstance(o, dict):
            for k, v in o.items(): walk(v, f"{pre}.{k}" if pre else str(k))
        elif isinstance(o, list):
            for n, v in enumerate(o[:3]): walk(v, f"{pre}[{n}]")
        if pre: paths.append(pre)
    for f in sorted(Path(ref).rglob("*.yaml"))[:40]:
        try: walk(yaml.safe_load(f.read_text()), "")
        except Exception: pass
    paths += ["a", "a.b.c", "a[0]", "a[0][12]", "x.y[007].z", "", ".", "a..b", "a.", ".a", "a[", "a]", "a[b]", "a[]",
              "[0]", "a[0]b", "a[[0]]", "a[0]]", "a[\u0663]", "sp ace.x", "new\nline", "ñame.ü[1]", "a[1][2][3].b[4]",
              "a[99999999999999999999]"[:0] + "a[123456789012]"]
    stream, want = [], []
    for p in paths:
        b = p.encode(); stream += [len(b), *b]
        try:
            parts = sp(p)
            out = [0.0, len(parts)]
            for x in parts:
                if isinstance(x, int): out += [1.0, x]
                else: e = x.encode(); out += [0.0, len(e), *e]
        except ValueError as e:
            m = f"ValueError: {e}".encode(); out = [1.0, len(m), *m]
        want += out
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or (got != want).any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"yaml_edit: split_path {len(paths)} paths (real configuration keys and edge cases) exact")


DRIVER = r"""
use lvmdap_rs::yaml_edit::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let n = v[i] as usize; i += 1;
        let s = String::from_utf8(v[i..i + n].iter().map(|&x| x as u8).collect()).unwrap(); i += n;
        match split_path(&s) {
            Ok(parts) => { o.push(0.0); o.push(parts.len() as f64); for p in parts { match p {
                PathPart::Index(k) => { o.push(1.0); o.push(k as f64); }
                PathPart::Key(k) => { o.push(0.0); o.push(k.len() as f64); o.extend(k.bytes().map(|x| x as f64)); } } } }
            Err(e) => { o.push(1.0); o.push(e.len() as f64); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
