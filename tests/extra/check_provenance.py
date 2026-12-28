"""Replay of _provenance.source_git_sha / dap_git_sha (src/provenance.rs) against the pinned Python with
SOURCE_ROOT pointed at real git states built in a temporary directory: not a repository, a clean repository, a
modified tracked file (dirty), untracked files only (clean: --untracked-files=no), a staged new file (dirty), a
repository without commits (rev-parse fails), a bogus .git file (git fails), plus the pinned reference checkout
itself (read-only, git reads only); each with and without an lvmdap._build_info module. Compared: both results."""
import os, subprocess, sys, tempfile, types
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def git(d, *a):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *a], cwd=d, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    from subprocess import DEVNULL, CalledProcessError, check_output
    g = {"DEVNULL": DEVNULL, "CalledProcessError": CalledProcessError, "check_output": check_output}
    reference(str(ref), "lvmdap/_provenance.py", {"source_git_sha", "dap_git_sha"}, g)
    base = Path(tempfile.mkdtemp())
    dirs = []
    for state in ("plain", "clean", "dirty", "untracked", "staged", "nocommit", "bogus"):
        d = base / state; d.mkdir(); dirs.append(d)
        if state == "plain": continue
        if state == "bogus": (d / ".git").write_text("gitdir: /nonexistent\n"); continue
        git(d, "init", "-q")
        if state == "nocommit": continue
        (d / "a.txt").write_text("a\n"); git(d, "add", "a.txt"); git(d, "commit", "-q", "-m", "x")
        if state == "dirty": (d / "a.txt").write_text("b\n")
        if state == "untracked": (d / "u.txt").write_text("u\n")
        if state == "staged": (d / "s.txt").write_text("s\n"); git(d, "add", "s.txt")
    dirs.append(ref)
    want, stream = [], []
    for d in dirs:
        for info in (None, "abc1234"):
            g["SOURCE_ROOT"] = d
            pkg = sys.modules.setdefault("lvmdap", types.ModuleType("lvmdap"))
            if info is None:
                sys.modules.pop("lvmdap._build_info", None)
                if hasattr(pkg, "_build_info"): delattr(pkg, "_build_info")
                pkg.__path__ = []
            else:
                m = types.ModuleType("lvmdap._build_info"); m.DAP_GIT_SHA = info; sys.modules["lvmdap._build_info"] = m
            s = g["source_git_sha"](); r = g["dap_git_sha"]()
            want += ([0] if s is None else [1] + text(s)) + text(r)
            stream += text(str(d)) + ([0] if info is None else [1] + text(info))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"_provenance: source_git_sha/dap_git_sha on {len(dirs)} git states x 2 build-info cases identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let rd = |i: &mut usize| -> String { let n = v[*i] as usize; let s = v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8 as char).collect(); *i += 1 + n; s };
    while i < v.len() {
        let d = rd(&mut i); let info = if v[i] != 0.0 { i += 1; Some(rd(&mut i)) } else { i += 1; None };
        let p = std::path::Path::new(&d);
        match lvmdap_rs::provenance::source_git_sha(p) { None => o.push(0.0), Some(s) => { o.push(1.0); txt(&mut o, &s) } }
        txt(&mut o, &lvmdap_rs::provenance::dap_git_sha(p, info.as_deref()));
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
