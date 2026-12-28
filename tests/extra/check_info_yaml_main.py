"""Replay of _cmdline/info_yaml.main (lvm-dap-info-yaml; src/info_yaml.rs) against the pinned Python.

Inputs: the shipped DAP output (no REPLAY -> exit 1), DAP-like files whose INFO header carries REPLAY written as
dap.py does (b64encode(yaml.safe_dump(_info_yaml_value(config))) of every shipped configuration, long strings split
by astropy into CONTINUE cards), plain and gzip-compressed, a short single-card REPLAY, corrupted base64 (non-alphabet
characters, bad padding, 4k+1 data characters, excess data after padding), non-UTF-8 payloads, a missing INFO
extension, missing input files, output paths in missing directories or on directories, and argparse argument
vectors (help/abbreviations/explicit arguments, missing and unrecognized arguments, '--', negative numbers).
Compared: exit code or exception text, stdout, stderr and the written file bytes."""
import contextlib, gzip, io, sys, tempfile, shutil
from base64 import b64decode, b64encode
from pathlib import Path
import argparse
import numpy as np
import yaml
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref = Path(sys.argv[1])
    from check_wls import native_driver, reference
    g = {"argparse": argparse, "b64decode": b64decode, "Path": Path, "fits": fits}
    reference(str(ref), "lvmdap/_cmdline/info_yaml.py", {"main"}, g)
    d = {"np": np, "yaml": yaml}; reference(str(ref), "lvmdap/dap_core.py", {"_info_yaml_value"}, d)
    tmp = Path(tempfile.mkdtemp())
    files = [str(ref / "_examples/output_dap/dap-4-00006109.dap.fits.gz")]
    def dap_like(name, replay, gz=False, info=True):
        hdus = [fits.PrimaryHDU()]
        if info:
            h = fits.BinTableHDU.from_columns([fits.Column(name="param", format="8A", array=np.array(["a"]))], name="INFO")
            if replay is not None: h.header["REPLAY"] = replay
            hdus.append(h)
        p = tmp / name; fits.HDUList(hdus).writeto(p)
        if gz:
            q = tmp / (name + ".gz"); q.write_bytes(gzip.compress(p.read_bytes())); p.unlink(); p = q
        files.append(str(p)); return str(p)
    configs = sorted(ref.glob("_examples/*.yaml")) + sorted(ref.glob("_legacy/*.yaml"))
    for k, c in enumerate(configs):
        cfg = yaml.safe_load(c.read_text())
        if not isinstance(cfg, dict): continue
        enc = b64encode(yaml.safe_dump(d["_info_yaml_value"](cfg), sort_keys=False).encode("utf-8")).decode("ascii")
        dap_like(f"cfg{k}.fits", enc, gz=k % 2 == 1)
    good = b64encode("a: 1\nb: [x, 'é']\n".encode()).decode()
    dap_like("short.fits", good)
    dap_like("noalpha.fits", good[:6] + "!!**" + good[6:])
    dap_like("badpad.fits", good.rstrip("=")[:-1] if good.endswith("=") else good[:-2])
    dap_like("plus1.fits", "QUJD" * 5 + "Q")
    dap_like("excess.fits", "QUI=" + "QUJD")
    dap_like("pad1.fits", "QU=I")
    dap_like("latin.fits", b64encode("café".encode("latin-1")).decode())
    dap_like("noinfo.fits", None, info=False)
    dap_like("noreplay.fits", None)
    out_ok = str(tmp / "out.yaml")
    cases = [[f, out_ok] for f in files]
    cases += [[str(tmp / "missing.fits"), out_ok], [files[1], str(tmp / "nodir/out.yaml")], [files[1], str(tmp)]]
    cases += [[], ["a"], ["-h"], ["--help"], ["--he"], ["--h"], ["--help=x"], ["-hx"], ["-h=x"], ["-h="], ["--help="], ["--hel=y"], ["-hh"], ["-hx=y"], ["a", "b", "c"], ["-x"], [files[1], "-x", out_ok],
              ["-x", files[1], out_ok, "extra"], ["--", "-h", out_ok], ["-1", out_ok], ["-.5", out_ok], ["-a b", out_ok], ["a", "--", "-h"],
              ["--x=1", "a", "b"], ["-", out_ok], [files[1], out_ok, "-h"], [files[1], out_ok, "x", "--", "y"], ["a", "--", "b", "c"], ["--", "--", "b"], ["--=x", "a", "b"]]
    want, stream = [], []
    for argv in cases:
        Path(out_ok).unlink(missing_ok=True)
        so, se = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
                r = g["main"](argv)
            res = [1, r]
        except SystemExit as e:
            res = [1, e.code if isinstance(e.code, int) else 1]
        except Exception as e:
            res = [2] + text(f"{type(e).__name__}: {e}")
        written = Path(out_ok).read_bytes() if Path(out_ok).exists() else None
        want += res + text(so.getvalue()) + text(se.getvalue()) + ([0] if written is None else [1, len(written), *written])
        stream += [len(argv)]
        for a in argv: stream += text(a)
    stream = text(out_ok) + [len(cases)] + stream
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), np.uint64)
    want = np.asarray(want, float).view(np.uint64)
    shutil.rmtree(tmp)
    if got.size != want.size or not np.array_equal(got, want):
        m = min(got.size, want.size); bad = np.flatnonzero(got[:m] != want[:m]); print("MISMATCH", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"info_yaml.main: {len(cases)} argument vectors ({len(files)} real/DAP-like files) identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
use lvmdap_rs::info_yaml::{info_yaml_main, Outcome};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let rd = |i: &mut usize| -> String { let n = v[*i] as usize; let s = String::from_utf8(v[*i + 1..*i + 1 + n].iter().map(|&c| c as u8).collect()).unwrap(); *i += 1 + n; s };
    let mut i = 0;
    let out_ok = rd(&mut i);
    let nc = v[i] as usize; i += 1;
    let cases: Vec<Vec<String>> = (0..nc).map(|_| { let n = v[i] as usize; i += 1; (0..n).map(|_| rd(&mut i)).collect() }).collect();
    let mut o: Vec<f64> = Vec::new();
    for argv in cases {
        let _ = std::fs::remove_file(&out_ok);
        let (r, so, se) = info_yaml_main(&argv);
        match r { Outcome::Exit(c) => o.extend([1.0, c as f64]), Outcome::Exception(e) => { assert!(!e.starts_with("Unsupported"), "{e}"); o.push(2.0); txt(&mut o, &e) } }
        txt(&mut o, &so); txt(&mut o, &se);
        match std::fs::read(&out_ok) { Ok(w) => { o.extend([1.0, w.len() as f64]); o.extend(w.iter().map(|&c| c as f64)); } Err(_) => o.push(0.0) }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
