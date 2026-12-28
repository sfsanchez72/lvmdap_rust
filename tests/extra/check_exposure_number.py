"""Replay of Claude's port of bin_frame._exposure_number.

Names: the real binned SFrame file names (lvmSFrame-bin-*-000NNNNN.fits), the pinned example frames, longer and
shorter digit runs, Unicode Nd digits, and digits next to letters. EXPOSURE values: the real primary-header values
of those frames, ints, floats, bools, strings with whitespace, missing, and invalid values."""
import sys
import itertools
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref, root = sys.argv[1], sys.argv[2]
    import re
    g = {"re": re, "np": np}
    reference(ref, "lvmdap/bin_frame.py", {"_exposure_number"}, g)
    names, exps = [], []
    for p in sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")) + sorted((Path(ref) / "_examples/data").glob("*.fits")):
        names.append(p.name)
        exps.append(fits.getheader(p).get("EXPOSURE"))
    names += ["frame.fits", "x123456789.fits", "a1234567.fits", "12345678", "٠١٢٣٤٥٦٧.fits", "ab12345678cd", "1234567_12345678", "123456789012", ""]
    hv = [e for e in exps if e is not None] + [None, 6109, 6109.0, True, " 6109 ", "00006109", "123456789", "-12", "", "61a9", 0]
    stream, want = [], []
    for nm, e in itertools.product(names, hv):
        hdr = {} if e is None else {"EXPOSURE": e}
        try:
            r = g["_exposure_number"](Path("/data") / nm if nm else Path(""), hdr); out = "OK:" + r
        except ValueError:
            out = "ERR"
        want.append(out)
        nb = (nm if nm else Path("").name).encode()
        kind, payload = (0, b"") if e is None else (1, str(e).encode()) if isinstance(e, bool) is False and isinstance(e, int) else \
            (2, repr(e).encode()) if isinstance(e, float) else (3, str(e).encode()) if isinstance(e, bool) else (4, e.encode())
        val = float(e) if kind in (1, 2) else 0.0
        stream += [len(nb), *nb, kind, val, len(payload), *payload]
    with native_driver(None, DRIVER) as run:
        got = run(np.array(stream, float).tobytes()).decode().split("\n")[:-1]
    if got != want:
        print("mismatch", [(a, b) for a, b in zip(got, want) if a != b][:4], len(got), len(want)); sys.exit(1)
    print(f"_exposure_number: {len(want)} name x EXPOSURE combinations (real SFrame names and headers included) matched exactly")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{exposure_number, HeaderValue}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize; let mut out = std::io::stdout().lock();
    let s = |i: &mut usize| { let n = v[*i] as usize; *i += 1; let t = String::from_utf8(v[*i..*i + n].iter().map(|x| *x as u8).collect()).unwrap(); *i += n; t };
    while i < v.len() {
        let name = s(&mut i); let kind = v[i] as i32; let val = v[i + 1]; i += 2; let text = s(&mut i);
        let hvv = match kind { 0 => HeaderValue::Missing, 1 => HeaderValue::Int(val as i64), 2 => HeaderValue::Float(val), 3 => HeaderValue::Bool(text == "True"), _ => HeaderValue::Str(&text) };
        let r = match exposure_number(&name, hvv) { Ok(x) => format!("OK:{x}"), Err(_) => "ERR".into() };
        writeln!(out, "{r}").unwrap();
    }
}
"""

if __name__ == "__main__":
    main()
