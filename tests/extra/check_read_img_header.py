"""Replay of Claude's port of pyFIT3D tools.read_img_header on real LVM FITS files.

Files are the real binned SFrames and the pinned example frames. Card lists are every plain keyword of each primary
header (and lower-case/padded spellings), plus missing keywords, in chunks. The printed line is compared exactly
(Python run with stdout captured and with an output file)."""
import contextlib
import io
import sys
import tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    g = {"np": np, "io": io, "sys": sys, "get_data_from_fits": pio.get_data_from_fits}
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"read_img_header"}, g)
    files = sorted(Path(root).glob("*/*/*/lvmSFrame-bin-*.fits")) + sorted((Path(ref) / "_examples/data").glob("*.fits"))
    tmp = Path(tempfile.mkdtemp(prefix="rih-", dir="/tmp/claude-1000/s/913557857182/scratchpad"))
    crafted = [["LONGK   = 'abc&'", "CONTINUE  'def'"], ["LONGK   = 'ab''c&'", "CONTINUE  'd''''ef&' / cm1", "CONTINUE  'gh  ' / cm2"],
               ["LONGK   = 'abc   &'", "CONTINUE  '  def   '"],
               ["LONGK   = 'abc&'  / first", "CONTINUE  '&'", "CONTINUE  ''"], ["LONGK   = 'a''&'", "CONTINUE  '''b'"],
               ["LONGK   = 'p&q&'", "CONTINUE  'r&  ' /x", "CONTINUE  's' y'"]]
    for j, cs in enumerate(crafted):
        raw = "".join(c.ljust(80) for c in ["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0"] + cs + ["OTHER   = 'after   '", "END"]).ljust(2880)
        fp = tmp / f"crafted{j}.fits"; fp.write_bytes(raw.encode()); files.append(fp)
    want, stream, ncards, nlong = [], [], 0, [0]
    for f in files:
        h = fits.getheader(f)
        keys = [c.keyword for c in h.cards if c.keyword and c.keyword not in ("COMMENT", "HISTORY") and len(c.keyword) <= 8 and "." not in c.keyword
                and not isinstance(c.value, fits.card.Undefined)]
        nlong[0] += sum("CONTINUE" in c.image for c in h.cards)
        keys += [k.lower() for k in keys[:10]] + [f" {k} " for k in keys[:5]] + ["NOPE", "XYZZY"]
        for i in range(0, len(keys), 17):
            chunk = keys[i:i + 17]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                g["read_img_header"](str(f), chunk)
            out = tmp / "o.txt"
            g["read_img_header"](str(f), chunk, str(out))
            if out.read_text() != buf.getvalue():
                print("python stdout/file differ"); sys.exit(1)
            want.append(buf.getvalue())
            enc = lambda s: [len(s.encode()), *s.encode()]
            stream += [*enc(str(f)), len(chunk)]
            for k in chunk:
                stream += enc(k)
            ncards += len(chunk)
    with native_driver(None, DRIVER) as run:
        got = run(np.array(stream, float).tobytes()).decode().split("\x02")[:-1]
    if got != want:
        print("mismatch", [(a, b) for a, b in zip(got, want) if a != b][:2]); sys.exit(1)
    print(f"read_img_header: {len(want)} calls on {len(files) - len(crafted)} real + {len(crafted)} crafted FITS files ({ncards} card lookups, hits and misses) matched exactly, including {nlong[0]} long-string (CONTINUE) cards, real and crafted")


DRIVER = r"""
use lvmdap_rs::fit3d_file_tools::read_img_header; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0usize; let mut out = std::io::stdout().lock();
    let s = |i: &mut usize| { let n = v[*i] as usize; *i += 1; let t = String::from_utf8(v[*i..*i + n].iter().map(|x| *x as u8).collect()).unwrap(); *i += n; t };
    while i < v.len() {
        let f = s(&mut i); let n = v[i] as usize; i += 1;
        let keys: Vec<String> = (0..n).map(|_| s(&mut i)).collect();
        let k: Vec<&str> = keys.iter().map(|x| x.as_str()).collect();
        write!(out, "{}\x02", read_img_header(&f, &k).unwrap()).unwrap();
    }
}
"""

if __name__ == "__main__":
    main()
