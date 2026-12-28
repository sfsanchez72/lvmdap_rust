"""Replay of Claude's gzip reader (src/gzip_read.rs) against Python's gzip module and astropy.

Streams are made from a real LVM SFrame file (first 2 MB) and its FITS HDUs:
- gzip.compress at levels 0 (stored), 1, 4, 6 and 9;
- zlib with fixed-Huffman-only strategy;
- a multi-member file with zero padding between and after members;
- an empty member and a file name/comment/extra header;
- corrupt CRC, truncated stream and bad magic.
gunzip output (or error text) must match gzip.GzipFile(...).read(), the reader astropy uses. A gzipped real FITS file must read through
read_hdus_raw with the same headers and data as astropy."""
import gzip, io, sys, tempfile, zlib, struct
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def member(raw, level=6, strategy=None, name=None, comment=None, extra=None):
    if strategy is None and name is None and comment is None and extra is None:
        return gzip.compress(raw, compresslevel=level, mtime=0)
    c = zlib.compressobj(level, zlib.DEFLATED, -15, 8, strategy if strategy is not None else zlib.Z_DEFAULT_STRATEGY)
    body = c.compress(raw) + c.flush()
    flg = (4 if extra else 0) | (8 if name else 0) | (16 if comment else 0)
    h = b"\x1f\x8b\x08" + bytes([flg]) + b"\0\0\0\0\0\xff"
    if extra: h += struct.pack("<H", len(extra)) + extra
    if name: h += name + b"\0"
    if comment: h += comment + b"\0"
    return h + body + struct.pack("<II", zlib.crc32(raw), len(raw) & 0xffffffff)


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver
    from check_batch8_audit import frames
    f = list(map(str, frames(root)))[3]
    raw = Path(f).read_bytes()[:2_000_000]
    small = raw[:70_000]
    blobs = [(f"level{l}", gzip.compress(raw, compresslevel=l, mtime=0)) for l in (0, 1, 4, 6, 9)]
    blobs += [("fixed", member(small, 6, zlib.Z_FIXED)), ("huffonly", member(small, 6, zlib.Z_HUFFMAN_ONLY)), ("rle", member(small, 9, zlib.Z_RLE)),
              ("multi+pad", member(small[:30000], 1) + b"\0" * 7 + member(small[30000:], 9) + b"\0" * 3), ("empty", member(b"")),
              ("hdrfields", member(small, 4, name=b"x.fits", comment=b"real frame", extra=b"ab\x02\x00zz"))]
    good = member(small, 6)
    blobs += [("badcrc", good[:-8] + struct.pack("<II", 12345, len(small))), ("trunc", good[: len(good) // 2]), ("badmagic", good + b"\x1f\x8c" + good[2:])]
    stream, want = [], []
    for label, b in blobs:
        try: want += [1, *np.frombuffer(gzip.GzipFile(fileobj=io.BytesIO(b)).read(), np.uint8)]
        except Exception as e: want += [2, *text(f"{type(e).__module__ + '.' if type(e).__module__ not in ('builtins',) else ''}{type(e).__name__}: {e}")]
        stream += [len(b), *np.frombuffer(b, np.uint8)]
    with tempfile.TemporaryDirectory() as tmp:
        gz = Path(tmp) / "frame.fits.gz"
        gz.write_bytes(gzip.compress(Path(f).read_bytes(), compresslevel=4))
        with fits.open(gz) as hl:
            astro = [(len(h.header.tostring()), h.header.tostring(), h.fileinfo()["datSpan"]) for h in hl]
            datas = []
            for h in hl:
                b = Path(f).read_bytes(); loc = h.fileinfo()["datLoc"]; n = h.fileinfo()["datSpan"]
                datas.append(b[loc:loc + n])
        p = str(gz).encode()
        with native_driver(None, DRIVER) as run:
            got = np.frombuffer(run(np.asarray(stream + [-1, len(p), *p], float).tobytes()), float)
        exp = list(want) + [len(astro)]
        for (L, hs, n), d in zip(astro, datas): exp += [*text(hs.rstrip())]; exp += [*np.frombuffer(d[:n], np.uint8)[:4096]]
    exp = np.asarray(exp, float)
    if got.size != exp.size or not np.array_equal(got, exp):
        n = min(got.size, exp.size); k = np.flatnonzero(got[:n] != exp[:n])
        print("mismatch", got.size, exp.size, k[:5], bytes(got[max(0, k[0] - 40):k[0] + 60].astype(np.uint8)) if k.size else "", bytes(exp[max(0, k[0] - 40):k[0] + 60].astype(np.uint8)) if k.size else ""); sys.exit(1)
    print(f"gzip_read: {len(blobs)} streams ({', '.join(l for l, _ in blobs)}) match gzip.GzipFile.read (bytes or error text); "
          f"gzipped real SFrame read_hdus_raw matches astropy ({len(astro)} HDUs)")


DRIVER = r"""
use lvmdap_rs::gzip_read::gunzip; use lvmdap_rs::pyfits::read_hdus_raw; use std::io::{Read, Write};
fn text(o: &mut Vec<f64>, s: &str) { let b = s.as_bytes(); o.push(b.len() as f64); o.extend(b.iter().map(|&x| x as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        if v[i] < 0.0 {
            let n = v[i + 1] as usize; let p = String::from_utf8(v[i + 2..i + 2 + n].iter().map(|&x| x as u8).collect()).unwrap(); i += 2 + n;
            let hdus = read_hdus_raw(std::path::Path::new(&p)).unwrap();
            o.push(hdus.len() as f64);
            for (h, d) in &hdus { text(&mut o, h.tostring().unwrap().trim_end()); o.extend(d.iter().take(4096).map(|&x| x as f64)); }
            continue;
        }
        let n = v[i] as usize; let data: Vec<u8> = v[i + 1..i + 1 + n].iter().map(|&x| x as u8).collect(); i += 1 + n;
        match gunzip(&data) { Ok(out) => { o.push(1.0); o.extend(out.iter().map(|&x| x as f64)); } Err(e) => { o.push(2.0); text(&mut o, &e); } }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
