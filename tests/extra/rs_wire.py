"""A self-delimiting byte encoding of Python values for the native Rust replay drivers, and its Rust decoder.

Encodings (every token delimits itself):
  PyVal   N | b0 | b1 | i<int>; | f<16 hex bits> | s<nbytes>:<utf8> | l<n>:<items> | t<n>:<items> | d<n>:<k v>...
          | B0/B1 (np.bool_) | I<int>; (np.int64) | F<16 hex> (np.float64) | o<s> (other object, by repr)
  array   A<n>:<16 hex>*n (float64)  |  Z<n>:<0|1>*n (bool)  |  J<n>:<int;>*n (int64)  |  S<n>:<s...>*n (str)
  MTable  M<nrows>;<ncols>;  then per column: <s name> <kind d|f|i|b|s> <mask 0|1> <data> [<Z mask>]
          (d float64 hex, f float32 8-hex bits, i int;, b 0|1, s strings)
"""
import struct

import numpy as np


def _hex(x):
    return f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}"


def _s(x):
    b = str(x).encode()
    return b"s%d:" % len(b) + b


def pyval(v):
    if v is None:
        return b"N"
    if isinstance(v, np.bool_):
        return b"B1" if v else b"B0"
    if isinstance(v, bool):
        return b"b1" if v else b"b0"
    if isinstance(v, np.integer):
        return b"I%d;" % int(v)
    if isinstance(v, int):
        return b"i%d;" % v
    if isinstance(v, np.floating):
        return b"F" + _hex(v).encode()
    if isinstance(v, float):
        return b"f" + _hex(v).encode()
    if isinstance(v, str):
        return _s(v)
    if isinstance(v, list):
        return b"l%d:" % len(v) + b"".join(pyval(x) for x in v)
    if isinstance(v, tuple):
        return b"t%d:" % len(v) + b"".join(pyval(x) for x in v)
    if isinstance(v, dict):
        return b"d%d:" % len(v) + b"".join(pyval(k) + pyval(x) for k, x in v.items())
    b = repr(v).encode()
    return b"o%d:" % len(b) + b


def namespace(ns):
    """An argparse Namespace as a dict PyVal (attribute order kept)."""
    return pyval(dict(vars(ns)))


def farr(a):
    a = np.ravel(np.asarray(a, dtype=float))
    return b"A%d:" % a.size + "".join(_hex(x) for x in a).encode()


def barr(a):
    a = np.ravel(np.asarray(a, dtype=bool))
    return b"Z%d:" % a.size + bytes(48 + int(x) for x in a)


def iarr(a):
    a = np.ravel(np.asarray(a, dtype=np.int64))
    return b"J%d:" % a.size + b"".join(b"%d;" % int(x) for x in a)


def sarr(a):
    a = [x.decode() if isinstance(x, bytes) else str(x) for x in np.ravel(np.asarray(a))]
    return b"S%d:" % len(a) + b"".join(_s(x) for x in a)


def mtable(t):
    out = [b"M%d;%d;" % (len(t), len(t.colnames))]
    for c in t.colnames:
        col = t[c]
        mask = getattr(col, "mask", None)
        has_mask = mask is not None and np.ndim(mask) == 1
        data = np.asarray(col.data if hasattr(col, "data") else col)
        k = data.dtype.kind
        if data.ndim != 1:
            raise ValueError(f"multi-dimensional column {c}")
        if k == "f" and data.dtype.itemsize == 8:
            body = b"d" + b"".join(_hex(x).encode() for x in data)
        elif k == "f" and data.dtype.itemsize == 4:
            body = b"f" + b"".join(f"{x:08x}".encode() for x in data.view(np.uint32))
        elif k in "iu":
            body = b"i" + b"".join(b"%d;" % int(x) for x in data)
        elif k == "b":
            body = b"b" + bytes(48 + int(x) for x in data)
        else:
            body = b"s" + b"".join(_s(x.decode() if isinstance(x, bytes) else x) for x in data)
        out.append(_s(c) + body[:1] + (b"1" if has_mask else b"0") + body[1:] + (barr(mask) if has_mask else b""))
    return b"".join(out)


RUST = r"""
#[allow(dead_code)]
mod wire {
    use lvmdap_rs::pyyaml_dump::PyVal;
    use lvmdap_rs::strong_priority::{MCol, MData, MTable};
    pub struct W<'a> { pub b: &'a [u8], pub p: usize }
    impl<'a> W<'a> {
        pub fn new(b: &'a [u8]) -> Self { W { b, p: 0 } }
        fn c(&mut self) -> u8 { let c = self.b[self.p]; self.p += 1; c }
        fn upto(&mut self, t: u8) -> &'a str {
            let s = self.p; while self.b[self.p] != t { self.p += 1; } let r = std::str::from_utf8(&self.b[s..self.p]).unwrap(); self.p += 1; r
        }
        fn hex(&mut self, n: usize) -> u64 { let s = std::str::from_utf8(&self.b[self.p..self.p + n]).unwrap(); self.p += n; u64::from_str_radix(s, 16).unwrap() }
        fn int(&mut self) -> i64 { self.upto(b';').parse().unwrap() }
        fn str_body(&mut self) -> String { let n: usize = self.upto(b':').parse().unwrap(); let s = String::from_utf8(self.b[self.p..self.p + n].to_vec()).unwrap(); self.p += n; s }
        pub fn s(&mut self) -> String { assert_eq!(self.c(), b's'); self.str_body() }
        pub fn pyval(&mut self) -> PyVal {
            match self.c() {
                b'N' => PyVal::None,
                b'b' => PyVal::Bool(self.c() == b'1'),
                b'B' => PyVal::NpBool(self.c() == b'1'),
                b'i' => PyVal::Int(self.int()),
                b'I' => PyVal::NpInt64(self.int()),
                b'f' => PyVal::Float(f64::from_bits(self.hex(16))),
                b'F' => PyVal::NpFloat64(f64::from_bits(self.hex(16))),
                b's' => PyVal::Str(self.str_body()),
                b'o' => PyVal::Other(self.str_body()),
                b'l' => { let n: usize = self.upto(b':').parse().unwrap(); PyVal::List((0..n).map(|_| self.pyval()).collect()) }
                b't' => { let n: usize = self.upto(b':').parse().unwrap(); PyVal::Tuple((0..n).map(|_| self.pyval()).collect()) }
                b'd' => { let n: usize = self.upto(b':').parse().unwrap(); PyVal::Dict((0..n).map(|_| (self.pyval(), self.pyval())).collect()) }
                c => panic!("bad PyVal tag {}", c as char),
            }
        }
        pub fn ns(&mut self) -> lvmdap_rs::py_ns::Ns {
            match self.pyval() {
                PyVal::Dict(d) => lvmdap_rs::py_ns::Ns(d.into_iter().map(|(k, v)| (match k { PyVal::Str(s) => s, _ => panic!() }, v)).collect()),
                _ => panic!("namespace"),
            }
        }
        pub fn farr(&mut self) -> Vec<f64> { assert_eq!(self.c(), b'A'); let n: usize = self.upto(b':').parse().unwrap(); (0..n).map(|_| f64::from_bits(self.hex(16))).collect() }
        pub fn barr(&mut self) -> Vec<bool> { assert_eq!(self.c(), b'Z'); let n: usize = self.upto(b':').parse().unwrap(); (0..n).map(|_| self.c() == b'1').collect() }
        pub fn iarr(&mut self) -> Vec<i64> { assert_eq!(self.c(), b'J'); let n: usize = self.upto(b':').parse().unwrap(); (0..n).map(|_| self.int()).collect() }
        pub fn sarr(&mut self) -> Vec<String> { assert_eq!(self.c(), b'S'); let n: usize = self.upto(b':').parse().unwrap(); (0..n).map(|_| self.s()).collect() }
        pub fn mtable(&mut self) -> MTable {
            assert_eq!(self.c(), b'M');
            let len = self.int() as usize; let nc = self.int() as usize;
            let mut cols = Vec::new();
            for _ in 0..nc {
                let name = self.s();
                let kind = self.c(); let has_mask = self.c() == b'1';
                let data = match kind {
                    b'd' => MData::F64((0..len).map(|_| f64::from_bits(self.hex(16))).collect()),
                    b'f' => MData::F32((0..len).map(|_| f32::from_bits(self.hex(8) as u32)).collect()),
                    b'i' => MData::I64((0..len).map(|_| self.int()).collect()),
                    b'b' => MData::Bool((0..len).map(|_| self.c() == b'1').collect()),
                    _ => MData::Str((0..len).map(|_| self.s()).collect()),
                };
                let mask = if has_mask { Some(self.barr()) } else { None };
                cols.push(MCol { name, data, mask });
            }
            MTable { len, cols }
        }
    }
    pub fn hx(v: f64) -> String { format!("{:016x}", v.to_bits()) }
    pub fn hxs(v: &[f64]) -> String { v.iter().map(|&x| hx(x)).collect::<Vec<_>>().join(",") }
}
"""


def hexs(a):
    return ",".join(_hex(x) for x in np.ravel(np.asarray(a, dtype=float)))
