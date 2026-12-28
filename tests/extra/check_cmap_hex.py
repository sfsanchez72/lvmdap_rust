"""Replay of Claude's ports of hex_to_rgb and rgb_to_dec (cmapCLC.py and cmaps_CLC.py, identical bodies).

Inputs: every hex string literal in the two pinned modules (their real colour lists), short forms ('#fff'),
lengths not divisible by 3, '#' on both ends, whitespace, signs, 0x prefixes and underscores inside chunks, and
invalid strings (ValueError). Results and error/no-error status are compared bit for bit for both modules."""
import re
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    mods = []
    lits = set()
    for f in ("lvmdap/cmapCLC.py", "lvmdap/cmaps_CLC.py"):
        g = {}
        reference(ref, f, {"hex_to_rgb", "rgb_to_dec"}, g)
        mods.append(g)
        lits |= set(re.findall(r'"(#[0-9a-fA-F]+)"', (Path(ref) / f).read_text()))
    cases = sorted(lits) + ["#fff", "abc", "#01025a#", "##ABCDEF", "1234", "#12345", "0x10x20x3", " 1 2 3", "+1+2+3", "1_21_21_2",
                            "_12_12_1", "#zzzzzz", "#1", "", "-f-f-f", "0x_10x_10x_1", "1__21__21__2", "ffffffffffff", "é1é2é3", "١٢٣", "\u00a0a\u00a0b\u00a0c"]
    stream, want = [], []
    for s in cases:
        b = s.encode()
        stream += [len(b), *b]
        for g in mods:
            try:
                r = g["hex_to_rgb"](s); d = g["rgb_to_dec"](r)
                want += [1.0, len(r), *map(float, r), *d]
            except ValueError:
                want += [0.0]
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.array(stream, float).tobytes()), dtype=float)
    want = np.array(want)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        print("mismatch", got.size, want.size); sys.exit(1)
    print(f"hex_to_rgb/rgb_to_dec of cmapCLC and cmaps_CLC: {len(cases)} strings ({len(lits)} pinned colour literals) matched "
          f"bit-exactly in both modules ({want.size} values incl. error flags)")


DRIVER = r"""
use lvmdap_rs::recipe_ports::{hex_to_rgb, rgb_to_dec}; use std::io::{Read, Write};
fn main() {
    let mut b = vec![]; std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let (mut i, mut o) = (0usize, Vec::<f64>::new());
    while i < v.len() {
        let n = v[i] as usize; i += 1; let s = String::from_utf8(v[i..i + n].iter().map(|x| *x as u8).collect()).unwrap(); i += n;
        for _ in 0..2 {
            match hex_to_rgb(&s) {
                Ok(r) => { o.push(1.0); o.push(r.len() as f64); o.extend(r.iter().map(|x| *x as f64)); o.extend(rgb_to_dec(&r)); }
                Err(_) => o.push(0.0),
            }
        }
    }
    let mut out = std::io::stdout().lock();
    for x in &o { out.write_all(&x.to_ne_bytes()).unwrap(); }
}
"""

if __name__ == "__main__":
    main()
