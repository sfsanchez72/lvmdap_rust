#!/usr/bin/env python3
"""Replay of astropy 7.2 `Table.write(..., format='ascii.ecsv')` with table meta against
astropy_ecsv_write::ecsv_text_meta (header through pyyaml_dump::dump_nodes at width 130).

Tables: Gaia-cache-like columns (int64 source_id, float64 with nan/inf/-0.0/long reprs, bool, bytes S16/S41 with
empty, spaced and quoted values) and small edge tables (one column, zero rows, names needing quotes).
Meta: none, the real gaia_live cone ADQL (single-quoted and wrapped at width 130), timestamps, number-like and
boolean-like strings ('2.1.6', '1.0', 'yes', 'null', '~'), strings with ': ', '#', quotes, leading spaces, empty
strings and very long words that cannot be wrapped.
Delimiters: ' ' (default) and ','.
Compared: the written text, byte for byte.

usage: python3 check_ecsv_meta_write.py REF
"""
import io
import struct
import sys
import types
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_local_batch12 import consts  # noqa: E402
from check_wls import native_driver, reference  # noqa: E402

DRIVER = r"""
use lvmdap_rs::astropy_ecsv_write::*; use std::io::Read;
fn hx(s: &str) -> String { String::from_utf8((1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    let mut out = String::new();
    let mut lines = inp.lines();
    while let Some(h) = lines.next() {
        let p: Vec<&str> = h.split(' ').collect();   // T <delim hex> <ncols> <nmeta>
        let delim = hx(p[1]).chars().next().unwrap();
        let (nc, nm): (usize, usize) = (p[2].parse().unwrap(), p[3].parse().unwrap());
        let mut cols = Vec::new();
        for _ in 0..nc {
            let c: Vec<&str> = lines.next().unwrap().split(' ').collect();
            let v: Vec<&str> = lines.next().unwrap().split(' ').filter(|x| !x.is_empty()).collect();
            let col = match c[1] {
                "i8" => EcsvCol::I64(v.iter().map(|x| x.parse().unwrap()).collect()),
                "f8" => EcsvCol::F64(v.iter().map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap())).collect()),
                "b1" => EcsvCol::Bool(v.iter().map(|x| *x == "1").collect()),
                _ => EcsvCol::Str(v.iter().map(|x| hx(x)).collect()),
            };
            cols.push((hx(c[0]), col));
        }
        let meta: Vec<(String, String)> = (0..nm).map(|_| { let l = lines.next().unwrap(); let (k, v) = l.split_once(' ').unwrap(); (hx(k), hx(v)) }).collect();
        match ecsv_text_meta(&cols, delim, &meta) { Ok(t) => out.push_str(&t), Err(e) => out.push_str(&format!("ERR {e}\n")) }
        out.push_str("@@\n");
    }
    print!("{out}");
}
"""


def x(s):
    return "x" + s.encode().hex()


def main():
    ref = sys.argv[1]
    from astropy.table import Table
    g = {"np": np}
    gsn = {"np": np}
    consts(ref, "lvmdap/gaia_stars.py", {"SOURCE_COLUMNS", "PHYSICAL", "AP_COLUMNS", "RADIUS_DEG"}, gsn)
    g["gs"] = types.SimpleNamespace(**{k: gsn[k] for k in ("SOURCE_COLUMNS", "AP_COLUMNS", "RADIUS_DEG")})
    consts(ref, "lvmdap/gaia_live.py", {"RELEASE", "CONE_COLUMNS", "PARAMETERS", "ARCHIVE"}, g)
    reference(ref, "lvmdap/gaia_live.py", {"query"}, g)
    rng = np.random.default_rng(424242)
    adqls = [g["query"](ra, de, gm, nm, g["gs"].RADIUS_DEG) for ra, de, gm, nm in
             ((10.5, -70.0, 16.0, 20000), (359.99999999, 89.9, 17.5, 5), (0.0, -0.0, 16, 100000))]
    metas = [None,
             OrderedDict(QUERY=adqls[0], DATE="2026-12-24T22:00:00.123456+00:00", ARCHIVE=g["ARCHIVE"], GAIAREL="gaiadr4",
                         CODEVER="2.1.6", CACHEID="0123456789abcdef0123456789abcdef"),
             OrderedDict(QUERY=adqls[1], DATE="2026-01-01T00:00:00+00:00", ARCHIVE="https://example.invalid/tap/",
                         GAIAREL="gaiadr4", CODEVER="1.0", CACHEID="00000000000000000000000000000000"),
             OrderedDict(QUERY=adqls[2], A="yes", B="null", C="~", D="a: b", E="x # y", F="it's", G=' "q" ', H="",
                         I="w" * 200, J="2026-12-24", K="0x1F", L="-.inf", M="a" + " b" * 90)]

    def gaia_table(n):
        d = OrderedDict()
        d["source_id"] = np.arange(10**17, 10**17 + 7 * n, 7, dtype=np.int64)[:n]
        for k in ("ra", "dec", "phot_g_mean_mag", "parallax"):
            v = rng.normal(0, 50, n)
            if n > 3:
                v[0], v[1], v[2], v[3] = np.nan, np.inf, -0.0, 0.1 + 0.2
            d[k] = v
        d["has_xp_continuous"] = rng.random(n) < 0.5
        d["phot_variable_flag"] = np.array([[b"", b"VARIABLE", b"NOT AVAILABLE", b'x"y'][i % 4] for i in range(n)], dtype="S16")
        d["non_single_star"] = (rng.random(n) < 0.3).astype(float)
        d["flags_gspspec"] = np.array([[b"", b"0" * 41, b"12 34"][i % 3] for i in range(n)], dtype="S41")
        return Table(d)

    tables = [gaia_table(0), gaia_table(1), gaia_table(5), gaia_table(40),
              Table({"a": np.array([1, 2], dtype=np.int64)}), Table({"only": np.array([b"", b"z"], dtype="S4")}),
              Table({"x y": np.array([1.5]), "q'": np.array([True])})]
    stdin, want = [], []
    for ti, t in enumerate(tables):
        for mi, meta in enumerate(metas):
            for delim in (" ", ","):
                tt = t.copy()
                tt.meta.clear()
                if meta:
                    tt.meta.update(meta)
                s = io.StringIO()
                kw = {} if delim == " " else {"delimiter": ","}
                tt.write(s, format="ascii.ecsv", **kw)
                want.append((s.getvalue(), ti, mi, delim))
                lines = [f"T {x(delim)} {len(tt.colnames)} {len(tt.meta)}"]
                for c in tt.colnames:
                    a = np.asarray(tt[c])
                    if a.dtype == np.int64:
                        k, v = "i8", " ".join(str(int(q)) for q in a)
                    elif a.dtype == np.float64:
                        k, v = "f8", " ".join(f"{struct.unpack('=Q', struct.pack('=d', q))[0]:016x}" for q in a)
                    elif a.dtype == bool:
                        k, v = "b1", " ".join("1" if q else "0" for q in a)
                    else:
                        k, v = "s", " ".join(x(bytes(q).decode()) for q in a)
                    lines += [f"{x(c)} {k}", v]
                lines += [f"{x(k)} {x(v)}" for k, v in tt.meta.items()]
                stdin.append("\n".join(lines))
    with native_driver(None, DRIVER) as run:
        got = run(("\n".join(stdin) + "\n").encode()).decode().split("@@\n")
    bad = 0
    for (w, ti, mi, d), gv in zip(want, got):
        if gv != w:
            bad += 1
            wl, gl = w.splitlines(), gv.splitlines()
            i = next((i for i, (a, b) in enumerate(zip(wl, gl)) if a != b), min(len(wl), len(gl)))
            print(f"table {ti} meta {mi} delim {d!r}: MISMATCH at line {i}\n  py {wl[i] if i < len(wl) else None!r}\n  rs {gl[i] if i < len(gl) else None!r}")
    assert len(got) == len(want) + 1
    print(f"ecsv_text_meta: {len(want)} tables written; text {'byte-identical' if bad == 0 else 'DIFFERS'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
