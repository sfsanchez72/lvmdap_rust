#!/usr/bin/env python3
"""Replay of gaia_live.acquire on its archive-query path (acquire_locked: split_catalog, the cache meta, the ECSV
write through atomic_write, the timing line, cache_provenance) against gaia_live::acquire_with.

The pinned lvmdap.gaia_live module is imported. Its `tap`, `sleep`, `perf_counter`, `datetime` and `uuid4`
globals are replaced by stubs; the live Gaia TAP service is out of scope. The TAP answers are recorded on the
Python side and replayed in order by the Rust stub; the clock, timer and CACHEID values are fed the same way.
Per real exposure of the four binned SFrames (`exposure_geometry`), in a fresh cache directory per side:
- a cold query: status 'query', with N stars over 1-3 parameter batches, including an empty catalogue;
- the same request again: status 'cache', read back from the written file;
- gaia_refresh: a new query even though the cache matches;
- a larger radius: no cache match, so a query; a smaller one (subset of a cached catalogue): status 'cache';
- a persistent TAP failure: the exception, with no file written;
- an invalid gaia_timeout.
Compared: the returned rows (every column bit for bit) and meta, the status, the provenance (name, SHA-256,
size), the warnings, stdout, the exception text, and the cache files written (bytes).

usage: python3 check_gaia_acquire_query.py REF
"""
import contextlib
import glob
import io
import os
import re
import struct
import sys
import tempfile
import types
import warnings
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_gaia_live_split_catalog import enc_col  # noqa: E402
from check_wls import native_driver  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


class TapError(Exception):
    pass


def ser_rows(t):
    out = []
    for k in t.colnames:
        a = np.asarray(t[k])
        if a.dtype == np.int64:
            v = "i8 " + ",".join(str(int(x)) for x in a)
        elif a.dtype == np.float64:
            v = "f8 " + ",".join(f"{struct.unpack('=Q', struct.pack('=d', x))[0]:016x}" for x in a)
        elif a.dtype == bool:
            v = "b1 " + "".join("1" if x else "0" for x in a)
        else:
            v = f"S{a.dtype.itemsize} " + ",".join(bytes(x).hex() for x in a)
        out.append(f"{k} {v}")
    out.append("M " + "|".join(f"{k}={v}" for k, v in t.meta.items()))
    return "\n".join(out)


DRIVER = r"""
use lvmdap_rs::gaia_live::*; use lvmdap_rs::pyfits::Column; use lvmdap_rs::pyyaml_dump::PyVal; use std::io::Read;
fn hexs(s: &str) -> Vec<u8> { (1..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }
fn hstr(s: &str) -> String { String::from_utf8(hexs(s)).unwrap() }
fn rows_s(r: &Rows) -> String {
    let mut o: Vec<String> = r.cols.iter().map(|(k, c)| format!("{k} {}", match c {
        NCol::I64(v) => format!("i8 {}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
        NCol::F64(v) => format!("f8 {}", v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(",")),
        NCol::Bool(v) => format!("b1 {}", v.iter().map(|&x| if x { "1" } else { "0" }).collect::<String>()),
        NCol::S(v, w) => format!("S{w} {}", v.iter().map(|b| b.iter().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(",")),
    })).collect();
    o.push(format!("M {}", r.meta.iter().map(|(k, v)| match (k, v) { (PyVal::Str(a), PyVal::Str(b)) => format!("{a}={b}"), _ => panic!() }).collect::<Vec<_>>().join("|")));
    o.join("\n")
}
fn main() {
    let mut inp = String::new(); std::io::stdin().read_to_string(&mut inp).unwrap();
    let mut lines = inp.lines();
    while let Some(head) = lines.next() {
        // CASE dir expnum ra dec gmax radius nmax refresh offline timeout url perf0 perf1 date uuid nresp
        let p: Vec<&str> = head.split(' ').collect();
        let f = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
        let args = AcquireArgs { gaia_star_gmax: f(p[5]), gaia_star_nmax: p[7].parse().unwrap(), gaia_radius: f(p[6]),
            gaia_refresh: p[8] == "1", gaia_offline: p[9] == "1", gaia_cache_dir: PyVal::Str(hstr(p[1])),
            gaia_tap_url: hstr(p[11]), gaia_timeout: f(p[10]) };
        let perf = [f(p[12]), f(p[13])];
        let (date, uuid) = (hstr(p[14]), hstr(p[15]));
        let nresp: usize = p[16].parse().unwrap();
        let mut resp: std::collections::VecDeque<Result<Vec<GCol>, String>> = Default::default();
        for _ in 0..nresp {
            let h = lines.next().unwrap();
            if let Some(e) = h.strip_prefix("ERR ") { resp.push_back(Err(hstr(e))); continue; }
            let nc: usize = h.strip_prefix("TAB ").unwrap().parse().unwrap();
            let mut t = Vec::new();
            for _ in 0..nc {
                let c: Vec<&str> = lines.next().unwrap().split(' ').collect();
                let n: usize = c[3].parse().unwrap();
                let vl = lines.next().unwrap();
                let v: Vec<&str> = if n == 0 { vec![] } else { vl.split(' ').collect() };
                let m = lines.next().unwrap();
                let mask = if m == "M-" { None } else { Some(m[1..].bytes().map(|b| b == b'1').collect()) };
                let data = match c[2] {
                    "bool" => GData::Num(Column::Bool(v.iter().map(|x| *x == "1").collect())),
                    "i64" => GData::Num(Column::I64(v.iter().map(|x| x.parse().unwrap()).collect())),
                    "f64" => GData::Num(Column::F64(v.iter().map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap())).collect())),
                    "bytes" => GData::Bytes(v.iter().map(|x| hexs(x)).collect()),
                    "text" => GData::Text(v.iter().map(|x| hstr(x)).collect()),
                    k => panic!("{k}"),
                };
                t.push(GCol { name: c[1].to_string(), data, mask, description: None });
            }
            resp.push_back(Ok(t));
        }
        let mut k = 0usize;
        let mut tap = |_a: &str, _q: &str, _t: f64| -> Result<Vec<GCol>, String> { resp.pop_front().unwrap() };
        let mut sleep = |_s: f64| {};
        let mut perf_counter = || { let v = perf[k.min(1)]; k += 1; v };
        let mut now_iso = || date.clone();
        let mut uuid_hex = || uuid.clone();
        let mut io = QueryIo { tap: &mut tap, sleep: &mut sleep, perf_counter: &mut perf_counter, now_iso: &mut now_iso,
                               uuid_hex: &mut uuid_hex, code_version: "2.1.6".into() };
        println!("@@CASE");
        let r = acquire_with(&args, p[2].parse().unwrap(), f(p[3]), f(p[4]), None, Some(&mut io));
        let txt = match r {
            Err(e) => format!("ERR {e}"),
            Ok((rows, st, prov, w)) => format!("{}\nS {st}\nV {} {} {}\nW {}", rows_s(&rows), prov.0, prov.1, prov.2, w.join("|")),
        };
        println!("@@RESULT\n{txt}");
    }
}
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.gaia_live as gl
    import lvmdap.gaia_stars as gs
    from astropy.table import MaskedColumn, Table
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    geoms = [gl.exposure_geometry(f)[:3] for f in frames]
    rng = np.random.default_rng(2512)

    def cone(n, ra, dec):
        ids = rng.choice(np.arange(10**17, 10**17 + 50 * max(n, 1), 7, dtype=np.int64), n, replace=False)
        cols = []
        for k in gl.CONE_COLUMNS:
            if k == "source_id":
                cols.append(MaskedColumn(ids, name=k))
            elif k == "phot_variable_flag":
                cols.append(MaskedColumn(rng.choice(["VARIABLE", "NOT_AVAILABLE", "CONSTANT"], n), name=k, mask=rng.random(n) < 0.2))
            elif k in ("ra", "dec"):
                c = ra if k == "ra" else dec
                cols.append(MaskedColumn(c + rng.normal(0, 0.1, n), name=k))
            else:
                cols.append(MaskedColumn(rng.normal(10, 3, n) * 10.0 ** rng.integers(-3, 4, n), name=k, mask=rng.random(n) < 0.1))
        return Table(cols)

    def part(table, columns, ids):
        sel = ids[rng.random(len(ids)) < 0.6]
        sel = sel[rng.permutation(len(sel))]
        cols = [MaskedColumn(sel, name="source_id")]
        for k in columns:
            if k == "flags_gspspec":
                cols.append(MaskedColumn(["".join(rng.choice(list("0123456789 "), 41)) for _ in sel], name=k, mask=rng.random(len(sel)) < 0.25))
            else:
                cols.append(MaskedColumn(rng.normal(0, 1, len(sel)), name=k, mask=rng.random(len(sel)) < 0.2))
        return Table(cols)

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        tmp = Path(tmp)
        stdin, want, dirs = [], [], []
        counter = [0]
        for gi, (expnum, ra, dec) in enumerate(geoms):
            dpy, drs = tmp / f"py{gi}", tmp / f"rs{gi}"
            dirs.append((dpy, drs))
            nstars = [0, 7, 1003, 2100][gi]
            r0 = gs.RADIUS_DEG
            plan = [("cold", 16.0, r0, 20000, False, 300.0, None), ("again", 16.0, r0, 20000, False, 300.0, None),
                    ("refresh", 16.0, r0, 20000, True, 45.0, None), ("radius", 16.0, 0.4, 500, False, 300.0, None), ("subset", 15.5, 0.2, 500, False, 300.0, None),
                    ("fail", 17.0, 0.3, 50, False, 300.0, "persistent"), ("badtimeout", 17.0, 0.3, 50, False, float("nan"), None)]
            for name, gmax, radius, nmax, refresh, timeout, fault in plan:
                answers = []
                ncone = nstars if name != "radius" else min(nstars, 30)
                cone_t = cone(ncone, ra, dec)

                def tap(archive, adql, to):
                    if fault == "persistent":
                        answers.append(("ERR", "TapError: HTTP Error 503"))
                        raise TapError("HTTP Error 503")
                    if adql.startswith("SELECT TOP"):
                        t = cone_t
                    else:
                        m = re.match(r"SELECT (?:DISTINCT )?(.*?) FROM \w+\.(\w+) WHERE source_id IN \((.*)\)$", adql)
                        ids = np.array([int(x) for x in m.group(3).split(",")], dtype=np.int64)
                        t = part(m.group(2), gl.PARAMETERS[m.group(2)], ids)
                    answers.append(("TAB", t))
                    return t
                perf = [1000.0 + 7.25 * counter[0], 1000.0 + 7.25 * counter[0] + 1.23456 + 0.005 * gi]
                pc = iter(perf)
                date = f"2026-12-24T22:{gi:02d}:{counter[0] % 60:02d}.{123456 + counter[0]:06d}+00:00"
                uid = f"{counter[0]:032x}"
                counter[0] += 1
                gl.tap = tap
                gl.sleep = lambda s: None
                gl.perf_counter = lambda: next(pc)
                gl.datetime = types.SimpleNamespace(now=lambda tz, d=date: types.SimpleNamespace(isoformat=lambda: d))
                gl.uuid4 = lambda u=uid: types.SimpleNamespace(hex=u)
                args = Namespace(gaia_star_gmax=gmax, gaia_star_nmax=nmax, gaia_radius=radius, gaia_refresh=refresh,
                                 gaia_offline=False, gaia_cache_dir=str(dpy), gaia_tap_url=gl.ARCHIVE, gaia_timeout=timeout)
                out = io.StringIO()
                with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(out):
                    warnings.simplefilter("always")
                    try:
                        rows, status, prov = gl.acquire(args, expnum, ra, dec, "2.1.6")
                        txt = (ser_rows(rows) + f"\nS {status}\nV {prov['gaia_catalog_cache']} {prov['gaia_catalog_sha256']} "
                               f"{prov['gaia_cache_bytes']}")
                    except Exception as exc:  # noqa: BLE001
                        txt = f"ERR {type(exc).__name__}: {exc}"
                    if not txt.startswith("ERR"):
                        txt += "\nW " + "|".join(str(x.message) for x in w)
                want.append((name, gi, out.getvalue().replace(str(dpy), "<D>"), txt.replace(str(dpy), "<D>")))
                f = lambda v: f"{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}"  # noqa: E731
                lines = [" ".join(["CASE", "x" + str(drs).encode().hex(), str(expnum), f(ra), f(dec), f(gmax), f(radius), str(nmax),
                                   str(int(refresh)), "0", f(timeout), "x" + gl.ARCHIVE.encode().hex(), f(perf[0]), f(perf[1]),
                                   "x" + date.encode().hex(), "x" + uid.encode().hex(), str(len(answers))])]
                for kind, t in answers:
                    if kind == "ERR":
                        lines.append("ERR x" + t.encode().hex())
                    else:
                        lines.append(f"TAB {len(t.colnames)}")
                        lines.append("".join(enc_col(c, t[c]) for c in t.colnames).rstrip("\n"))
                stdin.append("\n".join(lines))
        with native_driver(None, DRIVER) as run:
            raw = run(("\n".join(stdin) + "\n").encode()).decode()
        got = raw.split("@@CASE\n")[1:]
        bad = 0
        for (name, gi, wout, wtxt), g in zip(want, got):
            gout, gtxt = g.split("@@RESULT\n", 1)
            drs = str(dirs[gi][1])
            gout, gtxt = gout.replace(drs, "<D>"), gtxt.rstrip("\n").replace(drs, "<D>")
            if gtxt.startswith("ERR Unsupported"):
                bad += 1
                print(f"exposure {gi} {name}: refused by Rust ({gtxt[:150]})")
            elif (gout, gtxt) != (wout, wtxt):
                bad += 1
                wl, gl_ = (wout + wtxt).splitlines(), (gout + gtxt).splitlines()
                i = next((i for i, (a, b) in enumerate(zip(wl, gl_)) if a != b), min(len(wl), len(gl_)))
                print(f"exposure {gi} {name}: MISMATCH at line {i}\n  py {wl[i][:250] if i < len(wl) else None}\n  rs {gl_[i][:250] if i < len(gl_) else None}")
        nfiles = 0
        for dpy, drs in dirs:
            pf = sorted(p.name for p in dpy.glob("*")) if dpy.exists() else []
            rf = sorted(p.name for p in drs.glob("*")) if drs.exists() else []
            if pf != rf:
                bad += 1
                print(f"cache directory listing differs: py {pf} rs {rf}")
                continue
            if os.environ.get("ACQ_LIST"):
                print("listing", dpy.name, pf)
            for n in pf:
                nfiles += 1
                if (dpy / n).read_bytes() != (drs / n).read_bytes():
                    bad += 1
                    print(f"cache file {n} differs")
        assert len(got) == len(want)
    kinds = {}
    for name, *_ in want:
        kinds[name] = kinds.get(name, 0) + 1
    print(f"acquire (query path): {len(want)} cases over {len(geoms)} real exposures {kinds}; rows, meta, status, provenance, "
          f"stdout and {nfiles} cache files {'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
