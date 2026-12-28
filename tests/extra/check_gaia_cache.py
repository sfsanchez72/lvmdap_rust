"""Replay of the astropy ECSV reader (src/astropy_ecsv.rs) and the Gaia cache lookup (gaia_live.cached, cache_hit,
acquire's cache/offline paths) against the pinned Python (astropy 7.2.0 Table.read/Table.write).

Part 1, ECSV reader: catalogues written by astropy itself in the `normalize` schema at the real exposures' geometry,
with full `acquire` meta (long ADQL queries folded by the YAML emitter, ISO dates, uuid). They include NaN/inf,
masked values, and strings with quotes, spaces, tabs and empty values. The files are then mutated textually:
- comma delimiter, CRLF, blank and indented comment lines, extra spaces, quoted multi-line fields;
- column-count mismatches, bad bool/int/float values, renamed header columns, missing/garbled `%ECSV` lines;
- broken YAML, missing `datatype`, float32 columns, a `# ` line inside a folded query.
Every column is compared (name, kind, values bitwise, mask), plus the meta repr, or the exception class and message.

Part 2, cache lookup: per real SFrame exposure (`exposure_geometry`), a cache directory with exact, larger
magnitude/radius and TOP-capped caches, wrong queries, missing keys and invalid files; `cache_hit`
(rows, path, warnings), and `acquire` offline (status, provenance, RuntimeError), refresh/limit errors, all
compared column by column."""
import glob, os, shutil, sys, tempfile, uuid, warnings
from argparse import Namespace
from pathlib import Path
import numpy as np
from astropy.table import Table, MaskedColumn
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[3] / "lvmdap_rust_handoff/verified-_p5fui_i/LVM/spectro/redux/1.4.0-alpha-bin"


def hx(s): return s.encode().hex()


def ser_table(t):
    out = [f"T\t{len(t.colnames)}"]
    for k in t.colnames:
        a = np.array(np.ma.getdata(t[k])); m = np.ma.getmaskarray(t[k]) if isinstance(t[k], MaskedColumn) else None
        kind = a.dtype.kind
        if kind == "f" and a.dtype.itemsize == 8: vals = [f"{v:016x}" for v in a.view("<u8").tolist()]; kd = "F"
        elif kind == "f": vals = [f"{v:08x}" for v in a.astype("<f4").view("<u4").tolist()]; kd = "f"
        elif kind == "i": vals = [str(v) for v in a.tolist()]; kd = "I"
        elif kind == "b": vals = ["1" if v else "0" for v in a.tolist()]; kd = "B"
        elif kind == "U": vals = [hx(v) for v in a.tolist()]; kd = "U"
        elif kind == "S": vals = [v.hex() for v in a.tolist()]; kd = "S"
        else: raise TypeError(a.dtype)
        out.append("\t".join(["C", hx(k), kd, str(len(a)), ",".join(vals), "-" if m is None else "".join("1" if x else "0" for x in m)]))
    meta = dict(t.meta)
    out.append("M\t" + hx(repr(meta)))
    return "\n".join(out)


def exc_text(e):
    name = type(e).__name__
    return f"E\t{hx(name + ': ' + str(e))}"


def main():
    ref = Path(sys.argv[1]); sys.path.insert(0, str(ref))
    import lvmdap.gaia_live as gl, lvmdap.gaia_stars as gs
    from check_wls import native_driver
    rng = np.random.default_rng(1224)
    tmp = Path(tempfile.mkdtemp(prefix="gaia_cache_", dir=os.environ.get("TMPDIR")))
    frames = sorted(glob.glob(str(ROOT / "*/*/*/lvmSFrame-bin-*.fits")))
    geoms = [gl.exposure_geometry(f)[:3] for f in frames]

    def catalogue(ra, dec, n, gmax=16.0, radius=gs.RADIUS_DEG, masked=False, odd=False):
        cols = {}
        th = rng.uniform(0, 2 * np.pi, n); rr = radius * np.sqrt(rng.uniform(0, 1.15, n))
        sra = ra + rr * np.cos(th) / np.cos(np.deg2rad(dec)); sdec = dec + rr * np.sin(th)
        for k in gs.SOURCE_COLUMNS + gs.AP_COLUMNS:
            if k == "source_id": cols[k] = rng.choice(np.arange(10**15, 10**15 + 10 * n + 10), n, replace=False).astype(np.int64)
            elif k == "ra": cols[k] = sra
            elif k == "dec": cols[k] = sdec
            elif k == "phot_g_mean_mag": cols[k] = np.sort(rng.uniform(5, gmax + 0.5, n))
            elif k == "flags_gspspec": cols[k] = np.array([("0" * 13 if i % 3 else "1 2" + "0" * 10)[: 13 - (i % 4 == 1) * 13] for i in range(n)], "S41")
            elif k == "phot_variable_flag": cols[k] = np.array([b"VARIABLE" if i % 4 == 0 else (b"" if i % 4 == 1 else b"NOT_AVAILABLE") for i in range(n)], "S16")
            elif k == "has_xp_continuous": cols[k] = rng.random(n) < 0.5
            else:
                v = rng.normal(5.0, 30.0, n) * 10.0 ** rng.integers(-3, 4, n)
                v[rng.random(n) < 0.2] = np.nan
                if odd: v[rng.random(n) < 0.05] = np.inf
                cols[k] = v
        t = gl.normalize(Table(cols))
        if masked:
            for k in ("parallax", "ruwe"):
                t[k] = MaskedColumn(t[k], mask=rng.random(n) < 0.1)
        return t

    def write_cache(path, rows, adql, **over):
        rows = rows.copy()
        meta = dict(QUERY=adql, DATE="2026-12-23T%02d:%02d:%02d.%06d+00:00" % tuple(rng.integers(0, 59, 4)), ARCHIVE=gl.ARCHIVE,
                    GAIAREL=gl.RELEASE, CODEVER="2.1.6", CACHEID=uuid.UUID(int=int(rng.integers(0, 2**62))).hex)
        meta.update(over)
        for k in [k for k, v in meta.items() if v is None]: del meta[k]
        rows.meta.clear(); rows.meta.update(meta)
        rows.write(path, format="ascii.ecsv", overwrite=True)

    # ---------------- part 1: reader
    rd_dir = tmp / "reader"; rd_dir.mkdir()
    files = []
    for k, (expnum, ra, dec) in enumerate(geoms):
        for j, (n, masked, odd) in enumerate(((60, False, False), (25, True, True), (0, False, False))):
            p = rd_dir / f"base_{k}_{j}.ecsv"
            write_cache(p, catalogue(ra, dec, n, masked=masked, odd=odd), gl.query(ra, dec, 16.0, 20000, round(gs.RADIUS_DEG, 10)))
            files.append(p)
    t = Table({"s": np.array(['a b', 'x"y', '', '  pad  ', 'tab\there', 'q""', '#hash', 'é'], dtype="U12"),
               "b": np.array([True, False] * 4), "i": np.arange(8, dtype=np.int64) - 3, "f": np.array([0.1, -0.0, 1e300, 5e-324, np.nan, np.inf, -np.inf, 2.5]),
               "g": np.arange(8, dtype=np.float32) / np.float32(3)})
    t.meta.update(dict(QUERY="SELECT a, b\nFROM x WHERE 'q' = \"z\"", N=3, F=1.5, L=[1, "two"], E="", Z=None))
    p = rd_dir / "strings.ecsv"; t.write(p, format="ascii.ecsv"); files.append(p)
    base_text = (rd_dir / "base_0_0.ecsv").read_text()
    s_text = p.read_text()
    muts = {
        "crlf": base_text.replace("\n", "\r\n"),
        "blank_comment": base_text.replace("# datatype:\n", "#\n# datatype:\n\n   \n").replace("# schema", "   # schema"),
        "extra_spaces": "\n".join(l if l.startswith("#") else "   " + l.replace(" ", "   ") + "  " for l in base_text.splitlines()),
        "mismatch": base_text.rstrip("\n") + "\n1 2 3\n",
        "rename": base_text.replace("\nsource_id ra", "\nsource_ID ra"),
        "no_ecsv": base_text.replace("# %ECSV 1.0", "# %ECSV x"),
        "ecsv_three": base_text.replace("# %ECSV 1.0", "# %ECSV 1.0.2"),
        "ecsv_noline": "\n".join(base_text.splitlines()[1:]),
        "bad_yaml": base_text.replace("# datatype:", "# datatype: [unclosed"),
        "no_datatype": base_text.replace("# datatype:", "# datatypes:"),
        "bad_float": s_text.replace("\n0.1", "\nabc", 1) if "\n0.1" in s_text else s_text.replace(" 0.1 ", " abc "),
        "bad_bool": s_text.replace(" True ", " yes ", 1),
        "bad_int": s_text.replace(" -3 ", " -3.5 ", 1),
        "big_int": s_text.replace(" -3 ", " 99999999999999999999 ", 1),
        "underscore": s_text.replace(" -3 ", " -1_0 ", 1).replace(" 2.5 ", " 2_5.0_1 ", 1),
        "comma": s_text.replace("# schema: astropy-2.0", "# delimiter: ','\n# schema: astropy-2.0"),
        "bad_delim": s_text.replace("# schema: astropy-2.0", "# delimiter: ';'\n# schema: astropy-2.0"),
        "multiline": s_text.replace('"a b"', '"a\nb"', 1),
        "folded_hash": base_text.replace(", g.ra AS ra", ",\n#\n#   g.ra AS ra", 1),
        "nan_forms": s_text.replace(" 0.1 ", " NaN ", 1).replace(" 2.5 ", " -Infinity ", 1),
        "trailing_quote": s_text.rstrip("\n") + '\n"open 1 2 3 4\n',
        "empty_quoted": s_text.replace(" -3 ", ' "" ', 1),
        "subtype": s_text.replace("{name: i, datatype: int64}", "{name: i, datatype: string, subtype: 'int64[2]'}"),
        "omap_bad": base_text.replace("# meta: !!omap", "# meta: !!omap\n# - {A: 1, B: 2}"),
        "no_meta": "\n".join(l for l in s_text.splitlines() if not (l.startswith("# meta") or l.startswith("# - {Q") or l.startswith("# - {N") or l.startswith("# - {F") or l.startswith("# - {L") or l.startswith("# - {E") or l.startswith("# - {Z") or l.startswith("#   FROM") or l == "# ")),
    }
    for name, text in muts.items():
        p = rd_dir / f"mut_{name}.ecsv"; p.write_bytes(text.encode()); files.append(p)
    files.append(rd_dir / "missing.ecsv")
    requests, want = [], []
    for p in files:
        requests.append(f"R\t{hx(str(p))}")
        try:
            want.append(ser_table(Table.read(p, format="ascii.ecsv")))
        except Exception as e:
            want.append(exc_text(e))

    # ---------------- part 2: cache lookup
    def rows_text(res):
        rows, cat = res
        return ser_table(rows) + f"\nP\t{hx(str(cat))}"

    ncache = 0
    for k, (expnum, ra, dec) in enumerate(geoms):
        d = tmp / f"cache_{k}"; d.mkdir()
        r0 = round(gs.RADIUS_DEG, 10)
        big = catalogue(ra, dec, 400, gmax=17.0, radius=0.4)
        write_cache(gl.cache_paths(d, expnum, 17.0, 0.4, 20000), big, gl.query(ra, dec, 17.0, 20000, 0.4))
        capped = catalogue(ra, dec, 50, gmax=18.0, radius=0.5)
        write_cache(gl.cache_paths(d, expnum, 18.0, 0.5, 50), capped, gl.query(ra, dec, 18.0, 50, 0.5))
        write_cache(gl.cache_paths(d, expnum, 19.0, 0.6, 1000), catalogue(ra, dec, 30), "SELECT wrong")
        write_cache(gl.cache_paths(d, expnum, 20.0, 0.6, 1000), catalogue(ra, dec, 30), gl.query(ra, dec, 20.0, 1000, 0.6), CODEVER="")
        (Path(gl.cache_paths(d, expnum, 21.0, 0.6, 1000))).write_text("# %ECSV 1.0\n# ---\n# datatype: [\n")
        (d / f"{expnum:08d}_gabc_r0.5_n10_gaiadr4_gaia.ecsv").write_text("junk")
        (d / f"{expnum:08d}_g16.5_r0.3_x_n5_gaiadr4_gaia.ecsv").write_text("junk")
        (d / f"{expnum:08d}_g16.5_r0.3_n_gaiadr4_gaia.ecsv").mkdir()
        os.symlink("nowhere", d / f"{expnum:08d}_g16.6_r0.3_n9_gaiadr4_gaia.ecsv")
        ncache += 9
        if k == 0:
            write_cache(gl.cache_paths(d, expnum, 16.0, r0, 20000), catalogue(ra, dec, 80), gl.query(ra, dec, 16.0, 20000, r0))
        params = [(16.0, r0, 20000), (15.0, 0.2, 10), (16.9, 0.4, 20000), (17.5, 0.45, 30), (18.0, 0.5, 50), (19.5, 0.6, 5), (np.nan, 0.2, 10), (16.0, 0.39999999999, 7)]
        for gmax, radius, nmax in params:
            requests.append("H\t" + "\t".join([hx(str(d)), str(expnum)] + [f"{np.float64(x).view(np.uint64):016x}" for x in (ra, dec, gmax, radius)] + [str(nmax)]))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    res = gl.cache_hit(d, expnum, ra, dec, gmax, radius, nmax)
                    txt = "N" if res is None else rows_text(res)
                except Exception as e:
                    txt = exc_text(e)
            want.append(txt + "".join(f"\nW\t{hx(str(x.message))}" for x in w))
        for gmax, radius, nmax, refresh, offline, timeout in [(16.0, gs.RADIUS_DEG, 20000, False, True, 300.0), (17.0, 0.4, 20000, False, True, 300.0),
                                                              (30.0, 0.4, 20000, False, True, 300.0), (16.0, 0.2, 0, False, True, 300.0),
                                                              (16.0, 200.0, 10, False, True, 300.0), (np.inf, 0.2, 10, False, True, 300.0),
                                                              (16.0, 0.2, 10, True, True, 300.0), (30.0, 0.4, 20000, False, False, -1.0),
                                                              (17.0, 0.4, 20000, False, False, 300.0)]:
            args = Namespace(gaia_star_gmax=gmax, gaia_star_nmax=nmax, gaia_radius=radius, gaia_refresh=refresh, gaia_offline=offline,
                             gaia_cache_dir=str(d), gaia_tap_url=gl.ARCHIVE, gaia_timeout=timeout)
            requests.append("A\t" + "\t".join([hx(str(d)), str(expnum)] + [f"{np.float64(x).view(np.uint64):016x}" for x in (ra, dec, gmax, radius, timeout)]
                                              + [str(nmax), str(int(refresh)), str(int(offline))]))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    rows, status, prov = gl.acquire(args, expnum, ra, dec, "2.1.6")
                    txt = ser_table(rows) + f"\nS\t{status}\nV\t{hx(repr(prov))}"
                except Exception as e:
                    txt = exc_text(e)
            want.append(txt + "".join(f"\nW\t{hx(str(x.message))}" for x in w))
    with native_driver(None, DRIVER) as run:
        raw = run(("\n".join(requests) + "\n").encode()).decode()
    got = raw.split("\n\x1e\n")[:-1]
    if len(got) != len(want):
        print("MISMATCH count", len(got), len(want)); sys.exit(1)
    unsupported = 0; nrows = 0
    for i, (g, w) in enumerate(zip(got, want)):
        if g.startswith("E\t") and bytes.fromhex(g.split("\t")[1].split("\n")[0]).decode().startswith("Unsupported"):
            # TAP query: the only refusal allowed, where Python goes online
            msg = bytes.fromhex(g.split("\t")[1].split("\n")[0]).decode()
            if ("TAP query" in msg and requests[i].startswith("A")) or ("subtype" in msg and "mut_subtype" in bytes.fromhex(requests[i].split("\t")[1]).decode()):
                unsupported += 1; continue
            print("UNSUPPORTED", i, requests[i][:60], msg); sys.exit(1)
        if g != w:
            print("MISMATCH", i, requests[i][:80]); 
            for a, b in zip(g.split("\n"), w.split("\n")):
                if a != b:
                    print(" rust:", a[:300]); print(" py:  ", b[:300])
                    for x in (a, b):
                        parts = x.split("\t")
                        if parts[0] in ("E", "W", "M", "V"): print("   ", bytes.fromhex(parts[1]).decode()[:600])
                    break
            sys.exit(1)
        nrows += sum(int(l.split("\t")[3]) for l in w.split("\n")[:3] if l.startswith("C\t"))
    shutil.rmtree(tmp)
    print(f"astropy ECSV reader and Gaia cache lookup: {len(want)} requests ({len(files)} ECSV files incl. {len(muts)} mutations, "
          f"{len(geoms)} real exposures x {ncache // len(geoms)} cache entries), identical; {unsupported} documented refusals (online TAP queries, ECSV subtype)")


DRIVER = r"""
use std::io::{BufRead, Write};
use lvmdap_rs::astropy_ecsv::{read_ecsv, EData};
use lvmdap_rs::gaia_live::{cache_hit, acquire, AcquireArgs, NCol, Rows};
use lvmdap_rs::pyyaml_dump::{py_repr_value, PyVal};
fn hx(s: &str) -> String { s.bytes().map(|b| format!("{b:02x}")).collect() }
fn unhx(s: &str) -> String { String::from_utf8((0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i+2], 16).unwrap()).collect()).unwrap() }
fn f(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn meta_repr(m: &[(PyVal, PyVal)]) -> String { py_repr_value(&PyVal::Dict(m.to_vec())).unwrap_or_else(|e| e) }
fn mask_s(m: &Option<Vec<bool>>) -> String { match m { None => "-".into(), Some(v) => v.iter().map(|&b| if b { '1' } else { '0' }).collect() } }
fn rows_s(r: &Rows) -> String {
  let mut o = vec![format!("T\t{}", r.cols.len())];
  for (k, c) in &r.cols {
    let (kd, n, vals): (&str, usize, Vec<String>) = match c {
      NCol::I64(v) => ("I", v.len(), v.iter().map(|x| x.to_string()).collect()),
      NCol::F64(v) => ("F", v.len(), v.iter().map(|x| format!("{:016x}", x.to_bits())).collect()),
      NCol::Bool(v) => ("B", v.len(), v.iter().map(|&x| if x { "1".into() } else { "0".into() }).collect()),
      NCol::S(v, _) => ("S", v.len(), v.iter().map(|x| x.iter().map(|b| format!("{b:02x}")).collect()).collect()) };
    o.push(format!("C\t{}\t{kd}\t{n}\t{}\t-", hx(k), vals.join(",")));
  }
  o.push(format!("M\t{}", hx(&meta_repr(&r.meta))));
  o.join("\n")
}
fn err(e: &str) -> String { format!("E\t{}", hx(e)) }
fn main() {
  let stdin = std::io::stdin(); let mut out = std::io::stdout().lock();
  for line in stdin.lock().lines() {
    let line = line.unwrap(); let p: Vec<&str> = line.split('\t').collect();
    let txt = match p[0] {
      "R" => match read_ecsv(&unhx(p[1])) {
        Err(e) => err(&e),
        Ok(t) => {
          let mut o = vec![format!("T\t{}", t.cols.len())];
          for c in &t.cols {
            let (kd, vals): (&str, Vec<String>) = match &c.data {
              EData::F64(v) => ("F", v.iter().map(|x| format!("{:016x}", x.to_bits())).collect()),
              EData::F32(v) => ("f", v.iter().map(|x| format!("{:08x}", x.to_bits())).collect()),
              EData::I64(v) => ("I", v.iter().map(|x| x.to_string()).collect()),
              EData::Bool(v) => ("B", v.iter().map(|&x| if x { "1".into() } else { "0".into() }).collect()),
              EData::Str(v) => ("U", v.iter().map(|x| hx(x)).collect()) };
            o.push(format!("C\t{}\t{kd}\t{}\t{}\t{}", hx(&c.name), c.len(), vals.join(","), mask_s(&c.mask)));
          }
          o.push(format!("M\t{}", hx(&meta_repr(&t.meta))));
          o.join("\n")
        }
      },
      "H" => {
        let (d, e) = (unhx(p[1]), p[2].parse::<i64>().unwrap());
        match cache_hit(&d, e, f(p[3]), f(p[4]), f(p[5]), f(p[6]), p[7].parse().unwrap()) {
          Err(x) => err(&x),
          Ok((hit, w)) => {
            let mut s = match hit { None => "N".to_string(), Some((r, cat)) => format!("{}\nP\t{}", rows_s(&r), hx(&cat)) };
            for x in w { s.push_str(&format!("\nW\t{}", hx(&x))); }
            s
          }
        }
      }
      _ => {
        let d = unhx(p[1]); let e = p[2].parse::<i64>().unwrap();
        let args = AcquireArgs { gaia_star_gmax: f(p[5]), gaia_star_nmax: p[8].parse().unwrap(), gaia_radius: f(p[6]), gaia_refresh: p[9] == "1",
                                 gaia_offline: p[10] == "1", gaia_cache_dir: PyVal::Str(d), gaia_tap_url: String::new(), gaia_timeout: f(p[7]) };
        match acquire(&args, e, f(p[3]), f(p[4]), None, "2.1.6") {
          Err(x) => err(&x),
          Ok((r, st, prov, w)) => {
            let mut s = format!("{}\nS\t{st}\nV\t{}", rows_s(&r), hx(&format!("{{'gaia_catalog_cache': '{}', 'gaia_catalog_sha256': '{}', 'gaia_cache_bytes': {}}}", prov.0, prov.1, prov.2)));
            for x in w { s.push_str(&format!("\nW\t{}", hx(&x))); }
            s
          }
        }
      }
    };
    out.write_all(txt.as_bytes()).unwrap(); out.write_all(b"\n\x1e\n").unwrap();
  }
}
"""

if __name__ == "__main__":
    main()
