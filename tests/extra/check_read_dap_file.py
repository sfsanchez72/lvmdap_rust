"""Replay of the Rust port of lvmdap.dap_tools.read_DAP_file (with its astropy left-join emulation) against the
pinned reference.

Inputs:
- a real production DAP product given as argument (read-only copy), read whole with verbose False and True;
- variants derived from it, each restricted to the first 300 PT fibres (and their rows in every table) and
  written to a scratch directory. They cover masked joins from ids missing in RSP/NP_ELINES_R/COEFFS, chunked
  NP bands (NCHUNKS), DAP_VER 2.x with PM_ELINES_B/R/I, BEST/PEK bands, compact (OUTPROF) and PRODVER-tagged
  component layouts, heliocentric keywords (HVCOR, HIERARCH WAVE HELIORV_SCI), and the error paths (missing
  PT/PM_ELINES/PM bands/id, duplicate ids, an HVCOR column, invalid DAP_VER, chunk order, conflicting columns).
  A GAS_SPATIAL_SEED product is a listed refusal.

Compared:
- per column: name and order, dtype, mask (or plain), unit, description, and the data at unmasked entries (floats
  as bit patterns). Data under a mask is unspecified (np.ma.masked_all leaves it uninitialised);
- stdout, the UserWarning messages, and the exception class.

usage: python3 check_read_dap_file.py REF PRODUCT.dap.fits.gz [--no-variants]
"""
import ast
import contextlib
import io
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, join
from packaging.version import InvalidVersion, Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use lvmdap_rs::pt_tables::GCol;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        match lvmdap_rs::read_dap::read_dap_file(std::path::Path::new(a[0]), a[1] == "1") {
            Ok(r) => {
                let mut f = std::io::BufWriter::new(std::fs::File::create(a[2]).unwrap());
                for (name, c) in &r.table {
                    let m = c.mask.as_ref();
                    let masked = |i: usize| m.is_some_and(|m| m[i]);
                    let vals: Vec<String> = match &c.data {
                        GCol::Int(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { x.to_string() }).collect(),
                        GCol::Bool(v) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { (*x as u8).to_string() }).collect(),
                        GCol::F32(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { format!("{:08x}", x.to_bits()) }).collect(),
                        GCol::F64(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { format!("{:016x}", x.to_bits()) }).collect(),
                        GCol::Str(v, _) => v.iter().enumerate().map(|(i, x)| if masked(i) { "*".into() } else { x.clone() }).collect(),
                    };
                    let ms = match m { None => "None".to_string(), Some(m) => m.iter().map(|&b| if b { '1' } else { '0' }).collect() };
                    writeln!(f, "{name}\t{}\t{ms}\t{}\t{}\t{}", c.data.dtype(), c.unit.clone().unwrap_or("None".into()),
                             c.description.clone().unwrap_or("None".into()), vals.join("\x1f")).unwrap();
                }
                println!("OK\x1e{}\x1e{}", r.stdout.replace('\n', "\\n"), r.warnings.join("\x1d"));
            }
            Err(e) => println!("ERR\x1e{}", e.split(':').next().unwrap()),
        }
    }
}
'''


def canon(tab):
    for name in tab.colnames:
        c = tab[name]
        a = np.asarray(c.data if hasattr(c, "mask") else c)
        m = np.asarray(c.mask) if hasattr(c, "mask") else None
        if a.dtype.kind == "f":
            v = a.astype(a.dtype.newbyteorder("="))
            raw = [f"{x:08x}" if v.dtype.itemsize == 4 else f"{x:016x}" for x in v.view(np.uint32 if v.dtype.itemsize == 4 else np.uint64)]
        elif a.dtype.kind in "iu":
            raw = [str(int(x)) for x in a]
        elif a.dtype.kind == "b":
            raw = [str(int(x)) for x in a]
        else:
            raw = [str(x) for x in a]
        vals = ["*" if (m is not None and m[i]) else raw[i] for i in range(len(raw))]
        ms = "None" if m is None else "".join("1" if x else "0" for x in m)
        unit = "None" if c.unit is None else str(c.unit)
        desc = "None" if c.description is None else str(c.description)
        yield f"{name}\t{a.dtype}\t{ms}\t{unit}\t{desc}\t{chr(31).join(vals)}"


def make_variants(src, tmp):
    h = fits.open(src)
    pt = Table(h["PT"].data)
    keep_ids = set(np.char.strip(np.asarray(pt["id"]).astype(str))[:300])
    def sub(hdu, ids=keep_ids):
        t = Table(hdu.data)
        if "id" in t.colnames:
            t = t[[str(x).strip() in ids for x in t["id"]]]
        return t
    base = {}
    for x in h[1:]:
        if x.name in ("ELINES_CHI2_AVG", "INFO"):
            continue
        base[x.name] = sub(x)
    hdr0 = h[0].header.copy()
    h.close()

    def write(name, tables, hdr_changes=None, hdr_del=(), extra_headers=None):
        p = Path(tmp) / f"{name}.fits"
        hh = hdr0.copy()
        for k, v in (hdr_changes or {}).items():
            hh[k] = v
        for k in hdr_del:
            if k in hh:
                del hh[k]
        hdus = [fits.PrimaryHDU(header=hh)]
        for ext, t in tables.items():
            b = fits.BinTableHDU(t, name=ext)
            for k, v in (extra_headers or {}).get(ext, {}).items():
                b.header[k] = v
            hdus.append(b)
        fits.HDUList(hdus).writeto(p)
        return str(p)

    V = {}
    V["sub"] = write("sub", base)
    d = dict(base)
    d["RSP"] = base["RSP"][5:]
    d["NP_ELINES_R"] = base["NP_ELINES_R"][[i for i in range(len(base["NP_ELINES_R"])) if i % 15 != 3]]
    d["COEFFS"] = base["COEFFS"][: len(base["COEFFS"]) - 500]
    V["masked"] = write("masked", d)
    V["hvcor"] = write("hvcor", base, {"HVCOR": 12.5})
    V["hier"] = write("hier", base, {"HIERARCH WAVE HELIORV_SCI": -3.25, "HVCOR": 7.0})
    b = base["NP_ELINES_B"]
    cols = [c for c in b.colnames if c != "id"]
    parts = [cols[:300], cols[300:600], cols[600:]]
    chunked = {k: v for k, v in base.items() if k != "NP_ELINES_B"}
    tabs = {"NP_ELINES_B": b[["id"] + parts[0]], "NP_ELINES_B2": b[["id"] + parts[1]], "NP_ELINES_B3": b[["id"] + parts[2]]}
    V["chunk"] = write("chunk", {**tabs, **chunked}, extra_headers={k: {"NCHUNKS": 3} for k in tabs})
    bad = dict(tabs)
    bad["NP_ELINES_B2"] = bad["NP_ELINES_B2"][::-1]
    V["chunk_bad"] = write("chunk_bad", {**bad, **chunked}, extra_headers={k: {"NCHUNKS": 3} for k in tabs})
    V["chunk_missing"] = write("chunk_missing", {"NP_ELINES_B": tabs["NP_ELINES_B"], **chunked}, extra_headers={"NP_ELINES_B": {"NCHUNKS": 2}})

    def suffixed(t, suf):
        t = t.copy()
        for c in list(t.colnames):
            if c != "id":
                t.rename_column(c, c + suf)
        return t
    pm = {f"PM_ELINES_{k}": suffixed(base[f"NP_ELINES_{k}"], "_pm") for k in "BRI"}
    V["v2"] = write("v2", {**base, **pm}, {"DAP_VER": "2.1.6"})
    V["v2_nopm"] = write("v2_nopm", {k: v for k, v in base.items() if k != "PM_ELINES"}, {"DAP_VER": "2.1.6"})
    V["v2_missing"] = write("v2_missing", base, {"DAP_VER": "2.1.6"})
    bp = {**{f"BEST_ELINES_{k}": suffixed(base[f"NP_ELINES_{k}"], "_best") for k in "BRI"},
          **{f"PEK_ELINES_{k}": suffixed(base[f"NP_ELINES_{k}"], "_pek") for k in "BRI"}}
    V["bestpek"] = write("bestpek", {**base, **bp})
    V["best_incomplete"] = write("best_incomplete", {**base, "BEST_ELINES_B": bp["BEST_ELINES_B"]})
    comp = {k: v for k, v in base.items() if not k.startswith("NP_ELINES")}
    tagged = {}
    for k in "BRI":
        t = base[f"NP_ELINES_{k}"]
        if k != "B":
            t = t[[c for c in t.colnames if c not in ("X_sq", "RMS")]]
        tagged[f"NP_ELINES_{k}_1_C01"] = t
    V["compact"] = write("compact", {**comp, **tagged}, {"OUTPROF": "compact"})
    V["compact_conflict"] = write("compact_conflict", {**comp, **{f"NP_ELINES_{k}_1_C01": base[f"NP_ELINES_{k}"] for k in "BRI"}}, {"OUTPROF": "compact"})
    V["prodver"] = write("prodver", {**comp, **{f"NP_ELINES_{k}_C01": t for k, t in zip("BRI", tagged.values())}}, {"PRODVER": "2.1.3"})
    V["nopm"] = write("nopm", {k: v for k, v in base.items() if k != "PM_ELINES"})
    V["nopt"] = write("nopt", {k: v for k, v in base.items() if k != "PT"})
    p2 = base["PT"].copy(); p2["HVCOR"] = 1.0
    V["hvcol"] = write("hvcol", {**base, "PT": p2})
    r2 = Table(base["RSP"], copy=True); r2["id"][3] = r2["id"][4]
    V["dupid"] = write("dupid", {**base, "RSP": r2})
    V["noid"] = write("noid", {**base, "RSP": base["RSP"][[c for c in base["RSP"].colnames if c != "id"]]})
    V["badver"] = write("badver", base, {"DAP_VER": "not.a.version"})
    V["floatver"] = write("floatver", base, {"DAP_VER": 1.5})
    V["seed"] = write("seed", {**base, "GAS_SPATIAL_SEED": base["PT"][["id", "ra", "dec"]]})
    V["missing"] = str(Path(tmp) / "missing.fits")
    return V


def main():
    # --no-variants: only the whole product (verbose False/True). For compact products, whose 12401-column MODEL-like
    # tables astropy cannot write back (TFIELDS > 999), so the 300-fibre variants cannot be derived from them.
    whole_only = "--no-variants" in sys.argv[3:]
    ref, product = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    src = Path(ref, "lvmdap/dap_tools.py").read_text()
    nodes = [n for n in ast.parse(src).body if getattr(n, "name", "") == "read_DAP_file"]
    ns = {"np": np, "fits": fits, "Table": Table, "join": join, "warnings": warnings, "Version": Version, "InvalidVersion": InvalidVersion}
    exec(compile(ast.Module(nodes, []), "dap_tools.py", "exec"), ns)
    refusals = {"seed"}
    bad = refused = n_ok = 0
    with tempfile.TemporaryDirectory() as tmp:
        V = {} if whole_only else make_variants(product, tmp)
        cases = [("product", product, False), ("product", product, True)]
        if not whole_only:
            cases += [(k, v, False) for k, v in V.items()] + [("v2", V["v2"], True), ("compact", V["compact"], True)]
        dumps = [str(Path(tmp) / f"rs{i}.tsv") for i in range(len(cases))]
        with native_driver(None, DRIVER) as run:
            got = run(("".join(f"{p}\t{int(vb)}\t{d}\n" for (_, p, vb), d in zip(cases, dumps))).encode()).decode().split("\n")[:-1]
        for (name, path, vb), g, dump in zip(cases, got, dumps):
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out), warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    tab = ns["read_DAP_file"](path, verbose=vb)
                want = "OK\x1e" + out.getvalue().replace("\n", "\\n") + "\x1e" + "\x1d".join(str(w.message) for w in wl if w.category is UserWarning)
            except Exception as e:  # noqa: BLE001
                tab, want = None, f"ERR\x1e{type(e).__name__}"
            if g != want and name in refusals and g == "ERR\x1eUnsupported":
                refused += 1
                print(f"  {name}: listed refusal (Python: {want.split(chr(30))[0]})")
                continue
            ok = g == want
            ncols = 0
            if ok and tab is not None:
                with open(dump) as f:
                    for k, (pl, rl) in enumerate(zip(canon(tab), f)):
                        ncols += 1
                        if pl != rl.rstrip("\n"):
                            ok = False
                            a, b = pl.split("\t"), rl.rstrip("\n").split("\t")
                            print(f"    column {k} {a[0]!r} vs {b[0]!r}: " + next((f"field {i}: py {x[:150]!r} rs {y[:150]!r}" for i, (x, y) in enumerate(zip(a, b)) if x != y), "length"))
                            break
                    else:
                        if ncols != len(tab.colnames) or f.readline():
                            ok = False
                            print("    column count differs")
                Path(dump).unlink()
            bad += not ok
            n_ok += ok
            desc = want.split("\x1e")[1] if tab is None else f"{len(tab)} rows x {len(tab.colnames)} cols, {sum(hasattr(tab[c], 'mask') for c in tab.colnames)} masked"
            print(f"  {name} verbose={vb}: {'ok' if ok else 'MISMATCH'} {desc}")
            if not ok and g != want:
                print("    py", want[:300].replace("\x1e", " | "), "\n    rs", g[:300].replace("\x1e", " | "))
    print(f"read_DAP_file: {len(cases)} cases ({Path(product).name}{'' if whole_only else ' and 300-fibre variants'}); tables, masks, dtypes, units, "
          f"stdout and warnings identical in {n_ok}, {refused} listed refusals; mismatches {bad}")
    sys.exit(1 if bad or len(got) != len(cases) else 0)


if __name__ == "__main__":
    main()
