#!/usr/bin/env python3
"""Replay of gaia_live.probe_schema against gaia_live::probe_schema, with `tap` replaced by the same stub on both
sides (the live Gaia TAP service is out of scope).

The stub answers each query with a column list derived from the ADQL's selected fields:
- all columns present, with extra columns, or with duplicates;
- columns dropped from the cone query or from a parameter table (several, so their sorted order matters);
- source_id missing;
- an exception raised by the n-th query.
The functions run from the pinned source (hash-checked), with the constants of gaia_live.py and gaia_stars.py.
Compared: the outcome (None or the exception text) and the stub call log (archive, ADQL text, timeout).

usage: python3 check_gaia_live_probe_schema.py REF
"""
import json
import re
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_local_batch12 import consts  # noqa: E402
from check_wls import native_driver, reference  # noqa: E402


class TapError(Exception):
    pass


def fields(adql):
    sel = re.match(r"SELECT (?:TOP \d+ )?(?:DISTINCT )?(.*?) FROM ", adql).group(1)
    return [f.split(" AS ")[-1].strip() for f in sel.split(",")]


def main():
    ref = sys.argv[1]
    g = {"np": np}
    gsn = {}
    consts(ref, "lvmdap/gaia_stars.py", {"SOURCE_COLUMNS", "PHYSICAL", "AP_COLUMNS", "RADIUS_DEG"}, gsn)
    g["gs"] = types.SimpleNamespace(**{k: gsn[k] for k in ("SOURCE_COLUMNS", "AP_COLUMNS", "RADIUS_DEG")})
    consts(ref, "lvmdap/gaia_live.py", {"RELEASE", "CONE_COLUMNS", "PARAMETERS", "ARCHIVE"}, g)
    reference(ref, "lvmdap/gaia_live.py", {"query", "parameters_query", "probe_schema"}, g)
    # scenario: (drop {query index: [names]}, extra columns, duplicate columns, raise at query index)
    scen = [({}, False, False, None), ({}, True, False, None), ({}, False, True, None),
            ({0: ["ruwe"]}, False, False, None), ({0: ["pmra", "dec", "bp_rp"]}, True, False, None),
            ({1: ["teff_gspphot_upper", "ag_gspphot", "azero_gspphot_lower"]}, False, False, None),
            ({2: ["flags_gspspec", "alphafe_gspspec"]}, False, False, None), ({3: ["source_id"]}, False, False, None),
            ({4: ["source_id"]}, True, True, None), ({1: ["mh_gspphot"], 2: ["logg_gspspec"]}, False, False, None),
            ({}, False, False, 0), ({}, False, False, 2), ({}, False, False, 4), ({2: ["feh_gspspec"]}, False, False, 3)]
    calls = [((), {}), (("https://example.invalid/tap/",), {}), ((g["ARCHIVE"],), {"timeout": 12.5}), (("a",), {"timeout": 300.0})]
    want, code = [], ["use lvmdap_rs::gaia_live::*;", "fn main() { let mut o: Vec<String> = Vec::new();"]
    for si, (drop, extra, dup, boom) in enumerate(scen):
        for ci, (args, kw) in enumerate(calls):
            log = []

            def tap(archive, adql, timeout):
                k = len(log)
                log.append(f"{archive}\t{adql}\t{float(timeout)!r}")
                if boom == k:
                    raise TapError(f"HTTP Error 503 on query {k}")
                cols = [c for c in fields(adql) if c not in drop.get(k, [])]
                if extra:
                    cols = ["designation", *cols, "random_index"]
                if dup:
                    cols = cols + cols[:2]
                return types.SimpleNamespace(colnames=cols)

            g["tap"] = tap
            try:
                g["probe_schema"](*args, **kw)
                w = "ok"
            except ValueError as exc:
                w = f"ValueError: {exc}"
            except TapError as exc:
                w = f"TapError: {exc}"
            want.append((w, log))
            archive = json.dumps(args[0] if args else g["ARCHIVE"])
            timeout = float(kw.get("timeout", 300))
            drops = " ".join(f"{k} => vec![{','.join(json.dumps(n) for n in v)}]," for k, v in drop.items())
            code.append(f"""{{ let mut log: Vec<String> = Vec::new();
 let r = {{ let lg = std::cell::RefCell::new(&mut log);
  let mut tap = |a: &str, q: &str, t: f64| -> Result<Vec<String>, String> {{
    let k = lg.borrow().len(); lg.borrow_mut().push(format!("{{a}}\\t{{q}}\\t{{}}", lvmdap_rs::npcompat::py_repr_f64(t)));
    if {('Some(' + str(boom) + 'usize)') if boom is not None else 'None::<usize>'} == Some(k) {{ return Err(format!("TapError: HTTP Error 503 on query {{k}}")); }}
    let drop: Vec<&str> = match k {{ {drops} _ => vec![] }};
    let sel = q.split(" FROM ").next().unwrap().trim_start_matches("SELECT ");
    let sel = if sel.starts_with("TOP ") {{ sel.splitn(3, ' ').nth(2).unwrap() }} else {{ sel }};
    let sel = sel.trim_start_matches("DISTINCT ");
    let mut cols: Vec<String> = sel.split(',').map(|f| f.rsplit(" AS ").next().unwrap().trim().to_string())
        .filter(|c| !drop.contains(&c.as_str())).collect();
    if {str(extra).lower()} {{ cols.insert(0, "designation".into()); cols.push("random_index".into()); }}
    if {str(dup).lower()} {{ let d: Vec<String> = cols[..cols.len().min(2)].to_vec(); cols.extend(d); }}
    Ok(cols) }};
  probe_schema({archive}, {timeout!r}f64, &mut tap) }};
 o.push(format!("{{}}\\n{{}}", match r {{ Ok(()) => "ok".to_string(), Err(e) => e }}, log.join("\\n"))); }}""")
    code.append('print!("{}", o.join("\\n@@\\n")); }')
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\n@@\n")
    bad, kinds = 0, {}
    for i, ((w, log), gv) in enumerate(zip(want, got)):
        gk, *glog = gv.split("\n")
        kinds[w.split(":")[0]] = kinds.get(w.split(":")[0], 0) + 1
        if gk != w or glog != log:
            bad += 1
            print(f"case {i}: MISMATCH\n  py {w}\n  rs {gk}\n  py log {log[-1:]}\n  rs log {glog[-1:]}")
    assert len(got) == len(want)
    print(f"probe_schema: {len(want)} cases ({kinds}); outcome and TAP call log "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
