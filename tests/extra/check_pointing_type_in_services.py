#!/usr/bin/env python3
"""Replay of lvmdap._cmdline.pointing_type.in_services against pointing_type::in_services.

The network clients are replaced on both sides by the same stubs:
- `simbad_redshift_query`: None, an empty table, or astropy tables of `main_id` and a masked float64
  `rvz_redshift` (finite, NaN, masked, negative, ties, values at z_max), or a DALServiceError;
- `Ned.query_object`: None, an empty table, a `Redshift` column (finite, masked), RemoteServiceError
  ('No object found', 'NO OBJECTS FOUND for x', other texts), astroquery TimeoutError, requests
  ConnectionError, or KeyError.
The functions number, lv_result and in_services are executed from the pinned source (hash-checked). The exception
classes main catches are stand-ins, as in check_pointing_type_classify.py (astroquery and pyvo are not installed in
the replay environment); `from astroquery.ipac.ned import Ned` resolves to a stub module.
Compared: the returned dict (bit for bit), the exception (class, text) and the stub call log
(the SIMBAD pointing, radius and criteria, and the NED names).

usage: python3 check_pointing_type_in_services.py REF
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402

M = "masked"


def main():
    ref = sys.argv[1]
    import math
    import types
    from astropy import units as u
    from astropy.table import MaskedColumn, Table
    from check_wls import reference as load

    class DALServiceError(Exception):
        pass

    class ReqConn(Exception):
        pass

    class QueryTimeout(Exception):
        pass

    class RemoteServiceError(Exception):
        pass

    ned_mod = types.ModuleType("astroquery.ipac.ned")
    for name in ("astroquery", "astroquery.ipac"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["astroquery.ipac.ned"] = ned_mod
    g = {"np": np, "math": math, "u": u, "RemoteServiceError": RemoteServiceError}
    load(ref, "lvmdap/_cmdline/pointing_type.py", {"number", "lv_result", "in_services"}, g)
    pt = types.SimpleNamespace(in_services=lambda *a: g["in_services"](*a))

    def stable(rows):
        if rows is None or isinstance(rows, Exception):
            return rows
        z = [np.nan if r[1] == M else r[1] for r in rows]
        return Table([MaskedColumn([r[0] for r in rows], name="main_id", dtype=object),
                      MaskedColumn(z, name="rvz_redshift", dtype=np.float64, mask=[r[1] == M for r in rows])])

    def ntable(z):
        if z is None or isinstance(z, Exception):
            return z
        return Table([MaskedColumn([np.nan if x == M else x for x in z], name="Redshift", dtype=np.float64,
                                   mask=[x == M for x in z])])

    gal = [("NGC 1", 0.001), ("NGC 2", -0.0004), ("UGC 3", M), ("PGC 4", float("nan")), ("ESO 5", 0.02),
           ("IC 6", 0.0004), ("DDO 7", 0.01)]
    neds = {"UGC 3": [0.0002], "PGC 4": [M, 0.1]}
    cases = [
        (None, {}), ([], {}), (gal, neds), (gal[:2], {}), (gal[4:], {}), ([("A", 0.01), ("B", -0.01)], {}),
        ([("A", 0.01)], {}), ([("A", 0.0099999)], {}), ([("A", M), ("B", 0.003)], {"A": [0.001]}),
        ([("A", M), ("B", 0.003)], {"A": []}), ([("A", M), ("B", 0.003)], {"A": None}),
        ([("A", M)], {"A": [M]}), ([("A", M), ("B", M)], {"A": RemoteServiceError("No object found"), "B": [0.004]}),
        ([("A", M), ("B", 0.003)], {"A": RemoteServiceError("Error: NO OBJECTS FOUND for 'A'")}),
        ([("A", M), ("B", 0.003)], {"A": RemoteServiceError("Server error 500")}),
        ([("A", M)], {"A": QueryTimeout("timed out")}), ([("A", M)], {"A": ReqConn("refused")}),
        ([("A", M)], {"A": KeyError("Redshift")}), (DALServiceError("SIMBAD lookup failed"), {}),
        ([("A", float("inf")), ("B", -0.0)], {"A": [-0.0001]}), ([("A", 0.0), ("B", -0.0)], {}),
    ]
    pointings = [((10.5, -71.25), 0.25, 0.01), ((0.0, 0.0), 1.0, 0.0099999), ((350.0, 45.0), 0.1, 0.05)]

    def outcome(fn):
        try:
            r = fn()
            if r is None:
                return ["none"]
            return ["ok", r["type"], r["name"], struct.pack("=d", r["redshift"]).hex(), r["source"]]
        except (DALServiceError, ReqConn, QueryTimeout, RemoteServiceError) as exc:
            return ["net", str(exc)]
        except Exception as exc:  # noqa: BLE001
            return ["exc", f"{type(exc).__name__}: {exc}"]

    want, code = [], ["use lvmdap_rs::pointing_type::*; use lvmdap_rs::pyyaml_dump::PyVal;",
                      "fn hx(z: f64) -> String { z.to_ne_bytes().iter().map(|b| format!(\"{:02x}\", b)).collect() }",
                      "fn main() { let mut o: Vec<String> = Vec::new();"]
    for ci, (rows, nedmap) in enumerate(cases):
        for pi, (pointing, radius, zmax) in enumerate(pointings):
            log = []

            def simbad(method, p, radius=None, criteria=None):
                log.append(["simbad", method, list(map(float, p)), float(radius.value), str(radius.unit), criteria])
                if isinstance(rows, Exception):
                    raise rows
                return stable(rows)

            class Ned:
                @staticmethod
                def query_object(name):
                    log.append(["ned", name])
                    r = nedmap.get(name)
                    if isinstance(r, Exception):
                        raise r
                    return ntable(r)

            g["simbad_redshift_query"] = simbad
            ned_mod.Ned = Ned
            want.append((outcome(lambda: pt.in_services(pointing, radius, zmax)), log))
            if isinstance(rows, Exception):
                srs = f"Err(\"Network: \".to_string() + {json.dumps(str(rows))})"
            elif rows is None:
                srs = "Ok(None)"
            else:
                items = ",".join(f"SimbadGalaxy{{main_id:{json.dumps(n)}.into(),rvz_redshift:"
                                 + ("None" if z == M else f"Some(f64::from_bits({struct.unpack('=Q', struct.pack('=d', z))[0]}))") + "}"
                                 for n, z in rows)
                srs = f"Ok(Some(vec![{items}]))"
            arms = []
            for name, r in nedmap.items():
                if isinstance(r, RemoteServiceError):
                    v = f"Err(NedError::RemoteService({json.dumps(str(r))}.into()))"
                elif isinstance(r, (QueryTimeout, ReqConn, DALServiceError)):
                    v = f"Err(NedError::Network({json.dumps(str(r))}.into()))"
                elif isinstance(r, Exception):
                    v = f"Err(NedError::Other({json.dumps(f'{type(r).__name__}: {r}')}.into()))"
                elif r is None:
                    v = "Ok(None)"
                else:
                    v = "Ok(Some(vec![" + ",".join("None" if x == M else f"Some(f64::from_bits({struct.unpack('=Q', struct.pack('=d', x))[0]}))" for x in r) + "]))"
                arms.append(f"{json.dumps(name)} => {v},")
            code.append(f"""{{ let mut log: Vec<String> = Vec::new();
 let r = {{ let lg = std::cell::RefCell::new(&mut log);
  let mut simbad = |p: (f64, f64), rad: f64| -> Result<Option<Vec<SimbadGalaxy>>, String> {{
    lg.borrow_mut().push(format!("simbad {{}} {{}} {{}}", hx(p.0), hx(p.1), hx(rad))); {srs} }};
  let mut ned = |n: &str| -> Result<NedResult, NedError> {{ lg.borrow_mut().push(format!("ned {{n}}"));
    match n {{ {' '.join(arms)} _ => panic!("unexpected NED name {{n}}") }} }};
  in_services(({pointing[0]!r}f64, {pointing[1]!r}f64), {radius!r}f64, {zmax!r}f64, &mut simbad, &mut ned) }};
 let k = match r {{ Ok(None) => "none".to_string(),
   Ok(Some(d)) => {{ let g = |k: &str| d.iter().find(|x| x.0 == k).unwrap().1.clone();
     let s = |v: PyVal| match v {{ PyVal::Str(s) => s, _ => panic!() }};
     let z = match g("redshift") {{ PyVal::Float(f) => f, _ => panic!() }};
     format!("ok\\t{{}}\\t{{}}\\t{{}}\\t{{}}", s(g("type")), s(g("name")), hx(z), s(g("source"))) }}
   Err(e) if e.starts_with("Network: ") => format!("net\\t{{}}", &e[9..]),
   Err(e) => format!("exc\\t{{e}}") }};
 o.push(format!("{{k}}\\n{{}}", log.join("|"))); }}""")
    code.append('print!("{}", o.join("\\n@@\\n")); }')
    with native_driver(None, "\n".join(code)) as run:
        got = run(b"").decode().split("\n@@\n")
    bad = 0
    hx = lambda x: struct.pack("=d", x).hex()  # noqa: E731
    for i, ((w, log), g) in enumerate(zip(want, got)):
        gk, glog = g.split("\n", 1)
        wlog = "|".join(f"simbad {hx(e[2][0])} {hx(e[2][1])} {hx(e[3])}" if e[0] == "simbad" else f"ned {e[1]}" for e in log)
        okq = all(e[1] == "query_region" and e[4] == "deg" and e[5] == "otype='G..'" for e in log if e[0] == "simbad")
        if gk.startswith("exc\tUnsupported"):
            bad += 1
            print(f"case {i}: refused by Rust {gk}")
        elif gk.split("\t") != w or glog != wlog or not okq:
            bad += 1
            print(f"case {i}: MISMATCH py {w} {wlog} rs {gk} {glog}")
    kinds = {}
    for w, _ in want:
        kinds[w[0]] = kinds.get(w[0], 0) + 1
    print(f"in_services: {len(want)} cases ({kinds}); result, exception and stub calls "
          f"{'identical' if bad == 0 else 'DIFFER'}; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
