"""Replay of the SIMBAD/NED clients of pointing_type.in_services (src/simbad_ned.rs) against Python, on saved responses.

Owner decision (25 Dec 2026, online items): port them, compare with saved responses, plus one live test (the live
test is the lvm-dap-pointing-type run on the binned 6109 frame, see port/discrepancies.md).

Python: `pointing_type.in_services(SkyCoord(ra, dec, unit=deg), radius, z_max)` of the pinned reference with
astroquery 0.4.12 and pyvo 1.10.0 (a separate overlay; the pinned environment is not modified), astroquery's
response cache off, and `requests.Session.request` replaced by a replay of the scenario's saved responses.
Rust: `simbad_ned::services` with a replay `Fetch` of the same responses.

Responses: VOSI capabilities and TAP VOTables built here (TABLEDATA and BINARY2, with masked redshifts), two real
NED answers saved on 25 Dec 2026 (an object found, an unresolved name) and HTTP errors, connection failures and read
timeouts. Scenarios: success on the first mirror, failover after 404/timeouts/connection failures, a TAP
QUERY_STATUS ERROR (as 200 and as HTTP 400 with a VOTable body), failures on every mirror, NED found / empty /
unresolved / HTTP 500, and no galaxy.

Compared: the result dict (or None), or the error text of the exceptions `main` catches (DALServiceError,
RequestException, astroquery TimeoutError, RemoteServiceError) and of any other exception; and the whole request
sequence (method, URL, query or form items in order, timeouts).

usage: PYTHONPATH= runs/pyrun_bin/python3 -s tests/extra/check_simbad_ned.py REF OVERLAY \
       tests/extra/data/ned_ngc1_found.xml tests/extra/data/ned_unresolved.xml
(runs/pyrun_bin and the OVERLAY of links are made by tests/extra/make_pyrun_bin.sh; see port/discrepancies.md)
"""
import io
import json
import sys
from pathlib import Path

REF, OVERLAY, NED_FOUND, NED_NONE = sys.argv[1:5]
sys.path[:0] = [REF, str(Path(__file__).resolve().parent)]
sys.path.append(OVERLAY)

import numpy as np  # noqa: E402
import requests  # noqa: E402
import urllib3  # noqa: E402
from astropy.coordinates import SkyCoord  # noqa: E402
import astropy.units as u  # noqa: E402
from astropy.io.votable.tree import VOTableFile, Resource, Table, Field, Info  # noqa: E402
from astroquery import cache_conf  # noqa: E402
from astroquery.exceptions import RemoteServiceError, TimeoutError as QueryTimeout  # noqa: E402
from pyvo.dal.exceptions import DALServiceError  # noqa: E402
import mpl_stub  # noqa: E402

mpl_stub.install()
from lvmdap._cmdline import pointing_type as pt  # noqa: E402
import astroquery.simbad.core as simbad_core  # noqa: E402
from check_wls import native_driver  # noqa: E402

cache_conf.cache_active = False


# ------------------------------------------------------------------ saved responses

def votable(fields, rows, fmt="tabledata", status="OK", status_text=None, masked=()):
    vot = VOTableFile()
    res = Resource(type="results")
    vot.resources.append(res)
    res.infos.append(Info(name="QUERY_STATUS", value=status, content=status_text))
    if status != "OK":
        return xml(vot, fmt)
    t = Table(vot, nrows=len(rows))
    res.tables.append(t)
    for name, dt, arraysize in fields:
        kw = dict(name=name, datatype=dt)
        if arraysize:
            kw["arraysize"] = arraysize
        t.fields.append(Field(vot, **kw))
    t.create_arrays(len(rows))
    for i, r in enumerate(rows):
        t.array[i] = r
    for i, j in masked:
        t.array.mask[i][fields[j][0]] = True
    return xml(vot, fmt)


def xml(vot, fmt):
    b = io.BytesIO()
    vot.to_xml(b, tabledata_format=fmt)
    return b.getvalue()


CAPS = (b'<?xml version="1.0" encoding="UTF-8"?>\n<vosi:capabilities xmlns:vosi="http://www.ivoa.net/xml/VOSICapabilities/v1.0" '
        b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:tr="http://www.ivoa.net/xml/TAPRegExt/v1.0" '
        b'xmlns:vs="http://www.ivoa.net/xml/VODataService/v1.1">'
        b'<capability standardID="ivo://ivoa.net/std/VOSI#capabilities"><interface xsi:type="vs:ParamHTTP">'
        b'<accessURL use="full">https://x/capabilities</accessURL></interface></capability>'
        b'<capability standardID="ivo://ivoa.net/std/TAP" xsi:type="tr:TableAccess"><interface xsi:type="vs:ParamHTTP" role="std">'
        b'<accessURL use="base">https://x</accessURL></interface><language><name>ADQL</name><version ivo-id="ivo://ivoa.net/std/ADQL#v2.0">2.0</version>'
        b'<description>ADQL</description></language>'
        b'<outputLimit><default unit="row">10000</default><hard unit="row">2000000</hard></outputLimit></capability>'
        b'</vosi:capabilities>\n')
CAPS_NO_TAP = CAPS.replace(b' xsi:type="tr:TableAccess"', b'')
HTML404 = b"<html><head><title>404 Not Found</title></head><body>Not Found</body></html>"
TABLES = votable([("name", "char", "*"), ("description", "char", "*")], [("ids", "identifiers"), ("mesVelocities", "velocities")])
BASIC = votable([("table_name", "char", "*"), ("column_name", "char", "*"), ("datatype", "char", "*"),
                 ("description", "char", "*"), ("unit", "char", "*"), ("ucd", "char", "*")],
                [("basic", c, "DOUBLE", "d", "", "u") for c in
                 ("main_id", "ra", "dec", "coo_err_maj", "coo_err_min", "coo_err_angle", "coo_wavelength",
                  "coo_bibcode", "otype", "rvz_redshift")])
FILTERS = votable([("name", "char", "*"), ("description", "char", "*")], [("U", "U band"), ("B", "B band")])
CONE_FIELDS = [("main_id", "char", "*"), ("ra", "double", None), ("dec", "double", None), ("coo_err_maj", "float", None),
               ("coo_err_min", "float", None), ("coo_err_angle", "short", None), ("coo_wavelength", "char", "1"),
               ("coo_bibcode", "char", "*"), ("rvz_redshift", "double", None)]
ROWS3 = [("NGC 1", 1.0, 2.0, 0.1, 0.1, 90, "O", "2020yCat", 0.0012), ("UGC 99", 1.1, 2.1, 0.1, 0.1, 90, "O", "", 0.0),
         ("PGC 5", 1.2, 2.2, 0.1, 0.1, 90, "I", "", -0.0005)]
CONE_TD = votable(CONE_FIELDS, ROWS3, masked=[(1, 8)])
CONE_B2 = votable(CONE_FIELDS, ROWS3, fmt="binary2", masked=[(1, 8)])
CONE_ONLY_MASKED = votable(CONE_FIELDS, ROWS3[1:2], masked=[(0, 8)])
CONE_EMPTY = votable(CONE_FIELDS, [])
CONE_FAR = votable(CONE_FIELDS, [("NAME Far", 1.0, 2.0, 0.1, 0.1, 90, "O", "", 0.5), ("NAME Near-z", 1.0, 2.0, 0.1, 0.1, 9, "O", "", -0.003)],
                   fmt="binary2")
TAP_ERROR = votable([], [], status="ERROR", status_text="Incorrect ADQL query: syntax")
NED_F = Path(NED_FOUND).read_bytes()
NED_N = Path(NED_NONE).read_bytes()
NED_EMPTY = NED_F.replace(b'nrows="1"', b'nrows="0"')
NED_EMPTY = NED_EMPTY[:NED_EMPTY.index(b"<TR>")] + NED_EMPTY[NED_EMPTY.index(b"</TABLEDATA>"):]

CDS, HARV, IDIA = ("https://simbad.cds.unistra.fr/simbad", "https://simbad.harvard.edu/simbad", "https://simbad.idia.ac.za/simbad")
NED = "https://ned.ipac.caltech.edu/NED::API/ConeSearchByTarget"


def ok(body, ctype="text/xml"):
    return dict(status=200, reason="OK", ctype=ctype, body=body)


def mirror_ok(base, cone):
    return {("GET", f"{base}/sim-tap/capabilities"): ok(CAPS), ("POST", f"{base}/sim-tap/sync#tables"): ok(TABLES),
            ("POST", f"{base}/sim-tap/sync#basic"): ok(BASIC), ("POST", f"{base}/sim-tap/sync#filters"): ok(FILTERS),
            ("POST", f"{base}/sim-tap/sync#cone"): cone}


def caps_404(base):
    return {("GET", f"{base}/sim-tap/capabilities"): dict(status=404, reason="Not Found", ctype="text/html", body=HTML404),
            ("GET", f"{base}/capabilities"): dict(status=404, reason="Not Found", ctype="text/html", body=HTML404)}


def ned(name, resp):
    return {("GET", f"{NED}?{name}"): resp}


CONN = dict(exc="connection", text="HTTPSConnectionPool: Max retries exceeded (fixture)")
TIMEOUT = dict(exc="timeout", text="HTTPSConnectionPool: Read timed out. (read timeout=30)")
SCEN = [
    ("first mirror, TABLEDATA, NED count", (10.0, 20.0, 0.25, 0.0129),
     {**mirror_ok(CDS, ok(CONE_TD)), **ned("UGC 99", ok(NED_F, "application/xml"))}),
    ("404 then BINARY2, NED unresolved", (97.600321, 4.921521, 0.2683333333333333, 0.0129),
     {**caps_404(CDS), **mirror_ok(HARV, ok(CONE_B2)), **ned("UGC 99", ok(NED_N, "application/xml; charset=utf-8"))}),
    ("every mirror fails", (0.5, -30.0, 0.1, 0.0129),
     {("GET", f"{CDS}/sim-tap/capabilities"): CONN, ("GET", f"{HARV}/sim-tap/capabilities"): TIMEOUT,
      ("GET", f"{HARV}/capabilities"): TIMEOUT,
      ("GET", f"{IDIA}/sim-tap/capabilities"): dict(status=500, reason="Internal Server Error", ctype="text/html",
                                                     body=b"<html>oops</html>")}),
    ("TAP QUERY_STATUS ERROR then no galaxy", (359.25, 89.5, 0.3, 0.0129),
     {("GET", f"{CDS}/sim-tap/capabilities"): ok(CAPS), ("POST", f"{CDS}/sim-tap/sync#tables"): ok(TAP_ERROR),
      **mirror_ok(HARV, ok(CONE_EMPTY))}),
    ("only masked galaxy, NED empty", (150.0, 2.0, 0.2, 0.0129),
     {**mirror_ok(CDS, ok(CONE_ONLY_MASKED)), **ned("UGC 99", ok(NED_EMPTY, "application/xml"))}),
    ("HTTP 400 VOTable error, POST failure, third mirror", (45.0, -45.0, 0.2, 0.01),
     {**mirror_ok(CDS, dict(status=400, reason="Bad Request", ctype="text/xml", body=TAP_ERROR)),
      ("GET", f"{HARV}/sim-tap/capabilities"): ok(CAPS), ("POST", f"{HARV}/sim-tap/sync#tables"): CONN,
      **mirror_ok(IDIA, ok(CONE_FAR))}),
    ("NED HTTP 500", (10.0, 20.0, 0.25, 0.0129),
     {**mirror_ok(CDS, ok(CONE_ONLY_MASKED)), **ned("UGC 99", dict(status=500, reason="Internal Server Error",
                                                                 ctype="text/html", body=b"<html>x</html>"))}),
    ("last mirror POST failure", (10.0, 20.0, 0.25, 0.0129),
     {**caps_404(CDS), **caps_404(HARV), ("GET", f"{IDIA}/sim-tap/capabilities"): ok(CAPS),
      ("POST", f"{IDIA}/sim-tap/sync#tables"): CONN}),
    ("capabilities without a TableAccess capability", (10.0, 20.0, 0.25, 0.0129),
     {("GET", f"{CDS}/sim-tap/capabilities"): ok(CAPS_NO_TAP), **mirror_ok(HARV, ok(CONE_TD)),
      **ned("UGC 99", ok(NED_F, "application/xml"))}),
    ("text/plain HTTP error on the cone", (10.0, 20.0, 0.25, 0.0129),
     {**mirror_ok(CDS, dict(status=503, reason="Service Unavailable", ctype="text/plain", body=b"maintenance")),
      **caps_404(HARV), ("GET", f"{IDIA}/sim-tap/capabilities"): CONN}),
]


def which_query(items):
    q = dict(items).get("QUERY", "")
    if "TAP_SCHEMA.keys" in q:
        return "tables"
    if "TAP_SCHEMA.columns" in q:
        return "basic"
    if "FROM filter" in q:
        return "filters"
    return "cone"


def route_key(method, url, items):
    if method == "POST":
        return (method, f"{url}#{which_query(items)}")
    if url == NED:
        return (method, f"{url}?{dict(items)['TARGET']}")
    return (method, url)


# ------------------------------------------------------------------ Python side

def run_python(routes, args):
    log = []

    def fake(self, method, url, params=None, data=None, timeout=None, **kw):
        items = [[k, str(v)] for k, v in (params or {}).items()] + [[k, str(v)] for k, v in (dict(data) if data else {}).items()]
        if isinstance(timeout, tuple):
            to = [float(timeout[0]), float(timeout[1])]
        else:
            to = [float(timeout), float(timeout)]
        log.append([method.upper(), url, items, to])
        r = routes.get(route_key(method.upper(), url, items))
        if r is None:
            raise requests.RequestException(f"no saved response for {method} {route_key(method.upper(), url, items)[1]}")
        if "exc" in r:
            raise {"connection": requests.exceptions.ConnectionError, "timeout": requests.exceptions.ReadTimeout}[r["exc"]](r["text"])
        resp = requests.Response()
        resp.status_code = r["status"]
        resp.reason = r["reason"]
        resp.headers = requests.structures.CaseInsensitiveDict({"Content-Type": r["ctype"]})
        resp._content = r["body"]
        resp.raw = urllib3.response.HTTPResponse(body=io.BytesIO(r["body"]), preload_content=False, status=r["status"])
        resp.url = requests.Request(method, url, params=params).prepare().url
        resp.encoding = None
        return resp

    orig = requests.Session.request
    requests.Session.request = fake
    simbad_core._cached_query_tap.cache_clear()
    ra, dec, radius, z_max = args
    try:
        res = pt.in_services(SkyCoord(ra, dec, unit=u.deg), radius, z_max)
        out = ["ok", res]
    except (DALServiceError, requests.RequestException, QueryTimeout, RemoteServiceError) as exc:
        out = ["network", str(exc)]
    except Exception as exc:  # noqa: BLE001
        out = ["error", f"{type(exc).__name__}: {exc}"]
    finally:
        requests.Session.request = orig
    return out, log


# ------------------------------------------------------------------ Rust side

DRIVER = r'''
use std::io::Read;
use lvmdap_rs::pyyaml_dump::PyVal as P;
use lvmdap_rs::simbad_ned::Http;
fn unhex(s: &str) -> Vec<u8> { (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect() }
fn s(v: &P) -> String { match v { P::Str(x) => x.clone(), o => panic!("not a str: {o:?}") } }
fn f(v: &P) -> f64 { match v { P::Float(x) => *x, P::Int(i) => *i as f64, o => panic!("not a number: {o:?}") } }
fn get<'a>(d: &'a P, k: &str) -> Option<&'a P> {
    match d { P::Dict(v) => v.iter().find(|(a, _)| matches!(a, P::Str(x) if x == k)).map(|(_, b)| b), _ => None }
}
fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let doc = lvmdap_rs::py_json::loads(&text).unwrap();
    let P::List(scen) = doc else { panic!() };
    let mut out = Vec::new();
    for sc in &scen {
        let P::List(routes) = get(sc, "routes").unwrap() else { panic!() };
        let P::List(args) = get(sc, "args").unwrap() else { panic!() };
        let mut log: Vec<P> = Vec::new();
        let mut fetch = |method: &str, url: &str, form: Option<&[(&str, &str)]>, query: Option<&[(&str, &str)]>, c: f64, r: f64| -> Http {
            let items: Vec<(&str, &str)> = query.unwrap_or(&[]).iter().chain(form.unwrap_or(&[]).iter()).cloned().collect();
            log.push(P::List(vec![P::Str(method.into()), P::Str(url.into()),
                P::List(items.iter().map(|(k, v)| P::List(vec![P::Str(k.to_string()), P::Str(v.to_string())])).collect()),
                P::List(vec![P::Float(c), P::Float(r)])]));
            let q = items.iter().find(|(k, _)| *k == "QUERY").map(|x| x.1).unwrap_or("");
            let key = if method == "POST" {
                let w = if q.contains("TAP_SCHEMA.keys") { "tables" } else if q.contains("TAP_SCHEMA.columns") { "basic" }
                        else if q.contains("FROM filter") { "filters" } else { "cone" };
                format!("{url}#{w}")
            } else if url.ends_with("ConeSearchByTarget") {
                format!("{url}?{}", items.iter().find(|(k, _)| *k == "TARGET").unwrap().1)
            } else { url.to_string() };
            let Some(route) = routes.iter().find(|rt| s(get(rt, "method").unwrap()) == method && s(get(rt, "key").unwrap()) == key)
                else { return Http::Other(format!("no saved response for {method} {key}")) };
            match get(route, "exc").map(s).as_deref() {
                Some("connection") => Http::ConnectionError(s(get(route, "text").unwrap())),
                Some("timeout") => Http::Timeout(s(get(route, "text").unwrap())),
                _ => Http::Resp(f(get(route, "status").unwrap()) as u16, s(get(route, "reason").unwrap()),
                                s(get(route, "ctype").unwrap()), unhex(&s(get(route, "body").unwrap()))),
            }
        };
        let r = lvmdap_rs::simbad_ned::services(&mut fetch, (f(&args[0]), f(&args[1])), f(&args[2]), f(&args[3]));
        let res = match r {
            Ok(None) => P::List(vec![P::Str("ok".into()), P::None]),
            Ok(Some(d)) => P::List(vec![P::Str("ok".into()), P::Dict(d.into_iter().map(|(k, v)| (P::Str(k), v)).collect())]),
            Err(e) => match e.strip_prefix("Network: ") {
                Some(m) => P::List(vec![P::Str("network".into()), P::Str(m.into())]),
                None => P::List(vec![P::Str("error".into()), P::Str(e)]),
            },
        };
        out.push(P::List(vec![res, P::List(log)]));
    }
    println!("{}", lvmdap_rs::py_json::dumps(&P::List(out), false).unwrap());
}
'''


def main():
    payload = []
    for _, args, routes in SCEN:
        rl = []
        for (method, key), r in routes.items():
            e = dict(method=method, key=key)
            if "exc" in r:
                e.update(exc=r["exc"], text=r["text"])
            else:
                e.update(status=r["status"], reason=r["reason"], ctype=r["ctype"], body=r["body"].hex())
            rl.append(e)
        payload.append(dict(args=list(args), routes=rl))
    with native_driver(None, DRIVER, features="openblas64 tap") as drv:
        rust = json.loads(drv(json.dumps(payload).encode()))
    same = 0
    for (title, args, routes), (rres, rlog) in zip(SCEN, rust):
        pres, plog = run_python(routes, args)
        pres = json.loads(json.dumps(pres))
        ok_res, ok_log = pres == rres, plog == rlog
        same += ok_res and ok_log
        print(f"{'IDENTICAL' if ok_res and ok_log else 'DIFFERENT'}  {title}: {len(plog)} requests; result {pres[0]}"
              + ("" if ok_res else f"\n    python: {pres}\n    rust:   {rres}")
              + ("" if ok_log else f"\n    python requests: {plog}\n    rust requests:   {rlog}"))
    print(f"TOTAL {same}/{len(SCEN)} scenarios identical (result and request sequence)")
    return 0 if same == len(SCEN) else 1


if __name__ == "__main__":
    sys.exit(main())
