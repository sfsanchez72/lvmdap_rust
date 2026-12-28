//! The live SIMBAD and NED clients behind `pointing_type.in_services` (LVM-DAP 2.1.6):
//! `lvmdap/simbad_lookup.py::simbad_redshift_query('query_region', pointing, radius=radius*u.deg,
//! criteria="otype='G..'")` and `astroquery.ipac.ned.Ned.query_object(name)`, as astroquery 0.4.12 and
//! pyvo 1.10.0 (the versions of the LVM-DAP 2.1.6 installation) run them.
//!
//! SIMBAD, per mirror of `dict.fromkeys((conf.server, *conf.servers_list))` = CDS, Harvard, IDIA, with a new
//! client whose session requests use `timeout=(5, 30)` (connect, read):
//! 1. `add_votable_fields('rvz_redshift')` runs `list_votable_fields`, whose first `query_tap` reads the
//!    `hardlimit`: GET `{tap}/capabilities`, then its sibling `/simbad/capabilities` (pyvo `_get_endpoint`:
//!    404 and read timeouts try the next URL; connection failures, other HTTP codes and other errors stop);
//!    then three TAP queries with MAXREC=10000: the tables linked to `basic`, `list_columns('basic')` and the
//!    filter names. `rvz_redshift` must be a column of `basic` (the deprecated-field branch is refused).
//! 2. The cone query `SELECT basic."main_id", ... basic."rvz_redshift" FROM basic WHERE (otype='G..') AND
//!    CONTAINS(POINT('ICRS', basic.ra, basic.dec), CIRCLE('ICRS', ra, dec, radius)) = 1` with MAXREC=hardlimit.
//!    Every TAP query is the pyvo sync POST (REQUEST=doQuery, LANG=ADQL, MAXREC, QUERY) to `{tap}/sync`.
//! A DALFormatError, DALQueryError, DALServiceError, astroquery TimeoutError, RemoteServiceError or
//! RequestException moves to the next mirror; after the last one the error is
//! `DALServiceError('SIMBAD lookup failed on <mirrors>: <last error>')`, which `pointing_type.main` catches.
//!
//! NED: GET `https://ned.ipac.caltech.edu/NED::API/ConeSearchByTarget?TARGET=<name>&RADIUS=0` with
//! `timeout=60`, the first VOTable table read with `use_names_over_ids=True`, and its `Redshift` column. Note
//! (existing behaviour, kept): in that service the FIELD named `Redshift` (ID `n_zdf`) is the number of redshift
//! measurements, not the redshift, which is the FIELD `Redshift (z)`. An unparsable answer whose
//! `QUERY_STATUS` is ERROR is `RemoteServiceError("The remote service returned the following message.\nERROR:
//! <text>")`; one without that status is astroquery's TableParseError, which `main` does not catch.
//!
//! Owner decision (25 Dec 2026, as for the Gaia TAP client): the HTTP bytes need not match requests'; the
//! requests, their order, timeouts, failover, errors and the classification must. The texts of
//! connection-level errors (requests' urllib3 reprs) only reach the stderr diagnostic line and are approximated;
//! the pyvo endpoint messages, the SIMBAD failover message and the NED messages are replicated.

use crate::gaia_live::{GCol, GData};
use crate::pointing_type::{NedError, NedResult, SimbadGalaxy};

/// The User-Agent headers of the Python sessions (pinned environment: Python 3.12.16, Linux): SIMBAD's pyvo session
/// and astroquery's NED session.
pub const UA_SIMBAD: &str = "astroquery/0.4.12 pyVO/1.10.0 Python/3.12.16 (Linux) python-requests/2.34.2";
pub const UA_NED: &str = "astroquery/0.4.12 Python/3.12.16 (Linux) python-requests/2.34.2";
pub const SIMBAD_SERVERS: [&str; 3] = ["simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za"];
pub const NED_DBR: &str = "https://ned.ipac.caltech.edu/NED::API/";
pub const DEFAULT_COLUMNS: [&str; 8] = ["main_id", "ra", "dec", "coo_err_maj", "coo_err_min", "coo_err_angle",
                                        "coo_wavelength", "coo_bibcode"];

pub const QUERY_TABLES: &str = "SELECT DISTINCT table_name AS name, tables.description
        FROM TAP_SCHEMA.keys JOIN  TAP_SCHEMA.key_columns USING (key_id)
        JOIN TAP_SCHEMA.tables ON TAP_SCHEMA.keys.from_table = TAP_SCHEMA.tables.table_name
        OR TAP_SCHEMA.keys.target_table = TAP_SCHEMA.tables.table_name
        WHERE TAP_SCHEMA.tables.schema_name = 'public'
        AND (from_table = 'basic' OR target_table = 'basic')
        AND from_table != 'h_link'
        ";
pub const QUERY_BASIC_COLUMNS: &str = "SELECT table_name, column_name, datatype, description, unit, ucd FROM \
TAP_SCHEMA.columns WHERE table_name NOT LIKE 'TAP_SCHEMA.%' AND LOWERCASE(table_name) = 'basic' ORDER BY table_name, \
principal DESC, column_name";
pub const QUERY_FILTERS: &str = "SELECT filtername AS name, description FROM filter";

/// The cone query of `query_region(SkyCoord(ra, dec, unit=deg), radius=radius*u.deg, criteria="otype='G..'")`
/// after `add_votable_fields('rvz_redshift')` (ROW_LIMIT -1: no TOP). `ra` must already be in [0, 360).
pub fn cone_query(ra: f64, dec: f64, radius: f64) -> Result<String, String> {
    let r = crate::gaia_live::py_repr;
    let cols: Vec<String> = DEFAULT_COLUMNS.iter().chain(["rvz_redshift"].iter()).map(|c| format!("basic.\"{c}\"")).collect();
    Ok(format!("SELECT {} FROM basic WHERE (otype='G..') AND CONTAINS(POINT('ICRS', basic.ra, basic.dec), \
CIRCLE('ICRS', {}, {}, {})) = 1", cols.join(", "), r(ra), r(dec), r(radius)))
}

/// pyvo `_build_error_message(endpoint, attempted_urls)`.
pub fn endpoint_error(endpoint: &str, attempted: &[String]) -> String {
    format!("Unable to access the {endpoint} endpoint at:\n{}\n\nThis could mean:\n1. The service URL is incorrect\n\
2. The service is temporarily unavailable\n3. The service doesn't support this protocol\n\
4. If a 503 was encountered, retry after the suggested delay.\n", attempted.join("\n"))
}

/// `url_sibling(url, sibling)`: the last path component replaced.
fn url_sibling(url: &str, sibling: &str) -> String {
    match url.trim_end_matches('/').rfind('/') { Some(i) => format!("{}/{sibling}", &url[..i]), None => sibling.to_string() }
}

/// `get_tap_capability().outputlimit.hard.content` of a VOSI capabilities document: the first `capability` whose
/// `xsi:type` is `TableAccess` in the TAPRegExt namespace (pyvo `isinstance(capa, tr.TableAccess)`).
/// `Err((true, ...))`: pyvo's DALServiceError when there is none (the SIMBAD loop catches it); `Err((false, ...))`:
/// the AttributeError of a missing outputLimit or hard limit, or a document this port refuses.
pub fn tap_hardlimit(xml: &[u8]) -> Result<i64, (bool, String)> {
    use crate::gaia_tap::Tok;
    const TR: &str = "http://www.ivoa.net/xml/TAPRegExt/v1.0";
    const XSI: &str = "http://www.w3.org/2001/XMLSchema-instance";
    let text = std::str::from_utf8(xml).map_err(|_| (false, "Unsupported: VOSI capabilities not UTF-8".to_string()))?;
    let toks = crate::gaia_tap::tokenize_ns(text, true).map_err(|e| (false, format!("Unsupported: VOSI capabilities: {e}")))?;
    // namespace declarations (document-wide; SIMBAD declares them on the root element)
    let mut ns: Vec<(String, String)> = vec![];
    for t in &toks {
        if let Tok::Start(_, attrs, _) = t {
            for (k, v) in attrs { if let Some(p) = k.strip_prefix("xmlns:") { ns.push((p.to_string(), v.clone())); } }
        }
    }
    let uri = |p: &str| ns.iter().rev().find(|(q, _)| q == p).map(|(_, v)| v.as_str());
    let is_table_access = |attrs: &[(String, String)]| attrs.iter().any(|(k, v)| {
        let Some((kp, kl)) = k.split_once(':') else { return false };
        if kl != "type" || uri(kp) != Some(XSI) { return false; }
        match v.split_once(':') { Some((vp, vl)) => vl == "TableAccess" && uri(vp) == Some(TR), None => false }
    });
    let local = |n: &str| n.rsplit(':').next().unwrap_or(n).to_string();
    let start = toks.iter().position(|t| matches!(t, Tok::Start(n, a, _) if local(n) == "capability" && is_table_access(a)))
        .ok_or((true, "Invalid TAP service: Does not expose a tr:TableAccess capability".to_string()))?;
    let mut depth = 0i32;
    let (mut in_limit, mut in_hard, mut limit_seen, mut hard) = (false, false, false, None::<String>);
    for t in &toks[start..] {
        match t {
            Tok::Start(n, _, empty) => {
                let l = local(n);
                if l == "outputLimit" && depth == 1 && !limit_seen { in_limit = true; limit_seen = true; }
                if l == "hard" && in_limit && depth == 2 { hard = Some(String::new()); in_hard = !*empty; }
                if !*empty { depth += 1; }
            }
            Tok::End(n) => {
                depth -= 1;
                let l = local(n);
                if l == "hard" { in_hard = false; }
                if l == "outputLimit" && depth == 1 { in_limit = false; }
                if depth == 0 { break; }
            }
            Tok::Text(x) if in_hard => hard.as_mut().unwrap().push_str(x),
            _ => {}
        }
    }
    if !limit_seen { return Err((false, "AttributeError: 'NoneType' object has no attribute 'hard'".into())); }
    let hard = hard.ok_or((false, "AttributeError: 'NoneType' object has no attribute 'content'".to_string()))?;
    hard.trim().parse::<i64>().map_err(|_| (false, "Unsupported: VOSI hard limit is not an integer".to_string()))
}

/// `_check_ned_valid(content)`: `Some(message)` for a QUERY_STATUS ERROR (PARAM DESCRIPTION, else INFO text),
/// `Some("")` for an ERROR without a message, `None` when valid.
pub fn ned_error_status(xml: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(xml);
    let tag = if text.contains("<PARAM") { "<PARAM" } else { "<INFO" };
    for part in text.split(tag).skip(1) {
        let head = &part[..part.find('>').unwrap_or(part.len())];
        let get = |k: &str| -> Option<String> {
            for q in ['"', '\''] {
                let pat = format!("{k}={q}");
                if let Some(i) = head.find(&pat) {
                    let v = &head[i + pat.len()..];
                    return v.find(q).map(|e| v[..e].to_string());
                }
            }
            None
        };
        if get("name").as_deref() == Some("QUERY_STATUS") {
            if get("value").as_deref() == Some("ERROR") {
                let rest = &part[part.find('>').map(|i| i + 1).unwrap_or(part.len())..];
                let msg = if tag == "<PARAM" {
                    rest.find("<DESCRIPTION>").and_then(|i| {
                        let r = &rest[i + 13..];
                        r.find("</DESCRIPTION>").map(|e| r[..e].trim().to_string())
                    }).unwrap_or_default()
                } else {
                    rest[..rest.find('<').unwrap_or(rest.len())].trim().to_string()
                };
                return Some(msg);
            }
            return None;
        }
    }
    None
}

/// A parsed XML element (for the pyvo DALResults checks).
struct Node { name: String, attrs: Vec<(String, String)>, kids: Vec<Node>, text: String }

fn xml_tree(body: &[u8]) -> Option<Node> {
    use crate::gaia_tap::Tok;
    let text = std::str::from_utf8(body).ok()?;
    let toks = crate::gaia_tap::tokenize(text).ok()?;
    let mut stack: Vec<Node> = vec![Node { name: String::new(), attrs: vec![], kids: vec![], text: String::new() }];
    for t in toks {
        match t {
            Tok::Start(n, a, empty) => {
                let node = Node { name: n, attrs: a, kids: vec![], text: String::new() };
                if empty { stack.last_mut()?.kids.push(node); } else { stack.push(node); }
            }
            Tok::End(n) => {
                let node = stack.pop()?;
                if node.name != n || stack.is_empty() { return None; }
                stack.last_mut()?.kids.push(node);
            }
            Tok::Text(x) => stack.last_mut()?.text.push_str(&x),
        }
    }
    if stack.len() != 1 { return None; }
    let root = stack.pop()?;
    root.kids.into_iter().find(|k| k.name == "VOTABLE")
}

fn a<'n>(n: &'n Node, k: &str) -> Option<&'n str> { crate::gaia_tap::attr(&n.attrs, k) }

/// pyvo `DALResults.__init__` on a parsed response: `Err(DALQueryError | DALFormatError text)`; `Ok(())` when the
/// status is OK or OVERFLOW and the results resource has a table with fields.
fn dal_results_check(root: &Node) -> Result<(), String> {
    // _findresultsresource: the first RESOURCE whose type (astropy default 'results') is 'results'
    let res = root.kids.iter().filter(|k| k.name == "RESOURCE")
        .find(|r| a(r, "type").unwrap_or("results").to_lowercase() == "results");
    // _findstatusinfo: the last INFO named QUERY_STATUS (case-insensitive) of each group, in pyvo's search order
    let last = |n: &Node| -> Option<(String, String)> {
        n.kids.iter().filter(|k| k.name == "INFO" && a(k, "name").map(|x| x.to_lowercase() == "query_status").unwrap_or(false))
            .last().map(|k| (a(k, "value").unwrap_or("").to_string(), k.text.trim().to_string()))
    };
    let status = res.and_then(|r| last(r).or_else(|| r.kids.iter().find(|k| k.name == "TABLE").and_then(last)))
        .or_else(|| last(root)).unwrap_or(("OK".into(), "QUERY_STATUS not specified".into()));
    if !["ok", "overflow"].contains(&status.0.to_lowercase().as_str()) { return Err(format!("DALQueryError: {}", status.1)); }
    let table = res.and_then(|r| r.kids.iter().find(|k| k.name == "TABLE"))
        .ok_or("DALFormatError: VOTable response missing results table")?;
    if !table.kids.iter().any(|k| k.name == "FIELD") { return Err("DALFormatError: response table missing column descriptions.".into()); }
    // votable_table reads the first TABLE of the document: it must be the results table
    let first_table_is_results = root.kids.iter().filter(|k| k.name == "RESOURCE").flat_map(|r| first_table(r)).next()
        .map(|t| std::ptr::eq(t, table)).unwrap_or(false);
    if !first_table_is_results { return Err("Unsupported: VOTable with a table before the results table".into()); }
    Ok(())
}

fn first_table(n: &Node) -> Option<&Node> {
    for k in &n.kids {
        if k.name == "TABLE" { return Some(k); }
        if k.name == "RESOURCE" { if let Some(t) = first_table(k) { return Some(t); } }
    }
    None
}

fn text_col<'a>(cols: &'a [GCol], name: &str) -> Option<Vec<String>> {
    cols.iter().find(|c| c.name == name).map(|c| match &c.data {
        GData::Text(v) => v.clone(),
        GData::Bytes(v) => v.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect(),
        GData::Num(_) => vec![],
    })
}

fn f64_col(cols: &[GCol], name: &str) -> Result<Vec<Option<f64>>, String> {
    let c = cols.iter().find(|c| c.name == name).ok_or_else(|| format!("KeyError: '{name}'"))?;
    let vals: Vec<f64> = match &c.data {
        GData::Num(crate::pyfits::Column::F64(v)) => v.clone(),
        GData::Num(crate::pyfits::Column::F32(v)) => v.iter().map(|&x| x as f64).collect(),
        GData::Num(crate::pyfits::Column::I64(v)) => v.iter().map(|&x| x as f64).collect(),
        GData::Num(crate::pyfits::Column::I32(v)) => v.iter().map(|&x| x as f64).collect(),
        GData::Num(crate::pyfits::Column::I16(v)) => v.iter().map(|&x| x as f64).collect(),
        _ => return Err(format!("Unsupported: column {name} type")),
    };
    Ok(match &c.mask {
        Some(m) => vals.iter().zip(m).map(|(&x, &k)| if k { None } else { Some(x) }).collect(),
        None => vals.into_iter().map(Some).collect(),
    })
}

// ------------------------------------------------------------------ HTTP (feature tap)

/// The outcome of one requests call: a response (status, reason, content type, body) or a requests exception.
#[derive(Debug, Clone)]
pub enum Http { Resp(u16, String, String, Vec<u8>), ConnectionError(String), Timeout(String), Other(String) }

/// One HTTP request: (method, url, form data, query parameters, connect timeout, read timeout) -> outcome.
/// [`live_fetch`] performs it; the replay tests pass saved responses.
pub type Fetch<'a> = dyn FnMut(&str, &str, Option<&[(&str, &str)]>, Option<&[(&str, &str)]>, f64, f64) -> Http + 'a;

#[cfg(feature = "tap")]
pub fn live_fetch(method: &str, url: &str, form: Option<&[(&str, &str)]>, query: Option<&[(&str, &str)]>, connect: f64, read: f64) -> Http {
    use std::io::Read;
    let agent = ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs_f64(connect))
        .timeout_read(std::time::Duration::from_secs_f64(read)).timeout_write(std::time::Duration::from_secs_f64(read))
        .redirects(30).user_agent(if url.contains("simbad") { UA_SIMBAD } else { UA_NED }).build();
    let mut req = agent.request(method, url);
    if let Some(q) = query { for (k, v) in q { req = req.query(k, v); } }
    let r = match form { Some(f) => req.send_form(f), None => req.call() };
    let resp = match r {
        Ok(r) => r,
        Err(ureq::Error::Status(_, r)) => r,
        Err(ureq::Error::Transport(t)) => {
            let io_timeout = std::error::Error::source(&t).and_then(|s| s.downcast_ref::<std::io::Error>())
                .map(|e| matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock)).unwrap_or(false);
            return match t.kind() {
                ureq::ErrorKind::Dns | ureq::ErrorKind::ConnectionFailed => Http::ConnectionError(format!("{t}")),
                _ if io_timeout => Http::Timeout(format!("{t}")),
                _ => Http::Other(format!("{t}")),
            };
        }
    };
    let (status, reason) = (resp.status(), resp.status_text().to_string());
    let ctype = resp.header("Content-Type").unwrap_or("").to_string();
    let mut body = Vec::new();
    match resp.into_reader().read_to_end(&mut body) {
        Ok(_) => Http::Resp(status, reason, ctype, body),
        Err(e) if matches!(e.kind(), std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock) => Http::Timeout(format!("{e}")),
        Err(e) => Http::Other(format!("{e}")),
    }
}

/// pyvo `_get_endpoint('capabilities')` + `hardlimit`. `Err((network, text))`: `network` for the errors the
/// SIMBAD loop catches.
fn simbad_hardlimit(http: &mut Fetch, tap_url: &str) -> Result<i64, (bool, String)> {
    let mut attempted = Vec::new();
    for url in [format!("{tap_url}/capabilities"), url_sibling(tap_url, "capabilities")] {
        match http("GET", &url, None, None, 5.0, 30.0) {
            Http::Resp(s, reason, ctype, body) if s < 400 => {
                let _ = (reason, ctype);
                return tap_hardlimit(&body);
            }
            Http::Resp(s, reason, ctype, body) => {
                let rb = if ctype.starts_with("text") {
                    format!(" Response body: {}", String::from_utf8_lossy(&body).chars().take(500).collect::<String>())
                } else { String::new() };
                if s == 429 { return Err((true, format!("HTTP Code: 429 {reason}{rb}"))); }
                if s == 503 { attempted.push(format!("- {url}: HTTP Code: 503 {reason}{rb}")); break; }
                if s == 404 { attempted.push(format!("- {url}: 404 Not Found")); continue; }
                attempted.push(format!("- {url}: HTTP Code: {s} {reason}{rb}"));
                break;
            }
            Http::ConnectionError(_) => {
                attempted.push(format!("- {url}: Connection failed (Possible causes: incorrect URL, DNS issue, or service is down)"));
                break;
            }
            Http::Timeout(_) => attempted.push(format!("- {url}: Request timed out (Service may be overloaded or slow)")),
            Http::Other(e) => { attempted.push(format!("- {url}: {e}")); break; }
        }
    }
    Err((true, endpoint_error("capabilities", &attempted)))
}

/// One pyvo sync TAP query (`TAPService.search`): the table (names over IDs), or `Err((network, text))`.
/// `execute_stream` keeps an HTTP error and returns the body anyway; when the body is not a VOTable the stored
/// `DALServiceError.from_except` is raised, otherwise the DALResults checks apply. Exceptions of the POST itself
/// are requests exceptions.
fn simbad_tap(http: &mut Fetch, tap_url: &str, adql: &str, maxrec: i64) -> Result<Vec<GCol>, (bool, String)> {
    let url = format!("{tap_url}/sync");
    let m = maxrec.to_string();
    let form: Vec<(&str, &str)> = vec![("REQUEST", "doQuery"), ("LANG", "ADQL"), ("MAXREC", m.as_str()), ("QUERY", adql)];
    match http("POST", &url, Some(&form), None, 5.0, 30.0) {
        Http::Resp(s, reason, ctype, body) => {
            let stored = (s >= 400).then(|| if ctype.contains("text/plain") { format!("{} for {url}", String::from_utf8_lossy(&body)) }
                                         else { format!("{s} {} Error: {reason} for url: {url}", if s < 500 { "Client" } else { "Server" }) });
            let Some(root) = xml_tree(&body) else {
                return Err((true, stored.unwrap_or_else(|| "DALFormatError: the response is not a VOTable".into())));
            };
            dal_results_check(&root).map_err(|e| (!e.starts_with("Unsupported"), e))?;
            crate::gaia_tap::votable_table_names(&body).map_err(|e| (true, format!("DALFormatError: {e}")))
        }
        // raised inside execute_votable's try: re-raised as DALFormatError(exc), whose text is "<Type>: <message>"
        Http::ConnectionError(e) => Err((true, format!("ConnectionError: {e}"))),
        Http::Timeout(e) => Err((true, format!("ReadTimeout: {e}"))),
        Http::Other(e) => Err((true, format!("RequestException: {e}"))),
    }
}

/// `simbad_redshift_query('query_region', SkyCoord(ra, dec, unit=deg), radius=radius*u.deg,
/// criteria="otype='G..'")`: the (main_id, rvz_redshift) rows; `Err("Network: ...")` after every mirror failed.
pub fn simbad_query_region(http: &mut Fetch, pointing: (f64, f64), radius: f64) -> Result<Option<Vec<SimbadGalaxy>>, String> {
    let (ra, dec) = pointing;
    if !(0.0..360.0).contains(&ra) { return Err("Unsupported: SkyCoord longitude wrapping".into()); }
    let cone = cone_query(ra, dec, radius)?;
    let mut last = String::new();
    for server in SIMBAD_SERVERS {
        let tap_url = format!("https://{server}/simbad/sim-tap");
        let mut attempt = || -> Result<Vec<SimbadGalaxy>, (bool, String)> {
            let hard = simbad_hardlimit(http, &tap_url)?;
            if 10000 > hard { return Err((false, format!("ValueError: The maximum number of records cannot exceed {hard}."))); }
            simbad_tap(http, &tap_url, QUERY_TABLES, 10000)?;
            let basic = simbad_tap(http, &tap_url, QUERY_BASIC_COLUMNS, 10000)?;
            simbad_tap(http, &tap_url, QUERY_FILTERS, 10000)?;
            let names = text_col(&basic, "column_name").unwrap_or_default();
            if !names.iter().any(|n| n.to_lowercase() == "rvz_redshift") {
                return Err((false, "Unsupported: rvz_redshift is not a column of basic (deprecated votable field branch)".into()));
            }
            let t = simbad_tap(http, &tap_url, &cone, hard)?;
            // _query: `if len(response) == 0 and top != 0: warnings.warn(..., NoResultsWarning)` (ROW_LIMIT -1),
            // shown by astropy's logger on stderr
            if t.first().map(|c| c.len()).unwrap_or(0) == 0 {
                eprintln!("WARNING: NoResultsWarning: The request executed correctly, but there was no data corresponding to \
these criteria in SIMBAD [astroquery.simbad.core]");
            }
            let ids = text_col(&t, "main_id").ok_or((false, "KeyError: 'main_id'".to_string()))?;
            let z = f64_col(&t, "rvz_redshift").map_err(|e| (false, e))?;
            Ok(ids.into_iter().zip(z).map(|(main_id, rvz_redshift)| SimbadGalaxy { main_id, rvz_redshift }).collect())
        };
        match attempt() {
            Ok(g) => return Ok(Some(g)),
            Err((true, e)) => last = e,
            Err((false, e)) => return Err(e),
        }
    }
    Err(format!("Network: SIMBAD lookup failed on {}: {last}", SIMBAD_SERVERS.join(", ")))
}

/// `Ned.query_object(name)`: the `Redshift` column (names over IDs) of the first table.
pub fn ned_query_object(http: &mut Fetch, name: &str) -> Result<NedResult, NedError> {
    let url = format!("{NED_DBR}ConeSearchByTarget");
    match http("GET", &url, None, Some(&[("TARGET", name), ("RADIUS", "0")]), 60.0, 60.0) {
        Http::Resp(s, reason, _, _) if s >= 400 => {
            let full = format!("{url}?{}", crate::gaia_tap::urlencode(&[("TARGET", name), ("RADIUS", "0")]));
            Err(NedError::Network(format!("{s} {} Error: {reason} for url: {full}", if s < 500 { "Client" } else { "Server" })))
        }
        Http::Resp(_, _, _, body) => {
            match crate::gaia_tap::votable_table_names(&body) {
                Ok(cols) => {
                    let z = f64_col(&cols, "Redshift").map_err(NedError::Other)?;
                    Ok(Some(z))
                }
                Err(_) => match ned_error_status(&body) {
                    Some(m) if !m.is_empty() => Err(NedError::RemoteService(format!(
                        "The remote service returned the following message.\nERROR: {m}"))),
                    Some(_) => Err(NedError::RemoteService("The remote service returned an error with no message.".into())),
                    None => Err(NedError::Other("astroquery.exceptions.TableParseError: Failed to parse NED result! The raw \
response can be found in Ned.response, and the error in Ned.table_parse_error.".into())),
                },
            }
        }
        Http::ConnectionError(e) | Http::Timeout(e) | Http::Other(e) => Err(NedError::Network(e)),
    }
}

/// `in_services` with the clients on `http` (the `Services` of `pointing_type_main`).
pub fn services(http: &mut Fetch, pointing: (f64, f64), radius: f64, z_max: f64) -> Result<Option<crate::pointing_type::JDict>, String> {
    let cell = std::cell::RefCell::new(http);
    crate::pointing_type::in_services(pointing, radius, z_max,
        &mut |p, r| simbad_query_region(&mut **cell.borrow_mut(), p, r),
        &mut |n| ned_query_object(&mut **cell.borrow_mut(), n))
}

/// [`services`] with [`live_fetch`].
#[cfg(feature = "tap")]
pub fn live_services(pointing: (f64, f64), radius: f64, z_max: f64) -> Result<Option<crate::pointing_type::JDict>, String> {
    services(&mut live_fetch, pointing, radius, z_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cone_query_text() {
        assert_eq!(cone_query(97.600321, 4.921521, 0.2683333333333333).unwrap(),
                   "SELECT basic.\"main_id\", basic.\"ra\", basic.\"dec\", basic.\"coo_err_maj\", basic.\"coo_err_min\", \
basic.\"coo_err_angle\", basic.\"coo_wavelength\", basic.\"coo_bibcode\", basic.\"rvz_redshift\" FROM basic WHERE \
(otype='G..') AND CONTAINS(POINT('ICRS', basic.ra, basic.dec), CIRCLE('ICRS', 97.600321, 4.921521, 0.2683333333333333)) = 1");
    }

    #[test]
    fn ned_status() {
        let x = b"<VOTABLE><RESOURCE><PARAM name=\"QUERY_STATUS\" datatype='char' arraysize='*' value=\"ERROR\">\n<DESCRIPTION>\nGeneralFault:\nService could not complete request; Failed to resolve input object name (6)\n</DESCRIPTION>\n</PARAM></RESOURCE></VOTABLE>";
        assert_eq!(ned_error_status(x).unwrap(), "GeneralFault:\nService could not complete request; Failed to resolve input object name (6)");
    }

    #[test]
    fn hardlimit() {
        let x = br#"<vosi:capabilities xmlns:vosi="http://www.ivoa.net/xml/VOSICapabilities/v1.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:tr="http://www.ivoa.net/xml/TAPRegExt/v1.0"><capability standardID="ivo://ivoa.net/std/VOSI#capabilities"/><capability standardID="ivo://ivoa.net/std/TAP" xsi:type="tr:TableAccess"><outputLimit><default unit="row">10000</default><hard unit="row">2000000</hard></outputLimit></capability></vosi:capabilities>"#;
        assert_eq!(tap_hardlimit(x).unwrap(), 2000000);
        let y = br#"<capabilities><capability standardID="ivo://ivoa.net/std/TAP"><outputLimit><hard>5</hard></outputLimit></capability></capabilities>"#;
        assert!(tap_hardlimit(y).unwrap_err().0);
    }
}
