//! `lvmdap.dap_tools.read_DAP_file` (pinned reference) and the pieces of astropy 7.2 and packaging 26.3 it uses:
//! `Table(hdu.data)`, `join(keys='id', join_type='left')`, masked columns and `Version(...) >= Version('2.0.0')`.
use crate::pt_tables::{read_bintable, GCol};
use crate::pyfits::{read_hdus_raw, Header, Value};
use crate::pyyaml_dump::py_repr_string;

/// An astropy Table column: data with its NumPy dtype, an optional mask (`MaskedColumn`), `unit`, `description`.
/// Data under a mask is not specified: Python's `np.ma.masked_all` leaves it uninitialised.
#[derive(Clone, Debug)]
pub struct ACol { pub data: GCol, pub mask: Option<Vec<bool>>, pub unit: Option<String>, pub description: Option<String> }

impl ACol {
    pub fn plain(data: GCol) -> Self { ACol { data, mask: None, unit: None, description: None } }
    pub fn len(&self) -> usize { self.data.len() }
    pub fn is_empty(&self) -> bool { self.data.is_empty() }
    /// `col[idx]` / `col.take(idx)` with Python negative indices (only -1 is produced here).
    pub(crate) fn take(&self, idx: &[isize]) -> ACol {
        let n = self.len() as isize;
        let ix: Vec<usize> = idx.iter().map(|&i| if i < 0 { (n + i) as usize } else { i as usize }).collect();
        ACol { data: take_g(&self.data, &ix), mask: self.mask.as_ref().map(|m| ix.iter().map(|&i| m[i]).collect()),
               unit: self.unit.clone(), description: self.description.clone() }
    }
    fn filter(&self, keep: &[bool]) -> ACol {
        let ix: Vec<isize> = keep.iter().enumerate().filter(|x| *x.1).map(|x| x.0 as isize).collect();
        self.take(&ix)
    }
}

fn take_g(c: &GCol, ix: &[usize]) -> GCol {
    match c {
        GCol::Int(v, d) => GCol::Int(ix.iter().map(|&i| v[i]).collect(), d),
        GCol::Bool(v) => GCol::Bool(ix.iter().map(|&i| v[i]).collect()),
        GCol::F32(v, d) => GCol::F32(ix.iter().map(|&i| v[i]).collect(), d),
        GCol::F64(v, d) => GCol::F64(ix.iter().map(|&i| v[i]).collect(), d),
        GCol::Str(v, w) => GCol::Str(ix.iter().map(|&i| v[i].clone()).collect(), *w),
    }
}

/// An astropy Table: ordered named columns.
pub type ATable = Vec<(String, ACol)>;

fn names(t: &ATable) -> Vec<String> { t.iter().map(|c| c.0.clone()).collect() }
pub(crate) fn has(t: &ATable, n: &str) -> bool { t.iter().any(|c| c.0 == n) }
pub(crate) fn col<'a>(t: &'a ATable, n: &str) -> Result<&'a ACol, String> {
    t.iter().find(|c| c.0 == n).map(|c| &c.1).ok_or_else(|| format!("KeyError: {}", py_repr_string(n).unwrap_or_default()))
}
pub(crate) fn nrows(t: &ATable) -> usize { t.first().map_or(0, |c| c.1.len()) }
pub(crate) fn rename(t: &mut ATable, a: &str, b: &str) -> Result<(), String> {
    // str(KeyError(msg)) is repr(msg)
    let key_err = |m: String| format!("KeyError: {}", py_repr_string(&m).unwrap_or_default());
    if has(t, b) { return Err(key_err(format!("Column {b} already exists"))); }
    let c = t.iter_mut().find(|c| c.0 == a).ok_or_else(|| key_err(format!("Column {a} does not exist")))?;
    c.0 = b.to_string();
    Ok(())
}
pub(crate) fn filter_rows(t: &ATable, keep: &[bool]) -> ATable { t.iter().map(|(k, c)| (k.clone(), c.filter(keep))).collect() }

/// `str.strip()` (Python whitespace).
fn py_strip(s: &str) -> &str { s.trim_matches(crate::py_textio::py_isspace) }

/// `text_values(col)`: `np.char.strip(np.asarray(col).astype(str))` for text columns.
fn text_values(c: &ACol) -> Result<Vec<String>, String> {
    match &c.data {
        GCol::Str(v, _) => Ok(v.iter().map(|s| py_strip(s).to_string()).collect()),
        _ => Err("Unsupported: text_values of a non-text column".into()),
    }
}

/// `np.asarray(col, dtype=float)` (the data, masks ignored).
fn as_f64(c: &ACol) -> Result<Vec<f64>, String> {
    Ok(match &c.data {
        GCol::Int(v, _) => v.iter().map(|&x| x as f64).collect(),
        GCol::Bool(v) => v.iter().map(|&x| x as i64 as f64).collect(),
        GCol::F32(v, _) => v.iter().map(|&x| x as f64).collect(),
        GCol::F64(v, _) => v.clone(),
        GCol::Str(..) => return Err("Unsupported: float conversion of a text column".into()),
    })
}

/// astropy `join(left, right, keys=key, join_type='left')` for unique keys in each table (the structured-array
/// argsort is not stable, so the order within a key group is only defined for at most one row per side).
///
/// Rows follow the sorted key order; right-only keys are dropped; unmatched left rows take the right table's last
/// row with the mask set (`MaskedColumn`), and only when some row is unmatched. Name conflicts get `_1`/`_2`.
pub fn join_left(left: &ATable, right: &ATable, key: &str) -> Result<ATable, String> {
    for (t, label) in [(left, "Left"), (right, "Right")] {
        let c = t.iter().find(|c| c.0 == key).map(|c| &c.1)
            .ok_or_else(|| format!("TableMergeError: {label} table does not have key column {}", py_repr_string(key).unwrap_or_default()))?;
        if c.mask.as_ref().is_some_and(|m| m.iter().any(|&x| x)) {
            return Err(format!("TableMergeError: {label} key column {} has missing values", py_repr_string(key).unwrap_or_default()));
        }
    }
    let (nl, nr) = (nrows(left), nrows(right));
    if nl == 0 || nr == 0 { return Err("ValueError: input tables for join must both have at least one row".into()); }
    let (lk, rk) = (col(left, key)?, col(right, key)?);
    // Sort keys: (text or int, side, index)
    #[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
    enum K { S(String), I(i64) }
    let keys = |c: &ACol| -> Result<Vec<K>, String> {
        Ok(match &c.data {
            GCol::Str(v, _) => v.iter().map(|s| K::S(s.clone())).collect(),
            GCol::Int(v, _) => v.iter().map(|&i| K::I(i)).collect(),
            _ => return Err("Unsupported: join key of a float or logical column".into()),
        })
    };
    let (kl, kr) = (keys(lk)?, keys(rk)?);
    if std::mem::discriminant(&kl[0]) != std::mem::discriminant(&kr[0]) { return Err("Unsupported: join keys of different kinds".into()); }
    for (k, side) in [(&kl, "left"), (&kr, "right")] {
        let mut s = k.clone(); s.sort();
        if s.windows(2).any(|w| w[0] == w[1]) { return Err(format!("Unsupported: duplicate join keys in the {side} table")); }
    }
    let mut rmap: std::collections::BTreeMap<K, usize> = std::collections::BTreeMap::new();
    for (i, k) in kr.iter().enumerate() { rmap.insert(k.clone(), i); }
    let mut order: Vec<(K, usize)> = kl.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
    order.sort();
    let left_out: Vec<isize> = order.iter().map(|x| x.1 as isize).collect();
    let right_idx: Vec<Option<usize>> = order.iter().map(|x| rmap.get(&x.0).copied()).collect();
    let right_out: Vec<isize> = right_idx.iter().map(|r| r.map_or(-1, |i| i as isize)).collect();
    let right_mask: Vec<bool> = right_idx.iter().map(|r| r.is_none()).collect();
    let masked = right_mask.iter().any(|&m| m);
    // get_col_name_map
    let (ln, rn) = (names(left), names(right));
    let mut out_names: Vec<(String, Option<usize>, Option<usize>)> = Vec::new();
    for (i, n) in ln.iter().enumerate() {
        if n == key { out_names.push((n.clone(), Some(i), rn.iter().position(|x| x == key))); }
        else if rn.contains(n) { out_names.push((format!("{n}_1"), Some(i), None)); }
        else { out_names.push((n.clone(), Some(i), None)); }
    }
    for (j, n) in rn.iter().enumerate() {
        if n == key { continue; }
        if ln.contains(n) { out_names.push((format!("{n}_2"), None, Some(j))); } else { out_names.push((n.clone(), None, Some(j))); }
    }
    let mut seen = std::collections::HashMap::new();
    let mut repeated = vec![];
    for (n, _, _) in &out_names { *seen.entry(n.clone()).or_insert(0) += 1; }
    for (n, _, _) in &out_names { if seen[n] > 1 && !repeated.contains(n) { repeated.push(n.clone()); } }
    if !repeated.is_empty() {
        let r: Vec<String> = repeated.iter().map(|s| py_repr_string(s).unwrap_or_default()).collect();
        return Err(format!("TableMergeError: Merging column names resulted in duplicates: [{}].  Change uniq_col_name or table_names args to fix this.", r.join(", ")));
    }
    let mut out: ATable = Vec::new();
    for (n, li, ri) in out_names {
        match (li, ri) {
            (Some(i), Some(j)) => {
                let (a, b) = (&left[i].1, &right[j].1);
                let data = match (&a.data, &b.data) {
                    (GCol::Str(_, wa), GCol::Str(_, wb)) => { let GCol::Str(v, _) = take_g(&a.data, &left_out.iter().map(|&x| x as usize).collect::<Vec<_>>()) else { unreachable!() }; GCol::Str(v, (*wa).max(*wb)) }
                    (GCol::Int(_, da), GCol::Int(_, db)) => {
                        let GCol::Int(v, _) = take_g(&a.data, &left_out.iter().map(|&x| x as usize).collect::<Vec<_>>()) else { unreachable!() };
                        GCol::Int(v, if da == db { da } else if da.ends_with("i8") && db.ends_with("i8") { "int64" } else { return Err("Unsupported: mixed integer key dtypes".into()) })
                    }
                    _ => return Err("Unsupported: key column types".into()),
                };
                if a.unit.is_some() || b.unit.is_some() || a.description.is_some() || b.description.is_some() {
                    return Err("Unsupported: key column with unit or description".into());
                }
                let mask = if a.mask.is_some() || b.mask.is_some() { Some(vec![false; left_out.len()]) } else { None };
                out.push((n, ACol { data, mask, unit: None, description: None }));
            }
            (Some(i), None) => out.push((n, left[i].1.take(&left_out))),
            (None, Some(j)) => {
                let mut c = right[j].1.take(&right_out);
                if masked {
                    let mut m = c.mask.take().unwrap_or_else(|| vec![false; right_out.len()]);
                    for (k, &u) in right_mask.iter().enumerate() { if u { m[k] = true; } }
                    c.mask = Some(m);
                }
                out.push((n, c));
            }
            _ => unreachable!(),
        }
    }
    Ok(out)
}

/// packaging 26.3 `Version(s) >= Version('2.0.0')` (`InvalidVersion` as `Err(())`). The pattern's possessive and
/// atomic groups make a sequential parse exact.
pub fn version_ge_2(s: &str) -> Result<bool, Option<String>> {
    let b = s.as_bytes();
    // Fast path: only digits and dots.
    if s.chars().all(|c| c == '.' || c.is_ascii_digit()) {
        let parts: Vec<&str> = s.split('.').collect();
        if parts.iter().any(|p| p.is_empty()) { return Err(None); }
        if parts.iter().any(|p| p.len() > 4300) { return Err(Some("ValueError: int() digit limit".into())); }
        let rel: Vec<&str> = parts;
        return Ok(cmp_key(0, &rel, None, None, None, false) >= cmp_key(0, &["2", "0", "0"], None, None, None, false));
    }
    let n = b.len();
    let mut i = 0;
    let ws = |i: &mut usize| { while *i < n && s[*i..].chars().next().is_some_and(char::is_whitespace) { *i += s[*i..].chars().next().unwrap().len_utf8(); } };
    ws(&mut i);
    let lower = s.to_ascii_lowercase();
    let lb = lower.as_bytes();
    if i < n && lb[i] == b'v' { i += 1; }
    let digits = |i: usize| -> usize { let mut j = i; while j < n && b[j].is_ascii_digit() { j += 1; } j };
    // epoch
    let mut epoch: u128 = 0;
    let j = digits(i);
    if j > i && j < n && b[j] == b'!' {
        epoch = s[i..j].parse().map_err(|_| Some("Unsupported: huge epoch".to_string()))?;
        i = j + 1;
    }
    // release
    let j = digits(i);
    if j == i { return Err(None); }
    let mut rel: Vec<&str> = vec![&s[i..j]];
    i = j;
    while i + 1 < n && b[i] == b'.' && b[i + 1].is_ascii_digit() { let j = digits(i + 1); rel.push(&s[i + 1..j]); i = j; }
    let sep = |i: usize| i < n && matches!(b[i], b'.' | b'_' | b'-');
    let word = |i: usize, ws: &[&str]| -> Option<(usize, String)> {
        ws.iter().find(|w| lower[i..].starts_with(*w)).map(|w| (i + w.len(), w.to_string()))
    };
    let num = |i: usize| -> (usize, Option<&str>) { let j = digits(i); if j > i { (j, Some(&s[i..j])) } else { (i, None) } };
    // pre
    let mut pre: Option<(i32, String)> = None;
    {
        let mut k = i;
        if sep(k) { k += 1; }
        if let Some((k2, w)) = word(k, &["alpha", "a", "beta", "b", "preview", "pre", "c", "rc"]) {
            let mut k = k2;
            if sep(k) { k += 1; }
            let (k3, d) = num(k);
            let rank = match w.as_str() { "alpha" | "a" => 0, "beta" | "b" => 1, _ => 2 };
            pre = Some((rank, d.unwrap_or("0").to_string()));
            i = k3;
        }
    }
    // post
    let mut post: Option<String> = None;
    if i < n && b[i] == b'-' && digits(i + 1) > i + 1 {
        let j = digits(i + 1); post = Some(s[i + 1..j].to_string()); i = j;
    } else {
        let try_at = |k: usize| -> Option<(usize, String)> {
            let (k2, _) = word(k, &["post", "rev", "r"])?;
            let mut k = k2;
            if sep(k) { k += 1; }
            let (k3, d) = num(k);
            Some((k3, d.unwrap_or("0").to_string()))
        };
        let r = if sep(i) { try_at(i + 1).or_else(|| try_at(i)) } else { try_at(i) };
        if let Some((k, d)) = r { post = Some(d); i = k; }
    }
    // dev
    let mut dev: Option<String> = None;
    {
        let mut k = i;
        if sep(k) { k += 1; }
        if lower[k..].starts_with("dev") {
            let mut k = k + 3;
            if sep(k) { k += 1; }
            let (k3, d) = num(k);
            dev = Some(d.unwrap_or("0").to_string());
            i = k3;
        }
    }
    // local
    let mut local = false;
    if i < n && b[i] == b'+' {
        let alnum = |k: usize| k < n && (lb[k].is_ascii_lowercase() || lb[k].is_ascii_digit());
        let mut k = i + 1;
        if alnum(k) {
            while alnum(k) { k += 1; }
            while sep(k) && alnum(k + 1) { k += 1; while alnum(k) { k += 1; } }
            local = true;
            i = k;
        }
    }
    ws(&mut i);
    if i != n { return Err(None); }
    let all_ints = rel.iter().copied().chain(pre.as_ref().map(|p| p.1.as_str())).chain(post.as_deref()).chain(dev.as_deref());
    if all_ints.into_iter().any(|d| d.len() > 4300) { return Err(Some("ValueError: int() digit limit".into())); }
    if epoch > 0 { return Ok(true); }
    Ok(cmp_key(0, &rel, pre.as_ref().map(|p| (p.0, p.1.as_str())), post.as_deref(), dev.as_deref(), local)
        >= cmp_key(0, &["2", "0", "0"], None, None, None, false))
}

/// A non-negative decimal integer compared by value: (digit count, digits) after stripping leading zeros.
type Big = (usize, String);
fn big(d: &str) -> Big { let t = d.trim_start_matches('0'); let t = if t.is_empty() { "0" } else { t }; (t.len(), t.to_string()) }

/// `_cmpkey` without the local segment's contents: (epoch, trimmed release, suffix, has_local).
fn cmp_key(epoch: u128, rel: &[&str], pre: Option<(i32, &str)>, post: Option<&str>, dev: Option<&str>, local: bool)
    -> (u128, Vec<Big>, (i32, Big, i32, Big, i32, Big), bool) {
    let mut r: Vec<Big> = rel.iter().map(|x| big(x)).collect();
    while r.last().is_some_and(|x| x.1 == "0") { r.pop(); }
    let z = || big("0");
    let (pr, pn) = match (pre, post, dev) {
        (None, None, Some(_)) => (-1, z()),
        (None, _, _) => (3, z()),
        (Some((k, d)), _, _) => (k, big(d)),
    };
    let (qr, qn) = match post { None => (0, z()), Some(d) => (1, big(d)) };
    let (dr, dn) = match dev { None => (1, z()), Some(d) => (0, big(d)) };
    (epoch, r, (pr, pn, qr, qn, dr, dn), local)
}

/// One FITS HDU as `fits.open` exposes it: name (EXTNAME upper-cased, `PRIMARY` for the first) and header/raw.
struct Hdus { list: Vec<(String, Header, Vec<u8>)> }

impl Hdus {
    fn index(&self, name: &str) -> Option<usize> {
        let k = name.trim().to_uppercase();
        self.list.iter().position(|h| h.0 == k)
    }
    fn contains(&self, name: &str) -> bool { self.index(name).is_some() }
    fn table(&self, name: &str) -> Result<ATable, String> {
        let i = self.index(name).ok_or_else(|| format!("KeyError: \"Extension '{name}' not found.\""))?;
        let (_, h, raw) = &self.list[i];
        Ok(read_bintable(h, raw, name)?.into_iter().map(|(k, c)| (k, ACol::plain(c))).collect())
    }
    fn header(&self, name: &str) -> &Header { &self.list[self.index(name).unwrap()].1 }
}

/// Python `str(header_value)`.
fn py_str(v: &Value) -> Result<String, String> {
    Ok(match v {
        // astropy strips the trailing blanks of FITS string values
        Value::Str(s) => s.trim_end_matches(' ').to_string(),
        Value::Int(i) | Value::NpInt(i) => i.to_string(),
        Value::Float(f) | Value::NpFloat(f) => crate::npcompat::py_repr_f64(*f),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Undefined => return Err("Unsupported: undefined header value".into()),
    })
}

/// `read_DAP_file` result: the table, stdout, and the `warnings.warn` messages (UserWarning).
pub struct DapRead { pub table: ATable, pub stdout: String, pub warnings: Vec<String> }

/// `np.isclose(a, b, rtol, atol, equal_nan=True)` for float64.
fn isclose(x: f64, y: f64, rtol: f64, atol: f64) -> bool {
    (((x - y).abs() <= atol + rtol * y.abs()) && y.is_finite()) || x == y || (x.is_nan() && y.is_nan())
}

/// `normalize_line_identifiers(tab, suffix)`.
fn normalize_line_identifiers(tab: &mut ATable, suffix: &str) -> Result<(), String> {
    if names(tab).iter().any(|c| !c.is_ascii()) { return Err("Unsupported: non-ASCII column name".into()); }
    for c in names(tab) {
        // re.search('_(\d+(?:\.\d+)?)' + re.escape(suffix) + '$', col): leftmost '_' whose remainder matches.
        let Some(stem) = c.strip_suffix(suffix) else { continue };
        let mut found: Option<(usize, usize)> = None;
        for (p, ch) in stem.char_indices() {
            if ch != '_' { continue; }
            let rest = &stem[p + 1..];
            let ok = |t: &str| !t.is_empty() && t.chars().all(|x| x.is_ascii_digit());
            let m = match rest.split_once('.') { None => ok(rest), Some((a, bb)) => ok(a) && ok(bb) };
            if m { found = Some((p + 1, stem.len())); break; }
        }
        let Some((s0, s1)) = found else { continue };
        let old = &c[s0..s1];
        let v: f64 = old.parse().map_err(|_| "Unsupported: float()".to_string())?;
        let new = format!("{}{}{}", &c[..s0], crate::npcompat::py_format_f(v, 2), suffix);
        if new != c {
            if has(tab, &new) { return Err(format!("ValueError: Line wavelength-name collision: {c} -> {new}")); }
            rename(tab, &c, &new)?;
        }
    }
    Ok(())
}

/// The pinned `wide_by_key(long_tab, group_col, values, group_fmt='{}')`.
fn wide_by_key(long_tab: &ATable, group_col: &str, values: &[String]) -> Result<Option<ATable>, String> {
    if nrows(long_tab) == 0 { return Ok(None); }
    if !has(long_tab, "id") { return Err("KeyError: \"Input long table lacks the 'id' column\"".into()); }
    let idc = col(long_tab, "id")?;
    let (idv, idw) = match &idc.data { GCol::Str(v, w) => (v.clone(), *w), _ => return Err("Unsupported: non-text id".into()) };
    let mut ids = idv.clone(); ids.sort(); ids.dedup();
    let id_inverse: Vec<usize> = idv.iter().map(|s| ids.binary_search(s).unwrap()).collect();
    let g = col(long_tab, group_col)?;
    // np.unique of the group column: sorted, NaNs collapsed at the end; suffix and skip rules.
    enum G { F(f64), I(i64) }
    let float_groups = |v: Vec<f64>| -> (Vec<G>, Vec<usize>) {
        let mut u: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
        u.sort_by(|a, b| a.partial_cmp(b).unwrap());
        u.dedup_by(|a, b| a == b);
        let inv: Vec<usize> = v.iter().map(|x| if x.is_nan() { u.len() } else { u.iter().position(|y| y == x).unwrap() }).collect();
        let has_nan = v.iter().any(|x| x.is_nan());
        let mut gs: Vec<G> = u.into_iter().map(G::F).collect();
        if has_nan { gs.push(G::F(f64::NAN)); }
        (gs, inv)
    };
    let (groups, group_inverse): (Vec<G>, Vec<usize>) = match &g.data {
        GCol::F64(v, _) => float_groups(v.clone()),
        GCol::F32(v, _) => float_groups(v.iter().map(|&x| x as f64).collect()),
        GCol::Int(v, _) => {
            let mut u = v.clone(); u.sort(); u.dedup();
            let inv = v.iter().map(|x| u.binary_search(x).unwrap()).collect();
            (u.into_iter().map(G::I).collect(), inv)
        }
        _ => return Err("Unsupported: group column type".into()),
    };
    let mut result: ATable = vec![("id".into(), ACol::plain(GCol::Str(ids.clone(), idw)))];
    for (gi, grp) in groups.iter().enumerate() {
        let suffix = match grp {
            G::F(x) => {
                if group_col == "wl" && (!x.is_finite() || *x <= 0.0) { continue; }
                if group_col == "wl" { crate::npcompat::py_format_f(*x, 2) } else { crate::npcompat::py_repr_f64(*x) }
            }
            G::I(i) => {
                if group_col == "wl" && *i <= 0 { continue; }
                if group_col == "wl" { crate::npcompat::py_format_f(*i as f64, 2) } else { i.to_string() }
            }
        };
        let rows: Vec<usize> = group_inverse.iter().enumerate().filter(|x| *x.1 == gi).map(|x| x.0).collect();
        let indices: Vec<usize> = rows.iter().map(|&r| id_inverse[r]).collect();
        let mut s = indices.clone(); s.sort(); s.dedup();
        if s.len() != indices.len() { return Err(format!("ValueError: {group_col}={suffix}: duplicate fiber IDs in input")); }
        for c in values {
            let name = format!("{c}_{suffix}");
            if has(&result, &name) { return Err(format!("ValueError: {group_col}: output column collision: {name}")); }
            let src = col(long_tab, c)?;
            let n = ids.len();
            let mut mask = vec![true; n];
            let data = match &src.data {
                GCol::F64(v, d) => { let mut o = vec![f64::NAN; n]; for (k, &r) in rows.iter().enumerate() { o[indices[k]] = v[r]; } GCol::F64(o, d) }
                GCol::F32(v, d) => { let mut o = vec![f32::NAN; n]; for (k, &r) in rows.iter().enumerate() { o[indices[k]] = v[r]; } GCol::F32(o, d) }
                GCol::Int(v, d) => { let mut o = vec![0; n]; for (k, &r) in rows.iter().enumerate() { o[indices[k]] = v[r]; } GCol::Int(o, d) }
                GCol::Bool(v) => { let mut o = vec![false; n]; for (k, &r) in rows.iter().enumerate() { o[indices[k]] = v[r]; } GCol::Bool(o) }
                GCol::Str(v, w) => { let mut o = vec![String::new(); n]; for (k, &r) in rows.iter().enumerate() { o[indices[k]] = v[r].clone(); } GCol::Str(o, *w) }
            };
            for (k, &r) in rows.iter().enumerate() { mask[indices[k]] = src.mask.as_ref().is_some_and(|m| m[r]); }
            result.push((name, ACol { data, mask: Some(mask), unit: None, description: None }));
        }
    }
    Ok(if result.len() > 1 { Some(result) } else { None })
}

fn py_list_repr(v: &[String]) -> String {
    format!("[{}]", v.iter().map(|s| py_repr_string(s).unwrap_or_default()).collect::<Vec<_>>().join(", "))
}

/// `combine_band_global_metrics(tables, method)` on the B/R/I band tables (present ones, in insertion order).
fn combine_band_global_metrics(tables: &mut Vec<(String, ATable)>, method: &str) -> Result<(), String> {
    if tables.is_empty() { return Ok(()); }
    let ending = match method { "np" => "", "pm" => "_pm", "pek" => "_PEK", "best" => "_BEST", _ => return Err(format!("ValueError: Unknown emission-line method: {method}")) };
    let idx = |t: &Vec<(String, ATable)>, b: &str| t.iter().position(|x| x.0 == b).ok_or_else(|| format!("KeyError: '{b}'"));
    for metric in ["X_sq", "RMS"] {
        let target = format!("{metric}{ending}");
        let mut legacy = vec![metric.to_string()];
        if method == "np" { legacy.push(format!("{metric}_np")); }
        if method == "pek" { legacy.push(format!("{metric}_pek")); }
        let mut candidates = vec![target.clone()];
        candidates.extend(legacy.into_iter().filter(|n| *n != target));
        let ib = idx(tables, "B")?;
        let present: Vec<String> = candidates.iter().filter(|n| has(&tables[ib].1, n)).cloned().collect();
        if present.is_empty() { continue; }
        if present.len() != 1 { return Err(format!("ValueError: {method}: ambiguous global metric names {}", py_list_repr(&present))); }
        let source = present[0].clone();
        let reference = as_f64(col(&tables[ib].1, &source)?)?;
        for band in ["R", "I"] {
            let it = idx(tables, band)?;
            let available: Vec<String> = candidates.iter().filter(|n| has(&tables[it].1, n)).cloned().collect();
            if available.len() != 1 { return Err(format!("ValueError: {method}: inconsistent {metric} columns in {band}")); }
            let comparison = as_f64(col(&tables[it].1, &available[0])?)?;
            if comparison.len() != reference.len() { return Err("Unsupported: band tables of different lengths".into()); }
            if !reference.iter().zip(&comparison).all(|(&a, &b)| isclose(a, b, 1e-10, 1e-12)) {
                return Err(format!("ValueError: {method}: inconsistent global {metric} across bands"));
            }
            tables[it].1.retain(|c| c.0 != available[0]);
        }
        if source != target { rename(&mut tables[ib].1, &source, &target)?; }
    }
    Ok(())
}

/// The pinned `read_DAP_file(dap_file, verbose=False)`.
///
/// Replicated:
/// - the version gate (packaging 26.3), the compact/tagged product detection, the heliocentric keyword search and
///   its UserWarning, the HVCOR column (unit `km / s`, description);
/// - `read_wide_emission_band` (NCHUNKS chunks, identity checks, `normalize_line_identifiers`),
///   `combine_band_global_metrics`, the alias renames, the `wide_by_key` pivots (`np.unique`, masked_all), and
///   every `right_join` check;
/// - astropy's left join (sorted ids, masks) and the verbose listing.
/// Refused: products with `GAS_SPATIAL_SEED` (`Table.read` with units and masking is not replicated), duplicate
/// left ids, and the table-reader refusals (scaled or vector columns).
pub fn read_dap_file(path: &std::path::Path, verbose: bool) -> Result<DapRead, String> {
    let raw = read_hdus_raw(path).map_err(|e| match e {
        crate::pyfits::FitsError::Io(e) if e.kind() == std::io::ErrorKind::NotFound =>
            format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", path.display()),
        crate::pyfits::FitsError::Unsupported(m) => format!("Unsupported: {m}"),
        e => format!("OSError: {e:?}"),
    })?;
    let hdus = Hdus { list: raw.into_iter().enumerate().map(|(i, (h, r))| {
        let name = if i == 0 { "PRIMARY".to_string() } else {
            match h.get("EXTNAME") { Some(Value::Str(s)) => s.trim_end().to_uppercase(), _ => String::new() }
        };
        (name, h, r)
    }).collect() };
    let mut out = String::new();
    let mut warnings = vec![];
    let header = hdus.list[0].1.clone();
    let version_string = py_strip(&match header.get("DAP_VER") { Some(v) => py_str(v)?, None => "0.0.0".into() }).to_string();
    let is_v2 = match version_ge_2(&version_string) {
        Ok(b) => b,
        Err(None) => return Err(format!("ValueError: Invalid DAP_VER in primary header: {}", py_repr_string(&version_string)?)),
        Err(Some(e)) => return Err(e),
    };
    if verbose { out.push_str(&format!("# LVM-DAP version: {version_string} ({})\n", if is_v2 { "2.x" } else { "legacy" })); }
    let mut tab_pt = hdus.table("PT")?;
    let compact = matches!(header.get("OUTPROF"), Some(Value::Str(s)) if s.trim_end_matches(' ') == "compact");
    let product_version = header.get("PRODVER");
    let mut tagged = compact || matches!(product_version, Some(Value::Str(s)) if s.trim_end_matches(' ') == "2.0");
    if !tagged {
        if let Some(Value::Str(pv)) = product_version {
            let parts: Vec<&str> = pv.trim_end_matches(' ').split('.').collect();
            if parts.len() > 1 && parts.iter().all(|p| !p.is_empty() && p.is_ascii() && p.chars().all(|c| c.is_ascii_digit())) {
                let t: Vec<u128> = parts.iter().map(|p| p.parse().map_err(|_| "Unsupported: huge PRODVER part".to_string())).collect::<Result<_, _>>()?;
                tagged = t.as_slice() >= [2u128, 1, 3].as_slice();
            }
        }
    }
    let helio_v = ["WAVE HELIORV_SCI", "HELIORV_SCI", "HVCOR"].iter().find_map(|k| header.get(k));
    let helio = match helio_v {
        None => f64::NAN,
        Some(Value::Int(i)) | Some(Value::NpInt(i)) => *i as f64,
        Some(Value::Float(f)) | Some(Value::NpFloat(f)) => *f,
        Some(Value::Bool(b)) => *b as i64 as f64,
        Some(_) => return Err("Unsupported: non-numeric heliocentric keyword".into()),
    };
    if !helio.is_finite() { warnings.push(format!("{}: no finite heliocentric correction in primary header", path.display())); }
    if has(&tab_pt, "HVCOR") { return Err("ValueError: PT already contains HVCOR; refusing to overwrite it".into()); }
    let n_pt = nrows(&tab_pt);
    tab_pt.push(("HVCOR".into(), ACol { data: GCol::F64(vec![helio; n_pt], "float64"), mask: None, unit: Some("km / s".into()),
        description: Some("Add to uncorrected observed velocity to obtain heliocentric velocity".into()) }));
    let mut tab_rsp = hdus.table("RSP")?;
    let mut tab_coeffs = hdus.table("COEFFS")?;
    let mut tab_pe = if hdus.contains("PM_ELINES") { Some(hdus.table("PM_ELINES")?) } else { None };

    let emission_extension = |stem: &str| -> String {
        if !compact { return stem.to_string(); }
        let name = crate::recipe_ports::compact_extension_name(stem, 1, 1);
        if hdus.contains(&name) { name } else { format!("{stem}_C01") }
    };
    let read_wide_emission_band = |stem: &str, suffix: &str, component: i64| -> Result<ATable, String> {
        let ext_name = if tagged {
            let n = crate::recipe_ports::compact_extension_name(stem, 1, component);
            if hdus.contains(&n) { n } else { format!("{stem}_C{component:02}") }
        } else { emission_extension(stem) };
        if !hdus.contains(&ext_name) { return Err(format!("KeyError: 'Missing emission table extension {ext_name}'")); }
        let mut table = hdus.table(&ext_name)?;
        let nch = |h: &Header, d: i64| -> Result<i64, String> {
            match h.get("NCHUNKS") { None => Ok(d), Some(Value::Int(i)) | Some(Value::NpInt(i)) => Ok(*i),
                Some(Value::Float(f)) if f.is_finite() => Ok(f.trunc() as i64), Some(_) => Err("Unsupported: NCHUNKS type".into()) }
        };
        let n_chunks = nch(hdus.header(&ext_name), 1)?;
        if n_chunks < 1 { return Err(format!("ValueError: {ext_name}: invalid NCHUNKS={n_chunks}")); }
        let identity = ["id", "id_fib", "fiberid", "ID"];
        for part in 2..=n_chunks {
            let chunk_name = if tagged && ext_name == crate::recipe_ports::compact_extension_name(stem, 1, component) {
                crate::recipe_ports::compact_extension_name(stem, part, component)
            } else { format!("{ext_name}{part}") };
            if !hdus.contains(&chunk_name) { return Err(format!("KeyError: '{ext_name}: missing chunk {chunk_name}'")); }
            let chunk = hdus.table(&chunk_name)?;
            if nch(hdus.header(&chunk_name), n_chunks)? != n_chunks { return Err(format!("ValueError: {chunk_name}: inconsistent NCHUNKS")); }
            for key in identity {
                if has(&table, key) != has(&chunk, key) { return Err(format!("ValueError: {chunk_name}: inconsistent identity column {key}")); }
                if has(&table, key) {
                    let (a, b) = (col(&table, key)?, col(&chunk, key)?);
                    let eq = match (&a.data, &b.data) {
                        (GCol::Str(..), GCol::Str(..)) => text_values(a)? == text_values(b)?,
                        (GCol::Int(x, _), GCol::Int(y, _)) => x == y,
                        _ => return Err("Unsupported: identity column type".into()),
                    };
                    if !eq { return Err(format!("ValueError: {chunk_name}: fiber order differs for {key}")); }
                }
            }
            for (cname, c) in chunk {
                if identity.contains(&cname.as_str()) { continue; }
                if has(&table, &cname) { return Err(format!("ValueError: {chunk_name}: duplicated column {cname}")); }
                if c.len() != nrows(&table) { return Err("Unsupported: chunk length differs".into()); }
                table.push((cname, c));
            }
        }
        if !tagged { normalize_line_identifiers(&mut table, suffix)?; }
        Ok(table)
    };

    let mut tagged_bands: Vec<(String, ATable)> = vec![];
    let mut np_bands: Vec<(String, ATable)> = vec![];
    if tagged {
        for (name, _, _) in &hdus.list {
            // ((?:NP|PM|PEK|BEST)_ELINES_[BRI])(?:_1)?_C(\d{2})
            let mut m = None;
            for meth in ["NP", "PM", "PEK", "BEST"] {
                for band in ["B", "R", "I"] {
                    let stem = format!("{meth}_ELINES_{band}");
                    for mid in ["_1", ""] {
                        let pre = format!("{stem}{mid}_C");
                        if let Some(d) = name.strip_prefix(&pre) {
                            if d.len() == 2 && d.chars().all(|c| c.is_ascii_digit()) { m = Some((stem.clone(), d.parse::<i64>().unwrap())); }
                        }
                    }
                }
            }
            if let Some((stem, comp)) = m {
                let t = read_wide_emission_band(&stem, "", comp)?;
                match tagged_bands.iter_mut().find(|x| x.0 == *name) { Some(x) => x.1 = t, None => tagged_bands.push((name.clone(), t)) }
            }
        }
    } else {
        for band in ["B", "R", "I"] { np_bands.push((band.into(), read_wide_emission_band(&format!("NP_ELINES_{band}"), "", 1)?)); }
    }
    if tab_pe.is_none() && !is_v2 { return Err("KeyError: 'Legacy DAP product missing required PM_ELINES'".into()); }
    let mut tab_kel = if hdus.contains("PM_KEL") { Some(hdus.table("PM_KEL")?) } else { None };
    let tab_sigma = if hdus.contains("ELINES_SIGMA_CHI") { Some(hdus.table("ELINES_SIGMA_CHI")?) } else { None };
    if hdus.contains("GAS_SPATIAL_SEED") { return Err("Unsupported: GAS_SPATIAL_SEED (Table.read with units and masks)".into()); }
    let mut pm_bands: Vec<(String, ATable)> = vec![];
    if is_v2 && !tagged {
        for band in ["B", "R", "I"] {
            let ext = format!("PM_ELINES_{band}");
            if !hdus.contains(&ext) { return Err(format!("KeyError: 'DAP_VER={version_string}: missing required extension {ext}'")); }
            pm_bands.push((band.into(), read_wide_emission_band(&ext, "_pm", 1)?));
        }
    }
    let mut best_bands: Vec<(String, ATable)> = vec![];
    let mut pek_bands: Vec<(String, ATable)> = vec![];
    for (bands, kind, suf) in [(&mut best_bands, "BEST", "_best"), (&mut pek_bands, "PEK", "_pek")] {
        for band in ["B", "R", "I"] {
            let ext = format!("{kind}_ELINES_{band}");
            if !tagged && hdus.contains(&emission_extension(&ext)) { bands.push((band.into(), read_wide_emission_band(&ext, suf, 1)?)); }
        }
    }
    if !tagged { combine_band_global_metrics(&mut np_bands, "np")?; }
    combine_band_global_metrics(&mut pm_bands, "pm")?;
    if pek_bands.len() == 3 { combine_band_global_metrics(&mut pek_bands, "pek")?; }
    if !best_bands.is_empty() {
        if best_bands.len() != 3 { return Err("KeyError: 'Incomplete BEST_ELINES_B/R/I extensions'".into()); }
        combine_band_global_metrics(&mut best_bands, "best")?;
    }
    let renamed = |t: &mut ATable, m: &[(&str, String)]| -> Result<(), String> {
        for (a, b) in m { if has(t, a) && !has(t, b) { rename(t, a, b)?; } }
        Ok(())
    };
    let rsp_map: Vec<(&str, String)> = [("Av", "Av_st"), ("e_Av", "e_Av_st"), ("z", "z_st"), ("e_z", "e_z_st"), ("disp", "disp_st"), ("e_disp", "e_disp_st"),
        ("flux", "flux_st"), ("redshift", "redshift_st"), ("med_flux", "med_flux_st"), ("e_med_flux", "e_med_flux_st"), ("sys_vel", "vel_st")]
        .iter().map(|(a, b)| (*a, b.to_string())).collect();
    renamed(&mut tab_rsp, &rsp_map)?;
    let pe_columns = ["flux", "e_flux", "disp", "e_disp", "vel", "e_vel"];
    if let Some(t) = tab_pe.as_mut() { renamed(t, &pe_columns.iter().map(|c| (*c, format!("{c}_pe"))).collect::<Vec<_>>())?; }
    let pe_values: Vec<String> = pe_columns.iter().map(|c| format!("{c}_pe")).collect();
    let pek_values: Vec<String> = pe_columns.iter().map(|c| format!("{c}_pek")).collect();
    if let Some(t) = tab_kel.as_mut() { renamed(t, &pe_columns.iter().map(|c| (*c, format!("{c}_pek"))).collect::<Vec<_>>())?; }
    let coeff_map: Vec<(&str, String)> = [("rsp", "id_rsp"), ("TEFF", "Teff_rsp"), ("LOGG", "Log_g_rsp"), ("META", "Fe_rsp"), ("ALPHAM", "alpha_rsp"),
        ("COEFF", "W_rsp"), ("Min.Coeff", "min_W_rsp"), ("log(M/L)", "log_ML_rsp"), ("AV", "Av_rsp"), ("N.Coeff", "n_W_rsp"), ("Err.Coeff", "e_W_rsp")]
        .iter().map(|(a, b)| (*a, b.to_string())).collect();
    renamed(&mut tab_coeffs, &coeff_map)?;
    let coeff_values: Vec<String> = ["Teff_rsp", "Log_g_rsp", "Fe_rsp", "alpha_rsp", "W_rsp", "min_W_rsp", "log_ML_rsp", "Av_rsp", "n_W_rsp", "e_W_rsp"]
        .iter().map(|s| s.to_string()).collect();

    let right_join = |left: &ATable, right: &ATable, ext: &str| -> Result<ATable, String> {
        if !has(right, "id") { return Err(format!("KeyError: \"{ext}: missing 'id' column\"")); }
        let right: ATable = right.iter().filter(|(c, _)| c == "id" || !["id_fib", "fiberid", "ID"].contains(&c.as_str()) || !has(left, c)).cloned().collect();
        let mut tv = text_values(col(&right, "id")?)?; tv.sort(); tv.dedup();
        if tv.len() != nrows(&right) { return Err(format!("ValueError: {ext}: duplicate fiber IDs in input")); }
        let mut dups: Vec<String> = right.iter().map(|c| c.0.clone()).filter(|c| c != "id" && has(left, c)).collect();
        if !dups.is_empty() {
            dups.sort(); dups.dedup(); dups.truncate(10);
            return Err(format!("ValueError: {ext}: conflicting columns: {}", py_list_repr(&dups)));
        }
        join_left(left, &right, "id")
    };
    let mut tab_dap = tab_pt.clone();
    tab_dap = right_join(&tab_dap, &tab_rsp, "RSP")?;
    if tagged {
        for (name, table) in &tagged_bands {
            let repeated: Vec<String> = names(table).into_iter().filter(|c| {
                has(&tab_dap, c) && (c.starts_with("X_sq_") || c.starts_with("RMS_")) && (["X_sq_C", "RMS_C", "X_sq_c", "RMS_c"].iter().any(|p| c.starts_with(p))
                    || { let p: Vec<&str> = c.split('_').collect(); ["np", "pm", "pek", "best"].contains(&p[p.len() - 2].to_lowercase().as_str()) })
            }).collect();
            let t: ATable = table.iter().filter(|c| !repeated.contains(&c.0)).cloned().collect();
            if nrows(&t) > 0 { tab_dap = right_join(&tab_dap, &t, name)?; }
        }
    } else {
        for (band, t) in &np_bands { tab_dap = right_join(&tab_dap, t, &format!("NP_ELINES_{band}"))?; }
    }
    let mut tab_pe_ord = None;
    if let Some(pe) = &tab_pe {
        let keep: Vec<bool> = text_values(col(pe, "model")?)?.iter().map(|s| s == "eline").collect();
        tab_pe_ord = wide_by_key(&filter_rows(pe, &keep), "wl", &pe_values)?;
    }
    if let Some(t) = &tab_pe_ord { tab_dap = right_join(&tab_dap, t, "PM_ELINES (pivot)")?; }
    for (band, t) in &pm_bands { tab_dap = right_join(&tab_dap, t, &format!("PM_ELINES_{band}"))?; }
    for (band, t) in &pek_bands { tab_dap = right_join(&tab_dap, t, &format!("PEK_ELINES_{band}"))?; }
    for (band, t) in &best_bands { tab_dap = right_join(&tab_dap, t, &format!("BEST_ELINES_{band}"))?; }
    let mut tab_kel_ord = None;
    if let Some(kel) = &tab_kel {
        let keep: Vec<bool> = text_values(col(kel, "model")?)?.iter().map(|s| s == "eline").collect();
        tab_kel_ord = wide_by_key(&filter_rows(kel, &keep), "wl", &pek_values)?;
        if let Some(t) = &tab_kel_ord { tab_dap = right_join(&tab_dap, t, "PM_KEL (pivot)")?; }
    }
    let tab_c_ord = wide_by_key(&tab_coeffs, "id_rsp", &coeff_values)?;
    if let Some(t) = &tab_c_ord { tab_dap = right_join(&tab_dap, t, "COEFFS (pivot)")?; }
    if let Some(t) = &tab_sigma { tab_dap = right_join(&tab_dap, t, "ELINES_SIGMA_CHI")?; }
    if verbose {
        out.push_str(&format!("# PT fibers: {}\n", nrows(&tab_pt)));
        out.push_str(&format!("# Combined table: {} rows, {} columns\n", nrows(&tab_dap), tab_dap.len()));
        let mut listing: Vec<(String, Option<&ATable>)> = vec![("PT".into(), Some(&tab_pt)), ("RSP".into(), Some(&tab_rsp))];
        for (n, t) in &tagged_bands { listing.push((n.clone(), Some(t))); }
        if !tagged { for (b, t) in &np_bands { listing.push((format!("NP_ELINES_{b}"), Some(t))); } }
        listing.push(("PM_ELINES (pivot)".into(), tab_pe_ord.as_ref()));
        listing.push(("PM_KEL (pivot)".into(), tab_kel_ord.as_ref()));
        listing.push(("COEFFS (pivot)".into(), tab_c_ord.as_ref()));
        listing.push(("ELINES_SIGMA_CHI".into(), tab_sigma.as_ref()));
        for (name, t) in listing {
            if let Some(t) = t { out.push_str(&format!("\n---- {name}: {} columns ----\n{}\n", t.len(), names(t).join("\n"))); }
        }
        if !pm_bands.is_empty() {
            for (b, t) in &pm_bands { out.push_str(&format!("\n---- PM_ELINES_{b}: {} columns ----\n{}\n", t.len(), names(t).join("\n"))); }
            for (b, t) in &pek_bands { out.push_str(&format!("\n---- PEK_ELINES_{b}: {} columns ----\n{}\n", t.len(), names(t).join("\n"))); }
        }
    }
    Ok(DapRead { table: tab_dap, stdout: out, warnings })
}
