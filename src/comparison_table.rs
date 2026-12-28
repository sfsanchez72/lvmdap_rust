//! `lvmdap.analysis.plotting.build_comparison_table(tablea, tableb, labela, labelb, columns, delta_prefix)` on
//! pandas 3.1 DataFrames with a unique index and int64/float64 columns.
//!
//! Replicated, in order:
//! 1. `filter(items=columns)`: `Index(columns).intersection(labels)`, so the order of `columns`, without
//!    repeats or absent names.
//! 2. `add_suffix(f' {label}')`, then `pd.merge(..., left_index=True, right_index=True, how='inner')`: rows of
//!    `a` whose key is in `b`, in `a`'s order; the columns of a, then those of b. Names present on both sides
//!    (labela == labelb) get the merge suffixes `_x` / `_y`.
//! 3. `filter(like=label)` (substring test, so the columns of the other table match too when one label contains
//!    the other), renamed with `str.replace(f' {label}', '')`.
//! 4. Subtraction with column alignment: identical column lists keep their order; otherwise the sorted union, with
//!    all-NaN float columns where one side lacks the name (an empty side keeps the other's order, as
//!    `Index.union` does). int64 - int64 stays int64 (wrapping); any float makes
//!    float64.
//! 5. `add_prefix(delta_prefix)` and `concat(axis='columns')`.
//! Refused (Unsupported): duplicated index keys, and duplicated column names in an alignment that would have to
//! reindex (pandas raises there).

/// A column.
#[derive(Clone, Debug, PartialEq)]
pub enum Col { F64(Vec<f64>), I64(Vec<i64>) }

/// A DataFrame: index keys and named columns, in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame { pub index: Vec<String>, pub columns: Vec<(String, Col)> }

fn take(c: &Col, rows: &[usize]) -> Col {
    match c { Col::F64(v) => Col::F64(rows.iter().map(|&i| v[i]).collect()), Col::I64(v) => Col::I64(rows.iter().map(|&i| v[i]).collect()) }
}

fn unique(keys: &[String]) -> bool {
    let mut s: Vec<&String> = keys.iter().collect();
    s.sort();
    s.windows(2).all(|w| w[0] != w[1])
}

fn filter_items(f: &Frame, items: &[&str]) -> Frame {
    let mut seen: Vec<&str> = Vec::new();
    let mut cols = Vec::new();
    for &it in items {
        if seen.contains(&it) { continue; }
        if let Some((n, c)) = f.columns.iter().find(|(n, _)| n == it) { cols.push((n.clone(), c.clone())); seen.push(it); }
    }
    Frame { index: f.index.clone(), columns: cols }
}

fn sub(a: &Col, b: &Col) -> Col {
    match (a, b) {
        (Col::I64(x), Col::I64(y)) => Col::I64(x.iter().zip(y).map(|(p, q)| p.wrapping_sub(*q)).collect()),
        _ => {
            let f = |c: &Col| -> Vec<f64> { match c { Col::F64(v) => v.clone(), Col::I64(v) => v.iter().map(|&x| x as f64).collect() } };
            Col::F64(f(a).iter().zip(f(b)).map(|(p, q)| p - q).collect())
        }
    }
}

/// `build_comparison_table(...)`.
pub fn build_comparison_table(a: &Frame, b: &Frame, labela: &str, labelb: &str, columns: &[&str], delta_prefix: &str) -> Result<Frame, String> {
    if !unique(&a.index) || !unique(&b.index) { return Err("Unsupported: duplicated index keys".into()); }
    let fa = filter_items(a, columns);
    let fb = filter_items(b, columns);
    let mut ca: Vec<(String, Col)> = fa.columns.iter().map(|(n, c)| (format!("{n} {labela}"), c.clone())).collect();
    let mut cb: Vec<(String, Col)> = fb.columns.iter().map(|(n, c)| (format!("{n} {labelb}"), c.clone())).collect();
    let overlap: Vec<String> = ca.iter().filter(|(n, _)| cb.iter().any(|(m, _)| m == n)).map(|(n, _)| n.clone()).collect();
    for (n, _) in ca.iter_mut() { if overlap.contains(n) { n.push_str("_x"); } }
    for (n, _) in cb.iter_mut() { if overlap.contains(n) { n.push_str("_y"); } }
    // inner join on the index, left order
    let (mut ra, mut rb, mut index) = (Vec::new(), Vec::new(), Vec::new());
    for (i, k) in a.index.iter().enumerate() {
        if let Some(j) = b.index.iter().position(|x| x == k) { ra.push(i); rb.push(j); index.push(k.clone()); }
    }
    let mut comp: Vec<(String, Col)> = ca.iter().map(|(n, c)| (n.clone(), take(c, &ra))).collect();
    comp.extend(cb.iter().map(|(n, c)| (n.clone(), take(c, &rb))));
    let side = |label: &str| -> Vec<(String, Col)> {
        comp.iter().filter(|(n, _)| n.contains(label)).map(|(n, c)| (n.replace(&format!(" {label}"), ""), c.clone())).collect()
    };
    let (l, r) = (side(labela), side(labelb));
    let ln: Vec<&String> = l.iter().map(|e| &e.0).collect();
    let rn: Vec<&String> = r.iter().map(|e| &e.0).collect();
    let nrow = index.len();
    let mut resid: Vec<(String, Col)> = Vec::new();
    if ln == rn {
        for ((n, x), (_, y)) in l.iter().zip(&r) { resid.push((n.clone(), sub(x, y))); }
    } else {
        if !unique(&ln.iter().map(|s| s.to_string()).collect::<Vec<_>>()) || !unique(&rn.iter().map(|s| s.to_string()).collect::<Vec<_>>()) {
            return Err("Unsupported: duplicated column names in a reindexing alignment".into());
        }
        // Index.union: an empty side returns the other unchanged; otherwise the sorted union
        let names: Vec<String> = if ln.is_empty() { rn.iter().map(|s| s.to_string()).collect() }
            else if rn.is_empty() { ln.iter().map(|s| s.to_string()).collect() }
            else { let mut v: Vec<String> = ln.iter().chain(rn.iter()).map(|s| s.to_string()).collect(); v.sort(); v.dedup(); v };
        for n in names {
            let x = l.iter().find(|e| e.0 == n).map(|e| &e.1);
            let y = r.iter().find(|e| e.0 == n).map(|e| &e.1);
            let c = match (x, y) { (Some(x), Some(y)) => sub(x, y), _ => Col::F64(vec![f64::NAN; nrow]) };
            resid.push((n, c));
        }
    }
    comp.extend(resid.into_iter().map(|(n, c)| (format!("{delta_prefix}{n}"), c)));
    Ok(Frame { index, columns: comp })
}
