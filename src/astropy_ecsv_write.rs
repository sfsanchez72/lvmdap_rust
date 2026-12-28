//! astropy 7.2 `Table.write(path, format='ecsv', delimiter=',', overwrite=True)` for tables of 1-D float64, int64,
//! bool and str columns, with no units, formats, descriptions, column meta or table meta.
//!
//! - Header (`EcsvHeader.write` + `meta.get_yaml_from_header`): `# %ECSV 1.0`, `# ---`, then the PyYAML dump
//!   (`default_flow_style=None`, width 130, `TableDumper`). Top-level keys are sorted (`datatype`, `delimiter`,
//!   `schema`). `datatype` is an indentless block sequence of flow mappings `{name: N, datatype: T}` in
//!   ColumnDict order. Scalars use the emitter's plain / single-quoted choice (`pyyaml_dump`), and `delimiter: ','`
//!   is single quoted.
//! - The names line and the data rows go through `DefaultSplitter.join`:
//!   - each value is stripped of spaces and tabs;
//!   - csv QUOTE_MINIMAL with '"' quotes a field holding the delimiter, '"', '\r' or '\n', with quotes doubled;
//!   - a row whose only field is empty is written `""`.
//! - Values are `str()` of the NumPy scalars: float64 shortest repr (`nan`, `inf`), `True`/`False`, decimal ints.
//! Refused (Unsupported): other delimiters, names needing `ECSVHeaderSplitterQuoteAll` (a first name matching
//! `\s*#`, or names with surrounding whitespace), non-ASCII text, YAML scalars that need double quotes or folding,
//! and ragged columns.

/// One column.
#[derive(Clone, Debug)]
pub enum EcsvCol { F64(Vec<f64>), I64(Vec<i64>), Bool(Vec<bool>), Str(Vec<String>), F32(Vec<f32>) }

impl EcsvCol {
    fn len(&self) -> usize { match self { EcsvCol::F64(v) => v.len(), EcsvCol::I64(v) => v.len(), EcsvCol::Bool(v) => v.len(), EcsvCol::Str(v) => v.len(), EcsvCol::F32(v) => v.len() } }
    fn datatype(&self) -> &'static str { match self { EcsvCol::F64(_) => "float64", EcsvCol::I64(_) => "int64", EcsvCol::Bool(_) => "bool", EcsvCol::Str(_) => "string", EcsvCol::F32(_) => "float32" } }
    fn str_val(&self, i: usize) -> String {
        match self {
            EcsvCol::F64(v) => crate::npcompat::py_repr_f64(v[i]),
            // str(np.float32): the shortest float32 repr
            EcsvCol::F32(v) => crate::readers::np_str_f32(v[i]),
            EcsvCol::I64(v) => v[i].to_string(),
            EcsvCol::Bool(v) => if v[i] { "True".into() } else { "False".into() },
            EcsvCol::Str(v) => v[i].clone(),
        }
    }
}

/// `DefaultSplitter.join(vals)` with delimiter ','.
fn join(vals: &[String]) -> String {
    let fields: Vec<String> = vals.iter().map(|v| {
        let v = v.trim_matches(|c| c == ' ' || c == '\t');
        if v.contains([',', '"', '\r', '\n']) { format!("\"{}\"", v.replace('"', "\"\"")) } else { v.to_string() }
    }).collect();
    if fields.len() == 1 && fields[0].is_empty() { return "\"\"".into(); }
    fields.join(",")
}

/// The ECSV text of the table (`cols` in order).
pub fn ecsv_text(cols: &[(String, EcsvCol)]) -> Result<String, String> {
    let n = cols.first().map_or(0, |c| c.1.len());
    if cols.iter().any(|c| c.1.len() != n) { return Err("Unsupported: ragged columns".into()); }
    for (name, c) in cols {
        if !name.is_ascii() { return Err("Unsupported: non-ASCII column name".into()); }
        if let EcsvCol::Str(v) = c { if v.iter().any(|s| !s.is_ascii()) { return Err("Unsupported: non-ASCII string value".into()); } }
    }
    let names: Vec<String> = cols.iter().map(|c| c.0.clone()).collect();
    let first_comment = names.first().is_some_and(|s| s.trim_start_matches(|c: char| crate::py_textio::py_isspace(c)).starts_with('#'));
    if first_comment || names.iter().any(|s| s.trim() != s) {
        return Err("Unsupported: ECSV names written with ECSVHeaderSplitterQuoteAll".into());
    }
    let mut out = String::from("# %ECSV 1.0\n# ---\n# datatype:\n");
    for (name, c) in cols {
        let nm = crate::pyyaml_dump::single_line_str_scalar(name, true, false, 100)?;
        out.push_str(&format!("# - {{name: {nm}, datatype: {}}}\n", c.datatype()));
    }
    out.push_str("# delimiter: ','\n# schema: astropy-2.0\n");
    out.push_str(&join(&names));
    out.push('\n');
    for i in 0..n {
        let row: Vec<String> = cols.iter().map(|c| c.1.str_val(i)).collect();
        out.push_str(&join(&row));
        out.push('\n');
    }
    Ok(out)
}

/// `Table.write(path, overwrite=True, delimiter=',')` for a `.ecsv` path.
pub fn write_ecsv(path: &std::path::Path, cols: &[(String, EcsvCol)]) -> Result<(), String> {
    let text = ecsv_text(cols)?;
    std::fs::write(path, text).map_err(|e| format!("OSError: {e}"))
}

/// `DefaultSplitter.join(vals)` for `delimiter` ' ' or ',' (astropy `CsvWriter`: with a space delimiter an empty
/// field is written `""`; csv QUOTE_MINIMAL quotes fields holding the delimiter, '"', '\r' or '\n').
fn join_with(vals: &[String], delimiter: char) -> String {
    let fields: Vec<String> = vals.iter().map(|v| {
        let v = v.trim_matches(|c| c == ' ' || c == '\t');
        if delimiter == ' ' && v.is_empty() { return "\"\"".to_string(); }
        if v.contains([delimiter, '"', '\r', '\n']) { format!("\"{}\"", v.replace('"', "\"\"")) } else { v.to_string() }
    }).collect();
    if fields.len() == 1 && fields[0].is_empty() { return "\"\"".into(); }
    fields.join(&delimiter.to_string())
}

/// astropy 7.2 `Table.write(path, format='ascii.ecsv')` with `delimiter` ' ' (the default) or ',', and a table
/// `meta` of str values (an OrderedDict, written as `meta: !!omap`). The header is
/// `yaml.dump(header, default_flow_style=None, Dumper=TableDumper, width=130)`: top-level keys sorted (`datatype`,
/// `delimiter` only when not ' ', `meta` only when non-empty, `schema`), column dicts and meta pairs as flow mappings
/// of plain-style scalars, each line prefixed with `# `. Same refusals as `ecsv_text`.
pub fn ecsv_text_meta(cols: &[(String, EcsvCol)], delimiter: char, meta: &[(String, String)]) -> Result<String, String> {
    ecsv_text_meta_described(cols, delimiter, meta, &[])
}

/// `ecsv_text_meta` with column descriptions: a column with `info.description` gets `{name, datatype,
/// description}` (astropy's attribute order). `descriptions` may be shorter than `cols` (missing = none).
pub fn ecsv_text_meta_described(cols: &[(String, EcsvCol)], delimiter: char, meta: &[(String, String)],
                                descriptions: &[Option<String>]) -> Result<String, String> {
    use crate::pyyaml_dump::YNode;
    if delimiter != ' ' && delimiter != ',' { return Err("Unsupported: ECSV delimiter other than ' ' or ','".into()); }
    let n = cols.first().map_or(0, |c| c.1.len());
    if cols.iter().any(|c| c.1.len() != n) { return Err("Unsupported: ragged columns".into()); }
    for (name, c) in cols {
        if !name.is_ascii() { return Err("Unsupported: non-ASCII column name".into()); }
        if let EcsvCol::Str(v) = c { if v.iter().any(|s| !s.is_ascii()) { return Err("Unsupported: non-ASCII string value".into()); } }
    }
    if meta.iter().any(|(k, v)| !k.is_ascii() || !v.is_ascii()) { return Err("Unsupported: non-ASCII table meta".into()); }
    let names: Vec<String> = cols.iter().map(|c| c.0.clone()).collect();
    let first_comment = names.first().is_some_and(|s| s.trim_start_matches(|c: char| crate::py_textio::py_isspace(c)).starts_with('#'));
    if first_comment || names.iter().any(|s| s.trim() != s) {
        return Err("Unsupported: ECSV names written with ECSVHeaderSplitterQuoteAll".into());
    }
    let s = |x: &str| YNode::Str(x.to_string());
    if descriptions.iter().flatten().any(|d| !d.is_ascii()) { return Err("Unsupported: non-ASCII column description".into()); }
    let datatype = YNode::Seq { flow: false, tag: None, items: cols.iter().enumerate().map(|(i, (name, c))| {
        let mut items = vec![(s("name"), s(name)), (s("datatype"), s(c.datatype()))];
        if let Some(Some(d)) = descriptions.get(i) { items.push((s("description"), s(d))); }
        YNode::Map { flow: true, items }
    }).collect() };
    let mut top = vec![(s("datatype"), datatype)];
    if delimiter != ' ' { top.push((s("delimiter"), s(&delimiter.to_string()))); }
    if !meta.is_empty() {
        top.push((s("meta"), YNode::Seq { flow: false, tag: Some("tag:yaml.org,2002:omap".into()), items: meta.iter()
            .map(|(k, v)| YNode::Map { flow: true, items: vec![(s(k), s(v))] }).collect() }));
    }
    top.push((s("schema"), s("astropy-2.0")));
    render_ecsv(&names, top, delimiter, n, |i, j| cols[j].1.str_val(i))
}

fn render_ecsv(
    names: &[String], top: Vec<(crate::pyyaml_dump::YNode, crate::pyyaml_dump::YNode)>,
    delimiter: char, n: usize, cell: impl Fn(usize, usize) -> String,
) -> Result<String, String> {
    use crate::pyyaml_dump::YNode;
    let yaml = crate::pyyaml_dump::dump_nodes(&YNode::Map { flow: false, items: top }, 130)?;
    let mut out = String::from("# %ECSV 1.0\n# ---\n");
    for line in yaml.lines() { out.push_str("# "); out.push_str(line); out.push('\n'); }
    out.push_str(&join_with(&names, delimiter));
    out.push('\n');
    for i in 0..n {
        let row: Vec<String> = (0..names.len()).map(|j| cell(i, j)).collect();
        out.push_str(&join_with(&row, delimiter));
        out.push('\n');
    }
    Ok(out)
}

/// Render the ordered native DAP table with Astropy's default space delimiter.
pub fn ecsv_atable_text(cols: &crate::read_dap::ATable) -> Result<String, String> {
    use crate::pt_tables::GCol;
    use crate::pyyaml_dump::YNode;
    let n = cols.first().map_or(0, |(_, c)| c.len());
    if cols.iter().any(|(_, c)| c.len() != n || c.mask.as_ref().is_some_and(|mask| mask.len() != n)) {
        return Err("Ragged ECSV table or mask".into());
    }
    let names: Vec<_> = cols.iter().map(|(name, _)| name.clone()).collect();
    if names.first().is_some_and(|s| s.starts_with('#'))
        || names.iter().any(|s| !s.is_ascii() || s.trim() != s)
    {
        return Err("Unsupported ECSV column name".into());
    }
    let s = |x: &str| YNode::Str(x.to_string());
    let descriptors = cols.iter().map(|(name, c)| {
        let datatype = match &c.data {
            GCol::Bool(_) => "bool",
            GCol::Str(_, _) => "string",
            GCol::F32(_, _) => "float32",
            GCol::F64(_, _) => "float64",
            GCol::Int(_, ty) => match ty.trim_start_matches(['<', '>', '=', '|']) {
                "i1" | "int8" => "int8",
                "u1" | "uint8" => "uint8",
                "i2" | "int16" => "int16",
                "i4" | "int32" => "int32",
                "i8" | "int64" => "int64",
                _ => return Err(format!("Unsupported ECSV integer dtype {ty}")),
            },
        };
        let mut items = vec![(s("name"), s(name))];
        if let Some(unit) = &c.unit { items.push((s("unit"), s(unit))); }
        items.push((s("datatype"), s(datatype)));
        if let Some(description) = &c.description { items.push((s("description"), s(description))); }
        Ok(YNode::Map { flow: true, items })
    }).collect::<Result<_, String>>()?;
    let top = vec![
        (s("datatype"), YNode::Seq { flow: false, tag: None, items: descriptors }),
        (s("schema"), s("astropy-2.0")),
    ];
    render_ecsv(&names, top, ' ', n, |i, j| {
        let c = &cols[j].1;
        if c.mask.as_ref().is_some_and(|mask| mask[i]) { String::new() } else { c.data.elem_str(i) }
    })
}
