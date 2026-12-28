//! `lvmdap/output_precision.py` table casting (`cast_output_table`, `write_dap_tables`) on HDUs as stored in a
//! FITS file (header, raw data). The scalar helpers live in `recipe_ports`.
use crate::production_products::{rebuild_table, table_columns, TCol};
use crate::pyfits::{Header, Value};
use crate::recipe_ports::keep_double;

/// `cast_output_table(hdu, precision)`: for 32-bit output, every binary-table column whose TFORM fully matches
/// `\d*D` and whose name is not `keep_double` becomes `\d*E` (values cast to float32) and the table is rebuilt
/// with `BinTableHDU.from_columns(columns, header=copy)`. Without a change, or for 64-bit output or a non-table
/// HDU, the HDU is returned unchanged.
pub fn cast_output_table(hdu: &(Header, Vec<u8>), precision: i64) -> Result<(Header, Vec<u8>), String> {
    let is_bintable = matches!(hdu.0.get("XTENSION"), Some(Value::Str(s)) if s.trim_end() == "BINTABLE");
    if precision == 64 || !is_bintable { return Ok(hdu.clone()); }
    let (row, nrows, cols) = table_columns(&hdu.0)?;
    let mut out: Vec<TCol> = Vec::with_capacity(cols.len());
    let mut changed = false;
    for c in cols {
        let tform = match c.values.iter().find(|(k, _)| k == "TFORM") { Some((_, Value::Str(s))) => s.trim_end().to_string(), _ => String::new() };
        let digits = tform.strip_suffix('D').filter(|d| d.chars().all(|x| x.is_ascii_digit()));
        match digits {
            Some(d) if !keep_double(&c.name) => {
                let mut r = c.clone();
                for (k, v) in r.values.iter_mut() { if k == "TFORM" { *v = Value::Str(format!("{d}E")); } }
                r.cast32 = true;
                out.push(r);
                changed = true;
            }
            _ => out.push(c),
        }
    }
    if !changed { return Ok(hdu.clone()); }
    let picked: Vec<(&TCol, String)> = out.iter().map(|c| (c, c.name.clone())).collect();
    rebuild_table(&hdu.0, &hdu.1, row, &(0..nrows).collect::<Vec<_>>(), &picked, None)
}

/// `write_dap_tables(hdus, path, precision)`: casts every HDU when `precision == 32`, then writes the list
/// (overwrite=True).
pub fn write_dap_tables(hdus: &[(Header, Vec<u8>)], path: &std::path::Path, precision: i64) -> Result<(), String> {
    let out: Vec<(Header, Vec<u8>)> = if precision == 32 { hdus.iter().map(|h| cast_output_table(h, precision)).collect::<Result<_, _>>()? } else { hdus.to_vec() };
    let mut bytes = Vec::new();
    for (h, d) in &out { bytes.extend(crate::fits_table::hdu_bytes(h, d).map_err(|e| format!("{e:?}"))?); }
    std::fs::write(path, bytes).map_err(|e| format!("OSError: {e}"))
}
