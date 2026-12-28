//! Build the simulator DAP table using the native diagnostic readers.
use crate::pt_tables::GCol;
use crate::read_dap::{ACol, ATable};
use crate::strong_priority::MData;
use std::path::Path;

pub fn assemble_simulator_table(
    mut dap: ATable,
    source_ids: &[String],
    stellar: &Path,
    coefficients: &Path,
) -> Result<ATable, String> {
    let stellar = stellar.to_str().ok_or("Simulator stellar path is not UTF-8")?;
    let coefficients = coefficients.to_str().ok_or("Simulator coefficient path is not UTF-8")?;
    let id_width = source_ids.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let mut stellar: ATable = crate::read_rsp::read_rsp(stellar)?
        .cols.into_iter().map(|(k, v)| (k, ACol::plain(v))).collect();
    stellar.insert(0, ("id".into(), ACol::plain(GCol::Str(source_ids.to_vec(), id_width))));
    let stellar = crate::get_dap_tab::rename_rsp(&stellar)?;

    let coefficients = crate::dap_tools_rsp::read_coeffs_rsp(coefficients)?;
    let ids = match coefficients.get("id_fib").map(|col| &col.data) {
        Some(MData::I64(rows)) => rows.iter().map(|&row| {
            usize::try_from(row).ok().and_then(|i| source_ids.get(i)).cloned()
                .ok_or_else(|| format!("Invalid simulator coefficient row {row}"))
        }).collect::<Result<Vec<_>, _>>()?,
        _ => return Err("Simulator coefficients are missing integer row IDs".into()),
    };
    let mut coeffs = vec![("id".into(), ACol::plain(GCol::Str(ids, id_width)))];
    coeffs.extend(coefficients.cols.into_iter().map(|col| {
        let data = match col.data {
            MData::I64(values) => GCol::Int(values, "int64"),
            MData::F64(values) => GCol::F64(values, "float64"),
            MData::F32(values) => GCol::F32(values, "float32"),
            MData::Bool(values) => GCol::Bool(values),
            MData::Str(values) => {
                let width = values.iter().map(|s| s.chars().count()).max().unwrap_or(0);
                GCol::Str(values, width)
            }
        };
        (col.name, ACol { data, mask: col.mask, unit: None, description: None })
    }));
    let coeffs = crate::get_dap_tab::pivot_rsp_coefficients(&coeffs)?;
    for (name, column) in coeffs.into_iter().chain(stellar) {
        if column.len() != source_ids.len() {
            return Err(format!("Simulator output column {name} has the wrong row count"));
        }
        if let Some((_, existing)) = dap.iter_mut().find(|(key, _)| key == &name) {
            *existing = column;
        } else {
            dap.push((name, column));
        }
    }
    Ok(dap)
}
