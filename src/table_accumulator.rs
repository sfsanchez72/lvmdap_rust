//! Port of `lvmdap/table_accumulator.py` (TableAccumulator) together with the part of astropy 7.2
//! `table.vstack(join_type='outer')` it relies on, for `strong_priority::MTable` tables.
//!
//! vstack semantics reproduced: a single table is returned as is; output columns in first-seen order;
//! numpy common dtype (bool, numbers and text are mutually incompatible -> TableMergeError; numbers promote
//! int64+float32 -> float64, float32+float32 -> float32); the output is masked when any input column is masked
//! or any table lacks the column; rows of a table lacking the column are masked and hold the masked constant's
//! data (0 / False, or the text "0.0" cut to the column's character width). Table and column metadata are not
//! held by MTable, so `metadata_conflicts` has no effect here.
use crate::strong_priority::{MCol, MData, MTable};

/// `TableAccumulator.memory_summary()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySummary { pub rows: usize, pub chunks: usize, pub pending_tables: usize, pub batch_size: usize }

/// `TableAccumulator(batch_size=64, *, metadata_conflicts="warn")`.
#[derive(Debug, Clone)]
pub struct TableAccumulator { batch_size: usize, pending: Vec<MTable>, chunks: Vec<MTable>, nrows: usize }

impl TableAccumulator {
    /// Err "ValueError: batch_size must be a positive integer" for batch_size < 1 (non-int batch sizes are not
    /// representable).
    pub fn new(batch_size: i64) -> Result<Self, String> {
        if batch_size < 1 {
            return Err("ValueError: batch_size must be a positive integer".into());
        }
        Ok(Self { batch_size: batch_size as usize, pending: Vec::new(), chunks: Vec::new(), nrows: 0 })
    }

    /// `append(table)`: the table is queued and counted before the batch vstack, which may raise.
    pub fn append(&mut self, table: MTable) -> Result<(), String> {
        self.nrows += table.len;
        self.pending.push(table);
        if self.pending.len() >= self.batch_size {
            let chunk = vstack_outer(&self.pending)?;
            self.chunks.push(chunk);
            self.pending.clear();
        }
        Ok(())
    }

    /// `finish()`: vstack of the chunks then the pending tables; the state is reset only on success.
    pub fn finish(&mut self) -> Result<MTable, String> {
        let all: Vec<MTable> = self.chunks.iter().chain(self.pending.iter()).cloned().collect();
        let result = vstack_outer(&all)?;
        self.pending.clear();
        self.chunks.clear();
        self.nrows = 0;
        Ok(result)
    }

    /// `profile_tables()`: chunks, then pending tables.
    pub fn profile_tables(&self) -> impl Iterator<Item = &MTable> { self.chunks.iter().chain(self.pending.iter()) }

    pub fn memory_summary(&self) -> MemorySummary {
        MemorySummary { rows: self.nrows, chunks: self.chunks.len(), pending_tables: self.pending.len(), batch_size: self.batch_size }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind { F64, F32, I64, Bool, Str }

fn kind(d: &MData) -> Kind {
    match d { MData::F64(_) => Kind::F64, MData::F32(_) => Kind::F32, MData::I64(_) => Kind::I64, MData::Bool(_) => Kind::Bool, MData::Str(_) => Kind::Str }
}

fn width(d: &MData) -> usize {
    match d { MData::Str(v) => v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1), _ => 0 }
}

fn dtype_name(d: &MData) -> String {
    match d {
        MData::F64(_) => "float64".into(), MData::F32(_) => "float32".into(), MData::I64(_) => "int64".into(),
        MData::Bool(_) => "bool".into(), MData::Str(_) => format!("str{}", 32 * width(d)),
    }
}

fn as_f64(d: &MData) -> Vec<f64> {
    match d {
        MData::F64(v) => v.clone(), MData::F32(v) => v.iter().map(|&x| x as f64).collect(),
        MData::I64(v) => v.iter().map(|&x| x as f64).collect(), _ => unreachable!(),
    }
}

/// astropy `vstack(tables, join_type='outer')` (Err "ValueError: no values provided to stack." when empty).
pub fn vstack_outer(tables: &[MTable]) -> Result<MTable, String> {
    if tables.is_empty() {
        return Err("ValueError: no values provided to stack.".into());
    }
    if tables.len() == 1 {
        return Ok(tables[0].clone());
    }
    let mut names: Vec<&str> = Vec::new();
    for t in tables {
        for c in &t.cols {
            if !names.contains(&c.name.as_str()) { names.push(&c.name); }
        }
    }
    let n_rows: usize = tables.iter().map(|t| t.len).sum();
    let mut cols = Vec::with_capacity(names.len());
    for name in names {
        let present: Vec<Option<&MCol>> = tables.iter().map(|t| t.cols.iter().find(|c| c.name == name)).collect();
        let ins: Vec<&MCol> = present.iter().flatten().copied().collect();
        let kinds: Vec<Kind> = ins.iter().map(|c| kind(&c.data)).collect();
        let group = |k: Kind| match k { Kind::Bool => 0, Kind::Str => 2, _ => 1 };
        if kinds.iter().any(|&k| group(k) != group(kinds[0])) {
            let types: Vec<String> = ins.iter().map(|c| format!("'{}'", dtype_name(&c.data))).collect();
            return Err(format!("TableMergeError: The '{name}' columns have incompatible types: [{}]", types.join(", ")));
        }
        let out_kind = match group(kinds[0]) {
            0 => Kind::Bool, 2 => Kind::Str,
            _ => if kinds.iter().all(|&k| k == Kind::I64) { Kind::I64 }
                 else if kinds.iter().all(|&k| k == Kind::F32) { Kind::F32 } else { Kind::F64 },
        };
        let masked = ins.iter().any(|c| c.mask.is_some()) || present.iter().any(|p| p.is_none());
        let w = ins.iter().map(|c| width(&c.data)).max().unwrap_or(1);
        let filler: String = "0.0".chars().take(w).collect();
        let mut mask: Vec<bool> = Vec::with_capacity(n_rows);
        let mut data = match out_kind {
            Kind::F64 => MData::F64(Vec::with_capacity(n_rows)), Kind::F32 => MData::F32(Vec::with_capacity(n_rows)),
            Kind::I64 => MData::I64(Vec::with_capacity(n_rows)), Kind::Bool => MData::Bool(Vec::with_capacity(n_rows)),
            Kind::Str => MData::Str(Vec::with_capacity(n_rows)),
        };
        for (t, p) in tables.iter().zip(&present) {
            match p {
                Some(c) => {
                    match &c.mask { Some(m) => mask.extend(m), None => mask.extend(std::iter::repeat_n(false, t.len)) }
                    match (&mut data, &c.data) {
                        (MData::F64(o), d) => o.extend(as_f64(d)),
                        (MData::F32(o), MData::F32(v)) => o.extend(v),
                        (MData::I64(o), MData::I64(v)) => o.extend(v),
                        (MData::Bool(o), MData::Bool(v)) => o.extend(v),
                        (MData::Str(o), MData::Str(v)) => o.extend(v.iter().cloned()),
                        _ => unreachable!(),
                    }
                }
                None => {
                    mask.extend(std::iter::repeat_n(true, t.len));
                    match &mut data {
                        MData::F64(o) => o.extend(std::iter::repeat_n(0.0, t.len)),
                        MData::F32(o) => o.extend(std::iter::repeat_n(0.0, t.len)),
                        MData::I64(o) => o.extend(std::iter::repeat_n(0, t.len)),
                        MData::Bool(o) => o.extend(std::iter::repeat_n(false, t.len)),
                        MData::Str(o) => o.extend(std::iter::repeat_n(filler.clone(), t.len)),
                    }
                }
            }
        }
        cols.push(MCol { name: name.to_string(), data, mask: if masked { Some(mask) } else { None } });
    }
    Ok(MTable { len: n_rows, cols })
}
