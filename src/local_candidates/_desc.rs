pub fn _desc(shape: Option<&[i64]>, dtype: &str, nbytes: Option<i64>) -> Option<String> {
    let n = nbytes?;

    let shape_repr = match shape {
        None => String::from("None"),
        Some(values) => {
            if values.is_empty() {
                String::from("()")
            } else if values.len() == 1 {
                format!("({},)", values[0])
            } else {
                let mut repr = String::from("(");
                for (i, value) in values.iter().enumerate() {
                    if i > 0 {
                        repr.push_str(", ");
                    }
                    repr.push_str(&value.to_string());
                }
                repr.push(')');
                repr
            }
        }
    };

    let dtype_repr = if dtype.is_empty() { "None" } else { dtype };

    Some(format!(
        "shape={} dtype={} nbytes_GiB={:.4}",
        shape_repr,
        dtype_repr,
        n as f64 / 1073741824.0
    ))
}
