pub fn _line_key(id: &str, wl: f64) -> String {
    let mut start = 0;
    let mut end = id.len();

    while start < end {
        let ch = id[start..].chars().next().unwrap();
        if ch.is_whitespace()
            || ch == '\u{1c}'
            || ch == '\u{1d}'
            || ch == '\u{1e}'
            || ch == '\u{1f}'
        {
            start += ch.len_utf8();
        } else {
            break;
        }
    }

    while end > start {
        let ch = id[..end].chars().last().unwrap();
        if ch.is_whitespace()
            || ch == '\u{1c}'
            || ch == '\u{1d}'
            || ch == '\u{1e}'
            || ch == '\u{1f}'
        {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }

    let name = &id[start..end];

    let wl_part = if wl.is_nan() {
        String::from("nan")
    } else if wl == f64::INFINITY {
        String::from("inf")
    } else if wl == f64::NEG_INFINITY {
        String::from("-inf")
    } else if wl == 0.0 && wl.is_sign_negative() {
        String::from("-0.00")
    } else {
        format!("{:.2}", wl)
    };

    let mut result = String::with_capacity(name.len() + 1 + wl_part.len());
    result.push_str(name);
    result.push('_');
    result.push_str(&wl_part);
    result
}
