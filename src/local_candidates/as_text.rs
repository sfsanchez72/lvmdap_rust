use std::str;

pub fn as_text(fields: &[&[u8]]) -> Option<Vec<String>> {
    let is_python_whitespace = |c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{1f}'
            )
    };

    let mut out = Vec::with_capacity(fields.len());

    for field in fields {
        let mut byte_end = field.len();
        while byte_end > 0 && field[byte_end - 1] == 0 {
            byte_end -= 1;
        }

        let decoded = str::from_utf8(&field[..byte_end]).ok()?;

        let mut start = 0;
        while start < decoded.len() {
            let ch = decoded[start..].chars().next().unwrap();
            if is_python_whitespace(ch) {
                start += ch.len_utf8();
            } else {
                break;
            }
        }

        let mut end = decoded.len();
        while end > start {
            let ch = decoded[..end].chars().next_back().unwrap();
            if ch == '\0' || is_python_whitespace(ch) {
                end -= ch.len_utf8();
            } else {
                break;
            }
        }

        out.push(decoded[start..end].to_string());
    }

    Some(out)
}
