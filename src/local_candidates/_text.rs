pub fn _text(fields: &[&[u8]]) -> Option<Vec<String>> {
    let is_python_whitespace = |c: char| -> bool {
        c.is_whitespace()
            || matches!(c, '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{1f}')
    };

    let mut out: Vec<String> = Vec::with_capacity(fields.len());

    for field in fields {
        let end = field
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |i| i + 1);
        let bytes = &field[..end];
        let s = std::str::from_utf8(bytes).ok()?;

        let mut start = 0usize;
        for (idx, ch) in s.char_indices() {
            if is_python_whitespace(ch) {
                start = idx + ch.len_utf8();
            } else {
                break;
            }
        }

        let mut stop = s.len();
        for (idx, ch) in s.char_indices().rev() {
            if idx < start {
                break;
            }
            if is_python_whitespace(ch) || ch == '\0' {
                stop = idx;
            } else {
                break;
            }
        }

        out.push(s[start..stop].to_string());
    }

    Some(out)
}
