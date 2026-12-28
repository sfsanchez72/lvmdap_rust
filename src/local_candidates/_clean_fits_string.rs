pub fn _clean_fits_string(value: &[u8]) -> String {
    let s = String::from_utf8_lossy(value);
    let mut start = 0;
    let mut end = s.len();
    
    // Strip leading whitespace
    while start < end {
        let ch = s[start..].chars().next().unwrap();
        if ch.is_whitespace() || ch == '\u{1c}' || ch == '\u{1d}' || ch == '\u{1e}' || ch == '\u{1f}' {
            start += ch.len_utf8();
        } else {
            break;
        }
    }
    
    // Strip trailing whitespace
    while end > start {
        let ch = s[..end].chars().last().unwrap();
        if ch.is_whitespace() || ch == '\u{1c}' || ch == '\u{1d}' || ch == '\u{1e}' || ch == '\u{1f}' {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    
    s[start..end].to_string()
}
