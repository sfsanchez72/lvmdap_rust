//! CPython `open(path)` text reading on a regular file: `TextIOWrapper` over `BufferedReader`, strict
//! decoding, universal newlines. Line iteration decodes `read1(8192)` chunks with an incremental decoder; `read()`
//! decodes the whole file at once. Used by the /proc readers.

/// Decoder of the text stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Codec { Ascii, Utf8 }

/// First decode problem in `b` for a strict decoder: `(start, end, reason)` in CPython's terms (`end` exclusive),
/// or `None` if `b` decodes. With `final_ = false` a truncated UTF-8 sequence at the end of `b` is not an error
/// and its start is returned as `Err(start)` (bytes held for the next chunk).
fn scan(b: &[u8], codec: Codec, final_: bool) -> Result<Option<(usize, usize, &'static str)>, usize> {
    let n = b.len();
    let mut i = 0;
    while i < n {
        let c = b[i];
        if c < 0x80 { i += 1; continue; }
        if codec == Codec::Ascii { return Ok(Some((i, i + 1, "ordinal not in range(128)"))); }
        let (need, lo, hi) = match c {
            0xc2..=0xdf => (1, 0x80, 0xbf),
            0xe0 => (2, 0xa0, 0xbf),
            0xed => (2, 0x80, 0x9f),
            0xe1..=0xef => (2, 0x80, 0xbf),
            0xf0 => (3, 0x90, 0xbf),
            0xf4 => (3, 0x80, 0x8f),
            0xf1..=0xf3 => (3, 0x80, 0xbf),
            _ => return Ok(Some((i, i + 1, "invalid start byte"))),
        };
        // CPython quirk: a non-final input ending in 0xED + one continuation byte (any of 0x80..0xBF, surrogate
        // range included) is held for the next chunk; the surrogate check only happens once the sequence is complete.
        if !final_ && c == 0xed && i + need >= n {
            if i + 1 >= n || (0x80..=0xbf).contains(&b[i + 1]) { return Err(i); }
            return Ok(Some((i, i + 1, "invalid continuation byte")));
        }
        let mut j = 1;
        while j <= need {
            if i + j >= n {
                return if final_ { Ok(Some((i, n, "unexpected end of data"))) } else { Err(i) };
            }
            let d = b[i + j];
            let (l, h) = if j == 1 { (lo, hi) } else { (0x80, 0xbf) };
            if d < l || d > h { return Ok(Some((i, i + j, "invalid continuation byte"))); }
            j += 1;
        }
        i += need + 1;
    }
    Ok(None)
}

/// `str(UnicodeDecodeError)` for a problem at `[start, end)` of the decoder input `b`.
fn decode_error(codec: Codec, b: &[u8], start: usize, end: usize, reason: &str) -> String {
    let name = match codec { Codec::Ascii => "ascii", Codec::Utf8 => "utf-8" };
    if end - start == 1 {
        format!("UnicodeDecodeError: '{name}' codec can't decode byte 0x{:02x} in position {start}: {reason}", b[start])
    } else {
        format!("UnicodeDecodeError: '{name}' codec can't decode bytes in position {start}-{}: {reason}", end - 1)
    }
}

fn translate_newlines(s: &str) -> String { s.replace("\r\n", "\n").replace('\r', "\n") }

/// `for line in open(path)`: the lines yielded before iteration ends, and the decode error that ends it
/// (`"UnicodeDecodeError: ..."`, position relative to the decoder input of that chunk, held bytes included).
pub fn iter_lines(bytes: &[u8], codec: Codec) -> (Vec<String>, Option<String>) {
    const CHUNK: usize = 8192;
    let mut text = String::new();
    let mut held: Vec<u8> = Vec::new();
    let mut error = None;
    let mut pos = 0;
    loop {
        let chunk = &bytes[pos..(pos + CHUNK).min(bytes.len())];
        let final_ = chunk.is_empty();
        pos += chunk.len();
        let mut input = std::mem::take(&mut held);
        input.extend_from_slice(chunk);
        match scan(&input, codec, final_) {
            Ok(None) => text.push_str(std::str::from_utf8(&input).expect("validated")),
            Ok(Some((s, e, r))) => { error = Some(decode_error(codec, &input, s, e, r)); break; }
            Err(h) => { text.push_str(std::str::from_utf8(&input[..h]).expect("validated")); held = input[h..].to_vec(); }
        }
        if final_ { break; }
    }
    if error.is_some() && text.ends_with('\r') { text.pop(); }
    let text = translate_newlines(&text);
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_string).collect();
    if error.is_some() && lines.last().is_some_and(|l| !l.ends_with('\n')) { lines.pop(); }
    (lines, error)
}

/// `open(path).read()`: the whole file decoded at once (final), newlines translated.
pub fn read_all(bytes: &[u8], codec: Codec) -> Result<String, String> {
    match scan(bytes, codec, true) {
        Ok(None) => Ok(translate_newlines(std::str::from_utf8(bytes).expect("validated"))),
        Ok(Some((s, e, r))) => Err(decode_error(codec, bytes, s, e, r)),
        Err(_) => unreachable!("final decode never holds bytes"),
    }
}

/// `bytes.decode(codec)` (strict, no newline translation).
pub fn decode_strict(bytes: &[u8], codec: Codec) -> Result<String, String> {
    match scan(bytes, codec, true) {
        Ok(None) => Ok(std::str::from_utf8(bytes).expect("validated").to_string()),
        Ok(Some((s, e, r))) => Err(decode_error(codec, bytes, s, e, r)),
        Err(_) => unreachable!("final decode never holds bytes"),
    }
}

/// Python `str.isspace` (`str.split()` separators).
pub fn py_isspace(c: char) -> bool { c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) }

/// Python `str.split()` with no argument.
pub fn py_split(s: &str) -> Vec<&str> { s.split(py_isspace).filter(|x| !x.is_empty()).collect() }

/// Python `int(token)` (base 10) for a token holding no `str.isspace` character: `Err` is the ValueError text.
/// Non-ASCII tokens (Unicode decimal digits) and values beyond int64 are refused (Unsupported).
pub fn py_int(token: &str) -> Result<i64, String> {
    if !token.is_ascii() {
        // Characters certainly outside Unicode Nd (the decimal digits int() also accepts): U+0080..U+065F,
        // U+2000..U+2BFF, U+3000..U+303F, U+1F300..U+1FAFF. A token holding one cannot parse: ValueError.
        let non_digit = |c: char| matches!(c as u32, 0x80..=0x65f | 0x2000..=0x2bff | 0x3000..=0x303f | 0x1f300..=0x1faff);
        if token.chars().any(|c| !c.is_ascii() && non_digit(c)) {
            let r: String = crate::pyyaml_dump::py_repr_string(token)?.chars().take(200).collect();
            return Err(format!("ValueError: invalid literal for int() with base 10: {r}"));
        }
        return Err("Unsupported: int() of non-ASCII text".into());
    }
    let (neg, body) = match token.as_bytes().first() { Some(b'-') => (true, &token[1..]), Some(b'+') => (false, &token[1..]), _ => (false, token) };
    let b = body.as_bytes();
    let valid = !b.is_empty() && b[0].is_ascii_digit() && b[b.len() - 1].is_ascii_digit()
        && b.iter().enumerate().all(|(i, &c)| c.is_ascii_digit() || (c == b'_' && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit()));
    if !valid {
        // CPython formats the literal with `%.200R`: its repr truncated to 200 characters.
        let r: String = crate::pyyaml_dump::py_repr_string(token)?.chars().take(200).collect();
        return Err(format!("ValueError: invalid literal for int() with base 10: {r}"));
    }
    let v: i128 = body.replace('_', "").parse().map_err(|_| "Unsupported: integer beyond int64".to_string())?;
    i64::try_from(if neg { -v } else { v }).map_err(|_| "Unsupported: integer beyond int64".to_string())
}
