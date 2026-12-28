//! Gzip decompression (RFC 1952 members of RFC 1951 deflate streams) as Python's `gzip` module reads them.
//! astropy opens a FITS file through `gzip.GzipFile` when it starts with the gzip magic bytes. Several members
//! are concatenated; zero padding between or after members is skipped; CRC32 and ISIZE are checked.

struct Bits<'a> { d: &'a [u8], pos: usize, bit: u32, nbit: u32 }

impl<'a> Bits<'a> {
    fn need(&mut self, n: u32) -> Result<u32, String> {
        while self.nbit < n {
            let b = *self.d.get(self.pos).ok_or("EOFError: Compressed file ended before the end-of-stream marker was reached")?;
            self.pos += 1;
            self.bit |= (b as u32) << self.nbit;
            self.nbit += 8;
        }
        let v = self.bit & ((1u64 << n) - 1) as u32;
        self.bit >>= n;
        self.nbit -= n;
        Ok(v)
    }
    fn align(&mut self) { self.bit = 0; self.nbit = 0; }
}

/// Canonical Huffman decoding table (counts per length, symbols ordered by code).
struct Huff { count: [u16; 16], symbol: Vec<u16> }

impl Huff {
    fn new(lengths: &[u8]) -> Result<Huff, String> {
        let mut count = [0u16; 16];
        for &l in lengths { count[l as usize] += 1; }
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= count[len] as i32;
            if left < 0 { return Err("zlib.error: Error -3 while decompressing data: invalid code lengths set".into()); }
        }
        let mut offs = [0u16; 16];
        for len in 1..15 { offs[len + 1] = offs[len] + count[len]; }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 { symbol[offs[l as usize] as usize] = s as u16; offs[l as usize] += 1; }
        }
        Ok(Huff { count, symbol })
    }
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.need(1)? as i32;
            let count = self.count[len] as i32;
            if code - count < first { return Ok(self.symbol[(index + (code - first)) as usize]); }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("zlib.error: Error -3 while decompressing data: invalid code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                          8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn codes(b: &mut Bits, out: &mut Vec<u8>, lit: &Huff, dist: &Huff) -> Result<(), String> {
    loop {
        let sym = lit.decode(b)?;
        if sym < 256 { out.push(sym as u8); continue; }
        if sym == 256 { return Ok(()); }
        let s = (sym - 257) as usize;
        if s >= 29 { return Err("zlib.error: Error -3 while decompressing data: invalid literal/length code".into()); }
        let len = LBASE[s] as usize + b.need(LEXT[s] as u32)? as usize;
        let ds = dist.decode(b)? as usize;
        if ds >= 30 { return Err("zlib.error: Error -3 while decompressing data: invalid distance code".into()); }
        let d = DBASE[ds] as usize + b.need(DEXT[ds] as u32)? as usize;
        if d > out.len() { return Err("zlib.error: Error -3 while decompressing data: invalid distance too far back".into()); }
        let start = out.len() - d;
        for k in 0..len { let c = out[start + k]; out.push(c); }
    }
}

/// Raw deflate stream starting at `data[0]`; returns (decompressed bytes, bytes consumed).
pub fn inflate(data: &[u8]) -> Result<(Vec<u8>, usize), String> {
    let mut b = Bits { d: data, pos: 0, bit: 0, nbit: 0 };
    let mut out = Vec::new();
    loop {
        let last = b.need(1)?;
        match b.need(2)? {
            0 => {
                b.align();
                if b.pos + 4 > data.len() { return Err("EOFError: Compressed file ended before the end-of-stream marker was reached".into()); }
                let len = u16::from_le_bytes([data[b.pos], data[b.pos + 1]]) as usize;
                let nlen = u16::from_le_bytes([data[b.pos + 2], data[b.pos + 3]]) as usize;
                if len != (!nlen & 0xffff) { return Err("zlib.error: Error -3 while decompressing data: invalid stored block lengths".into()); }
                b.pos += 4;
                if b.pos + len > data.len() { return Err("EOFError: Compressed file ended before the end-of-stream marker was reached".into()); }
                out.extend_from_slice(&data[b.pos..b.pos + len]);
                b.pos += len;
            }
            1 => {
                let mut l = [0u8; 288];
                for (i, v) in l.iter_mut().enumerate() { *v = match i { 0..=143 => 8, 144..=255 => 9, 256..=279 => 7, _ => 8 }; }
                let lit = Huff::new(&l)?;
                let dist = Huff::new(&[5u8; 30])?;
                codes(&mut b, &mut out, &lit, &dist)?;
            }
            2 => {
                let nlen = b.need(5)? as usize + 257;
                let ndist = b.need(5)? as usize + 1;
                let ncode = b.need(4)? as usize + 4;
                if nlen > 286 || ndist > 30 { return Err("zlib.error: Error -3 while decompressing data: too many length or distance symbols".into()); }
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl = [0u8; 19];
                for &o in ORDER.iter().take(ncode) { cl[o] = b.need(3)? as u8; }
                let lencode = Huff::new(&cl)?;
                let mut lengths = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < nlen + ndist {
                    let sym = lencode.decode(&mut b)?;
                    if sym < 16 { lengths[i] = sym as u8; i += 1; continue; }
                    let (val, rep) = match sym {
                        16 => { if i == 0 { return Err("zlib.error: Error -3 while decompressing data: invalid bit length repeat".into()); } (lengths[i - 1], 3 + b.need(2)? as usize) }
                        17 => (0, 3 + b.need(3)? as usize),
                        _ => (0, 11 + b.need(7)? as usize),
                    };
                    if i + rep > nlen + ndist { return Err("zlib.error: Error -3 while decompressing data: invalid bit length repeat".into()); }
                    for _ in 0..rep { lengths[i] = val; i += 1; }
                }
                if lengths[256] == 0 { return Err("zlib.error: Error -3 while decompressing data: invalid code -- missing end-of-block".into()); }
                let lit = Huff::new(&lengths[..nlen])?;
                let dist = Huff::new(&lengths[nlen..])?;
                codes(&mut b, &mut out, &lit, &dist)?;
            }
            _ => return Err("zlib.error: Error -3 while decompressing data: invalid block type".into()),
        }
        if last == 1 { break; }
    }
    Ok((out, b.pos))
}

/// IEEE CRC-32 (zlib `crc32`).
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, t) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 { c = if c & 1 != 0 { 0xedb88320 ^ (c >> 1) } else { c >> 1 }; }
        *t = c;
    }
    let mut c = !0u32;
    for &x in data { c = table[((c ^ x as u32) & 0xff) as usize] ^ (c >> 8); }
    !c
}

/// Python `repr(bytes)` (single quotes; printable ASCII kept, `\\`, `\'`, `\t`, `\n`, `\r`, else `\xNN`).
fn py_bytes_repr(b: &[u8]) -> String {
    let q = if b.contains(&b'\'') && !b.contains(&b'"') { '"' } else { '\'' };
    let mut s = format!("b{q}");
    for &c in b {
        match c {
            b'\\' => s.push_str("\\\\"), b'\t' => s.push_str("\\t"), b'\n' => s.push_str("\\n"), b'\r' => s.push_str("\\r"),
            b'\'' if q == '\'' => s.push_str("\\'"),
            0x20..=0x7e => s.push(c as char),
            _ => s.push_str(&format!("\\x{c:02x}")),
        }
    }
    s.push(q);
    s
}

/// Whole-file `gzip.GzipFile(...).read()`.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0;
    let mut first = true;
    loop {
        if !first { while pos < data.len() && data[pos] == 0 { pos += 1; } }
        if pos >= data.len() { break; }
        if data.len() - pos < 2 || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err(format!("gzip.BadGzipFile: Not a gzipped file ({})", py_bytes_repr(&data[pos..(pos + 2).min(data.len())])));
        }
        if data.len() - pos < 10 { return Err("EOFError: Compressed file ended before the end-of-stream marker was reached".into()); }
        if data[pos + 2] != 8 { return Err("gzip.BadGzipFile: Unknown compression method".into()); }
        let flag = data[pos + 3];
        let mut p = pos + 10;
        let eof = || "EOFError: Compressed file ended before the end-of-stream marker was reached".to_string();
        if flag & 4 != 0 {
            if p + 2 > data.len() { return Err(eof()); }
            p += 2 + u16::from_le_bytes([data[p], data[p + 1]]) as usize;
        }
        for bit in [8u8, 16] {
            if flag & bit != 0 {
                while p < data.len() && data[p] != 0 { p += 1; }
                p += 1;
            }
        }
        if flag & 2 != 0 { p += 2; }
        if p > data.len() { return Err(eof()); }
        let (member, used) = inflate(&data[p..])?;
        p += used;
        if p + 8 > data.len() { return Err(eof()); }
        let crc = u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        let isize = u32::from_le_bytes(data[p + 4..p + 8].try_into().unwrap());
        let got = crc32(&member);
        if crc != got { return Err(format!("gzip.BadGzipFile: CRC check failed {crc:#x} != {got:#x}")); }
        if isize != (member.len() as u64 & 0xffff_ffff) as u32 { return Err("gzip.BadGzipFile: Incorrect length of data produced".into()); }
        out.extend(member);
        pos = p + 8;
        first = false;
    }
    Ok(out)
}

/// File contents as astropy sees them: gunzipped when the file starts with the gzip magic bytes.
pub fn read_maybe_gzip(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        gunzip(&raw).map_err(std::io::Error::other)
    } else {
        Ok(raw)
    }
}

/// A gzip member holding `data` in stored (uncompressed) deflate blocks. The header carries the FNAME and OS 255
/// fields that Python's `gzip.GzipFile` writes for astropy. Python compresses with zlib and stamps the current
/// time, so its bytes are not reproducible; the decompressed content is what matches.
pub fn gzip_stored(data: &[u8], fname: Option<&str>, mtime: u32) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 8, if fname.is_some() { 8 } else { 0 }];
    out.extend(mtime.to_le_bytes());
    out.extend([2u8, 255]);
    if let Some(n) = fname { out.extend(n.as_bytes()); out.push(0); }
    let mut chunks = data.chunks(65535).peekable();
    if data.is_empty() { out.extend([1u8, 0, 0, 0xff, 0xff]); }
    while let Some(c) = chunks.next() {
        out.push(if chunks.peek().is_none() { 1 } else { 0 });
        let len = c.len() as u16;
        out.extend(len.to_le_bytes());
        out.extend((!len).to_le_bytes());
        out.extend_from_slice(c);
    }
    out.extend(crc32(data).to_le_bytes());
    out.extend(((data.len() as u64) & 0xffff_ffff).to_le_bytes()[..4].iter());
    out
}

/// Writes FITS bytes the way astropy does for a file name: gzip-compressed when it ends with `.gz`.
pub fn write_fits_file(path: &std::path::Path, bytes: Vec<u8>, now: f64) -> std::io::Result<()> {
    let name = path.to_string_lossy();
    if name.ends_with(".gz") {
        let base = path.file_name().map(|f| f.to_string_lossy().trim_end_matches(".gz").to_string());
        std::fs::write(path, gzip_stored(&bytes, base.as_deref(), now.max(0.0) as u32))
    } else {
        std::fs::write(path, bytes)
    }
}
