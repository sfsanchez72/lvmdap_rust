#!/usr/bin/env python3
"""`gaia_tap::votable_table` + `lower_names` (the parsing half of `gaia_live.tap`) against astropy 7.2
`Table.read(BytesIO(payload), format='votable')` with lower-cased names. No network.

Cases: synthetic VOTables (TABLEDATA, BINARY, BINARY2; nulls, NaN, empty cells, hex and out-of-range integers,
booleans, fixed and variable chars, VALUES null, ID vs name, fix_id, descriptions, VOTable 1.2 empty integer, no
table, unsupported forms) and any real archive payloads given on the command line.
Compared per column: name, dtype, values (bits), mask and description; or the error.

usage: python3 check_gaia_votable.py REF [PAYLOAD.xml ...]
"""
import base64
import io
import struct
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from check_wls import native_driver  # noqa: E402

RUST = r"""
use std::io::Read;
use lvmdap_rs::gaia_live::GData;
use lvmdap_rs::pyfits::Column;
fn hx(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn main() {
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).unwrap();
    let mut out = String::new();
    for case in data.split(|&b| b == 0xff).filter(|c| !c.is_empty()) {
        match lvmdap_rs::gaia_tap::votable_table(case).and_then(lvmdap_rs::gaia_tap::lower_names) {
            Err(e) => out.push_str(&format!("ERR {}\n", hx(e.as_bytes()))),
            Ok(cols) => {
                out.push_str(&format!("N {}\n", cols.len()));
                for c in cols {
                    let (dt, vals): (&str, String) = match &c.data {
                        GData::Num(Column::I64(v)) => ("int64", v.iter().map(|x| hx(&x.to_le_bytes())).collect()),
                        GData::Num(Column::I32(v)) => ("int32", v.iter().map(|x| hx(&x.to_le_bytes())).collect()),
                        GData::Num(Column::I16(v)) => ("int16", v.iter().map(|x| hx(&x.to_le_bytes())).collect()),
                        GData::Num(Column::U8(v)) => ("uint8", v.iter().map(|x| hx(&x.to_le_bytes())).collect()),
                        GData::Num(Column::F64(v)) => ("float64", v.iter().map(|x| hx(&x.to_le_bytes())).collect()),
                        GData::Num(Column::F32(v)) => ("float32", v.iter().map(|x| hx(&x.to_le_bytes())).collect()),
                        GData::Num(Column::Bool(v)) => ("bool", v.iter().map(|&x| if x { "01" } else { "00" }).collect()),
                        GData::Text(v) => ("str", v.iter().map(|s| format!("{}.", hx(s.as_bytes()))).collect()),
                        GData::Bytes(_) => ("bytes", String::new()),
                    };
                    let m: String = c.mask.unwrap_or_default().iter().map(|&b| if b { '1' } else { '0' }).collect();
                    out.push_str(&format!("C {} {} {} {} {}\n", hx(c.name.as_bytes()), dt, vals, m,
                                          hx(c.description.unwrap_or_default().as_bytes())));
                }
            }
        }
    }
    print!("{out}");
}
"""


def hx(b):
    return b.hex()


def py_side(payload):
    from astropy.table import Table
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = Table.read(io.BytesIO(payload), format="votable")
            t.rename_columns(t.colnames, [k.lower() for k in t.colnames])
    except Exception as e:  # noqa: BLE001
        return f"ERR {type(e).__name__}: {e}"
    out = [f"N {len(t.colnames)}"]
    for k in t.colnames:
        c = t[k]
        a = np.asarray(c)
        m = np.ma.getmaskarray(c) if hasattr(c, "mask") else np.zeros(len(c), bool)
        if m.ndim > 1:
            m = m.reshape(len(c), -1).any(axis=1)
        if a.dtype.kind == "O" or a.dtype.kind in "U":
            dt, vals = "str", "".join(hx(str(x).encode()) + "." for x in a)
        elif a.dtype.kind == "b":
            dt, vals = "bool", "".join("01" if x else "00" for x in a)
        else:
            dt = str(a.dtype)
            vals = "".join(hx(x.tobytes()) for x in a.astype(a.dtype.newbyteorder("<")))
        out.append(f"C {hx(k.encode())} {dt} {vals} {''.join('1' if x else '0' for x in m)} "
                   f"{hx((c.description or '').encode())}")
    return "\n".join(out)


def vot(fields, data, version="1.4"):
    return (f'<?xml version="1.0"?>\n<VOTABLE version="{version}" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
            f'<RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/><TABLE>{fields}<DATA>{data}</DATA></TABLE>'
            f'</RESOURCE></VOTABLE>').encode()


F = ('<FIELD ID="SOURCE_ID" name="source_id" datatype="long" ucd="meta.id"><DESCRIPTION> Unique id </DESCRIPTION></FIELD>'
     '<FIELD name="ra" datatype="double" unit="deg"><DESCRIPTION>Right ascension</DESCRIPTION></FIELD>'
     '<FIELD name="phot_g_mean_mag" datatype="float"><DESCRIPTION>G &amp; mag</DESCRIPTION></FIELD>'
     '<FIELD name="phot_variable_flag" datatype="char" arraysize="*"/>'
     '<FIELD name="Flag3" datatype="char" arraysize="3"/>'
     '<FIELD name="has" datatype="boolean"/>'
     '<FIELD name="n" datatype="int"><VALUES null="-1"/></FIELD>'
     '<FIELD name="s" datatype="short"/>'
     '<FIELD name="b" datatype="unsignedByte"/>')


def binrow(mode2, sid, ra, g, var, f3, has, n, s, b, nulls=()):
    out = b""
    if mode2:
        bits = 0
        for i in nulls:
            bits |= 0x80 >> i if i < 8 else 0
        bits2 = 0x80 if 8 in nulls else 0
        out += bytes([bits, bits2])
    out += struct.pack(">q", sid) + struct.pack(">d", ra) + struct.pack(">f", g)
    out += struct.pack(">I", len(var)) + var + f3.ljust(3, b"\0")[:3] + has
    out += struct.pack(">i", n) + struct.pack(">h", s) + struct.pack(">B", b)
    return out


def cases():
    td = ("<TABLEDATA>"
          "<TR><TD>1</TD><TD>10.5</TD><TD>12.25</TD><TD>VARIABLE</TD><TD>ab</TD><TD>T</TD><TD>5</TD><TD>7</TD><TD>9</TD></TR>"
          "<TR><TD>0x10</TD><TD></TD><TD>NaN</TD><TD></TD><TD></TD><TD>?</TD><TD>-1</TD><TD>99999</TD><TD>300</TD></TR>"
          "<TR><TD> 3 </TD><TD>-0</TD><TD>1e-3</TD><TD>NOT_AVAILABLE</TD><TD>abcd</TD><TD>false</TD><TD></TD><TD>-5</TD><TD>0</TD></TR>"
          "<TR><TD>4</TD><TD>inf</TD><TD>-Infinity</TD><TD>x &lt; y</TD><TD>q</TD><TD>1</TD><TD>nan</TD><TD>1_0</TD><TD>2</TD></TR>"
          "<TR><TD>5</TD><TD>junk</TD><TD>+7</TD><TD> pad </TD><TD/><TD/><TD>0</TD><TD>0</TD><TD>0</TD></TR>"
          "</TABLEDATA>")
    yield "tabledata", vot(F, td)
    yield "tabledata_v12", vot(F, td.replace("<TD></TD><TD>-5</TD>", "<TD>3</TD><TD>-5</TD>"), version="1.2")
    yield "tabledata_v12_empty_int", vot(F, td, version="1.2")
    yield "empty_table", vot(F, "<TABLEDATA></TABLEDATA>")
    yield "no_data", vot(F, "").replace(b"<DATA></DATA>", b"")
    rows = [binrow(False, 1, 10.5, 12.25, b"VARIABLE", b"ab", b"T", 5, 7, 9),
            binrow(False, 2, float("nan"), float("nan"), b"", b"abc", b"?", -1, -3, 255),
            binrow(False, 3, -0.0, 1e30, b"NOT_AVAILABLE", b"\0\0\0", b"F", 2**31 - 1, 2**15 - 1, 0)]
    stream = base64.b64encode(b"".join(rows)).decode()
    yield "binary", vot(F, f'<BINARY><STREAM encoding="base64">\n{stream[:40]}\n{stream[40:]}\n</STREAM></BINARY>')
    rows2 = [binrow(True, 1, 10.5, 12.25, b"VARIABLE", b"ab", b"T", 5, 7, 9),
             binrow(True, 2, 3.0, 4.0, b"x", b"abc", b"F", 6, 8, 10, nulls=(1, 2, 3, 4, 5, 6, 7, 8)),
             binrow(True, 3, float("nan"), 1.0, b"", b"", b"?", -1, 0, 0, nulls=(0,))]
    stream2 = base64.b64encode(b"".join(rows2)).decode()
    yield "binary2", vot(F, f'<BINARY2><STREAM encoding="base64">{stream2}</STREAM></BINARY2>')
    yield "binary2_truncated", vot(F, f'<BINARY2><STREAM encoding="base64">{base64.b64encode(b"".join(rows2)[:-5]).decode()}</STREAM></BINARY2>')
    yield "fix_id", vot('<FIELD name="2mass id" datatype="int"/><FIELD name="a-b.c" datatype="int"/><FIELD name="" datatype="int"/>',
                        "<TABLEDATA><TR><TD>1</TD><TD>2</TD><TD>3</TD></TR></TABLEDATA>")
    yield "no_table", b'<?xml version="1.0"?><VOTABLE version="1.4"><RESOURCE><INFO name="QUERY_STATUS" value="ERROR">bad</INFO></RESOURCE></VOTABLE>'
    yield "two_descriptions", vot('<FIELD name="x" datatype="double"><DESCRIPTION>one</DESCRIPTION><DESCRIPTION>two</DESCRIPTION></FIELD>',
                                  "<TABLEDATA><TR><TD>1</TD></TR></TABLEDATA>")
    yield "blank_description", vot('<FIELD name="x" datatype="double"><DESCRIPTION>  </DESCRIPTION></FIELD>',
                                   "<TABLEDATA><TR><TD>1</TD></TR></TABLEDATA>")
    yield "float_null", vot('<FIELD name="x" datatype="double"><VALUES null="-999"/></FIELD>',
                            "<TABLEDATA><TR><TD>-999</TD></TR><TR><TD>NaN</TD></TR><TR><TD>2</TD></TR></TABLEDATA>")
    yield "same_lower_name", vot('<FIELD name="A" datatype="int"/><FIELD name="a" datatype="int"/>',
                                 "<TABLEDATA><TR><TD>1</TD><TD>2</TD></TR></TABLEDATA>")
    yield "array_field", vot('<FIELD name="v" datatype="double" arraysize="3"/>', "<TABLEDATA><TR><TD>1 2 3</TD></TR></TABLEDATA>")


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    allc = list(cases()) + [(Path(p).name, Path(p).read_bytes()) for p in sys.argv[2:]]
    with native_driver(None, RUST, features="openblas64") as run:
        rs = run(b"\xff".join(c for _, c in allc)).decode()
    blocks, cur = [], None
    for line in rs.splitlines():
        if line.startswith(("ERR ", "N ")):
            cur = [line]; blocks.append(cur)
        else:
            cur.append(line)
    ok = refused = bad = 0
    for (name, payload), block in zip(allc, blocks):
        py = py_side(payload)
        r = "\n".join(block)
        if r.startswith("ERR "):
            msg = bytes.fromhex(r[4:]).decode()
            if msg.startswith("Unsupported"):
                refused += 1; print(f"{name}: refused ({msg}); Python: {py[:120]!r}"); continue
            r = "ERR " + msg
        if r == py:
            ok += 1; print(f"{name}: identical")
        else:
            bad += 1; print(f"{name}: MISMATCH\n  py {py[:1500]!r}\n  rs {r[:1500]!r}")
    print(f"gaia_tap.votable_table vs astropy Table.read(format='votable'): {len(allc)} payloads, {ok} identical, "
          f"{refused} refused, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
