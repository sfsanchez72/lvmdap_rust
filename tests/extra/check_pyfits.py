"""Replay pyFIT3D.common.io FITS helpers (astropy 7.2) byte for byte.

array_to_fits (all dtypes, 1-3D, new_card, header None / dict / Header read from the real LVM
frames), write_img_header (type-sensitive updates: int->float, Python float vs np.float64,
whitespace-equal strings, new keywords, comments), get_data_from_fits (data, header, n_ext) and
get_wave_from_header. time.time() is pinned in the reference namespace (with and without a
fractional second) so the UNIXTIME card, including its local-time datetime comment, is compared.
"""
import json
import sys
import tempfile
import types
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference


def rv(v):
    if isinstance(v, (bool, np.bool_)): return f"Value::Bool({str(bool(v)).lower()})"
    if isinstance(v, np.integer): return f"Value::NpInt({int(v)})"
    if isinstance(v, int): return f"Value::Int({v})"
    if isinstance(v, np.floating): return f"Value::NpFloat({float(v)!r})"
    if isinstance(v, float): return f"Value::Float({v!r})"
    if isinstance(v, str): return f"Value::Str({json.dumps(v)}.into())"
    raise TypeError(v)


PIX = {"float64": "F64", "float32": "F32", "int16": "I16", "int32": "I32", "int64": "I64", "uint8": "U8"}


def img(a):
    v = json.dumps([float(x) if a.dtype.kind == "f" else int(x) for x in a.ravel()]).replace("NaN", "f64::NAN")
    cast = {"float32": " as f32", "float64": "", "int16": " as i16", "int32": " as i32", "int64": " as i64", "uint8": " as u8"}[a.dtype.name]
    conv = "" if not cast else f".iter().map(|&x| x{cast}).collect()"
    return f"Image{{shape:vec!{list(a.shape)},pixels:Pixels::{PIX[a.dtype.name]}({v}.to_vec(){conv if conv else ''})}}"


def main():
    ref = sys.argv[1]
    consts = {"__n_models_params__": 9, "__FWHM_to_sigma__": 0, "__version__": "pyPipe3D v1.1.5"}
    clock = types.SimpleNamespace(now=0.0)
    g = {"np": np, "fits": fits, "copy": deepcopy, "datetime": datetime, "sys": types.SimpleNamespace(argv=["lvm-dap"]), "os": __import__("os"),
         "time": types.SimpleNamespace(time=lambda: clock.now), **consts}
    reference(ref, "lvmdap/pyFIT3D/common/io.py",
              {"get_data_from_fits", "get_wave_from_header", "array_to_fits", "write_img_header"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    frames = [data / "m_lvmSCFrame-00006109.fits", data / "e_m_lvmSCFrame-00006109.fits"]
    gen = np.random.default_rng(2212)
    arrays = {
        "f64_2d": gen.normal(size=(3, 5)), "f32_1d": gen.normal(size=7).astype("f4"),
        "i16_3d": gen.integers(-300, 300, (2, 3, 4)).astype("i2"), "i32_2d": gen.integers(-9, 9, (4, 2)).astype("i4"),
        "i64_1d": gen.integers(-9, 9, 5), "u8_2d": gen.integers(0, 255, (2, 2)).astype("u1"),
        "f64_3d": np.where(gen.random((2, 2, 3)) < 0.2, np.nan, gen.normal(size=(2, 2, 3))),
    }
    nows = [1766400000.123456, 1766403600.0, 1700000000.9999996]
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN;",
            "use lvmdap_rs::pyfits::*; use std::path::Path; use std::io::Write;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim());",
            "let mut out=std::io::stdout().lock(); let mut put=|v:&[f64]|{for x in v {out.write_all(&x.to_ne_bytes()).unwrap();}};",
            "let ver=\"pyPipe3D v1.1.5\";"]
    expected = []
    with tempfile.TemporaryDirectory() as tmp:
        py, rs = Path(tmp) / "py", Path(tmp) / "rs"
        py.mkdir(); rs.mkdir()
        k = 0
        def call(name, arr, new_card, hdr_py, hdr_rs, now):
            clock.now = now
            g["array_to_fits"](str(py / name), arr, new_card=new_card, header=hdr_py, overwrite=True)
            code.append(f"array_to_fits(&d.join({json.dumps(name)}),&{img(arr)},{str(new_card).lower()},{hdr_rs},true,true,ver,{now!r}).unwrap();")
        for name, arr in arrays.items():
            for new_card in (False, True):
                k += 1
                call(f"{name}_{int(new_card)}.fits", arr, new_card, None, "HeaderArg::None", nows[k % 3])
        dct = {"CRVAL1": 3600.5, "BUNIT": "erg/s", "AAA": 3, "NPV": np.float64(2.5), "FLAG": True, "NI": np.int64(-4)}
        dct_rs = "HeaderArg::Dict(&[" + ",".join(f"({json.dumps(a)}.to_string(),{rv(b)})" for a, b in dct.items()) + "])"
        call("dict.fits", arrays["f64_2d"], False, dct, dct_rs, nows[0])
        for i, fr in enumerate(frames):
            arr_f, h = g["get_data_from_fits"](str(fr), header=True)
            hr = f"HeaderArg::Header(&mut get_data_from_fits(Path::new({json.dumps(str(fr))}),0).unwrap().1)"
            call(f"frame{i}.fits", arr_f, False, h, hr, nows[i])
            call(f"frame{i}_f64_3d.fits", arrays["f64_3d"], False, g["get_data_from_fits"](str(fr), header=True)[1],
                 hr, nows[2])
            call(f"frame{i}_nc.fits", arr_f, True, g["get_data_from_fits"](str(fr), header=True)[1], hr, nows[1])
            # Rust reads back the frame data and checks it against astropy
            expected.append(np.asarray(arr_f, float).ravel())
            code.append(f"{{let (im,_,n)=get_data_from_fits(Path::new({json.dumps(str(fr))}),0).unwrap(); assert_eq!(n,1);"
                        "match im.unwrap().pixels {Pixels::F32(v)=>put(&v.iter().map(|&x| x as f64).collect::<Vec<_>>()), _=>panic!()}}")
        # write_img_header on frame-derived outputs (type-sensitive updates)
        upd = [(["CRPIX1", "CRVAL1", "CDELT1", "NAXIS1", "NEWKEY", "BUNIT", "PIPELINE"],
                [1, 3600.0, np.float64(0.5), 12401, "abc", "Data Value  ", "x"],
                [None, "new comment", None, None, "c", None, None]),
               (["CRVAL1", "CDELT1", "CRPIX1", "NEWF"], [np.float64(3600.0), 0.5, np.int64(1), np.float64(1e-17)],
                ["c1", "", None, None])]
        for i, (keys, vals, coms) in enumerate(upd):
            src = f"frame{i}.fits"
            clock.now = nows[i]
            g["write_img_header"](str(py / src), keys, vals, comment=coms, output=str(py / f"hdr{i}.fits"))
            code.append(f"write_img_header(&d.join({json.dumps(src)}),&{json.dumps(keys)},&[{','.join('Some(' + rv(v) + ')' for v in vals)}],"
                        f"&[{','.join('None' if c is None else 'Some(' + json.dumps(c) + ')' for c in coms)}],Some(&d.join(\"hdr{i}.fits\")),ver,{nows[i]!r}).unwrap();")
        # output_emission_lines_spectra-style axis-3 keywords on a fresh cube
        clock.now = nows[0]
        wave = np.arange(3600.0, 3603.0, 0.5)
        h3 = ["CRPIX3", "CRVAL3", "CDELT3", "NAXIS3"]
        v3 = [1, wave[0], wave[1] - wave[0], wave.size]
        g["write_img_header"](str(py / "i16_3d_0.fits"), h3, v3)
        code.append(f"write_img_header(&d.join(\"i16_3d_0.fits\"),&{json.dumps(h3)},&[{','.join('Some(' + rv(v) + ')' for v in v3)}],&[None,None,None,None],None,ver,{nows[0]!r}).unwrap();")
        # get_wave_from_header
        for i, fr in enumerate(frames):
            w = g["get_wave_from_header"](g["get_data_from_fits"](str(fr), header=True)[1], wave_axis=1)
            expected.append(np.asarray(w, float))
            code.append(f"match get_wave_from_header(&get_data_from_fits(Path::new({json.dumps(str(fr))}),0).unwrap().1,Some(1)).unwrap() "
                        "{Wave::Float(v)=>put(&v), Wave::Int(v)=>put(&v.iter().map(|&x| x as f64).collect::<Vec<_>>())}")
        # message paths: missing file and a non-FITS file (data is the input value)
        import contextlib, io
        (py / "notfits.txt").write_text("hello\n" * 600)
        msgs = io.StringIO()
        with contextlib.redirect_stdout(msgs):
            r1 = g["get_data_from_fits"](str(py / "missing.fits"), header=True, return_n_extensions=True)
            r2 = g["get_data_from_fits"](str(py / "notfits.txt"), header=True, return_n_extensions=True)
        assert r1 == (str(py / "missing.fits"), None, 0) and r2 == (str(py / "notfits.txt"), None, 0)
        (rs / "notfits.txt").write_text("hello\n" * 600)
        code.append("drop(put); drop(out);")
        for name in ("missing.fits", "notfits.txt"):
            code.append(f"assert!(matches!(get_data_from_fits_py(Some(&d.join({json.dumps(name)})),0,\"lvm-dap\").unwrap(),FitsInput::Input));")
        code.append("}")
        with native_driver(None, "\n".join(code)) as run:
            raw = run((str(rs) + "\n").encode())
        want = np.concatenate(expected)
        got = np.frombuffer(raw[:want.size * 8], dtype=float)
        assert raw[want.size * 8:].decode().replace(str(rs), str(py)) == msgs.getvalue(), (raw[want.size * 8:], msgs.getvalue())
        assert got.size == want.size and np.array_equal(got.view("u8"), want.view("u8")), "data/wave mismatch"
        bad = []
        for p in sorted(py.glob("*.fits")):
            a, b = p.read_bytes(), (rs / p.name).read_bytes()
            if a != b:
                ha = [a[i:i + 80].decode() for i in range(0, 2880 * 2, 80)]
                hb = [b[i:i + 80].decode(errors="replace") for i in range(0, 2880 * 2, 80)]
                diff = [(i, x, y) for i, (x, y) in enumerate(zip(ha, hb)) if x != y][:4]
                bad.append((p.name, len(a), len(b), diff))
        if bad:
            for x in bad: print(x)
            sys.exit(1)
        n = sum(p.stat().st_size for p in py.glob("*.fits"))
        print(f"{len(list(py.glob('*.fits')))} FITS files from array_to_fits/write_img_header byte-identical ({n} bytes); "
              f"get_data_from_fits and get_wave_from_header bit-exact ({want.size} values); missing/non-FITS messages identical")


if __name__ == "__main__":
    main()
