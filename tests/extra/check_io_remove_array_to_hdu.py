"""Replay of pyFIT3D.common.io remove_isfile, clean_preview_results, clean_preview_results_files (src/pyio.rs) and
array_to_hdu (src/pyfits.rs) against the pinned Python.
Removal helpers: regular files, missing paths, directories, symlinks to files (the link is removed), dangling links,
and a file inside a read-only directory (PermissionError stops the sequence); final filesystem state and errno compared.
array_to_hdu: arrays of every dtype / dimensionality, new_card, header None / dict / the real LVM frame headers, string,
int and float labels, two clock values; the returned HDUList is written with writeto and compared byte for byte."""
import io, json, os, stat, sys, tempfile, types, shutil
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_pyfits import rv, img


def main():
    ref = sys.argv[1]
    clock = types.SimpleNamespace(now=0.0)
    g = {"np": np, "fits": fits, "copy": deepcopy, "datetime": datetime, "os": os, "sys": types.SimpleNamespace(argv=["x"]),
         "time": types.SimpleNamespace(time=lambda: clock.now), "__n_models_params__": 9, "__FWHM_to_sigma__": 0, "__version__": "pyPipe3D v1.1.5"}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"remove_isfile", "clean_preview_results", "clean_preview_results_files", "array_to_hdu",
                                                     "get_data_from_fits"}, g)
    # ---- removal helpers
    def layout(root):
        root.mkdir()
        (root / "a.txt").write_text("a"); (root / "b.txt").write_text("b"); (root / "dir").mkdir()
        (root / "target.txt").write_text("t"); os.symlink(root / "target.txt", root / "link.txt"); os.symlink(root / "nowhere", root / "dangling")
        (root / "ro").mkdir(); (root / "ro" / "f.txt").write_text("f"); os.chmod(root / "ro", stat.S_IRUSR | stat.S_IXUSR)
    names = ["a.txt", "b.txt", "dir", "target.txt", "link.txt", "dangling", "missing", "ro/f.txt"]
    seqs = [("remove_isfile", [n]) for n in names] + [
        ("clean_preview_results", ["a.txt", "dir", "link.txt", "missing", "b.txt"]),
        ("clean_preview_results_files", ["dangling", "a.txt", "ro/f.txt", "b.txt", "target.txt"]),
        ("clean_preview_results", ["missing", "ro/f.txt", "a.txt", "b.txt", "link.txt"]),
        ("clean_preview_results_files", ["a.txt", "b.txt", "target.txt", "link.txt", "dir"])]
    tmp = Path(tempfile.mkdtemp())
    want_fs = []
    for k, (fn, args) in enumerate(seqs):
        root = tmp / f"py{k}"; layout(root)
        p = [str(root / a) for a in args]
        try:
            if fn == "remove_isfile": g[fn](p[0])
            elif fn == "clean_preview_results": g[fn](types.SimpleNamespace(out_file=p[0], out_file_elines=p[1], out_file_single=p[2], out_file_coeffs=p[3], out_file_fit=p[4]))
            else: g[fn](*p)
            err = 0
        except OSError as e: err = e.errno
        state = [int(os.path.lexists(root / n)) for n in names]
        want_fs.append([err] + state)
    # ---- array_to_hdu
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    frames = [data / "m_lvmSCFrame-00006109.fits", data / "e_m_lvmSCFrame-00006109.fits"]
    gen = np.random.default_rng(627)
    arrays = {"f64_2d": gen.normal(size=(3, 5)), "f32_1d": gen.normal(size=7).astype("f4"), "i16_3d": gen.integers(-300, 300, (2, 3, 4)).astype("i2"),
              "i32_2d": gen.integers(-9, 9, (4, 2)).astype("i4"), "i64_1d": gen.integers(-9, 9, 5), "u8_2d": gen.integers(0, 255, (2, 2)).astype("u1")}
    nows = [1766400000.123456, 1766403600.0]
    code = ["use lvmdap_rs::pyfits::*; use std::path::Path; use std::io::Write;", "fn main(){let mut out=std::io::stdout().lock(); let ver=\"pyPipe3D v1.1.5\";",
            "let mut put=|b:&[u8]|{out.write_all(&(b.len() as u64).to_le_bytes()).unwrap(); out.write_all(b).unwrap();};"]
    want_hdu = []
    def call(label, arr, new_card, hdr_py, hdr_rs, now):
        clock.now = now
        h = g["array_to_hdu"](label, arr, new_card=new_card, header=hdr_py)
        b = io.BytesIO(); h.writeto(b); want_hdu.append(b.getvalue())
        code.append(f"put(&array_to_hdu(&{rv(label)},&{img(arr)},{str(new_card).lower()},{hdr_rs},false,true,ver,{now!r}).unwrap());")
    k = 0
    for name, arr in arrays.items():
        for new_card in (False, True):
            for label in ("SPEC", 7, 2.5):
                k += 1; call(label, arr, new_card, None, "HeaderArg::None", nows[k % 2])
    dct = {"CRVAL1": 3600.5, "BUNIT": "erg/s", "AAA": 3, "NPV": np.float64(2.5), "FLAG": True, "NI": np.int64(-4), "LABEL": "old"}
    dct_rs = "HeaderArg::Dict(&[" + ",".join(f"({json.dumps(a)}.to_string(),{rv(b)})" for a, b in dct.items()) + "])"
    call("dict", arrays["f64_2d"], False, dct, dct_rs, nows[0])
    for i, fr in enumerate(frames):
        arr_f, h = g["get_data_from_fits"](str(fr), header=True)
        hr = f"HeaderArg::Header(&mut get_data_from_fits(Path::new({json.dumps(str(fr))}),0).unwrap().1)"
        call(f"frame{i}", arr_f, False, h, hr, nows[i])
        call(f"frame{i}nc", arr_f, True, g["get_data_from_fits"](str(fr), header=True)[1], hr, nows[1 - i])
    # Rust driver: removal sequences run on fresh layouts made by Python just before the driver starts
    for k, (fn, args) in enumerate(seqs):
        layout(tmp / f"rs{k}")
    code.append("let names=" + json.dumps(names) + ";")
    for k, (fn, args) in enumerate(seqs):
        root = tmp / f"rs{k}"; p = [json.dumps(str(root / a)) for a in args]
        if fn == "remove_isfile": callrs = f"lvmdap_rs::pyio::remove_isfile(Path::new({p[0]}))"
        else: callrs = f"lvmdap_rs::pyio::{fn}([{','.join(f'Path::new({x})' for x in p)}])"
        code.append(f"{{let e = match {callrs} {{ Ok(()) => 0i64, Err(lvmdap_rs::pyio::PyIoError::Io(e)) => e.raw_os_error().unwrap() as i64, Err(_) => -1 }};"
                    f" let mut v = vec![e]; for n in names.iter() {{ v.push(std::fs::symlink_metadata(Path::new({json.dumps(str(root))}).join(n)).is_ok() as i64); }}"
                    " put(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());}")
    code.append("}")
    with native_driver(None, "\n".join(code)) as run:
        raw = run(b"")
    pos = 0; got = []
    while pos < len(raw):
        n = int.from_bytes(raw[pos:pos + 8], "little"); got.append(raw[pos + 8:pos + 8 + n]); pos += 8 + n
    for k in range(len(seqs)):
        for r in (tmp / f"py{k}", tmp / f"rs{k}"):
            if (r / "ro").exists(): os.chmod(r / "ro", stat.S_IRWXU)
    shutil.rmtree(tmp)
    got_hdu, got_fs = got[:len(want_hdu)], [list(np.frombuffer(x, "<i8")) for x in got[len(want_hdu):]]
    bad = [i for i, (a, b) in enumerate(zip(want_hdu, got_hdu)) if a != b]
    badfs = [k for k, (a, b) in enumerate(zip(want_fs, got_fs)) if a != b]
    if bad or badfs or len(got_hdu) != len(want_hdu):
        print("MISMATCH hdu", bad[:5], "fs", [(seqs[k], want_fs[k], got_fs[k]) for k in badfs[:3]]); sys.exit(1)
    errs = sum(1 for w in want_fs if w[0])
    print(f"io.remove_isfile / clean_preview_results / clean_preview_results_files: {len(seqs)} sequences identical (final filesystem state, {errs} PermissionError); "
          f"array_to_hdu: {len(want_hdu)} HDULists byte-identical after writeto ({sum(map(len, want_hdu))} bytes)")


if __name__ == "__main__":
    main()
