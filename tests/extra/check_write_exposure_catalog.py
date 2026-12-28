"""Replay of the Rust port of lvmdap._cmdline.local_runner.write_exposure_catalog (and src/py_csv.rs).

Inputs:
- the pinned seed catalogue _legacy/lvm_LV_galaxies.csv and the primary headers of the four binned SFrames
  (exposure 6101 has one catalogue row; 3489, 6109 and 9379 have none);
- the seed catalogue used through a missing `catalog` path;
- crafted CSVs for each branch of CPython's csv reader and DictReader/DictWriter: quoted commas, quotes and
  newlines; CR, LF and CRLF endings; blank lines; short and long rows; duplicate fieldnames; a missing target or
  expnum column; a UTF-8 BOM; empty and header-only files; a field over the size limit; an open quote at EOF; text
  after a closing quote;
- header variants (EXPOSURE int/float/str/missing; OBJECT missing/bool/padded) and an unwritable destination.

Compared: the outcome (or the exception class and message) and the destination file bytes, or its absence.

usage: python3 check_write_exposure_catalog.py REF BIN_ROOT
"""
import csv
import glob
import sys
import tempfile
from pathlib import Path

from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use std::path::Path;
use lvmdap_rs::local_runner::write_exposure_catalog;
use lvmdap_rs::pyfits::read_hdus_raw;
fn main() {
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<&str> = l.split('\t').collect();
        let h = read_hdus_raw(Path::new(a[2])).unwrap().remove(0).0;
        match write_exposure_catalog(Path::new(a[0]), Path::new(a[1]), &h, Path::new(a[3])) {
            Ok(()) => println!("OK"),
            Err(e) => println!("ERR\t{}", e.replace('\n', "\\n")),
        }
        std::io::stdout().flush().unwrap();
    }
}
'''

CSV_CASES = {
    "plain": "tileid,expnum,target,name\r\n1,6101,old,NGC1365\r\n2,6102,x,y\r\n",
    "quoted": 'expnum,target,note\n6101,"a,b","say ""hi"""\n',
    "multiline": 'expnum,target,note\n"6101","t","line1\nline2\rline3"\n',
    "cr_only": "expnum,target,x\r6101,t,1\r6102,u,2\r",
    "blank_lines": "expnum,target\n\n\n6101,t\n\n",
    "short_row": "expnum,target,x,y\n6101,t\n",
    "short_expnum": "a,b,expnum,target\n1,2\n",
    "long_row": "expnum,target\n6101,t,extra1,extra2\n",
    "dup_names": "expnum,target,expnum\n6101,t,6101\n",
    "dup_names_mismatch": "expnum,target,expnum\n6101,t,9999\n",
    "no_target": "expnum,name\n6101,n\n",
    "no_expnum": "exp,target\n6101,t\n",
    "bom": "\ufeffexpnum,target\n6101,t\n",
    "empty": "",
    "header_only": "expnum,target\n",
    "two_matches": "expnum,target\n6101,a\n 6101 ,b\n",
    "spaces": "expnum,target\n  6101\t,t\n",
    "open_quote_eof": 'expnum,target\n6101,"unterminated',
    "after_quote": 'expnum,target\n6101,"ab"cd\n',
    "no_newline_end": "expnum,target\n6101,t",
    "empty_fields": "expnum,target,a\n6101,,\n",
    "single_column": "expnum\n6101\n",
    "huge_field": "expnum,target,big\n6101,t," + "x" * 131073 + "\n",
    "nul_char": "expnum,target,n\n6101,t,a\x00b\n",
    "unicode": "expnum,target,name\n6101,t,Ñandú ✓\n",
    "first_line_blank": "\nexpnum,target\n6101,t\n",
    "trailing_comma": "expnum,target,\n6101,t,\n",
    "quote_newline_field": "expnum,target,q\n6101,t,\"a\r\nb\"\r\n",
}


def reference(ref, cat, dest, hdr, seed):
    # the pinned function source only (its module imports astroquery, which is not installed)
    from check_wls import reference as load
    g = {"csv": csv, "SEED_CATALOG": Path(seed), "Path": Path}
    load(str(ref), "lvmdap/_cmdline/local_runner.py", {"write_exposure_catalog"}, g)
    try:
        g["write_exposure_catalog"](Path(cat), Path(dest), fits.getheader(hdr))
    except Exception as exc:  # noqa: BLE001
        return f"ERR\t{type(exc).__name__}: {exc}".replace("\n", "\\n")
    return "OK"


def main():
    ref, root = Path(sys.argv[1]), Path(sys.argv[2])
    frames = sorted(glob.glob(str(root / "*/*/*/lvmSFrame-bin-*.fits")))
    seed = ref / "_legacy/lvm_LV_galaxies.csv"
    if len(frames) != 4 or not seed.is_file():
        raise SystemExit("FAIL: inputs not found")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hdr = {}
        for f in frames:
            h0 = fits.getheader(f)
            p = tmp / f"h_{h0['EXPOSURE']}.fits"
            fits.PrimaryHDU(header=h0).writeto(p)
            hdr[str(h0["EXPOSURE"])] = p
        base = fits.getheader(hdr["6101"])

        def variant(name, edit):
            h = base.copy()
            edit(h)
            p = tmp / f"hv_{name}.fits"
            fits.PrimaryHDU(header=h).writeto(p)
            return p
        hv = {
            "exp_float": variant("exp_float", lambda h: h.__setitem__("EXPOSURE", 6101.0)),
            "exp_str": variant("exp_str", lambda h: h.__setitem__("EXPOSURE", " 6101 ")),
            "exp_missing": variant("exp_missing", lambda h: h.remove("EXPOSURE")),
            "obj_missing": variant("obj_missing", lambda h: h.remove("OBJECT")),
            "obj_bool": variant("obj_bool", lambda h: h.__setitem__("OBJECT", True)),
            "obj_pad": variant("obj_pad", lambda h: h.__setitem__("OBJECT", "  NGC 1365  ")),
            "obj_float": variant("obj_float", lambda h: h.__setitem__("OBJECT", 1.5e-7)),
        }
        cases = []
        for e, p in hdr.items():                                # real catalogue, real headers
            cases.append((f"seed_{e}", str(seed), p))
            cases.append((f"missing_{e}", str(tmp / "nope.csv"), p))   # falls back to SEED_CATALOG
        for k, p in hv.items():
            cases.append((f"seed_{k}", str(seed), p))
        for name, text in CSV_CASES.items():
            c = tmp / f"{name}.csv"
            c.write_bytes(text.encode())
            cases.append((f"csv_{name}", str(c), hdr["6101"]))
            if name == "empty_fields":
                cases.append((f"csv_{name}_exp_missing", str(c), hv["exp_missing"]))
        empty_exp = tmp / "empty_exp.csv"
        empty_exp.write_bytes(b"expnum,target\n,t\n")
        cases.append(("csv_empty_expnum_vs_missing", str(empty_exp), hv["exp_missing"]))
        lines, plan = [], []
        for name, cat, h in cases:
            for side in ("py", "rs"):
                (tmp / side).mkdir(exist_ok=True)
            plan.append((name, cat, h))
            lines.append("\t".join([cat, str(tmp / "rs" / f"{name}.csv"), str(h), str(seed)]))
        # unwritable destination (directory does not exist)
        plan.append(("dest_missing_dir", str(seed), hdr["6101"]))
        lines.append("\t".join([str(seed), str(tmp / "rs/none/x.csv"), str(hdr["6101"]), str(seed)]))
        with native_driver(None, DRIVER) as drv:
            outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
        same = 0
        for (name, cat, h), rs in zip(plan, outs):
            dpy = tmp / ("py/none/x.csv" if name == "dest_missing_dir" else f"py/{name}.csv")
            drs = tmp / ("rs/none/x.csv" if name == "dest_missing_dir" else f"rs/{name}.csv")
            py = reference(ref, cat, dpy, h, seed)
            py = py.replace(str(tmp / "py"), "<D>")
            rs = rs.replace(str(tmp / "rs"), "<D>")
            bpy = dpy.read_bytes() if dpy.exists() else None
            brs = drs.read_bytes() if drs.exists() else None
            if py != rs or bpy != brs:
                raise SystemExit(f"FAIL {name}: Python {py!r} {bpy!r}\n          Rust   {rs!r} {brs!r}")
            same += 1
            print(f"same {name}: {py[:110]} | {len(bpy) if bpy is not None else 'no file'}")
        print(f"write_exposure_catalog: {same} of {len(plan)} cases identical (outcome, error text, destination bytes)")
        if same != len(plan) or len(plan) < 40:
            raise SystemExit("FAIL: incomplete replay")


if __name__ == "__main__":
    main()
