"""Replay tools.list_eml_compare on real peaks against the real LVM line lists.

Peaks come from the pinned peak_finder on chunks of the example LVM frame (both fibers); the
reference lists are the shipped LVM long/strong/sky lists plus edge files (comments, names on only
some lines, empty, underscores, CRLF). Redshifts 0, small and a crossmatch-like scan; abs_max_dist
2, 4, 10, plus tie-heavy peak lists (duplicated and equidistant peaks). Since D8 the NumPy argsort
tie order is replicated, so every call must be bit-identical, including verbose output.
"""
import contextlib
import io
import json
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference


def has_ties(a):
    a = np.asarray(a, float)
    return a.size != np.unique(a).size or np.isnan(a).any()


def main():
    ref = sys.argv[1]
    g = {"np": np, "copy": deepcopy, "sys": sys, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder", "list_eml_compare"}, g)
    leg = Path(ref) / "_legacy"
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    f = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(f.shape[1])
    code = ["use lvmdap_rs::redshift::*; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
            "let mut bin:Vec<u8>=Vec::new(); let put=|b:&mut Vec<u8>,v:&[f64]|{for x in v {b.extend_from_slice(&x.to_ne_bytes());}};",
            "let mut names:Vec<String>=Vec::new();"]
    want, wnames, out = [], [], io.StringIO()
    nref = nok = ntied = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        lists = {k: (leg / k).read_text() for k in ("emission_lines_long_list_LVM.txt", "emission_lines_strong_261119.LVM",
                                                    "emission_lines_sky.LVM")}
        lists["partial.txt"] = "# x\n6562.85 Ha\n6583.45\n4861.36 Hb\n\n"
        lists["empty.txt"] = "# none\n"
        lists["under.txt"] = "6_562.85 Ha\r\n4861.36 Hb\r\n#c\r\n5006.84 OIII extra\r\n"
        lists["dup.txt"] = "6562.85 Ha\n6562.85 Ha2\n"
        for k, v in lists.items():
            (tmp / k).write_bytes(v.encode())
        chunks = [(0, 3650, 4300), (1, 4300, 5200), (0, 6400, 6800), (1, 6400, 6800), (0, 8500, 9800), (1, 3600, 3700)]
        peak_sets = []
        for fib, a, b in chunks:
            m = (wl > a) & (wl < b)
            _, _, wh, _ = g["peak_finder"](wl[m], f[fib, m], 1, peak_threshold=2, dmin=1)
            peak_sets.append([float(x) for x in wh])
        base = peak_sets[2]
        peak_sets.append(base + base[:5])                                   # duplicated peaks
        peak_sets.append(sorted(base + [6562.85 - 1.5, 6562.85 + 1.5, 6583.45 - 2.0, 6583.45 + 2.0]))  # equidistant peaks
        for peaks in peak_sets:
            for k in lists:
                for z, dmax, verbose in ((0, 4, 1), (0.0012, 2, 0), (-0.0005, 10, 1)):
                    nref += 1
                    pos = out.tell()
                    try:
                        with contextlib.redirect_stdout(out):
                            r = g["list_eml_compare"](peaks, str(tmp / k), redshift=z, abs_max_dist_AA=dmax, verbose=verbose)
                        tag = 0.0
                    except ValueError:
                        r, tag = None, 2.0
                    tied = has_ties(peaks) or k == "dup.txt"
                    if not tied and r is not None:
                        refw = np.sort([float(l.split()[0].replace("_", "")) for l in lists[k].splitlines()
                                        if l.strip() and not l.startswith("#")])
                        d = np.sort(np.abs(refw[:, None] - np.asarray(peaks)[np.argsort(peaks)] / (1 + z)), axis=1)
                        tied = any(has_ties(row) for row in d) or any(has_ties(col) for col in d.T)
                    ntied += tied
                    if False:
                        want.append(9.0)
                        out.seek(pos); out.truncate(pos)  # Rust refuses before printing anything
                    else:
                        nok += 1
                        want.append(tag)
                        if r is not None:
                            want += [len(r[0])] + list(map(float, r[0])) + list(map(float, r[1])) + list(map(float, r[2])) + [float(len(r) == 4)]
                            if len(r) == 4: wnames += list(r[3])
                    code.append(f"match list_eml_compare(&{json.dumps(peaks)},&d.join({json.dumps(k)}),{float(z)!r},{float(dmax)!r},{verbose}) {{"
                                "Ok(r)=>{put(&mut bin,&[0.0,r.final_wave.len() as f64]); put(&mut bin,&r.final_wave);"
                                "put(&mut bin,&r.ifinal_assoc_peaks.iter().map(|&i| i as f64).collect::<Vec<_>>()); put(&mut bin,&r.final_assoc_peaks);"
                                "put(&mut bin,&[r.names.is_some() as i32 as f64]); if let Some(n)=r.names {names.extend(n);}}"
                                "Err(e) if e.contains(\"not replicated\")=>put(&mut bin,&[9.0]), Err(e) if e.starts_with(\"ValueError\")=>put(&mut bin,&[2.0]),"
                                "Err(e)=>panic!(\"{e}\")}")
        code.append("std::fs::write(d.join(\"bin\"),bin).unwrap(); std::fs::write(d.join(\"names\"),names.join(\"\\n\")).unwrap();}")
        with native_driver(None, "\n".join(code)) as run:
            sout = run((str(tmp) + "\n").encode()).decode()
        got = np.frombuffer((tmp / "bin").read_bytes(), dtype=float)
        want = np.array(want, float)
        assert got.size == want.size, (got.size, want.size)
        assert np.array_equal(got.view("u8"), want.view("u8")), np.flatnonzero(got.view("u8") != want.view("u8"))[:5]
        gn = (tmp / "names").read_text()
        assert gn == "\n".join(wnames), (gn[:200], wnames[:5])
        assert nok == nref
        print(f"list_eml_compare: {nref} calls compared value-for-value ({ntied} with argsort ties or NaN, D8), "
              f"{want.size} values, {len(wnames)} names; stdout compared below")
        return sout, out.getvalue()


if __name__ == "__main__":
    s, p = main()
    if s != p:
        import difflib
        print("".join(list(difflib.unified_diff(p.splitlines(True), s.splitlines(True)))[:30])); sys.exit(1)
    print(f"stdout identical ({len(s)} chars)")
