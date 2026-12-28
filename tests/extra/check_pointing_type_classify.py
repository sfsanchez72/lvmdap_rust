"""Replay of the Rust ports of lvmdap._cmdline.pointing_type.classify and main (with py_json.dumps).

`in_services` (SIMBAD/NED, network) is a separate ledger item. Both sides replace it with the same stub, chosen
per case:
- no match;
- a SIMBAD match, or a NED match with a NaN redshift;
- a lookup exception, which main catches;
- an unrelated exception, which propagates.
The stub's calls (dec, radius, z_max) are logged and compared.

Inputs:
- the primary headers of the four binned SFrames (3489, 6101, 6109, 9379), and edited copies of them: Cloud
  footprints, a missing pointing, string-valued keys, a missing EXPOSURE/POSCIPA/OBJECT, and an exposure number
  that is not in the catalogue;
- the pinned seed catalogue and edited copies of it: is_lv rows, a missing column, a short row, an extra-field
  row, an empty file.

Cases cover the catalogue match by exposure number, the in_table and services matches, the appended row written
through atomic_write (a cache is created or updated), every catalogue error and main's argparse, radius and z_max
paths.

Compared: the return value or exception text; stdout (JSON); stderr; the stub call log; and every file under the
side's root (cache CSV and lock file, bytes).

usage: python3 check_pointing_type_classify.py REF BIN_ROOT
"""
import contextlib
import csv
import glob
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference as load  # noqa: E402

DRIVER = r'''
use std::io::{BufRead, Write};
use std::path::Path;
use lvmdap_rs::local_runner::MainResult;
use lvmdap_rs::pointing_type::{classify, lv_dict, pointing_type_main, JDict};
use lvmdap_rs::pyyaml_dump::{py_repr_value, PyVal};
fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn unhex(s: &str) -> String { String::from_utf8((0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()).unwrap() }
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "case" {
        // case kind svc log legacy home [header z radius cache seed | argv...]
        let (kind, svc, log) = (&args[2], args[3].clone(), args[4].clone());
        let legacy = &args[5];
        let environ = vec![("HOME".to_string(), args[6].clone())];
        let mut services = move |p: (f64, f64), r: f64, z: f64| -> Result<Option<JDict>, String> {
            let mut f = std::fs::OpenOptions::new().append(true).create(true).open(&log).unwrap();
            writeln!(f, "services dec={} radius={} z_max={}", lvmdap_rs::npcompat::py_repr_f64(p.1),
                     lvmdap_rs::npcompat::py_repr_f64(r), lvmdap_rs::npcompat::py_repr_f64(z)).unwrap();
            match svc.as_str() {
                "match" => Ok(Some(lv_dict(PyVal::Str("NGC 9999".into()), 0.00123, "simbad"))),
                "nan" => Ok(Some(lv_dict(PyVal::Str("UGC 1".into()), f64::NAN, "ned"))),
                "net" => Err("Network: HTTPSConnectionPool(host='simbad.cds.unistra.fr'): Read timed out.".into()),
                "other" => Err("KeyError: 'main_id'".into()),
                _ => Ok(None),
            }
        };
        let tag = if kind == "classify" {
            let h = lvmdap_rs::pyfits::read_hdus_raw(Path::new(&args[7])).unwrap().into_iter().next().unwrap().0;
            let (z, r): (f64, f64) = (args[8].parse().unwrap(), args[9].parse().unwrap());
            match classify(&h, Path::new(&args[10]), r, z, Path::new(&args[11]), &mut services) {
                Ok(d) => format!("RET {}", py_repr_value(&PyVal::Dict(d.into_iter().map(|(k, v)| (PyVal::Str(k), v)).collect())).unwrap()),
                Err(e) => format!("ERR {e}"),
            }
        } else {
            match pointing_type_main("lvm-dap-pointing-type", &args[7..], Path::new(legacy), &environ, &mut services) {
                MainResult::Return(c) => format!("RET {c}"),
                MainResult::Exit(c, o, e) => { print!("{o}"); eprint!("{e}"); format!("EXIT {c}") }
                MainResult::Exception(e) => format!("ERR {e}"),
            }
        };
        std::io::stdout().flush().unwrap();
        eprint!("\n@@RESULT {tag}");
        return;
    }
    let me = std::env::current_exe().unwrap();
    for l in std::io::stdin().lock().lines() {
        let l = l.unwrap();
        let a: Vec<String> = l.split('\t').map(unhex).collect();
        let o = std::process::Command::new(&me).arg("case").args(&a[1..]).current_dir(&a[0]).env_clear().output().unwrap();
        println!("{}\t{}", hex(&o.stdout), hex(&o.stderr));
        std::io::stdout().flush().unwrap();
    }
}
'''


class DALServiceError(Exception):
    pass


class RequestException(Exception):
    pass


class QueryTimeout(Exception):
    pass


class RemoteServiceError(Exception):
    pass


def python_env(ref, legacy, svc, log):
    g = {"argparse": __import__("argparse"), "csv": csv, "json": json, "math": math, "Path": Path, "sys": sys,
         "SkyCoord": SkyCoord, "fits": fits, "u": u, "np": np, "yaml": yaml,
         "DALServiceError": DALServiceError, "RequestException": RequestException, "QueryTimeout": QueryTimeout,
         "RemoteServiceError": RemoteServiceError, "LEGACY": Path(legacy), "SEED_CATALOG": Path(legacy) / "lvm_LV_galaxies.csv",
         "GENERIC_YAML": Path(legacy) / "lvm-dap_SN5_general_2.1.6.yaml"}
    from fcntl import LOCK_EX, flock
    g.update(LOCK_EX=LOCK_EX, flock=flock)
    from uuid import uuid4
    ga = {"uuid4": uuid4}
    load(str(ref), "lvmdap/gaia_live.py", {"atomic_write"}, ga)
    g["gaia_live"] = type("gaia_live", (), {"atomic_write": staticmethod(ga["atomic_write"])})
    gv = {"np": np}
    exec("CLOUD_FOOTPRINTS = (('LMC', 1, 81.28, -69.78, 12.0), ('SMC', 2, 13.19, -72.83, 6.0), "
         "('MagBridge', 5, 45.0, -73.5, 7.0))", gv)
    load(str(ref), "lvmdap/gaia_velocity_lookup.py", {"cloud_map_region"}, gv)
    g["cloud_map_region"] = gv["cloud_map_region"]
    src = (ref / "lvmdap/_cmdline/pointing_type.py").read_text()
    import ast
    g["__doc__"] = ast.get_docstring(ast.parse(src), clean=False)
    load(str(ref), "lvmdap/_cmdline/pointing_type.py",
         {"number", "lv_result", "other_result", "in_table", "classify", "main"}, g)

    def in_services(pointing, radius, z_max):
        with open(log, "a") as f:
            f.write(f"services dec={float(pointing.dec.deg)!r} radius={float(radius)!r} z_max={float(z_max)!r}\n")
        if svc == "match":
            return g["lv_result"]("NGC 9999", 0.00123, "simbad")
        if svc == "nan":
            return g["lv_result"]("UGC 1", math.nan, "ned")
        if svc == "net":
            raise RequestException("HTTPSConnectionPool(host='simbad.cds.unistra.fr'): Read timed out.")
        if svc == "other":
            raise KeyError("main_id")
        return None
    g["in_services"] = in_services
    return g


def tree(root):
    out = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if rel.startswith(("legacy", "hdr", "log")):
            continue
        out[rel] = p.read_bytes() if p.is_file() else b"<dir>"
    return out


def norm(s, root):
    return s.replace(str(root), "<R>")


def main():
    ref, broot = Path(sys.argv[1]), Path(sys.argv[2])
    frames = {Path(f).name.split("-")[-1].split(".")[0]: f for f in glob.glob(str(broot / "*/*/*/lvmSFrame-bin-*.fits"))}
    if len(frames) != 4:
        raise SystemExit(f"FAIL: inputs not found {sorted(frames)}")
    seed_text = (ref / "_legacy/lvm_LV_galaxies.csv").read_text()
    seed_lines = seed_text.splitlines(keepends=True)

    with tempfile.TemporaryDirectory() as tmp, native_driver(None, DRIVER) as drv:
        tmp = Path(tmp)
        hdrs = tmp / "headers"
        hdrs.mkdir()

        def header(name, src="00006101", **edit):
            h = fits.getheader(frames[src], 0)
            for k, v in edit.items():
                k = k.upper()
                if v is None:
                    if k in h:
                        del h[k]
                else:
                    h[k] = v
            p = hdrs / f"{name}.fits"
            fits.PrimaryHDU(header=h).writeto(p)
            return str(p)

        H = {k: header(k, k) for k in frames}
        H["lmc"] = header("lmc", poscira=80.0, poscide=-69.0)
        H["smc"] = header("smc", poscira=13.0, poscide=-72.5)
        H["bridge"] = header("bridge", poscira=45.0, poscide=-73.6)
        H["no_ra"] = header("no_ra", poscira=None)
        H["dec_100"] = header("dec_100", poscide=100.0)
        H["str_ra"] = header("str_ra", poscira="53.40548", poscide="-36.13507")
        H["bad_ra"] = header("bad_ra", poscira="n/a")
        H["new_exp"] = header("new_exp", exposure=999999)
        H["new_exp_str"] = header("new_exp_str", exposure="  999998 ")
        H["no_exp"] = header("no_exp", exposure=None)
        H["no_pa"] = header("no_pa", exposure=999997, poscipa=None, pa=12.5)
        H["no_pa_none"] = header("no_pa_none", exposure=999996, poscipa=None, pa=None, object=None, tile_id=None)
        H["exp_3601"] = header("exp_3601", exposure=3601)
        # 0.05 deg east of NGC1365 (outside a 0.0001 deg radius): no table match, the services stub is consulted
        H["offset"] = header("offset", exposure=999995, poscira=53.45548)
        H["offset_no_pa"] = header("offset_no_pa", exposure=999994, poscira=53.45548, poscipa=None, pa=12.5)
        H["offset_no_keys"] = header("offset_no_keys", exposure=999993, poscira=53.45548, poscipa=None, pa=None,
                                     object=None, tile_id=None)

        cats = {}

        def cat(name, text):
            cats[name] = text

        cat("seed_copy", seed_text)
        cat("is_lv_false", seed_lines[0].rstrip("\r\n") + ",is_lv\r\n" + "".join(
            l.rstrip("\r\n") + (",False\r\n" if ",6101," in l else ",true\r\n") for l in seed_lines[1:]))
        cat("z_too_big", seed_text.replace("NGC1365,53.40548,-36.13507,180.40750122070312,0.005457",
                                           "NGC1365,53.40548,-36.13507,180.40750122070312,0.05"))
        cat("no_expnum", seed_text.replace("tileid,mjd,expnum,", "tileid,mjd,exp_no,", 1))
        cat("short_row", seed_lines[0] + "11111,60179\r\n" + "".join(seed_lines[1:]))
        cat("extra_field", seed_lines[0] + "".join(seed_lines[1:5]) + "1,2,3,4,5,6,7,8,9,10,11,12,13\n" + "".join(seed_lines[5:]))
        cat("no_pa_col", "".join(",".join(c for i, c in enumerate(l.rstrip("\r\n").split(",")) if i != 8) + "\n" for l in seed_lines))
        cat("empty", "")
        cat("blank_header", "\n" + "".join(seed_lines[1:]))
        cat("name_missing", seed_text.replace("NGC1365,53.40548,-36.13507,180.40750122070312,0.005457,nan,NGC1365",
                                              "NGC1365,53.40548,-36.13507,180.40750122070312,0.005457"))

        cases = []

        def classify_case(name, hdr, cache="cache/lv.csv", z=0.0129, r=0.2683333333333333, svc="none", catalogue=None):
            cases.append((name, "classify", svc, catalogue, [hdr, repr(z), repr(r), cache]))

        def main_case(name, argv, svc="none", catalogue=None, setup=()):
            cases.append((name, "main", svc, catalogue, argv, setup))

        for k in ("00003489", "00006101", "00006109", "00009379"):
            classify_case(f"frame_{k}", H[k])
            classify_case(f"frame_{k}_svc_match", H[k], svc="match", r=0.001)
        for k in ("lmc", "smc", "bridge", "no_ra", "dec_100", "str_ra", "bad_ra", "no_exp"):
            classify_case(k, H[k])
        classify_case("in_table_match", H["new_exp"])
        classify_case("in_table_match_str_exp", H["new_exp_str"])
        classify_case("in_table_existing_cache", H["new_exp"], catalogue="seed_copy")
        classify_case("services_match_pa", H["offset_no_pa"], r=0.0001, svc="match")
        classify_case("services_match_no_keys", H["offset_no_keys"], r=0.0001, svc="match")
        classify_case("services_none", H["offset"], r=0.0001)
        classify_case("services_net", H["offset"], r=0.0001, svc="net")
        classify_case("services_other", H["offset"], r=0.0001, svc="other")
        classify_case("services_nan", H["offset"], r=0.0001, svc="nan")
        classify_case("expnum_is_lv_false", H["00006101"], catalogue="is_lv_false")
        classify_case("expnum_lv_true", H["exp_3601"], catalogue="is_lv_false")
        classify_case("expnum_z_too_big", H["00006101"], catalogue="z_too_big")
        classify_case("z_max_small", H["00006101"], z=0.001)
        classify_case("no_expnum_col", H["00006101"], catalogue="no_expnum")
        classify_case("no_expnum_col_no_exp", H["no_exp"], catalogue="no_expnum")
        classify_case("short_row", H["00006101"], catalogue="short_row")
        classify_case("extra_field_write", H["new_exp"], catalogue="extra_field")
        classify_case("no_pa_col_write", H["new_exp"], catalogue="no_pa_col")
        classify_case("empty_catalogue", H["00006101"], catalogue="empty")
        classify_case("blank_header", H["new_exp"], catalogue="blank_header")
        classify_case("name_missing_expnum", H["00006101"], catalogue="name_missing")
        classify_case("nested_cache", H["new_exp"], cache="a/b//c/lv.csv")
        classify_case("cache_dot", H["new_exp"], cache=".")
        classify_case("cache_noext", H["new_exp"], cache="cache/lvcat")

        main_case("help", ["-h"])
        main_case("no_args", [])
        main_case("missing_cache", [H["00006101"]])
        main_case("bad_float", [H["00006101"], "--catalog-cache", "c.csv", "--z-max", "small"])
        main_case("z_zero", [H["00006101"], "--catalog-cache", "c.csv", "--z-max", "0"])
        main_case("z_inf", [H["00006101"], "--catalog-cache", "c.csv", "--z-max", "inf"])
        main_case("radius_neg", [H["00006101"], "--catalog-cache", "c.csv", "--radius-deg=-1"])
        main_case("radius_nan", [H["00006101"], "--catalog-cache", "c.csv", "--radius-deg", "nan"])
        main_case("default_radius", [H["00006101"], "--catalog-cache", "c.csv"])
        main_case("default_radius_missing_key", [H["00006101"], "--catalog-cache", "c.csv"], setup=("noradius",))
        main_case("table_lv", [H["new_exp"], "--catalog-cache", "~/cache/lv.csv", "--radius-deg", "0.3"])
        main_case("abbrev", [H["new_exp"], "--catalog", "c.csv", "--rad", " 3e-1 ", "--z", "1_0e-3"])
        main_case("cloud", [H["lmc"], "--catalog-cache", "c.csv"])
        main_case("no_pointing", [H["no_ra"], "--catalog-cache", "c.csv"])
        main_case("network", [H["offset"], "--catalog-cache", "c.csv", "--radius-deg", "0.0001"], svc="net")
        main_case("nan_dump", [H["offset"], "--catalog-cache", "c.csv", "--radius-deg", "0.0001"], svc="nan")
        main_case("services_match", [H["offset"], "--catalog-cache", "c.csv", "--radius-deg", "0.0001"], svc="match")
        main_case("missing_file", ["nope.fits", "--catalog-cache", "c.csv"])
        main_case("unknown", [H["00006101"], "--catalog-cache", "c.csv", "--verbose"])

        lines, plans = [], []
        for spec in cases:
            name, kind, svc, catalogue, argv = spec[:5]
            setup = spec[5] if len(spec) > 5 else ()
            plan = {}
            for side in ("py", "rs"):
                root = tmp / name / side
                legacy = root / "legacy"
                legacy.mkdir(parents=True)
                (legacy / "lvm_LV_galaxies.csv").write_text(seed_text)
                gy = (ref / "_legacy/lvm-dap_SN5_general_2.1.6.yaml").read_text()
                if "noradius" in setup:
                    gy = re.sub(r"(?m)^gaia_radius:.*\n", "", gy)
                (legacy / "lvm-dap_SN5_general_2.1.6.yaml").write_text(gy)
                home = root / "home"
                home.mkdir()
                if catalogue is not None:
                    (root / "cache").mkdir()
                    (root / "cache/lv.csv").write_bytes(cats[catalogue].encode())
                log = root / "log.txt"
                plan[side] = (root, legacy, home, log)
            root, legacy, home, log = plan["rs"]
            if kind == "classify":
                hdr, z, r, cache = argv
                fields = [str(root), "classify", svc, str(log), str(legacy), str(home), hdr, z, r, cache,
                          str(legacy / "lvm_LV_galaxies.csv")]
            else:
                fields = [str(root), "main", svc, str(log), str(legacy), str(home), *argv]
            lines.append("\t".join(f.encode().hex() for f in fields))
            plans.append((name, kind, svc, argv, plan))
        outs = drv(("\n".join(lines) + "\n").encode()).decode().splitlines()
        same = 0
        for (name, kind, svc, argv, plan), line in zip(plans, outs):
            so, se = (bytes.fromhex(x).decode() for x in line.split("\t"))
            se, _, rres = se.rpartition("\n@@RESULT ")
            root, legacy, home, log = plan["py"]
            g = python_env(ref, legacy, svc, log)
            out, err = io.StringIO(), io.StringIO()
            saved = (os.getcwd(), sys.argv[0], os.environ.get("HOME"))
            try:
                os.chdir(root)
                sys.argv[0] = "/x/lvm-dap-pointing-type"
                os.environ["HOME"] = str(home)
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    try:
                        if kind == "classify":
                            hdr, z, r, cache = argv
                            res = f"RET {g['classify'](fits.getheader(hdr, 0), Path(cache), float(r), float(z))!r}"
                        else:
                            res = f"RET {g['main'](argv)}"
                    except SystemExit as exc:
                        res = f"EXIT {exc.code}"
                    except (DALServiceError, RequestException, QueryTimeout, RemoteServiceError) as exc:
                        # the Rust services callback reports the exceptions main catches as "Network: <str(exc)>"
                        res = f"ERR Network: {exc}"
                    except Exception as exc:  # noqa: BLE001
                        res = f"ERR {type(exc).__name__}: {exc}"
            finally:
                os.chdir(saved[0])
                sys.argv[0] = saved[1]
                os.environ["HOME"] = saved[2]
            rroot = plan["rs"][0]
            rlog = plan["rs"][3]
            got_py = (norm(res, root), norm(out.getvalue(), root), norm(err.getvalue(), root),
                      log.read_text() if log.exists() else None, {k: v for k, v in tree(root).items()})
            got_rs = (norm(rres, rroot), norm(so, rroot), norm(se, rroot),
                      rlog.read_text() if rlog.exists() else None, {k: v for k, v in tree(rroot).items()})
            if got_py != got_rs:
                for i, what in enumerate(("result", "stdout", "stderr", "services log", "files")):
                    if got_py[i] != got_rs[i]:
                        a, b = got_py[i], got_rs[i]
                        if isinstance(a, dict) and isinstance(b, dict):
                            keys = sorted(set(a) | set(b))
                            k = next(k for k in keys if a.get(k) != b.get(k))
                            a, b = (k, a.get(k)), (k, b.get(k))
                        raise SystemExit(f"FAIL {name} {what}:\nPython {a!r}\nRust   {b!r}")
            same += 1
            calls = (got_py[3] or "").count("services")
            print(f"same {name}: {got_py[0][:110]} | out {got_py[1].strip()[:80]!r} | files {len(got_py[4])} | services calls {calls}")
        print(f"pointing_type classify+main: {same} of {len(plans)} cases identical "
              "(result, stdout, stderr, services log, files)")
        if same != len(plans):
            raise SystemExit("FAIL: incomplete replay")


if __name__ == "__main__":
    main()
