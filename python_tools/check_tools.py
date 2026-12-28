"""Offline check of the Python tools: pinned hashes, launcher shim, and the imports each tool needs.

usage: python3 python_tools/check_tools.py
Exits non-zero if a pinned file changed, if the shim cannot provide lvmdap.production_products, or if a tool does not
compile. Tools whose GUI dependencies (matplotlib, tkinter) are missing are reported as skipped, not run.
"""
import hashlib
import importlib.util
import py_compile
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAP = {"cmdline_tools/": "", "lvmdap/": "_lvmdap_min/lvmdap/"}
bad = 0
for line in (HERE / "PINNED_SHA256.txt").read_text().splitlines():
    digest, name = line.split()
    local = next(HERE / (v + name[len(k):]) for k, v in MAP.items() if name.startswith(k))
    if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
        print("CHANGED", local); bad += 1
for tool in ("LVMview_SFrame.py", "LVMview_DAP_cube.py", "LVMview_DAP_model.py", "LVMcompare_two_DAP_files.py"):
    py_compile.compile(str(HERE / tool), doraise=True)
probe = ("import sys; sys.path.insert(0, %r); import lvmdap, lvmdap.production_products as p; "
         "print(lvmdap.__version__, len(p.MODEL_INTERNAL_NAMES))") % str(HERE / "_lvmdap_min")
r = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True)
print("shim:", r.stdout.strip() or r.stderr.strip()[-300:])
bad += r.returncode != 0
missing = [m for m in ("matplotlib", "tkinter", "scipy", "astropy") if importlib.util.find_spec(m) is None]
print("GUI run skipped, missing:" if missing else "all tool dependencies importable", " ".join(missing))
sys.exit(1 if bad else 0)
