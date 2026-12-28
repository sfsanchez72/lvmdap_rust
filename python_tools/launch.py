#!/usr/bin/env python3
"""Run one of the LVM-DAP 2.1.6 tkinter tools from this repository.

usage: python3 python_tools/launch.py TOOL.py [tool arguments...]

The tools are verbatim copies of the pinned LVM-DAP 2.1.6 scripts (PINNED_SHA256.txt). Three of them import the
Python `lvmdap` package:
  * `lvmdap.production_products` (LVMview_DAP_cube.py, LVMview_DAP_model.py) - required;
  * `lvmdap.dap_tools.read_DAP_file` (LVMview_DAP_model.py, LVMcompare_two_DAP_files.py) - optional: without it the
    tools use their own simplified DAP reader.
If a full `lvmdap` (LVM-DAP 2.1.6) is importable, it is used unchanged. Otherwise this launcher puts
`_lvmdap_min/` first on sys.path: a minimal package with the pinned `lvmdap/__init__.py` and
`lvmdap/production_products.py` only (verbatim). `lvmdap.dap_tools` is then absent, so the optional import falls back
as the tools intend.
"""
import importlib.util
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = ("LVMview_SFrame.py", "LVMview_DAP_cube.py", "LVMview_DAP_model.py", "LVMcompare_two_DAP_files.py")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in TOOLS:
        sys.exit("usage: launch.py {" + ",".join(TOOLS) + "} [args...]")
    tool = HERE / sys.argv[1]
    if importlib.util.find_spec("lvmdap") is None:
        sys.path.insert(0, str(HERE / "_lvmdap_min"))
        print("# lvmdap not installed: using python_tools/_lvmdap_min (production_products only)", file=sys.stderr)
    sys.argv = [str(tool)] + sys.argv[2:]
    runpy.run_path(str(tool), run_name="__main__")


if __name__ == "__main__":
    main()
