#!/bin/bash
# Console scripts of the pinned Python reference (pyproject [tool.poetry.scripts]) in a separate bin directory, for
# lvm-dap-run comparisons: local_runner.main launches its subcommands from Path(sys.executable).parent, so the
# directory holds a python3 symlink to the pinned interpreter plus one wrapper per entry point.
# The pinned environment is not modified: astroquery/pyvo (imported by pointing_type) come from OVERLAY, a
# directory of links that is put on sys.path after the reference tree. The wrappers install mpl_stub (the pinned
# environment has no matplotlib) and report on stderr any use of the stub.
# OVERLAY holds links to the packages astroquery 0.4.12, pyvo 1.10.0, requests 2.34.2 (the poetry.lock versions) and
# their dependencies (urllib3, idna, certifi, charset_normalizer, bs4, html5lib, keyring, webencodings, soupsieve,
# jaraco, more_itertools) from a separate environment that has them.
# usage: make_pyrun_bin.sh PYTHON REF OVERLAY OUT
set -eu
PY=$1; REF=$(realpath "$2"); OVERLAY=$(realpath "$3"); OUT=$4
EXTRA=$(dirname "$(realpath "$0")")
mkdir -p "$OUT"; OUT=$(realpath "$OUT")
ln -sfn "$PY" "$OUT/python3"
for spec in lvm-dap-run=lvmdap._cmdline.local_runner:main \
            lvm-dap-conf=lvmdap._cmdline.dap:_dap_yaml \
            lvm-dap-yaml-set-z=lvmdap._cmdline.set_dap_redshift:_main \
            lvm-dap-pointing-type=lvmdap._cmdline.pointing_type:main \
            lvm-dap-clean-st-mw=lvmdap._cmdline.dap_clean_st_mw:main; do
    name=${spec%%=*}; target=${spec#*=}; mod=${target%%:*}; fn=${target#*:}
    cat > "$OUT/$name" <<EOF
#!$OUT/python3 -s
import sys
sys.path[:0] = ['$REF', '$EXTRA']
sys.path.append('$OVERLAY')
import mpl_stub
mpl_stub.install()
from $mod import $fn
mpl_stub.arm()
try:
    r = $fn()
finally:
    if mpl_stub.USED:
        print('# MPL_STUB_USED', mpl_stub.USED, file=sys.stderr, flush=True)
sys.exit(r)
EOF
    chmod +x "$OUT/$name"
done
