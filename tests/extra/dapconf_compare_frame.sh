#!/bin/bash
# Compare a finished Python/Rust lvm-dap-conf pair of one frame and make its figures.
# Usage: tests/extra/dapconf_compare_frame.sh runs/dapconf-NNNN LABEL
#   runs/dapconf-NNNN/{py,rs}/ hold the products; LABEL is the product label (dap-rsp342-sn5-0000NNNN).
# Writes cmp_py_vs_rs.{txt,json} and cmp_summary.{txt,json} in the run directory and the figures in
# port/figures/<run directory name>/ (picked up by the dashboard), with the DR20 Helix notebook figures of the main
# .dap.fits.gz products in port/figures/<run directory name>/helix/ (lvmdap_helix_figures.py; the stellar PDFs use the
# rsp-file of rs.yaml). Sequential, two CPUs, low priority.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=${1%/}
LABEL=$2
NAME=$(basename "$D")
PIN=$HOME/sda2/code/python/lvmdap_rust_env/py312/bin/python3          # pinned reference environment
PLOT=${DAPCONF_PLOT_PYTHON:-$HOME/miniconda3/envs/lvmdap-2.1.5/bin/python3}  # matplotlib (absent from the pinned env)
RUN="nice -n 19 taskset -c 0,1"
$RUN "$PIN" -W ignore tests/extra/cmp_dap_products.py "$D/py" "$D/rs" --json "$D/cmp_py_vs_rs.json" > "$D/cmp_py_vs_rs.txt" 2>&1 || true
$RUN "$PIN" tests/extra/cmp_dap_summary.py "$D/py" "$D/rs" --json "$D/cmp_summary.json" > "$D/cmp_summary.txt" 2>&1
$RUN "$PLOT" -s tests/extra/dap_compare_figures.py "$D/py" "$D/rs" "$LABEL" "port/figures/$NAME"
RSP=$(sed -n 's/^rsp-file: *//p' "$D/rs.yaml" | head -1)
$RUN "$PLOT" -s tests/extra/lvmdap_helix_figures.py "$D/py/$LABEL.dap.fits.gz" "$D/rs/$LABEL.dap.fits.gz" \
    --out "port/figures/$NAME/helix" ${RSP:+--rsp "$RSP"} > "$D/helix_figures.log" 2>&1 || echo "helix figures failed: see $D/helix_figures.log"
grep '^TOTAL' "$D/cmp_summary.txt"
