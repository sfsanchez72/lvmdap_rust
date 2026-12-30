#!/bin/bash
# Rust port of Python c5c79ca (grid_self narrow grid + stellar_sigma), dev bundle, not released.
# usage: run.sh CASE NODE [LABEL]   CASE = YAML name in yaml/ (now, wide, now_fit3d, st25_fit3d, st25_grid); LABEL default sig200_st25_sn20_el1_r9. Slurm from the Slurm controller, 2 CPUs.
set -euo pipefail
case=$1; node=$2; l=${3:-sig200_st25_sn20_el1_r9}; D=/storage/LVM/lvmdap_rust/sim-gridself; R=/storage/sanchez/LVM/lvmdap_paper_2.1.6
P=${LVMDAP_RUST_PREFIX:-/storage/LVM/lvmdap_rust/dev/gridself-382ca9f}; W=$D/$case
mkdir -p $W/gaia; cp -a $R/gaia_cache/. $W/gaia/
CMD='set -euo pipefail; date; hostname; export LVMDAP_SOURCE_ROOT="$6" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; t0=$(date +%s); rc=0; "$2/lvm-dap-run" --yaml "$9" --rsp-file "$7" --rsp-nl-file "$8" --output-path "$3" --gaia-cache-dir "$5" --output-profile compact --fiber-workers 2 --catalog-cache "${10}" "$1" "$4" || rc=$?; date; echo "WALL $(( $(date +%s) - t0 )) s"; echo "EXIT $rc"; exit $rc'
ARGS=($R/sim_desi/input/lvmSFrame-$l.fits $P/bin $W $l $W/gaia $D/ref /storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-342.fits /storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits $D/yaml/$case.yaml $R/catalog/lvm_LV_galaxies_00006109.csv)
Q=$(printf '%q ' /bin/bash -c "$CMD" _ "${ARGS[@]}")
ssh -o BatchMode=yes the Slurm controller "bash -c $(printf '%q' "sbatch --parsable --partition=compute --nodes=1 --ntasks=1 --cpus-per-task=2 --threads-per-core=1 --mem=12G --nodelist=$node --job-name=LVMRUST_GSELF_$case --output=$W/slurm-%j.out --error=$W/slurm-%j.err --wrap=$(printf '%q' "$Q")")"
