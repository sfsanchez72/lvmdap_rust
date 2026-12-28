#!/usr/bin/env bash
# Pilot for dap.py lines 423-509 (fibre selection, general mask, line tagging, clusters).
# usage: pilot_prepare_fit_inputs.sh PYTHON REF DATA_ROOT DERIVED_DIR OUTDIR
# DERIVED_DIR comes from tests/extra/make_prepare_derived.py (built from frame 9379 and the reference _legacy files).
set -uo pipefail
E=$1; REF=$2; D=$3; S=$4; O=$5; L=$REF/_legacy
mkdir -p "$O"; : > "$O/results.tsv"
# Rust Debug output escapes a newline as \n; for multi-line exceptions compare the final line, as Python prints it
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g; s/.*\\n//'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  $E -I -W ignore tests/extra/trace_prepare_fit_inputs.py $REF $file $d/py "$@" > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace prepare-fit-inputs $file $d/rs "$@" > $d/rs.log 2>&1; rr=$?
  if [ $pr -eq 0 ] && [ $rr -eq 0 ]; then $E -I tests/extra/compare_replay.py $d/py $d/rs --json $d/compare.json > $d/compare.out && st=PASS || st=FAIL
  elif [ $pr -ne 0 ] && [ $rr -ne 0 ] && [ "$(tail -1 $d/py.log)" = "$(tail -1 $d/rs.log | f)" ]; then st=PASS-SAME-ERROR
  else st="MISMATCH py=$pr rs=$rr"; fi
  printf '%s\t%s\n' $name "$st" | tee -a $O/results.tsv; }
P="--el-file $L/emission_lines_strong.LVM --el-long $L/emission_lines_long_list.LVM"
PROD="$P --mask-file $L/mask_bands_LVM_sky.txt --sky-file $L/emission_lines_sky.LVM"
for fr in 0011XX/11111/60222/lvmSFrame-bin-00006109.fits 0011XX/11111/60177/lvmSFrame-bin-00003489.fits \
          0011XX/11111/60222/lvmSFrame-bin-00006101.fits 1028XX/1028080/60293/lvmSFrame-bin-00009379.fits; do
  n=$(basename $fr .fits | sed 's/.*-//'); F=$D/$fr
  run $n-prod $F $PROD
  run $n-nomaskval $F $PROD --mask-to-val 0
done
F=$D/1028XX/1028080/60293/lvmSFrame-bin-00009379.fits
ST="--el-file $L/emission_lines_strong.LVM"; NO="--mask-file none --sky-file none"; LONG="--el-long $L/emission_lines_long_list.LVM"
run nomask-nosky $F $P $NO
run sky-half $F $P --mask-file none --sky-file $L/emission_lines_sky.LVM --sky-half 1.5
run clusters-tight $F $PROD --max-span 75 --max-adj 25 --sigma-gas 2.5
run clusters-loose $F $PROD --max-span 1000 --max-adj 400 --sigma-gas 0.1
run deselected $S/deselected.fits $PROD
run deselected-nomaskval $S/deselected.fits $PROD --mask-to-val 0
run mask-edge $F $P --mask-file $S/mask_edge.txt --sky-file $S/sky_edge.txt
run mask-bad $F $P --mask-file $S/mask_bad.txt --sky-file none
run mask-reversed $F $ST $LONG --mask-file $S/mask_reversed.txt --sky-file none
run mask-inf $F $ST $LONG --mask-file $S/mask_inf.txt --sky-file none
run sky-bad $F $P --mask-file none --sky-file $S/sky_bad.txt
run sky-inf $F $ST $LONG --mask-file none --sky-file $S/sky_inf.txt
run long-crlf $F $ST --el-long $S/long_crlf.LVM $NO
run long-onetoken $F $ST --el-long $S/long_onetoken.LVM $NO
run long-badfloat $F $ST --el-long $S/long_badfloat.LVM $NO
run long-leadspace $F $ST --el-long $S/long_leadspace.LVM $NO
run long-longid $F $ST --el-long $S/long_longid.LVM $NO
run long-empty $F $ST --el-long $S/empty.LVM $NO
run strong-missing $F --el-file $S/strong_missing.LVM $LONG $NO
run strong-empty $F --el-file $S/empty.LVM $LONG $NO
