#!/usr/bin/env bash
# Pilot for dap.py lines 520-548 (LSF mean, multi-component scan and continuum masks, scan columns).
# usage: pilot_make_masks.sh PYTHON REF DATA_ROOT OUTDIR
# Strong-list variants are derived in OUTDIR/derived from the reference _legacy list.
set -uo pipefail
E=$1; REF=$2; D=$3; O=$4; L=$REF/_legacy; S=$O/derived
mkdir -p "$O" "$S"; : > "$O/results.tsv"
grep -v Halpha $L/emission_lines_strong.LVM > $S/strong_noha.LVM
grep -v '\[NII\]\|\[OIII\]' $L/emission_lines_strong.LVM > $S/strong_nodoublets.LVM
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g; s/.*\\n//'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  OPENBLAS_NUM_THREADS=1 $E -I -W ignore tests/extra/trace_make_masks.py $REF $file $d/py "$@" > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace make-masks $file $d/rs "$@" > $d/rs.log 2>&1; rr=$?
  if [ $pr -eq 0 ] && [ $rr -eq 0 ]; then $E -I tests/extra/compare_replay.py $d/py $d/rs --json $d/compare.json > $d/compare.out && st=PASS || st=FAIL
  elif [ $pr -ne 0 ] && [ $rr -ne 0 ] && [ "$(tail -1 $d/py.log)" = "$(tail -1 $d/rs.log | f)" ]; then st=PASS-SAME-ERROR
  else st="MISMATCH py=$pr rs=$rr"; fi
  printf '%s\t%s\n' $name "$st" | tee -a $O/results.tsv; }
P="--el-file $L/emission_lines_strong.LVM --el-long $L/emission_lines_long_list.LVM"
PROD="$P --mask-file $L/mask_bands_LVM_sky.txt --sky-file $L/emission_lines_sky.LVM"
CLOUD="--cloud LMC:-58.2603:81.7397:100"
for fr in 0011XX/11111/60222/lvmSFrame-bin-00006109.fits 0011XX/11111/60177/lvmSFrame-bin-00003489.fits \
          0011XX/11111/60222/lvmSFrame-bin-00006101.fits 1028XX/1028080/60293/lvmSFrame-bin-00009379.fits; do
  n=$(basename $fr .fits | sed 's/.*-//'); F=$D/$fr
  run $n-prod $F $PROD $CLOUD
  run $n-nocloud $F $PROD
  run $n-gasz-differs $F $PROD --gas-z 0.0012 $CLOUD
done
F=$D/1028XX/1028080/60293/lvmSFrame-bin-00009379.fits
run gasz-none $F $PROD --gas-z none
run stage1-off $F $PROD $CLOUD --stage1 0
run nomaskval $F $PROD $CLOUD --mask-to-val 0
run nomask-nosky $F $P --mask-file none --sky-file none $CLOUD
run stellar-nan $F $PROD --stellar-z nan --gas-z 0.0009
run z-zero $F $PROD --stellar-z 0 --gas-z 0
run z-negative $F $PROD --stellar-z -0.002 --gas-z -0.0021
run settings-tight $F $PROD $CLOUD --scan-half 10 --sn-cut 2 --peak-nsigma 1.5 --mask-nsigma 1 --sigma-int 5
run settings-loose $F $PROD --scan-half 1200 --sn-cut 12 --peak-nsigma 6 --mask-nsigma 6 --sigma-int 90
run sncut-low $F $PROD $CLOUD --sn-cut 0.5
run cloud-smc-wide $F $PROD --cloud SMC:-400:400:300
run cloud-lv $F $PROD --cloud LV:-58:81:100
run cloud-narrow $F $PROD --cloud MagBridge:10:11:5
run strong-noha $F --el-file $S/strong_noha.LVM --el-long $L/emission_lines_long_list.LVM --mask-file none --sky-file none
run strong-nodoublets $F --el-file $S/strong_nodoublets.LVM --el-long $L/emission_lines_long_list.LVM --mask-file none --sky-file none $CLOUD
run err-halfrange $F $PROD --scan-half 5
run err-sncut $F $PROD --sn-cut 0
run err-prior-nan $F $PROD --gas-z nan
run err-cloud-reversed $F $PROD --cloud LMC:81:-58:100
run err-cloud-inf $F $PROD --cloud LMC:-inf:81:100
