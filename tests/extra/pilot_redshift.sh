#!/usr/bin/env bash
# Pilot for dap.py lines 630-651 (estimate_integrated_redshift on the gas-weighted integrated spectrum), run after
# the integrated block 550-614. usage: pilot_redshift.sh PYTHON REF DATA_ROOT OUTDIR
set -uo pipefail
E=$1; REF=$2; D=$3; O=$4; L=$REF/_legacy
mkdir -p "$O"; : > "$O/results.tsv"
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g; s/.*\\n//'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  OPENBLAS_NUM_THREADS=1 $E -I -W ignore tests/extra/trace_integrated.py $REF $file $d/py "$@" --redshift 1 > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace integrated $file $d/rs "$@" --redshift 1 > $d/rs.log 2>&1; rr=$?
  if [ $pr -eq 0 ] && [ $rr -eq 0 ]; then $E -I tests/extra/compare_replay.py $d/py $d/rs --json $d/compare.json > $d/compare.out && st=PASS || st=FAIL
  elif [ $pr -ne 0 ] && [ $rr -ne 0 ] && [ "$(tail -1 $d/py.log)" = "$(tail -1 $d/rs.log | f)" ]; then st=PASS-SAME-ERROR
  else st="MISMATCH py=$pr rs=$rr"; fi
  nsol=$($E -I -c "import json,sys; h=json.load(open('$d/py/meta.json'))['header']; print(len(h.get('solutions',[])))" 2>/dev/null)
  printf '%s\t%s\tsolutions=%s\n' $name "$st" "$nsol" | tee -a $O/results.tsv; }
PROD="--el-file $L/emission_lines_strong.LVM --el-long $L/emission_lines_long_list.LVM --mask-file $L/mask_bands_LVM_sky.txt --sky-file $L/emission_lines_sky.LVM"
for fr in 0011XX/11111/60222/lvmSFrame-bin-00006109.fits 0011XX/11111/60177/lvmSFrame-bin-00003489.fits \
          0011XX/11111/60222/lvmSFrame-bin-00006101.fits 1028XX/1028080/60293/lvmSFrame-bin-00009379.fits; do
  n=$(basename $fr .fits | sed 's/.*-//'); F=$D/$fr
  run $n-prod $F $PROD
  run $n-wide-verbose $F $PROD --auto-z-min -0.003 --auto-z-max 0.01 --rz-params 5,15,21,5,2,1,150,1 --rz-verbose 1
done
F=$D/1028XX/1028080/60293/lvmSFrame-bin-00009379.fits
run auto-off $F $PROD --rz-auto 0
run gas-prior $F $PROD --gas-prior-z 0.0009
run mask-none $F $PROD --rz-mask none
run fallback-minmatch $F $PROD --rz-params 5,15,21,5,2,1,150,20 --rz-verbose 1
run fallback-threshold $F $PROD --rz-params 5,15,21,5,60,1,150,3
run fallback-wide $F $PROD --rz-params 5,15,21,5,60,1,150,2 --auto-z-min -0.003 --auto-z-max 0.01 --rz-verbose 1
run vtol-small $F $PROD --rz-params 5,15,21,5,2,1,0.5,3
run vtol-large $F $PROD --rz-params 5,15,21,5,2,1,2000,2 --auto-z-min -0.01 --auto-z-max 0.02 --rz-verbose 1
run ncut-huge $F $PROD --rz-params 5,15,21,5,2,1e9,150,3
run ncut-zero-iter0 $F $PROD --rz-params 3,5,21,0,1,0,15,3 --rz-verbose 1
run auto-off-noprior-nosol $F $PROD --rz-auto 0 --rz-params 5,15,21,5,2,1e9,150,3 --gas-prior-z 0.0011
run zrange-empty $F $PROD --auto-z-min 0.5 --auto-z-max 0.6
run nan-halpha $F $PROD --nan-band 6450:6680
run sncut-float $F $PROD --sn-cut 5.0 --rz-params 4,9,31,2,1.5,2,100,2 --rz-verbose 1
