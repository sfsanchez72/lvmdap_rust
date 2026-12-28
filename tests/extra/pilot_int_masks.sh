#!/usr/bin/env bash
# Pilot for dap.py lines 694-705 (make_masks on the integrated spectrum), chained after 550-614 (and 630-651 where
# --redshift 1 is given). usage: pilot_int_masks.sh PYTHON REF DATA_ROOT OUTDIR
set -uo pipefail
E=$1; REF=$2; D=$3; O=$4; L=$REF/_legacy
mkdir -p "$O"; : > "$O/results.tsv"
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g; s/.*\\n//'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  OPENBLAS_NUM_THREADS=1 $E -I -W ignore tests/extra/trace_integrated.py $REF $file $d/py "$@" --int-masks 1 > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace integrated $file $d/rs "$@" --int-masks 1 > $d/rs.log 2>&1; rr=$?
  if [ $pr -eq 0 ] && [ $rr -eq 0 ]; then $E -I tests/extra/compare_replay.py $d/py $d/rs --json $d/compare.json > $d/compare.out && st=PASS || st=FAIL
  elif [ $pr -ne 0 ] && [ $rr -ne 0 ] && [ "$(tail -1 $d/py.log)" = "$(tail -1 $d/rs.log | f)" ]; then st=PASS-SAME-ERROR
  else st="MISMATCH py=$pr rs=$rr"; fi
  v=$($E -I -c "import numpy as np; print(np.round(np.fromfile('$d/py/M_velocities.bin'),2).tolist())" 2>/dev/null)
  printf '%s\t%s\t%s\n' $name "$st" "$v" | tee -a $O/results.tsv; }
PROD="--el-file $L/emission_lines_strong.LVM --el-long $L/emission_lines_long_list.LVM --mask-file $L/mask_bands_LVM_sky.txt --sky-file $L/emission_lines_sky.LVM"
GP="--gas-prior-z 0.0009375640589717304"
CLOUD="--cloud LMC:-58.2603:81.7397:100"
for fr in 0011XX/11111/60222/lvmSFrame-bin-00006109.fits 0011XX/11111/60177/lvmSFrame-bin-00003489.fits \
          0011XX/11111/60222/lvmSFrame-bin-00006101.fits 1028XX/1028080/60293/lvmSFrame-bin-00009379.fits; do
  n=$(basename $fr .fits | sed 's/.*-//'); F=$D/$fr
  run $n-prod $F $PROD $GP $CLOUD --redshift 1
  run $n-nocloud-noprior $F $PROD
done
F=$D/1028XX/1028080/60293/lvmSFrame-bin-00009379.fits
run prior-only $F $PROD $GP
run prior-offset $F $PROD --gas-prior-z 0.0012
run cloud-smc-wide $F $PROD $GP --cloud SMC:-400:400:300
run cloud-narrow $F $PROD $GP --cloud MagBridge:10:11:5
run half-narrow $F $PROD $GP --scan-half 50
run sn-low $F $PROD $GP --mm-sn-cut 1 --peak-nsigma 1.5 --mask-nsigma 2
run sn-high $F $PROD $GP --mm-sn-cut 1e6
run sigma-int $F $PROD $GP --sigma-int 80
run lv-subset $F $PROD $GP $CLOUD --integrated-fiberids 3,5,8,13,21,34,55,89
run nan-halpha $F $PROD $GP --nan-band 6450:6680
run err-half $F $PROD $GP --scan-half 5
run err-sn0 $F $PROD $GP --mm-sn-cut 0
run err-cloud-reversed $F $PROD $GP --cloud LMC:81:-58:100
run err-cloud-noprior $F $PROD $CLOUD
