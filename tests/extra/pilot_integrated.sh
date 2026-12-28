#!/usr/bin/env bash
# Pilot for dap.py lines 550-614 (integrated spectra, integrated repair, prepare_integrated_spectrum, flux scale).
# usage: pilot_integrated.sh PYTHON REF DATA_ROOT OUTDIR
set -uo pipefail
E=$1; REF=$2; D=$3; O=$4; L=$REF/_legacy
mkdir -p "$O"; : > "$O/results.tsv"
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g; s/.*\\n//'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  OPENBLAS_NUM_THREADS=1 $E -I -W ignore tests/extra/trace_integrated.py $REF $file $d/py "$@" > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace integrated $file $d/rs "$@" > $d/rs.log 2>&1; rr=$?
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
run sncut-all $F $PROD --sn-cut 1e9
run sncut-float $F $PROD --sn-cut 5.0
run sncut-negative $F $PROD --sn-cut -3
run z-zero $F $PROD --z 0 --auto-z-min -0.003 --auto-z-max 0.005
run fiberids-subset $F $PROD --integrated-fiberids 3,5,8,13,21,34,55,89
run fiberids-none-found $F $PROD --integrated-fiberids 100000,100001
run fiberids-two $F $PROD --integrated-fiberids 1,2
run fluxscale-given $F $PROD --flux-scale-org -2:5
run fluxscale-float $F $PROD --flux-scale-org -1.0:1.0
run fluxscale-half $F $PROD --flux-scale-org -1:2.5
run cw-fallback $F $PROD --negate-band 6390:6510
run we-fallback $F $PROD --negate-band 6400:6700
run nan-halpha $F $PROD --nan-band 6450:6680
run nan-quarter $F $PROD --nan-band 5000:7500
run err-halpha-outside $F $PROD --z 1.0
run err-autoz-empty $F $PROD --auto-z-min 10 --auto-z-max 10
