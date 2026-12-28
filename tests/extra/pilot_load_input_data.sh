#!/usr/bin/env bash
# Stage-1 pilot for load_input_data (LVM-frame branch): reference vs Rust on real SFrames and derived files.
# usage: pilot_load_input_data.sh PYTHON REF DATA_ROOT DERIVED_DIR OUTDIR
set -uo pipefail
E=$1; REF=$2; D=$3; S=$4; O=$5
mkdir -p "$O"; : > "$O/results.tsv"
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  $E -I -W ignore tests/extra/trace_load_input_data.py $REF $file $d/py "$@" > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace load-input-data $file $d/rs "$@" > $d/rs.log 2>&1; rr=$?
  if [ $pr -eq 0 ] && [ $rr -eq 0 ]; then $E -I tests/extra/compare_replay.py $d/py $d/rs --json $d/compare.json > $d/compare.out && st=PASS || st=FAIL
  elif [ $pr -ne 0 ] && [ $rr -ne 0 ] && [ "$(tail -1 $d/py.log)" = "$(tail -1 $d/rs.log | f)" ]; then st=PASS-SAME-ERROR
  else st="MISMATCH py=$pr rs=$rr"; fi
  printf '%s\t%s\n' $name "$st" | tee -a $O/results.tsv; }
for fr in 0011XX/11111/60222/lvmSFrame-bin-00006109.fits 0011XX/11111/60177/lvmSFrame-bin-00003489.fits \
          0011XX/11111/60222/lvmSFrame-bin-00006101.fits 1028XX/1028080/60293/lvmSFrame-bin-00009379.fits; do
  n=$(basename $fr .fits | sed 's/.*-//'); F=$D/$fr
  run $n-prod $F
  run $n-nomask $F --mask-to-val 0
  run $n-sky $F --sky-hack 1
  run $n-trim $F --nx 3000:9000 --ny 5:60
  run $n-negtrim $F --nx -2000:-10 --ny -30:-1
  run $n-scale $F --flux-scale 1 --sigma-gas 2.5
done
run der-no-lsf $S/no_lsf.fits --sigma-gas 1.7
run der-wl-metres $S/wl_metres.fits
run der-bad-fibres $S/bad_fibres.fits
run der-bad-fibres-nomask $S/bad_fibres.fits --mask-to-val 0
run der-bad-fibres-trim $S/bad_fibres.fits --nx 500:700 --ny 0:20
run der-all-bad $S/all_bad.fits
