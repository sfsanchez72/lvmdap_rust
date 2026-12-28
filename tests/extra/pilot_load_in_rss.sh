#!/usr/bin/env bash
# Stage-1 pilot for load_in_rss: Python reference vs Rust on real generic RSS files plus derived branch files.
# usage: pilot_load_in_rss.sh PYTHON REF OUTDIR IC342_DIR SHARED_DIR DERIVED_DIR
# Derived files come from tests/extra/make_in_rss_derived.py (built from the real IC342 RSS).
set -uo pipefail
E=$1; REF=$2; O=$3; IC=$4; SH=$5; S=$6
mkdir -p "$O"; : > "$O/results.tsv"
f(){ sed 's/^Error: "//; s/"$//; s/\\"/"/g'; }
run() { name=$1; file=$2; shift 2; d=$O/$name; mkdir -p $d
  $E -I -W ignore tests/extra/trace_load_lvm_rss.py --in-rss $REF $file $d/py "$@" > $d/py.log 2>&1; pr=$?
  target/release/lvmdap-trace load-in-rss $file $d/rs "$@" > $d/rs.log 2>&1; rr=$?
  if [ $pr -eq 0 ] && [ $rr -eq 0 ]; then $E -I tests/extra/compare_replay.py $d/py $d/rs --json $d/compare.json > $d/compare.out && st=PASS || st=FAIL
  elif [ $pr -ne 0 ] && [ $rr -ne 0 ] && [ "$(tail -1 $d/py.log)" = "$(tail -1 $d/rs.log | f)" ]; then st=PASS-SAME-ERROR
  else st="MISMATCH py=$pr rs=$rr"; fi
  printf '%s\t%s\n' $name "$st" | tee -a $O/results.tsv; }
run real-ic342-prod $IC/IC342.RSS.fits.gz --get-lsf 1 --get-mask 1
run real-ic342-default $IC/IC342.RSS.fits.gz
run real-ic342-trim $IC/IC342.RSS.fits.gz --get-lsf 1 --get-mask 1 --nx 100:4000 --ny 10:200
run real-ic342-neg $IC/IC342.RSS.fits.gz --get-mask 1 --nx -500:-1 --ny -30:-2
run real-ic342-scale1 $IC/IC342.RSS.fits.gz --flux-scale 1 --m2a 10
run real-eic342 $IC/eIC342.RSS.fits.gz --get-lsf 1 --get-mask 1
run real-shared-nhdu1 $SH/shared_rss.fits --nhdu 1 --get-lsf 1 --get-mask 1
run real-shared-nhdu1-trim $SH/shared_rss.fits --nhdu 1 --get-lsf 1 --get-mask 1 --nx 4000:9000 --ny 2:9
run real-shared-masked-lsf $SH/masked_lsf/shared_rss.fits --nhdu 1 --get-lsf 1 --get-mask 1
run real-shared-nhdu0-error $SH/shared_rss.fits --get-lsf 1 --get-mask 1
run real-missing-file $SH/does_not_exist.fits
run der-f32-err $S/ic342_f32_err.fits --get-lsf 1 --get-mask 1
run der-f32-err-trim $S/ic342_f32_err.fits --get-lsf 1 --get-mask 1 --nx 7:3000 --ny -100:300
run der-f32-noerr $S/ic342_f32_noerr.fits --get-lsf 1 --get-mask 1
run der-f32-noerr-scale $S/ic342_f32_noerr.fits --flux-scale 3.7 --m2a 0.1
run der-err-wins $S/ic342_both.fits
run der-badlsf-error $S/ic342_badlsf.fits --get-lsf 1
