#!/usr/bin/env bash
# Stage-1 pilot for load_LVM_rss: Python reference vs Rust on real binned SFrames, plus negative controls.
# usage: pilot_load_lvm_rss.sh PYTHON REF DATA_ROOT OUTDIR
set -uo pipefail
E=$1; REF=$2; D=$3; O=$4
mkdir -p "$O"; : > "$O/results.tsv"
frames=(0011XX/11111/60222/lvmSFrame-bin-00006109.fits 0011XX/11111/60177/lvmSFrame-bin-00003489.fits
        0011XX/11111/60222/lvmSFrame-bin-00006101.fits 1028XX/1028080/60293/lvmSFrame-bin-00009379.fits)
cases=("prod|--get-lsf 1 --get-mask 1 --sky-hack 1"
       "nosky|--get-lsf 1 --get-mask 1 --sky-hack 0"
       "defaults|"
       "ny-sub|--get-lsf 1 --get-mask 1 --ny 3:17"
       "ny-neg|--get-lsf 1 --get-mask 1 --ny -20:-3"
       "ny-over|--get-mask 1 --ny 100:500"
       "nx-sub|--get-lsf 1 --get-mask 1 --nx 4000:9000"
       "nx-over|--get-mask 1 --nx -300:20000"
       "nx-ny|--get-lsf 1 --get-mask 1 --nx 0:5500 --ny 50:60"
       "scale1|--get-mask 1 --flux-scale 1"
       "m2a10|--get-mask 1 --m2a 10")
fail=0
for fr in "${frames[@]}"; do
  ex=$(basename "$fr" .fits | sed 's/.*-//')
  for c in "${cases[@]}"; do
    name=${c%%|*}; args=${c#*|}
    d="$O/$ex/$name"; mkdir -p "$d"
    "$E" -I -W ignore tests/extra/trace_load_lvm_rss.py "$REF" "$D/$fr" "$d/py" $args > "$d/py.log" 2>&1; pr=$?
    target/release/lvmdap-trace load-lvm-rss "$D/$fr" "$d/rs" $args > "$d/rs.log" 2>&1; rr=$?
    if [ $pr -ne 0 ] || [ $rr -ne 0 ]; then
      st="py=$pr rs=$rr"; [ $pr -ne 0 ] && [ $rr -ne 0 ] && st="both-error" || fail=1
    else
      "$E" -I tests/extra/compare_replay.py "$d/py" "$d/rs" --json "$d/compare.json" > "$d/compare.out" && st=PASS || { st=FAIL; fail=1; }
    fi
    printf '%s\t%s\t%s\n' "$ex" "$name" "$st" >> "$O/results.tsv"
  done
done
# Negative controls on 6109/prod: each perturbation of the Rust output must be detected.
"$E" -I - "$O/00006109/prod" "$O/negative.tsv" <<'PY'
import json, os, shutil, subprocess, sys, numpy as np
base, out = sys.argv[1], sys.argv[2]
rows = []
def perturb(name, fn):
    d = os.path.join(os.path.dirname(base), "neg-" + name); shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(base, "rs"), d)
    fn(d)
    r = subprocess.run([sys.executable, "-I", "tests/extra/compare_replay.py", os.path.join(base, "py"), d], capture_output=True)
    rows.append((name, "DETECTED" if r.returncode == 1 else "MISSED"))
def arr(d, k):
    m = json.load(open(os.path.join(d, "meta.json")))["arrays"][k]
    return np.fromfile(os.path.join(d, k + ".bin"), dtype=np.dtype(m["dtype"]).newbyteorder("<")).reshape(m["shape"])
def save(d, k, a): a.tofile(os.path.join(d, k + ".bin"))
def rowswap(d):
    for k in ("flux", "eflux", "lsf", "mask"):
        a = arr(d, k); a[[0, 1]] = a[[1, 0]]; save(d, k, a)
def offbyone(d):
    for k in ("flux", "eflux", "lsf", "mask"):
        a = arr(d, k); save(d, k, np.roll(a, 1, axis=0))
def flux1ulp(d):
    a = arr(d, "flux"); i = np.flatnonzero(np.isfinite(a))[1234]; a.flat[i] = np.nextafter(a.flat[i], np.float32(np.inf)); save(d, "flux", a)
def maskbit(d):
    a = arr(d, "mask"); a.flat[777] ^= 1; save(d, "mask", a)
def errscale(d):
    a = arr(d, "eflux"); a *= np.float32(1.0000001); save(d, "eflux", a)
def wlshift(d):
    a = arr(d, "wl"); a += 0.5; save(d, "wl", a)
def logline(d):
    m = json.load(open(os.path.join(d, "meta.json"))); m["log"] = m["log"][1:]; json.dump(m, open(os.path.join(d, "meta.json"), "w"))
for n, f in [("row-swap", rowswap), ("off-by-one-rows", offbyone), ("flux-1ulp", flux1ulp), ("mask-bit", maskbit),
             ("error-scale", errscale), ("wavelength-crpix", wlshift), ("log-line", logline)]:
    perturb(n, f)
open(out, "w").write("".join(f"{a}\t{b}\n" for a, b in rows))
print(rows)
PY
grep -q MISSED "$O/negative.tsv" && fail=1
exit $fail
