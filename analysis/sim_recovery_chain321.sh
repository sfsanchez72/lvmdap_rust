#!/bin/bash
# Inject-and-recover with release 3.2.1 (30 Dec 2026), same frames, sim.yaml (random_seed 2612281608) and noise seeds as
# the 3.1.4 runs in ../sim-recovery-314 (inputs are links to those copies). usage: chain321.sh ID SUBPATH
# 1) truth fit of the Rust-binned frame with 3.2.1; 2) inject K=0.5,1,2; 3) refits with 3.2.1 (Slurm, any admitted node, 2 CPUs each).
set -uo pipefail
id=$1; sub=$2; D=/storage/LVM/lvmdap_rust/sim-recovery-321; O=/storage/LVM/lvmdap_rust/sim-recovery
P=${LVMDAP_RUST_PREFIX:-$HOME/.local/opt/lvmdap-rust/3.2.1}; PY=$HOME/sda2/code/python/lvmdap_rust_env/py312/bin/python; lab=dap-rsp342-sn5-0000$id
SF=$D/inputs/lvmSFrame-bin-0000$id-rust.fits  # copy of the NAS file $sub (node E does not mount the NAS path)
G=$O/p$id/gaia; [[ $id == 3489 ]] && G=$O/gaia-k1
W=$D/p$id; mkdir -p $W
CMD='set -euo pipefail; export LVMDAP_SOURCE_ROOT="$6" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; exec "$2/lvm-dap-run" "$1" "$4" --output-path "$3" --gaia-cache-dir "$5" --rsp-file "$7" --rsp-nl-file "$8" --fiber-workers 2 --output-profile compact --yaml "$9"'
submit() {  # name input outdir gaiadir
  mkdir -p $4; cp -a $G/. $4/
  local ARGS=($2 $P/bin $3 $lab $4 $O/ref /storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-342.fits /storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits $D/sim.yaml)
  local Q=$(printf '%q ' /bin/bash -c "$CMD" _ "${ARGS[@]}")
  ssh -o BatchMode=yes the Slurm controller "bash -c $(printf '%q' "sbatch --parsable --partition=compute --nodes=1 --ntasks=1 --cpus-per-task=2 --threads-per-core=1 --mem=8G ${SIM_EXCLUDE:+--exclude=$SIM_EXCLUDE} --job-name=LVMRUST321_SIM_${id}_$1 --output=$W/slurm-$1-%j.out --error=$W/slurm-$1-%j.err --wrap=$(printf '%q' "$Q")")"
}
waitjobs() { while ssh -o BatchMode=yes the Slurm controller 'bash -s' <<<"squeue -h -n $1" | grep -q .; do sleep 120; done; }
echo "$(date -Is) truth job $(submit truth $SF $W/truth $W/gaia)"
waitjobs LVMRUST321_SIM_${id}_truth
[[ -s $W/truth/$lab.model.fits.gz && -s $W/truth/$lab.dap.fits.gz ]] || { echo "$(date -Is) truth fit of $id failed"; exit 1; }
for k in 0.5 1 2; do
  if [[ $id == 3489 ]]; then case $k in 0.5) s=26122905;; 1) s=26122901;; 2) s=26122902;; esac; else s=$((26122900 + id % 1000)); fi
  nice -n 19 taskset -c 0,1 $PY -I $HOME/sda2/code/python/lvmdap_rust/analysis/sim_recovery_inject.py $SF $W/truth/$lab.model.fits.gz $W/sim-k$k.fits $k $s
  echo "$(date -Is) k=$k job $(submit k$k $W/sim-k$k.fits $W/run-k$k $W/gaia-k$k)"
done
for k in 0.5 1 2; do waitjobs LVMRUST321_SIM_${id}_k$k; done
echo "$(date -Is) done $id"
