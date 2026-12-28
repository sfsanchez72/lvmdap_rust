# Rust production preparation and validation

The five-command v3.0.1 release is installed in independent versioned
directories on all six compute nodes. The existing Python schedulers and
production outputs remain authoritative while the Rust science gates are open.

## Dry-run the the Slurm controller planners

The separate Rust planners under `LVM/ana_lvm/rust-3.0.1` emit one shell
command per exposure and do not submit it. Set the release prefix, candidate
output root, pinned legacy assets and the two DESI template paths for the
selected host. Keep outputs, YAML copies and caches outside Python production
trees. Preserve node-specific scratch and shared-storage staging when
preparing a pilot. The binned and unbinned templates select separate reduction
trees and namespaces. On 27 December 2026 both planners passed 24 dry renders
each for the four reference exposures and six nodes. No job was submitted.

node F passed deployment and a pinned redshift-prior smoke check. Its current
Slurm configuration does not enforce the required swap limit. Scheduler
selection and dry renders do not qualify the host for guarded science.

## Plan and run the four unbinned validations

Run `python3 deploy/prepare-unbinned.py runs/cube-e2e` to resolve frames
3489, 6101, 6109 and 9379, record the original YAML hash and fixed seed, and
list the saved Gaia-cache files. Recheck cache provenance during admission.
The validator makes independent cache copies, disables network refresh and
requires the pinned reference manifest. Use `validate-unbinned-frame.sh` only
inside the existing admitted two-CPU allocation after the binned science
gates pass. If the cached entry is unsuitable for an original SFrame, record
that before running and use a trusted reference cache for both engines.

Compare both saved output directories with
`tests/extra/compare_dap_science.sh PYTHON_DIR RUST_DIR LABEL OUTDIR`.
It emits a complete FITS comparison plus scientific CSV and the existing
map, scatter, residual and spectral figures. Use a versioned report output
in `port/figures` for dashboard publication through the established channel.
Apply the same plotting scales and existing parity policy to both
common-reference cubes and independently reconstructed data.

## Reproducible performance measurements

Use the same admitted host, two distinct bound physical cores, exact input and
YAML hashes, fixed seed, duplicate Gaia-cache snapshots, output profile and
compression mode. Run sequentially. Alternate engine order across repeated
pairs and record warm/cold state and production load. Include failed or
interrupted attempts in the record rather than treating them as timings.

For per-engine process-tree memory, set `LVMDAP_BENCH_IMPLEMENTATION` to
`python` or `rust` and use two separate guarded allocations. The validator
records wall, user and system CPU time, GNU time's command peak RSS, the
allocation cgroup's whole-run memory peak, OOM events and output bytes. The
default paired mode records one shared cgroup peak for the pair. Keep that
shared peak separate from per-engine peaks. Reports use
`python3 deploy/benchmark-summary.py PYTHON_RUN RUST_RUN COMPARISON_JSON`.
It requires the same host and input hashes and retains the raw FITS comparison
count. The release comparison still applies existing provenance allowances
and numerical criteria before interpreting performance as a validated result.
