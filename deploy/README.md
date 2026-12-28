# Versioned Rust deployment and validation

`pack-v3.0.1.sh` packages the five command binaries from the verified v3.0.1
release build, along with their pinned native libraries and checksums.
`install-v3.0.1.sh` verifies the inherited libraries, architecture, package
manifest and command versions before moving the package into
`~/.local/opt/lvmdap-rust/3.0.1`. Existing Python entry points and PATH are
untouched. Use the absolute path to the Rust command for a smoke check.
Rollback is selecting the previous application directory in the Rust job
configuration. The existing Python configuration requires no rollback.

The glibc 2.39 package needs glibc 2.39. For older hosts,
`relocate-v3.0.1.sh` creates a host-specific copy whose ELF interpreter and
library search path bind to a separately installed private glibc 2.39
runtime. The script keeps the original manifest for provenance and generates
a new manifest for the installed files. node E, node D and node F passed
the five version checks with this private runtime. Their system glibc
remains 2.31, 2.34 and 2.27 respectively. node F also passed dependency
resolution checks for all five ELF executables. A deployment smoke check
used the same real binned frame 6109 and pinned Gaia map. The installed
`lvm-dap-yaml-set-z` output matched the pinned Python YAML byte-for-byte.
This covers the redshift-prior calculation. Full node-level science parity
requires an admitted Slurm replay.

## the Slurm controller planners

`schedule-binned.sh` and `schedule-unbinned.sh` render one Slurm pilot command
from an explicit relative frame, node and measured memory reservation. They
use the production 2.1.6 launcher conventions for reduction trees, labels,
resource flags and a distinct output directory. The planner expects the pilot
root to exist on the selected node and needs an explicit installed Rust
prefix, pinned legacy-data tree and template pair. Where shared storage is
unavailable, use the existing node-local scratch and staging arrangement.
These planners generate commands for review. The controlled pilot still
requires the existing scientific gates and normal production-aware admission.
Both planners use the verified versioned node F installation when that node
is selected. node F is a validation candidate, but the live Slurm guard
rejects it because its job cgroups lack verified swap enforcement. A dry
render of either planner does not establish admission.

## Unbinned comparison

Run `python3 deploy/verify-unbinned-inputs.py runs/cube-e2e` to list the four
original SFrames and their sizes. `validate-unbinned-frame.sh` requires the
existing Slurm validation guard and the pinned reference manifest. It runs
the pinned Python and validated Rust commands sequentially using copies of
the same frozen YAML and separate output directories. It records time,
output sizes and job-wide cgroup memory. It compares the two saved product
trees using the existing numerical comparator. The unbinned tests remain
behind the binned cube-analysis gates.

The Sphinx operations page can be built with
`sphinx-build -W -b html docs/sphinx <output-directory>`.

## Final Kuva release

Use `pack-release.sh` from the verified source revision with a new
absolute staging directory, the verified commit and the verified
release binary directory. For a host that already uses the isolated
glibc runtime, pass its exact runtime prefix as the fourth argument.
The stage contains a version, source revision and checksum manifest.

Transfer the package into a unique staging directory on the target
installation filesystem and invoke `install-release.sh STAGE COMMIT`.
The installer verifies the checksum manifest, architecture, loader and
every command's version before atomically placing the package in its
versioned prefix. Reinstalling the same release verifies the existing
manifest. Rollback selects the previous verified prefix in the Rust
scheduler. Keep Python jobs and launchers in their existing allocation
and output trees.

See the [production runbook](../docs/PRODUCTION_RUNBOOK.md)
for the current validation and deployment scope.
