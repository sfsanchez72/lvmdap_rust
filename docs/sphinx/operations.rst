Validation and deployment
=========================

Release binaries are installed separately from the Python
environment. The validated v3.0.1 cluster bundle includes ``lvm-dap-run``,
``lvm-dap-conf``, ``lvm-dap-clean-st-mw``, ``lvm-dap-yaml-set-z`` and
``lvm-dap-pointing-type``. See ``deploy/README.md`` in the repository for
packaging, scheduler planning and unbinned validation.

The owner accepted the four binned cube reconstructions as scientifically
equivalent. Fitting and science-output comparisons have independent
release gates. On the shared Python reference cubes for 3489 and 6101,
the compact-profile audits found zero differences in comparable
numerical values and decoded labels. Full-profile and independently
reconstructed cube-to-DAP comparisons remain open.

Version 3.0.2 includes the native ``lvm-dap-sim`` command
behind the ``openblas64`` Cargo feature. The saved seed-216 comparison
matched all five products against the pinned Python reference.

Installing a release
--------------------

``deploy/pack-release.sh`` builds a release stage from the verified source
revision. The stage holds the command binaries, their pinned native
libraries, the version, the source revision and a SHA-256 manifest.
``deploy/install-release.sh STAGE COMMIT`` verifies the manifest, the
architecture, the ELF loader and the ``--version`` output of every
command. It then moves the package atomically into its versioned prefix,
``~/.local/opt/lvmdap-rust/<version>``. Hosts with an older system glibc
use a separately installed private glibc 2.39 runtime, passed to the
packer as its runtime prefix. Python entry points, ``PATH``, launchers,
output trees and job priorities are untouched. Rollback selects the
previous verified prefix in the Rust job configuration. Python needs no
rollback.

A passing installation establishes software integrity only: checksums,
loader resolution and command versions. It is not scientific evidence.
Scientific parity on a node requires a paired replay of the same input
through Python and Rust under the comparison criteria. Such a replay
runs only on a node that passes the production-aware admission check.

Production Slurm jobs have priority. Rust validation uses at most two
CPUs and measured memory limits. The the Slurm controller planners generate separate
binned and unbinned pilot commands and preserve the Python launchers.

Current ``lvm-dap-conf`` and ``lvm-dap-run`` validation uses the four
binned SFrames. The shared DAP comparison scripts produce matched-scale
figures and scientific tables from the saved products. See the
repository's ``docs/PRODUCTION_RUNBOOK.md`` for conditions and commands.

The preliminary appendix in ``docs/MANUSCRIPT_APPENDIX_RUST.md`` reports
the verified reconstruction and common-input results. Pending science
output comparisons and performance measurements are identified separately.
