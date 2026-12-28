Validation and deployment
=========================

Version 3.0.1 release binaries are installed separately from the Python
environment. The validated cluster bundle includes ``lvm-dap-run``,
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
