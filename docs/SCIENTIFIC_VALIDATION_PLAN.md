# Scientific validation and release plan

The final-development decision of 28 December 2026
supersedes the remaining validation work order below. Use the recorded
criteria to interpret saved products and disclose gaps in the evidence.

Owner decision, 26 December 2026. Scope is based on functional changes
in pinned LVM-DAP 2.1.6 (`8d55494`) and current scientific relevance.
Documentation changes carry no functional priority.

| Area | Last functional or pre-documentation change | Decision |
| --- | --- | --- |
| `cube_gen.py`, `cube_io.py` | 16 Dec 2026 | Validate reconstruction and native cube I/O first |
| `sim_spec_rsp.py` | 12 Dec 2026, pre-documentation | Required scientific command after the cube gates |
| `dap_v120.py::_dap_yaml` | 28 Oct 2026, pre-documentation | `lvm-dap-conf-v120` deprecated on 27 Dec. Preserve shared helpers and `lvm-dap-outdate`. |
| `gas_cube_extractor.py` | 29 Mar 2025 | Deprecated; retain existing Rust and validation evidence |
| `cube2map.py` | 6 Nov 2023 | Deprecated; retain existing Rust and validation evidence |
| `mwm_dap.231025.py`, `mwm_dap.py`, `preprocess_manga.py` | Owner decision, 27 Dec 2026 | Deprecated, including five exclusive functions and both registered commands |

The gas extractor and cube2map decisions removed two command entries and
seven exclusive symbols. The v120 decision removes only its command and
exclusive `_dap_yaml` entry point from the required migration inventory.
The MWM and MaNGA decision excludes seven entries from the migration
denominator, dispatcher, and release gates. Retain the detached MWM
candidate and all passed evidence. The MaNGA constants are also used by
the already deprecated gas extractor. Shared
cube reconstruction, cube input and output, model fitting, measurements,
WCS and map-writing routines remain in scope. Python-only tools are a
separate status. Other legacy entry points can be proposed to the owner
with evidence of function history and callers.

## Scientific gates

The completed 3489 compact-profile common-cube semantic audit compared 1,100
spaxels. It found exact values in 18,193 aligned numeric planes and matching
decoded values in 526 label planes. Five planes had no Rust unit metadata
and were excluded from numeric comparison: `second_vel_det` and three
`vcomp_scan_*` velocity planes, and `res_smooth_scale`. The sampled
MODEL observed, uncertainty, mask, stellar and gas arrays matched.
Full-profile parity and the rest of the cube release gate remain open.

The completed 6101 compact-profile audit on the shared Python cube
aligned 1,107 spaxels. It found zero finite or nonfinite value differences
across 11,328 numerical planes and five sampled MODEL profiles. Decoded
values matched in 261 label planes. It recorded 16 differing metadata
fields, 11 categorical encoding kind differences and eight differing
plane locations.

1. The owner accepted scientific equivalence for the reconstructed cubes
   from binned frames 3489, 6101, 6109 and 9379 on 26 December 2026.
   Bitwise agreement across FLUX, IVAR, SKY, LSF and MASK was 99.9985665%.
   Preserve the existing implementation and the measured residual evidence.
   Reopen this gate if systematic bias or scientifically significant changes
   are found. The acceptance applies only to these reconstruction results.
2. Reuse the completed 3489 Python analysis. On each frame compare
   the two engines on the Python cube, then compare their independent
   cube-to-DAP runs. Cover stellar and emission-line results,
   velocities, dispersions, uncertainties, models, residuals,
   extensions and WCS-registered maps. Keep permanent regression
   comparisons for both paths with frozen fixtures, seeds and run
   metadata.
3. The native `lvm-dap-sim` at `30c3d2a` matched all five products
   from the saved seed-216 replay. The required cube science gates
   remain open.
4. The current owner rule limits `lvm-dap-conf` and `lvm-dap-run`
   validation to binned SFrames. The single-fibre aperture gate covers
   the existing analytic control and one representative real cube.
5. After scientific validation inspect Slurm, node architectures,
   operating systems and dependencies via `the Slurm controller`. Reuse the
   existing binned and unbinned schedulers under `LVM/ana_lvm` as
   read-only references. Stage separate reproducible Rust installs,
   scheduler files and output paths for a controlled pilot.

Maintain Rustdoc and the Python-compatible API reference, Sphinx,
README, installation and operations instructions, CLI documentation,
CHANGELOG, release notes and dashboard as evidence becomes available.
Preserve replay manifests and runtime measurements for the manuscript
appendix and a possible methods and performance paper.

## Remaining work

Complete the remaining common-cube and independent cube-to-DAP replays
and their scientific comparison figures. The saved 6109 and 9379
reconstruction pairs are available. Their paired compact DAP and MODEL
products remain to be generated under the admitted replay workflow.
Keep full-profile comparisons and the aperture gate open.

The simulator and required Kuva plotting functions have passed their
recorded functional checks. Preserve the original simulator probe and
its `C01` failure, the compatible seed-216 fixture, and the
diagnostic-only [comparison overlay](PYTHON_2_1_6_KNOWN_ISSUES.md).
All six v3.0.1 installations are verified. The paired scheduler pilots
and release benchmarks follow the remaining scientific checks.

Use the existing exclusive two-CPU allocation, production-aware
memory guards, 95% included-quota stop and deterministic continuation.
Each pointing has its own spatial grid. Keep `v3.0.0` and `v3.0.1`
as historical checkpoints and use a new tag for a verified release.
