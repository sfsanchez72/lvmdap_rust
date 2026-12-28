# Preliminary appendix · Rust implementation and validation

The Rust port replicates the scientific workflow of LVM-DAP 2.1.6, pinned
to `8d5549427a5dfd86f21f1d017831c024d18ea1d9`. Validation uses saved inputs
and independent native execution of both engines. The release provenance,
random seed, numerical library configuration and output profile are retained
with the comparison.

The regression suite compares wavelength samples, masks, table values and
FITS structure. Known differences in program version, runtime and selected
provenance fields are recorded separately. This permits direct comparison
of agreed scientific quantities at their established criteria.

For cube reconstruction, each of four real binned LVM pointings was processed
on a separate grid. Across FLUX, inverse variance, SKY, LSF and MASK,
396,578,295 of 396,583,980 voxels were bit-identical (99.9985665%). Masks and
wavelength arrays were exact for all four fields. Maximum celestial WCS
separation at grid pixels was 9.17 × 10⁻¹⁰ arcsec. The maximum absolute FLUX
residual divided by Python's observational uncertainty was 8.49 × 10⁻⁶.
The reconstruction criterion records scientific equivalence for these four
fields. The complete residual tables and figures are available in the project
validation dashboard.

Independent reconstruction and analysis comparisons are separated by a
common-reference experiment. The Python cube was supplied to both fitting
engines. For the 3489 common input, the selected 1,100 spectra, 12,401
wavelength samples, masks and input uncertainty arrays matched exactly.
The resulting science-output parity trial is still in progress. The appendix
will report end-to-end agreement only after it passes the scientific gates.

The performance protocol pairs matching builds and inputs on the same host
with two exclusive physical cores. It distinguishes elapsed time and process
CPU time, and uses allocation-level cgroup peak memory to include child
processes. Planned unbinned measurements and pending timings are excluded
from the numerical results reported here.
