#!/usr/bin/env python3
"""Assemble a portable dashboard from saved LVM-DAP comparison products.

Run from a Python environment with Astropy and NumPy. The inputs are
saved products in the migration workspace. The output can travel with
the documentation and needs only a browser.
"""

import csv
import json
from html import escape
from pathlib import Path
from shutil import copyfile

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/sphinx/_static/scientific-comparisons"
SIMULATION = "runs/simulator-public-cli-flux-dtype"
SIMULATION_ATTEMPT = "evidence.OeVdbXiv"

FIGURES = (
    (
        "aperture-6109.png",
        "runs/cube-aperture/products.p1zEDAp7/coverage-refined/6109.png",
        "Binned 6109 aperture diagnostic",
        "The saved Hα comparison uses a 32 × 32 coverage subdivision and a 5% minimum coverage. "
        "The legacy display is divided by the nominal full-aperture size. "
        "The correction uses the measured aperture area. This is an aperture diagnostic.",
    ),
    (
        "rgb-cube-6109.png",
        "runs/kuva-cube-rgb/evidence.H4RCqkcY/p99-rgb-comparison.png",
        "Cube passband RGB for 6109",
        "Python and Rust matched every RGB byte on the saved fixture. Each channel uses its own p99 display limit.",
    ),
    (
        "rgb-emission-6109.svg",
        "runs/final-rgb-p99/evidence.ic3qgReT/rgb-6109.svg",
        "BEST emission-line RGB for 6109",
        "All 109 saved rows were plotted with per-channel p99 display scaling.",
    ),
    (
        "spectrum-6109.png",
        "port/figures/dapconf-6109/spectrum_bright.png",
        "Representative binned 6109 spectrum",
        "Saved full-frame lvm-dap-conf comparison, showing a bright fitted spectrum.",
    ),
    (
        "spectrum-9379.png",
        "port/figures/dapconf-9379/spectrum_faint.png",
        "Representative binned 9379 spectrum",
        "Saved full-frame lvm-dap-conf comparison, showing a faint fitted spectrum.",
    ),
    (
        "fit-rust.svg",
        "runs/kuva-fit-figure-oracle-fix/evidence.hyZhrOey/dap-fit-kuva.svg",
        "Kuva spectral fit and stellar population diagnostic",
        "The saved numerical figure check compares observed and model steps, "
        "the joint density, marginal densities and guide locations.",
    ),
    (
        "flux-residuals-3489.png",
        "runs/cube-e2e/metrics/3489-FLUX.png",
        "Cube reconstruction FLUX residuals for 3489",
        "The saved figure includes the wavelength distribution of differences and a histogram of nonzero residuals.",
    ),
    (
        "shared-cube-residuals-3489.png",
        "port/figures/cube-semantic-3489/residual-summary.png",
        "Shared-input compact cube audit for 3489",
        "The scientific alignment audit compares numeric planes, decoded labels and sampled model spectra.",
    ),
)

# Published timings describe single archived configurations. The intervals
# are observed runtimes, so the speedup is bounded by opposite endpoints.
BENCHMARKS = (
    ("lvm-dap-run", 3489, "archived Local Volume run", 2615, 2615, 288, 288, 0.95, 1.53),
    ("lvm-dap-run", 6109, "archived loaded node", 1693, 1706, 177, 200, 0.95, 1.41),
    ("lvm-dap-conf", 9379, "archived LMC run", 6427, 6427, 1160, 1160, 1.01, 1.49),
)


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def read_csv(relative):
    with (ROOT / relative).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, fields, rows):
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def table(headers, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values)

    headings = cells(headers, "th")
    body = "\n".join(f"<tr>{cells(values, 'td')}</tr>" for values in rows)
    return f'<div class="table"><table><thead><tr>{headings}</tr></thead><tbody>\n{body}\n</tbody></table></div>'


def figures(*names):
    blocks = []
    for name, _, title, description in FIGURES:
        if name in names:
            blocks.append(
                f'<figure><a href="{name}"><img src="{name}" alt="{escape(title)}" loading="lazy"></a>'
                f"<figcaption><strong>{escape(title)}</strong>. {escape(description)}</figcaption></figure>"
            )
    return '<div class="figures">' + "\n".join(blocks) + "</div>"


def reconstruction():
    saved = read_json("runs/cube-e2e/metrics/summary.json")
    fields = ("Frame", "Extension", "Voxels", "Bit-identical", "Differing", "Max |Δ|",
              "Max |Δ|/σ", "NaN mismatches", "Mask mismatches")
    rows = []
    for row in saved:
        sigma = row.get("difference_over_observational_sigma")
        rows.append((
            row["frame"], row["extension"], row["voxels"], row["bit_identical"], row["differing"],
            (row.get("signed") or {}).get("absolute", [None])[-1],
            sigma["absolute"][-1] if sigma else None, row["nan_mismatches"], row["mask_mismatches"],
        ))
    write_csv("cube-reconstruction.csv", fields, rows)
    abbreviated = [
        (frame, ext, f"{n:,}", f"{match:,}", f"{diff:,}", f"{abs_delta:.4g}" if abs_delta is not None else "—",
         f"{sigma:.4g}" if sigma is not None else "—", nan, mask)
        for frame, ext, n, match, diff, abs_delta, sigma, nan, mask in rows
    ]
    return table(fields, abbreviated), sum(row["voxels"] for row in saved), sum(row["bit_identical"] for row in saved)


def shared_cube_fits():
    rows = []
    for frame, evidence in (
        (3489, "runs/cube-3489-alignment/evidence.OGPhbfZf"),
        (6101, "runs/cube-6101-alignment/evidence.p3DqFZAl"),
    ):
        metadata = read_json(f"{evidence}/summary.json")
        aligned = read_csv(f"{evidence}/aligned-planes.csv")
        compared = [row for row in aligned if row["status"] == "compared"]
        labels = sum(row["status"] == "labels match" for row in aligned)
        if len(compared) != metadata["numeric_planes"] or labels != metadata["labels match"]:
            raise ValueError(f"Inconsistent aligned cube audit for {frame}")
        rows.append((
            frame, metadata["spaxels"], len(compared), labels,
            sum(int(row["differing_finite"]) for row in compared),
            sum(int(row["nonfinite_mismatches"]) for row in compared),
            metadata.get("unit mismatches", 0),
            metadata["metadata_fields_differing"], metadata["encoding_kind_differences"],
            metadata["plane_locations_differing"],
        ))
    fields = ("Frame", "Spaxels", "Numeric planes", "Matching label planes", "Finite differences",
              "Non-finite mismatches", "Unit mismatches", "Metadata differences",
              "Encoding differences", "Plane-location differences")
    write_csv("shared-cube-fits.csv", fields, rows)
    return table(fields, rows)


def performance():
    fields = ("Command", "Frame", "Configuration", "Python wall min (s)", "Python wall max (s)",
              "Rust wall min (s)", "Rust wall max (s)", "Python max RSS (GB)", "Rust max RSS (GB)")
    write_csv("performance.csv", fields, BENCHMARKS)
    rows = [
        (command, frame, context, f"{pmin}–{pmax}" if pmin != pmax else pmin,
         f"{rmin}–{rmax}" if rmin != rmax else rmin,
         f"{pmin / rmax:.2f}–{pmax / rmin:.2f}×" if pmin != pmax or rmin != rmax else f"{pmin / rmax:.2f}×",
         f"{py_rss:.2f}", f"{rs_rss:.2f}")
        for command, frame, context, pmin, pmax, rmin, rmax, py_rss, rs_rss in BENCHMARKS
    ]
    return table(("Command", "Frame", "Configuration", "Python wall (s)", "Rust wall (s)",
                  "Wall-time speedup", "Python max RSS (GB)", "Rust max RSS (GB)"), rows)


def simulation():
    manifest = read_json(f"{SIMULATION}/{SIMULATION_ATTEMPT}/cli-comparison.json")
    if manifest["differences"] or manifest["seed"] != 216 or len(manifest["files"]) != 5:
        raise ValueError("Expected the passing five-product seed-216 replay")
    write_csv("simulation-products.csv", ("Product", "Seed", "Differences"), (
        (name, manifest["seed"], 0) for name in manifest["files"]
    ))

    (filename,) = (name for name in manifest["files"] if name.endswith(".fits"))
    rows = []
    for engine, directory in (("Python", "ref"), ("Rust", f"{SIMULATION_ATTEMPT}/candidate")):
        with fits.open(ROOT / SIMULATION / directory / filename, mode="readonly") as hdus:
            for extension in ("FLUX", "ERROR", "MASK", "FWHM", "SKY", "SKY_ERROR", "WAVE"):
                data = hdus[extension].data
                rows.append((engine, extension, data.size, np.count_nonzero(np.isfinite(data)),
                             np.count_nonzero(np.isnan(data)), np.count_nonzero(np.isinf(data))))
    fields = ("Engine", "Extension", "Samples", "Finite", "NaN", "Infinite")
    write_csv("simulation-fits-coverage.csv", fields, rows)
    return table(fields, rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, path, _, _ in FIGURES:
        copyfile(ROOT / path, OUTPUT / name)
    write_csv("figure-sources.csv", ("Dashboard figure", "Saved product"), ((f[0], f[1]) for f in FIGURES))
    metrics, voxels, exact = reconstruction()
    alignment = shared_cube_fits()
    timing = performance()
    simulation_fits = simulation()

    page = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LVM-DAP scientific comparisons</title>
<style>
body {{ max-width: 76rem; margin: 2rem auto; padding: 0 1.2rem; font: 1rem/1.5 system-ui; color: #182b34; }}
h1, h2 {{ line-height: 1.15; }}
a {{ color: #105a78; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
.table {{ overflow: auto; }}
th, td {{ border-bottom: 1px solid #cbd7dc; padding: .4rem .55rem; text-align: left; }}
th {{ background: #ecf3f6; }}
.figures {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 24rem), 1fr)); gap: 1.1rem; }}
figure {{ margin: 0; border: 1px solid #cbd7dc; padding: .8rem; }}
figure img {{ display: block; width: 100%; height: auto; }}
figcaption {{ margin-top: .7rem; font-size: .95rem; }}
</style>
<main>
<h1>LVM-DAP scientific comparisons</h1>
<p>Saved comparisons of the native Rust implementation with LVM-DAP Python 2.1.6 at
<code>8d5549427a5dfd86f21f1d017831c024d18ea1d9</code>. Results below refer to the recorded inputs,
binaries and configurations. See <a href="figure-sources.csv">figure provenance</a>.</p>
<h2>Cube reconstruction</h2>
<p>Across four independently reconstructed binned pointings, {exact:,} of {voxels:,} stored
values ({exact / voxels:.7%}) were bit-identical. Masks and wavelength arrays matched.
The reported maximum sky-coordinate separation was 9.17 × 10<sup>−10</sup> arcsec.
The owner accepted scientific equivalence for these reconstruction pairs.</p>
{metrics}
<p>σ uses the Python FLUX inverse variance. For SKY it is an observational proxy.
An em dash indicates the statistic is unavailable or inapplicable.
<a href="cube-reconstruction.csv">Download reconstruction metrics</a>.</p>
{figures("flux-residuals-3489.png")}
<h2>Aperture normalization and RGB</h2>
<p>The legacy binned diagnostic varies with contributing aperture membership.
The saved analytical controls cover binned and single-fibre cases. The real unbinned
single-fibre aperture comparison is unavailable.</p>
{figures("aperture-6109.png", "rgb-cube-6109.png", "rgb-emission-6109.svg")}
<h2>Full-frame spectra and shared-input fits</h2>
{figures("spectrum-6109.png", "spectrum-9379.png", "fit-rust.svg")}
<p>The archived 3489 survey run matched the first pass and the Local Volume refit C01
products. Its archived Milky Way foreground comparison found a one-ULP input variance
difference at one spectrum sample and recorded the affected C02 quantities.</p>
<p>The compact-profile cube fits below used a shared Python reconstruction for each frame.
The table counts compared quantities and records remaining structure and metadata differences.
Five 3489 planes have missing Rust unit annotations in the saved product. A separate check
using their source units matched all 3,404 finite pairs.
<a href="shared-cube-fits.csv">Download shared-cube metrics</a>.</p>
{alignment}
{figures("shared-cube-residuals-3489.png")}
<p>Paired cube-to-DAP outputs are missing for 6109 and 9379. Full-profile and independent
cube-to-DAP equivalence are unmeasured by these comparisons.</p>
<h2>Simulation</h2>
<p>The corrected native CLI matched all five products from the saved seed-216 Python replay.
The reference used the documented Python 2.1.6 diagnostic verbosity overlay.
Both saved FITS products have 24,802 NaNs and zero finite samples in each of FLUX
and ERROR. The product comparator establishes agreement for this fixture,
including non-finite placement. It supplies no finite simulated-spectrum comparison.
<a href="simulation-products.csv">Download product list</a> or
<a href="simulation-fits-coverage.csv">download FITS sample coverage</a>.</p>
{simulation_fits}
<h2>Execution time and memory</h2>
<p>These archived runs measured elapsed time and reported peak RSS. They include earlier
Rust builds and host-specific configurations. No matched v3.0.2 timing,
job-wide memory or production throughput measurements are available here.</p>
{timing}
<p><a href="performance.csv">Download archived timings</a>. Timing sources are the repository's
recorded benchmark summary and the archived 3489 survey run in <code>SESSION_HANDOVER.md</code>.</p>
</main>
</html>
"""
    (OUTPUT / "index.html").write_text(page)
    print(f"Scientific comparisons assembled in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
