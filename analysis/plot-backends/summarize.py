"""Seal the complete plotting benchmark for the dashboard."""
import json
from pathlib import Path
import statistics
import sys
import xml.etree.ElementTree as ET


def main():
    attempt = Path(sys.argv[1])
    rows = []
    figures = ("spectrum", "halpha", "stellar")
    for backend in ("matplotlib", "kuva", "rizzma"):
        samples = []
        for replicate in ("1", "2", "3"):
            output = attempt / backend / replicate
            samples.append({key: float(value) for key, value in (
                field.split("=") for field in (output / "time.txt").read_text().split()
            )})
            for figure in figures:
                svg = ET.parse(output / f"{figure}.svg").getroot()
                if svg.tag != "{http://www.w3.org/2000/svg}svg" or not len(svg):
                    raise ValueError(f"empty or invalid SVG for {backend}/{replicate}/{figure}")
        rows.append(dict(backend=backend, samples=samples,
                         wall_s=statistics.median(s["wall_s"] for s in samples),
                         max_rss_kib=max(s["max_rss_kib"] for s in samples)))
    manifest = {"attempt": attempt.name, "node": sys.argv[2], "benchmarks": rows, "figures": figures}
    tmp = attempt.parent / "dashboard.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(attempt.parent / "dashboard.json")


if __name__ == "__main__":
    main()
