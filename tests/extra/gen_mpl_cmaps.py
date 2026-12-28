"""Writes src/mpl_cmaps.rs: the 256-entry lookup tables (float64 RGBA bits) of the matplotlib colormaps used by the
LVM-DAP map figures. Run with -I in the read-only matplotlib environment: gen_mpl_cmaps.py OUT.rs"""
import sys
import struct
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl

NAMES = ["plasma", "Spectral", "viridis"]
out = ["//! Lookup tables of matplotlib " + mpl.__version__ + " colormaps (`cmap._lut[:N]`, float64 RGBA bits), generated",
       "//! by tests/extra/gen_mpl_cmaps.py. Used by the kuva map figures; N = 256 (rcParams image.lut).", "",
       "pub const N: usize = 256;", ""]
for n in NAMES:
    cm = mpl.colormaps[n]; cm._init()
    assert cm.N == 256
    out.append(f"pub const {n.upper()}: [[u64; 4]; 256] = [")
    for row in cm._lut[:cm.N]:
        out.append("    [" + ", ".join(f"0x{struct.unpack('=Q', struct.pack('=d', float(v)))[0]:016x}" for v in row) + "],")
    out.append("];")
    out.append("")
out.append("/// The table of a colormap name (None for names not tabulated).")
out.append("pub fn lut(name: &str) -> Option<&'static [[u64; 4]; 256]> {")
out.append("    match name { " + " ".join(f'"{n}" => Some(&{n.upper()}),' for n in NAMES) + " _ => None }")
out.append("}")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
