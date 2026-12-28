"""Derived inputs for the dap.py 423-509 block. usage: make_prepare_derived.py SFRAME LEGACY_DIR OUTDIR"""
import sys, numpy as np
from astropy.io import fits
src, L, S = sys.argv[1:4]
with fits.open(src) as h:
    hd = [x.copy() for x in h]
names = [x.name for x in hd]
sm = hd[names.index("SLITMAP")].data
sm["fibstatus"][[3, 4, 50]] = 1
sm["targettype"][[10, 11, 70, 108]] = b"sky"
fits.HDUList(hd).writeto(f"{S}/deselected.fits", overwrite=True)
open(f"{S}/mask_edge.txt", "w").write("# header comment\n\n5775 5800   # trailing comment\r\n7520 7570\n  6298.0   6302.5\n3600 3605\n9990 10010\n")
open(f"{S}/mask_bad.txt", "w").write("5775 5800\n7520 7570 7600\n")
sky = open(f"{L}/emission_lines_sky.LVM").read().splitlines()
open(f"{S}/sky_edge.txt", "w").write("\n".join(sky[:40]) + "\n\n# note\n3500.0\n10050.5 extra tokens\n")
open(f"{S}/sky_bad.txt", "w").write("5577.3\nabc\n")
long = open(f"{L}/emission_lines_long_list.LVM").read().splitlines()
open(f"{S}/long_crlf.LVM", "w", newline="").write("\r\n".join(long) + "\r\n")
open(f"{S}/strong_missing.LVM", "w").write(open(f"{L}/emission_lines_strong.LVM").read() + "4000.123 FAKE\n")
# branch closers
open(f"{S}/long_onetoken.LVM", "w").write("\n".join(long[:10]) + "\n6563.0\n")
open(f"{S}/long_badfloat.LVM", "w").write("\n".join(long[:10]) + "\n65x3.0 Ha\n")
open(f"{S}/long_leadspace.LVM", "w").write("\n".join(long[:10]) + "\n 6563.0 Ha\n")
ids = [ln.split()[1] if len(ln.split()) > 1 else "" for ln in long]
long_id = [ln.split()[0] + " " + ("X" * 70 + str(i)) if i % 7 == 0 else ln for i, ln in enumerate(long)]
open(f"{S}/long_longid.LVM", "w").write("\n".join(long_id) + "\n")
open(f"{S}/empty.LVM", "w").write("")
open(f"{S}/mask_reversed.txt", "w").write("5800 5775\n")
open(f"{S}/mask_inf.txt", "w").write("inf 5800\n")
open(f"{S}/sky_inf.txt", "w").write("5577.3\ninf\n")
