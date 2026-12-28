"""Replay multicomp_continuum.assert_mask_superset on masks built from the real LVM line catalogue (pass, lost and
empty cases), including the error text."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]
    g = {"np": np}
    reference(ref, "lvmdap/multicomp_continuum.py", {"assert_mask_superset"}, g)
    wl = 3600.0 + 0.5 * np.arange(12401)
    rest = [float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()]
    cases = []
    for half, extra in ((3.0, 5.0), (3.0, 3.0), (5.0, 3.0), (0.0, 0.0), (8.0, 1.0)):
        r = np.zeros(wl.size, bool); a = np.zeros(wl.size, bool)
        for c in rest:
            r |= np.abs(wl - c) <= half; a |= np.abs(wl - c) <= extra
        cases.append((r, a))
    cases.append((np.zeros(0, bool), np.zeros(0, bool)))
    want, rs = [], []
    for r, a in cases:
        try: want.append(str(g["assert_mask_superset"](r, a)))
        except Exception as e: want.append(f"{type(e).__name__}: {e}")
        lit = lambda m: "&[" + ",".join("true" if b else "false" for b in m) + "]"
        rs.append(f'println!("{{}}", match assert_mask_superset({lit(r)},{lit(a)}) {{ Ok(v)=>v.to_string(), Err(e)=>e }});')
    code = "use lvmdap_rs::multicomp::assert_mask_superset;\nfn main(){\n" + "\n".join(rs) + "\n}\n"
    with native_driver(None, code) as run:
        got = run(b"").decode().strip().split("\n")
    assert got == want, (got, want)
    print(f"assert_mask_superset: {len(cases)} real-catalogue cases identical {want}")


if __name__ == "__main__":
    main()
