"""Replay of Claude's port of set_dap_redshift.gas_region_prior.

Rules from the pinned _legacy/gas_regions.yaml; positions: real SLITMAP fibres of the LVM SFrames, points scattered
around and on the edge of every configured region, and random sky points; real heliocentric corrections; Gaia
velocity/dispersion values (inside/outside the mixed threshold, NaN, negative). Also modified rules: invalid
region priors and invalid default windows. Results and ValueError messages compared exactly."""
import copy, sys
from pathlib import Path
import numpy as np
import yaml
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np}
    reference(ref, "lvmdap/_cmdline/set_dap_redshift.py", {"gas_region_prior"}, g)
    grp = g["gas_region_prior"]
    rules0 = yaml.safe_load((Path(ref) / "_legacy/gas_regions.yaml").read_text())
    gen = np.random.default_rng(2312)
    pts, corrs = [], []
    for f in map(str, frames(root)):
        sm = fits.getdata(f, "SLITMAP"); c = float(fits.getheader(f)["WAVE HELIORV_SCI"])
        for k in gen.choice(len(sm), 10, replace=False): pts.append((float(sm["ra"][k]), float(sm["dec"][k]))); corrs.append(c)
    for r in rules0["regions"]:
        for _ in range(12):
            d = float(r["radius_deg"]) * gen.uniform(0, 1.3)
            pa = gen.uniform(0, 2 * np.pi)
            pts.append((float(r["ra_deg"]) + d * np.cos(pa) / max(np.cos(np.radians(float(r["dec_deg"]))), 0.05), float(r["dec_deg"]) + d * np.sin(pa)))
            corrs.append(float(gen.uniform(-30, 30)))
        pts.append((float(r["ra_deg"]), float(r["dec_deg"]) + float(r["radius_deg"]))); corrs.append(0.0)
    for _ in range(40):
        pts.append((gen.uniform(0, 360), np.degrees(np.arcsin(gen.uniform(-1, 1))))); corrs.append(float(gen.uniform(-30, 30)))
    variants = [rules0]
    bad_region = copy.deepcopy(rules0); bad_region["regions"][0]["half_range_kms"] = 0; variants.append(bad_region)
    bad_default = copy.deepcopy(rules0); bad_default["default"]["half_range_min_kms"] = bad_default["default"]["half_range_max_kms"] * 2; variants.append(bad_default)
    stream, want, n = [], [], 0
    for vi, rules in enumerate(variants):
        for (ra, dec), corr in zip(pts, corrs):
            gv = float(gen.uniform(-50, 300)); gs = float(gen.choice([gen.uniform(0, 80), np.nan, -1.0, 0.0], p=[0.85, 0.05, 0.05, 0.05]))
            stream += [len(rules["regions"])]
            for r in rules["regions"]:
                nm = str(r["name"]).encode()
                stream += [len(nm), *nm] + [float(r[k]) for k in ("ra_deg", "dec_deg", "radius_deg", "center_kms", "half_range_kms")]
            d = rules["default"]
            stream += [float(d[k]) for k in ("half_range_nsigma", "half_range_min_kms", "half_range_max_kms", "sigma_gaia_mixed_kms")]
            stream += [ra, dec, gv, gs, corr]
            try:
                c, h, s = grp(rules, ra, dec, gv, gs, corr)
                b = s.encode(); out = [0.0, float(c), float(h), len(b), *b]
            except ValueError as e:
                b = f"ValueError: {e}".encode(); out = [1.0, len(b), *b]
            want += out; n += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch", got.size, want.size, badw[:5]); sys.exit(1)
    print(f"set_dap_redshift: gas_region_prior {n} calls ({len(rules0['regions'])} real regions, 3 rule sets): {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::set_dap_redshift::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let nr = v[i] as usize; i += 1;
        let mut regions = vec![];
        for _ in 0..nr {
            let l = v[i] as usize; i += 1;
            let name = String::from_utf8(v[i..i + l].iter().map(|&x| x as u8).collect()).unwrap(); i += l;
            regions.push(GasRegion { name, ra_deg: v[i], dec_deg: v[i + 1], radius_deg: v[i + 2], center_kms: v[i + 3], half_range_kms: v[i + 4] }); i += 5;
        }
        let d = GasDefault { half_range_nsigma: v[i], half_range_min_kms: v[i + 1], half_range_max_kms: v[i + 2], sigma_gaia_mixed_kms: v[i + 3] }; i += 4;
        let (ra, dec, gv, gs, c) = (v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4]); i += 5;
        match gas_region_prior(&regions, &d, ra, dec, gv, gs, c) {
            Ok((c, h, s)) => { o.extend([0.0, c, h, s.len() as f64]); o.extend(s.bytes().map(|x| x as f64)); }
            Err(e) => { o.extend([1.0, e.len() as f64]); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
