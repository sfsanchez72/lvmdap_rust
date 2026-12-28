"""Replay of Claude's port of lvmdap.two_component.mw_lsr_outside (and the astropy ICRS -> LSRK radial velocity).

Real LVM SLITMAP fibre positions with the frame's 'WAVE HELIORV_SCI' correction and velocities from -300 to
300 km/s (with NaN fibres and NaN positions); header-card precedence (WAVE HELIORV_SCI / HELIORV_SCI / HVCOR /
none); no valid fibre; single fibres whose velocity straddles |v_LSRK| = 100 km/s by a few ulps; and the
Latitude ValueError. The LSRK radial velocities of all real fibres and of 20,000 random sky positions (poles,
RA 0/360 included) are compared bit for bit with astropy, and the counts exactly."""
import sys, types, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.coordinates import LSRK, SkyCoord
from astropy import units as u
sys.path.insert(0, str(Path(__file__).resolve().parent))


def lsrk(ra, dec, rv):
    n = len(ra)
    c = SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, distance=np.ones(n) * u.kpc,
                 pm_ra_cosdec=np.zeros(n) * u.mas / u.yr, pm_dec=np.zeros(n) * u.mas / u.yr,
                 radial_velocity=np.asarray(rv) * u.km / u.s)
    return c.transform_to(LSRK()).radial_velocity.to_value(u.km / u.s)


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    for m in ("lvmdap.dap_core", "lvmdap.flux_elines_tools"):
        sys.modules.setdefault(m, types.ModuleType(m))
    import lvmdap.two_component as tc
    from check_wls import native_driver
    from check_batch8_audit import frames
    gen = np.random.default_rng(2312)
    stream, want, stats = [], [], {"calls": 0, "counts": 0, "nan": 0, "errors": 0, "velocities": 0}

    def call(ra, dec, cards, vel):
        hdr = fits.Header()
        for k, v in cards: hdr[k] = v
        pt = Table({"ra": np.asarray(ra, float), "dec": np.asarray(dec, float)})
        stream.extend([0, len(ra), *ra, *dec, *vel, len(cards)])
        for k, v in cards:
            b = k.encode(); stream.extend([len(b), *b, v])
        try:
            r = tc.mw_lsr_outside(pt, hdr, np.asarray(vel, float))
        except ValueError:
            want.extend([2.0]); stats["errors"] += 1
        else:
            if isinstance(r, float):
                want.extend([1.0, r]); stats["nan"] += 1
            else:
                assert type(r) is int, type(r)
                want.extend([0.0, r]); stats["counts"] += 1
        stats["calls"] += 1

    def velocities(ra, dec, rv):
        stream.extend([1, len(ra), *ra, *dec, *rv])
        want.extend(lsrk(ra, dec, rv)); stats["velocities"] += len(ra)

    for f in map(str, frames(root)):
        hdr0 = fits.getheader(f)
        corr = float(hdr0["WAVE HELIORV_SCI"])
        sm = fits.getdata(f, "SLITMAP")
        ra, dec = np.array(sm["ra"], float), np.array(sm["dec"], float)
        n = len(ra)
        for trial in range(6):
            vel = gen.uniform(-300, 300, n)
            vel[gen.random(n) < 0.1] = np.nan
            r2, d2 = ra.copy(), dec.copy()
            if trial == 1: r2[gen.random(n) < 0.1] = np.nan
            cards = [[("WAVE HELIORV_SCI", corr)], [("HELIORV_SCI", corr + 1.5), ("HVCOR", -3.0)], [("HVCOR", corr - 2.0)], [],
                     [("HELIORV_SCI", corr)], [("HVCOR", 4.0), ("WAVE HELIORV_SCI", corr)]][trial]
            call(r2, d2, cards, vel)
        call(ra, dec, [("WAVE HELIORV_SCI", corr)], np.full(n, np.nan))
        velocities(ra, dec, gen.uniform(-300, 300, n) + corr)
        # single fibres straddling |v_LSRK| = 100 km/s
        for k in gen.choice(n, 4, replace=False):
            for target in (100.0, -100.0):
                a0, a1 = lsrk([ra[k]] * 2, [dec[k]] * 2, [0.0, 1.0])
                v = (target - a0) / (a1 - a0) - corr
                for step in range(-3, 4):
                    x = v
                    for _ in range(abs(step)): x = np.nextafter(x, np.inf if step > 0 else -np.inf)
                    call([ra[k]], [dec[k]], [("WAVE HELIORV_SCI", corr)], [x])
    call([10.0, 20.0], [95.0, 0.0], [("HVCOR", 1.0)], [10.0, 20.0])
    m = 20000
    ra = gen.uniform(-30, 400, m); dec = np.degrees(np.arcsin(gen.uniform(-1, 1, m)))
    ra[:10] = [0, 90, 180, 270, 360, -0.0, 359.99999999999994, 720, -360, 1e-300]; dec[10:20] = [90, -90, 0, -0.0, 1e-300, 89.999999, -89.999999, 45, -45, 60]
    velocities(ra, dec, gen.uniform(-400, 400, m))
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    k = min(got.size, want.size)
    badw = np.flatnonzero((got[:k].view("u8") != want[:k].view("u8")) & ~(np.isnan(got[:k]) & np.isnan(want[:k])))
    if got.size != want.size or badw.size:
        print("mismatch: sizes", got.size, want.size, "words", badw.size, [(int(i), got[i], want[i]) for i in badw[:6]]); sys.exit(1)
    print(f"two_component: mw_lsr_outside {stats}: {want.size} values bit-exact")


DRIVER = r"""
use lvmdap_rs::two_component::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let mut take = |k: usize, i: &mut usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    while i < v.len() {
        let kind = v[i] as i64; let n = v[i + 1] as usize; i += 2;
        let ra = take(n, &mut i); let dec = take(n, &mut i); let vel = take(n, &mut i);
        if kind == 1 { o.extend(lsrk_radial_velocity(&ra, &dec, &vel).unwrap()); continue; }
        let nc = v[i] as usize; i += 1;
        let mut cards = vec![];
        for _ in 0..nc {
            let l = v[i] as usize; i += 1;
            let key: String = take(l, &mut i).iter().map(|&x| x as u8 as char).collect();
            let val = v[i]; i += 1;
            cards.push((key, val));
        }
        match mw_lsr_outside(&ra, &dec, &cards, &vel) {
            Ok(MwLsr::Count(c)) => { o.push(0.0); o.push(c as f64); }
            Ok(MwLsr::NaN) => { o.push(1.0); o.push(f64::NAN); }
            Err(_) => o.push(2.0),
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
