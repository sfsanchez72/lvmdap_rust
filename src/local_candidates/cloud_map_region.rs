use std::f64::consts::PI;

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
}

const FOOTPRINTS: [(i64, f64, f64, f64); 3] = [
    (1, 81.28, -69.78, 12.0),
    (2, 13.19, -72.83, 6.0),
    (5, 45.0, -73.5, 7.0),
];

#[inline]
fn sq(x: f64) -> f64 {
    unsafe { pow(x, std::hint::black_box(2.0)) }
}

#[inline]
fn clip_hav(hav: f64) -> f64 {
    if hav.is_nan() {
        hav
    } else {
        hav.max(0.0).min(1.0)
    }
}

pub fn cloud_map_region(ra: f64, dec: f64) -> i64 {
    let deg_to_rad = PI / 180.0;
    let rad_to_deg = 180.0 / PI;

    let rr = ra * deg_to_rad;
    let dr = dec * deg_to_rad;

    for &(code, center_ra, center_dec, radius) in &FOOTPRINTS {
        let cr = center_ra * deg_to_rad;
        let cd = center_dec * deg_to_rad;

        let hav = sq(((dr - cd) / 2.0).sin())
            + ((dr.cos() * cd.cos()) * sq(((rr - cr) / 2.0).sin()));

        let h = clip_hav(hav);
        let deg = (2.0 * h.sqrt().asin()) * rad_to_deg;

        if deg <= radius {
            return code;
        }
    }

    0
}
