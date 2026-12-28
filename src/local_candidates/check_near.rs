pub fn check_near(ix: i64, iy: i64, seg: &[i64], nx: usize) -> i64 {
    let ny = (seg.len() / nx) as i64;
    let mut ix1 = ix - 1;
    let mut ix2 = ix + 2;
    let mut iy1 = iy - 1;
    let mut iy2 = iy + 2;

    if ix1 < 0 {
        ix1 = 0;
        ix2 = ix1 + 3;
    }
    if ix2 > (nx as i64 - 1) {
        ix2 = (nx as i64 - 1);
        ix1 = ix2 - 3;
    }
    if iy1 < 0 {
        iy1 = 0;
        iy2 = iy1 + 3;
    }
    if iy2 > (ny - 1) {
        iy2 = ny - 1;
        iy1 = iy2 - 3;
    }

    let mut a = 0i64;
    for iix in ix1..ix2 {
        for iiy in iy1..iy2 {
            if (iix != ix) && (iiy != iy) && (iix > 0) && (iix < nx as i64) && (iiy > 0) && (iiy < ny) {
                let idx = (iiy * nx as i64 + iix) as usize;
                if seg[idx] > 0 {
                    a += 1;
                }
            }
        }
    }
    a
}
