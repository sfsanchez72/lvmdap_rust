pub fn _cap_cloud_refinement(
    win: &[f64],
    capped: &[bool],
    primary_start: &[f64],
    secondary_start: &[f64],
    cloud_windows: Option<&[f64]>,
    mw_component: &[i64],
) -> (Vec<f64>, Vec<i64>) {
    let n = capped.len();
    let mut win_out = win.to_vec();

    let cw = match cloud_windows {
        Some(v) => v,
        None => {
            let capped_out: Vec<i64> = capped
                .iter()
                .map(|&b| if b { 1 } else { 0 })
                .collect();
            return (win_out, capped_out);
        }
    };

    let mut capped_out: Vec<i64> = Vec::with_capacity(n);

    for r in 0..n {
        let mut rooms = [0.0_f64; 2];
        let mut available = [false; 2];

        for c in 0..2 {
            let s = if c == 0 {
                primary_start[r]
            } else {
                secondary_start[r]
            };
            let lo = cw[2 * c];
            let hi = cw[2 * c + 1];
            let a = s - lo;
            let b = hi - s;
            let room = if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if b < a {
                b
            } else {
                a
            };

            rooms[c] = room;

            let finite_room = room.is_finite();
            let nonnegative_room = room >= 0.0;
            let mw_is_two = mw_component[r] == 2;
            available[c] = finite_room && nonnegative_room && mw_is_two;
        }

        let mut capped_now = capped[r];
        for c in 0..2 {
            let original = win_out[2 * r + c];
            let exceeds = original > rooms[c];
            capped_now |= available[c] && exceeds;
        }
        capped_out.push(if capped_now { 1 } else { 0 });

        for c in 0..2 {
            if available[c] {
                let idx = 2 * r + c;
                let w = win_out[idx];
                win_out[idx] = if w.is_nan() {
                    w
                } else if rooms[c] < w {
                    rooms[c]
                } else {
                    w
                };
            }
        }
    }

    (win_out, capped_out)
}
