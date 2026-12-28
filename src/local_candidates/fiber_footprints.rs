extern "C" {
    fn pow(x: f64, y: f64) -> f64;
    fn exp(x: f64) -> f64;
}

#[inline]
fn c_pow(x: f64, y: f64) -> f64 {
    unsafe { pow(x, y) }
}

#[inline]
fn c_exp(x: f64) -> f64 {
    unsafe { exp(x) }
}

pub fn fiber_footprints(
    positions: &[f64],
    ny: usize,
    nx: usize,
    pixel_size: f64,
    kernel_radius: f64,
) -> Option<(Vec<i64>, Vec<f64>, Vec<i64>)> {
    let radius = kernel_radius / pixel_size;
    let ps2 = c_pow(pixel_size, std::hint::black_box(2.0));
    let kr2 = c_pow(kernel_radius, std::hint::black_box(2.0));

    let nx_i = nx as i64;
    let ny_i = ny as i64;

    let mut indices: Vec<i64> = Vec::new();
    let mut weights: Vec<f64> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();

    for pair in positions.chunks_exact(2) {
        let x = pair[0];
        let y = pair[1];

        let x0 = ((x - radius).ceil() as i64).max(0);
        let x1 = nx_i.min((x + radius).floor() as i64 + 1);

        let y0 = ((y - radius).ceil() as i64).max(0);
        let y1 = ny_i.min((y + radius).floor() as i64 + 1);

        if x1 < x0 || y1 < y0 {
            return None;
        }

        let mut count: i64 = 0;
        let mut yy = y0;

        while yy < y1 {
            let mut xx = x0;

            while xx < x1 {
                let dx = (xx as f64) - x;
                let dy = (yy as f64) - y;

                let distance_sq = (dx * dx + dy * dy) * ps2;

                if distance_sq <= kr2 {
                    let index = yy * nx_i + xx;
                    let weight = c_exp((-0.5 * distance_sq) / 342.25);

                    indices.push(index);
                    weights.push(weight);
                    count += 1;
                }

                xx += 1;
            }

            yy += 1;
        }

        counts.push(count);
    }

    Some((indices, weights, counts))
}
