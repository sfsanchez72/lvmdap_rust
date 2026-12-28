pub fn mean_bands(wave: &[f64], spectrum: &[f64], valid: &[bool]) -> Vec<f64> {
    const BANDS: [(f64, f64); 4] = [
        (3700.0, 4500.0),
        (4500.0, 5500.0),
        (6000.0, 6800.0),
        (8000.0, 9000.0),
    ];

    assert!(wave.len() == spectrum.len());
    assert!(wave.len() == valid.len());

    let mut result = Vec::with_capacity(4);

    for &(lo, hi) in &BANDS {
        let mut selected = Vec::new();

        for i in 0..wave.len() {
            let use_it = valid[i] & (wave[i] >= lo) & (wave[i] <= hi);
            if use_it {
                selected.push(spectrum[i]);
            }
        }

        if selected.is_empty() {
            result.push(f64::NAN);
        } else {
            let n = selected.len() as f64;
            let value = (0.0 + pairwise_sum(&selected)) / n;
            result.push(value);
        }
    }

    result
}

fn pairwise_sum(a: &[f64]) -> f64 {
    const PW_BLOCKSIZE: usize = 128;

    let n = a.len();

    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        return res;
    }

    if n <= PW_BLOCKSIZE {
        let mut r = [0.0_f64; 8];
        for i in 0..8 {
            r[i] = a[i];
        }

        let mut i = 8;
        let limit = n - (n % 8);

        while i < limit {
            r[0] += a[i];
            r[1] += a[i + 1];
            r[2] += a[i + 2];
            r[3] += a[i + 3];
            r[4] += a[i + 4];
            r[5] += a[i + 5];
            r[6] += a[i + 6];
            r[7] += a[i + 7];
            i += 8;
        }

        let mut res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));

        while i < n {
            res += a[i];
            i += 1;
        }

        return res;
    }

    let mut n2 = n / 2;
    n2 -= n2 % 8;

    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}
