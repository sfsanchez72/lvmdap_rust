pub fn find_confidence_interval(x: f64, pdf: &[f64], confidence_level: f64) -> f64 {
    let selected: Vec<f64> = pdf
        .iter()
        .copied()
        .filter(|&value| value > x)
        .collect();

    pairwise_sum(&selected) - confidence_level
}

fn pairwise_sum(values: &[f64]) -> f64 {
    const PW_BLOCKSIZE: usize = 128;
    let n = values.len();

    if n < 8 {
        let mut res = 0.0_f64;
        for &value in values {
            res += value;
        }
        return res;
    }

    if n <= PW_BLOCKSIZE {
        let mut r = [
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
        ];

        let mut i = 8usize;
        let block_end = n - (n % 8);

        while i < block_end {
            r[0] += values[i];
            r[1] += values[i + 1];
            r[2] += values[i + 2];
            r[3] += values[i + 3];
            r[4] += values[i + 4];
            r[5] += values[i + 5];
            r[6] += values[i + 6];
            r[7] += values[i + 7];
            i += 8;
        }

        let low = (r[0] + r[1]) + (r[2] + r[3]);
        let high = (r[4] + r[5]) + (r[6] + r[7]);
        let mut res = low + high;

        while i < n {
            res += values[i];
            i += 1;
        }

        return res;
    }

    let mut n2 = n / 2;
    n2 -= n2 % 8;

    pairwise_sum(&values[..n2]) + pairwise_sum(&values[n2..])
}
