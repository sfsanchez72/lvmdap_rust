fn pw(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        if n == 0 {
            return -0.0_f64;
        }
        let mut s = a[0];
        let mut i = 1usize;
        while i < n {
            s += a[i];
            i += 1;
        }
        return s;
    }

    if n <= 128 {
        let mut r = [0.0_f64; 8];
        let mut j = 0usize;
        while j < 8 {
            r[j] = a[j];
            j += 1;
        }

        let limit = n - (n % 8);
        let mut i = 8usize;
        while i < limit {
            let mut j = 0usize;
            while j < 8 {
                r[j] += a[i + j];
                j += 1;
            }
            i += 8;
        }

        let mut s = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));

        let mut k = limit;
        while k < n {
            s += a[k];
            k += 1;
        }
        return s;
    }

    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pw(&a[..n2]) + pw(&a[n2..])
}

pub fn PDF_get(data: &[f64], nz: usize, ny: usize, nx: usize, coeff: &[f64]) -> Option<Vec<f64>> {
    if coeff.len() != nz {
        return None;
    }

    let scl = pw(coeff);
    if scl == 0.0 {
        return None;
    }

    let pixels = ny * nx;
    let mut out = Vec::with_capacity(pixels);

    if pixels == 1 {
        let mut products = Vec::with_capacity(nz);
        let mut z = 0usize;
        while z < nz {
            products.push(data[z] * coeff[z]);
            z += 1;
        }
        let num = pw(&products);
        out.push(num / scl);
    } else {
        let mut p = 0usize;
        while p < pixels {
            let mut num = data[p] * coeff[0];
            let mut z = 1usize;
            while z < nz {
                num += data[z * pixels + p] * coeff[z];
                z += 1;
            }
            out.push(num / scl);
            p += 1;
        }
    }

    Some(out)
}
