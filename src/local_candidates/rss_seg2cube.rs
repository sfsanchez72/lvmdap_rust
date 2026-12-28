pub fn rss_seg2cube(rss: &[f64], nw: usize, seg: &[i64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(nw * seg.len());
    for w in 0..nw {
        for &id in seg {
            if id <= 0 {
                out.push(0.0);
            } else {
                let idx = ((id as usize) - 1) * nw + w;
                out.push(rss[idx]);
            }
        }
    }
    out
}
