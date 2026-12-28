//! Native two-dimensional Clough–Tocher interpolation for stellar PDF grids.
//! Based on SciPy's _interpnd, copyright Pauli Virtanen, 2010.
//! License: notices/SCIPY-CLOUGH-TOCHER (BSD-3-Clause).

use crate::qhull::{find_simplex, Delaunay};

pub struct CloughTocher {
    triangulation: Delaunay,
    values: Vec<f64>,
    gradients: Vec<[f64; 2]>,
}

fn point(t: &Delaunay, i: usize) -> [f64; 2] {
    [t.points[2*i], t.points[2*i+1]]
}

fn vertices(t: &Delaunay, i: usize) -> [usize; 3] {
    [t.simplices[3*i] as usize, t.simplices[3*i+1] as usize, t.simplices[3*i+2] as usize]
}

impl CloughTocher {
    pub fn new(points: &[f64], values: &[f64]) -> Result<Self, String> {
        if points.len() != values.len().saturating_mul(2) || values.len() < 3 {
            return Err("Clough–Tocher requires at least three matching 2D samples".into());
        }
        let t = Delaunay::new(points, values.len(), 2)?;
        let mut adjacent = vec![Vec::new(); values.len()];
        for i in 0..t.nsimplex {
            let tri = vertices(&t, i);
            for j in tri {
                for k in tri {
                    if j != k && !adjacent[j].contains(&k) {
                        adjacent[j].push(k);
                    }
                }
            }
        }

        let mut gradients = vec![[0.0_f64; 2]; values.len()];
        for _ in 0..400 {
            let mut error = 0.0_f64;
            for i in 0..values.len() {
                let [x, y] = point(&t, i);
                let (mut qxx, mut qxy, mut qyy, mut sx, mut sy) = (0., 0., 0., 0., 0.);
                for &j in &adjacent[i] {
                    let [u, v] = point(&t, j);
                    let (ex, ey) = (u-x, v-y);
                    let length = (ex*ex + ey*ey).sqrt();
                    let l3 = length * length * length;
                    let df2 = -ex*gradients[j][0] - ey*gradients[j][1];
                    let edge = 6.0*(values[i] - values[j]) - 2.0*df2;
                    qxx += 4.0*ex*ex/l3;
                    qxy += 4.0*ex*ey/l3;
                    qyy += 4.0*ey*ey/l3;
                    sx += edge*ex/l3;
                    sy += edge*ey/l3;
                }
                let det = qxx*qyy - qxy*qxy;
                let rx = (qyy*sx - qxy*sy)/det;
                let ry = (-qxy*sx + qxx*sy)/det;
                let old = gradients[i];
                gradients[i] = [-rx, -ry];
                let change = (old[0]+rx).abs().max((old[1]+ry).abs());
                error = error.max(change / 1.0_f64.max(rx.abs().max(ry.abs())));
            }
            if error < 1e-6 { break; }
        }
        Ok(Self {triangulation:t, values:values.to_vec(), gradients})
    }

    /// Evaluate ordered pairs, returning NaN outside the triangulation.
    pub fn evaluate(&self, points: &[[f64; 2]]) -> Vec<f64> {
        let mut start = 0;
        let eps = 100.0*f64::EPSILON;
        points.iter().map(|p| {
            let mut b = [0.; 3];
            let i = find_simplex(&self.triangulation, &mut b, p, &mut start, eps, eps.sqrt());
            if i < 0 { f64::NAN } else { self.patch(i as usize, b) }
        }).collect()
    }

    fn patch(&self, i: usize, b: [f64; 3]) -> f64 {
        let t = &self.triangulation;
        let ids = vertices(t, i);
        let p = ids.map(|j| point(t, j));
        let f = ids.map(|j| self.values[j]);
        let df = ids.map(|j| self.gradients[j]);
        let edge = |u: usize,v: usize| df[u][0]*(p[v][0]-p[u][0])+df[u][1]*(p[v][1]-p[u][1]);
        let [c3000,c0300,c0030] = f;
        let c2100 = (edge(0,1)+3.*c3000)/3.;
        let c2010 = (edge(0,2)+3.*c3000)/3.;
        let c1200 = (edge(1,0)+3.*c0300)/3.;
        let c0210 = (edge(1,2)+3.*c0300)/3.;
        let c1020 = (edge(2,0)+3.*c0030)/3.;
        let c0120 = (edge(2,1)+3.*c0030)/3.;
        let c2001 = (c2100+c2010+c3000)/3.;
        let c0201 = (c1200+c0300+c0210)/3.;
        let c0021 = (c1020+c0120+c0030)/3.;

        // Each shared edge uses the neighbouring centroid in local barycentric coordinates.
        let g: [f64; 3] = std::array::from_fn(|k| {
            let next = t.neighbors[3*i+k];
            if next < 0 { return -0.5; }
            let [a,b,c] = vertices(t,next as usize).map(|j|point(t,j));
            let tr = &t.transform[6*i..6*i+6];
            let dx = (a[0]+b[0]+c[0])/3. - tr[4];
            let dy = (a[1]+b[1]+c[1])/3. - tr[5];
            let u = tr[0]*dx+tr[1]*dy;
            let v = tr[2]*dx+tr[3]*dy;
            let cs = [u,v,1.-u-v];
            let (p,q) = (cs[(k+2)%3],cs[(k+1)%3]);
            (2.*p+q-1.)/(2.-3.*p-3.*q)
        });
        let c0111 = (g[0]*(-c0300+3.*c0210-3.*c0120+c0030)
                    +(-c0300+2.*c0210-c0120+c0021+c0201))/2.;
        let c1011 = (g[1]*(-c0030+3.*c1020-3.*c2010+c3000)
                    +(-c0030+2.*c1020-c2010+c2001+c0021))/2.;
        let c1101 = (g[2]*(-c3000+3.*c2100-3.*c1200+c0300)
                    +(-c3000+2.*c2100-c1200+c2001+c0201))/2.;
        let c1002 = (c1101+c1011+c2001)/3.;
        let c0102 = (c1101+c0111+c0201)/3.;
        let c0012 = (c1011+c0111+c0021)/3.;
        let c0003 = (c1002+c0102+c0012)/3.;

        let lo = b[0].min(b[1]).min(b[2]);
        let [a,b,c] = b.map(|x| x-lo);
        let d = 3.*lo;
        a.powi(3)*c3000 + 3.*a*a*b*c2100 + 3.*a*a*c*c2010
            + 3.*a*a*d*c2001 + 3.*a*b*b*c1200
            + 6.*a*b*d*c1101 + 3.*a*c*c*c1020 + 6.*a*c*d*c1011
            + 3.*a*d*d*c1002 + b.powi(3)*c0300 + 3.*b*b*c*c0210
            + 3.*b*b*d*c0201 + 3.*b*c*c*c0120 + 6.*b*c*d*c0111
            + 3.*b*d*d*c0102 + c.powi(3)*c0030 + 3.*c*c*d*c0021
            + 3.*c*d*d*c0012 + d.powi(3)*c0003
    }
}
