//! `scipy.spatial.cKDTree` (scipy 1.17.0): construction (`build.cxx`) and the k-nearest-neighbour query
//! (`query.cxx::query_single_point`) for the Euclidean norm (p = 2) without periodic boxes.
//!
//! The construction depends on the element order left by the C++ standard library. The routines used by
//! scipy's Linux wheels (GNU libstdc++) are transcribed literally:
//! - `std::nth_element`: introselect, median-of-three pivot moved to the first slot, unguarded partition,
//!   heap select at the depth limit, insertion sort below four elements;
//! - `std::partition`: the bidirectional two-ended swap;
//! - `std::min_element` / `std::max_element`: the first extremum.
//!
//! The query keeps the node priority queue and the bounded neighbour heap of `query.cxx` (same sift-up and
//! sift-down rules), so ties between equidistant points resolve as in scipy. Distances are kept squared
//! (`sqeuclidean_distance_double`, four-way unrolled accumulators) and rooted at the end.

#[derive(Clone, Debug)]
pub struct Node {
    pub split_dim: isize,
    pub split: f64,
    pub start_idx: usize,
    pub end_idx: usize,
    pub less: usize,
    pub greater: usize,
}

#[derive(Clone, Debug)]
pub struct CKDTree {
    pub n: usize,
    pub m: usize,
    pub leafsize: usize,
    pub data: Vec<f64>,
    pub maxes: Vec<f64>,
    pub mins: Vec<f64>,
    pub indices: Vec<usize>,
    pub nodes: Vec<Node>,
}

// ---------------------------------------------------------------- libstdc++ algorithms (stl_algo.h / stl_heap.h)

fn lg(n: usize) -> usize { (usize::BITS - 1 - n.leading_zeros()) as usize }

fn move_median_to_first<F: Fn(usize, usize) -> bool>(s: &mut [usize], result: usize, a: usize, b: usize, c: usize, less: &F) {
    if less(s[a], s[b]) {
        if less(s[b], s[c]) { s.swap(result, b) } else if less(s[a], s[c]) { s.swap(result, c) } else { s.swap(result, a) }
    } else if less(s[a], s[c]) {
        s.swap(result, a)
    } else if less(s[b], s[c]) {
        s.swap(result, c)
    } else {
        s.swap(result, b)
    }
}

fn unguarded_partition<F: Fn(usize, usize) -> bool>(s: &mut [usize], mut first: usize, mut last: usize, pivot: usize, less: &F) -> usize {
    loop {
        while less(s[first], s[pivot]) { first += 1; }
        last -= 1;
        while less(s[pivot], s[last]) { last -= 1; }
        if first >= last { return first; }
        s.swap(first, last);
        first += 1;
    }
}

fn unguarded_partition_pivot<F: Fn(usize, usize) -> bool>(s: &mut [usize], first: usize, last: usize, less: &F) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(s, first, first + 1, mid, last - 1, less);
    unguarded_partition(s, first + 1, last, first, less)
}

fn insertion_sort<F: Fn(usize, usize) -> bool>(s: &mut [usize], first: usize, last: usize, less: &F) {
    if first == last { return; }
    for i in first + 1..last {
        if less(s[i], s[first]) {
            let val = s[i];
            s.copy_within(first..i, first + 1);
            s[first] = val;
        } else {
            let val = s[i];
            let mut l = i;
            let mut next = i - 1;
            while less(val, s[next]) {
                s[l] = s[next];
                l = next;
                next -= 1;
            }
            s[l] = val;
        }
    }
}

fn push_heap<F: Fn(usize, usize) -> bool>(s: &mut [usize], first: usize, mut hole: usize, top: usize, value: usize, less: &F) {
    let mut parent = hole.wrapping_sub(1) / 2;
    while hole > top && less(s[first + parent], value) {
        s[first + hole] = s[first + parent];
        hole = parent;
        parent = hole.wrapping_sub(1) / 2;
    }
    s[first + hole] = value;
}

fn adjust_heap<F: Fn(usize, usize) -> bool>(s: &mut [usize], first: usize, mut hole: usize, len: usize, value: usize, less: &F) {
    let top = hole;
    let mut second = hole;
    while len >= 1 && second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if less(s[first + second], s[first + second - 1]) { second -= 1; }
        s[first + hole] = s[first + second];
        hole = second;
    }
    if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        s[first + hole] = s[first + second - 1];
        hole = second - 1;
    }
    push_heap(s, first, hole, top, value, less);
}

fn make_heap<F: Fn(usize, usize) -> bool>(s: &mut [usize], first: usize, last: usize, less: &F) {
    if last - first < 2 { return; }
    let len = last - first;
    let mut parent = (len - 2) / 2;
    loop {
        let value = s[first + parent];
        adjust_heap(s, first, parent, len, value, less);
        if parent == 0 { return; }
        parent -= 1;
    }
}

fn heap_select<F: Fn(usize, usize) -> bool>(s: &mut [usize], first: usize, middle: usize, last: usize, less: &F) {
    make_heap(s, first, middle, less);
    for i in middle..last {
        if less(s[i], s[first]) {
            // __pop_heap(first, middle, i)
            let value = s[i];
            s[i] = s[first];
            adjust_heap(s, first, 0, middle - first, value, less);
        }
    }
}

/// `std::nth_element(first, nth, last, comp)` on `s[first..last]`.
pub fn nth_element<F: Fn(usize, usize) -> bool>(s: &mut [usize], mut first: usize, nth: usize, mut last: usize, less: &F) {
    if first == last || nth == last { return; }
    let mut depth = 2 * lg(last - first);
    while last - first > 3 {
        if depth == 0 {
            heap_select(s, first, nth + 1, last, less);
            s.swap(first, nth);
            return;
        }
        depth -= 1;
        let cut = unguarded_partition_pivot(s, first, last, less);
        if cut <= nth { first = cut } else { last = cut }
    }
    insertion_sort(s, first, last, less);
}

/// `std::partition(first, last, pred)` (bidirectional iterators): returns the partition point.
pub fn partition<P: Fn(usize) -> bool>(s: &mut [usize], mut first: usize, mut last: usize, pred: &P) -> usize {
    loop {
        loop {
            if first == last { return first; }
            if pred(s[first]) { first += 1 } else { break }
        }
        last -= 1;
        loop {
            if first == last { return first; }
            if !pred(s[last]) { last -= 1 } else { break }
        }
        s.swap(first, last);
        first += 1;
    }
}

fn min_element<F: Fn(usize, usize) -> bool>(s: &[usize], first: usize, last: usize, less: &F) -> usize {
    let mut r = first;
    for i in first + 1..last { if less(s[i], s[r]) { r = i; } }
    r
}

fn max_element<F: Fn(usize, usize) -> bool>(s: &[usize], first: usize, last: usize, less: &F) -> usize {
    let mut r = first;
    for i in first + 1..last { if less(s[r], s[i]) { r = i; } }
    r
}

/// C `nextafter(x, +inf)`.
fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY { return x; }
    if x == 0.0 { return f64::from_bits(1); }
    let b = x.to_bits();
    f64::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}

// ---------------------------------------------------------------- construction

impl CKDTree {
    /// `cKDTree(data, leafsize, compact_nodes, copy_data, balanced_tree)` for `n` points of dimension `m` (row-major).
    /// Errors are the ValueError texts of `_ckdtree.pyx`.
    pub fn new(data: Vec<f64>, n: usize, m: usize, leafsize: i64, compact_nodes: bool, balanced_tree: bool) -> Result<CKDTree, String> {
        assert_eq!(data.len(), n * m);
        if !data.iter().all(|v| v.is_finite()) {
            return Err("ValueError: data must be finite, check for nan or inf values".into());
        }
        if leafsize < 1 { return Err("ValueError: leafsize must be at least 1".into()); }
        let mut maxes = vec![0.0; m];
        let mut mins = vec![0.0; m];
        if n > 0 {
            // np.amax / np.amin along axis 0 (all values finite, so the reduction order is immaterial).
            for j in 0..m {
                let (mut hi, mut lo) = (data[j], data[j]);
                for i in 1..n { let v = data[i * m + j]; if v > hi { hi = v } if v < lo { lo = v } }
                maxes[j] = hi; mins[j] = lo;
            }
        }
        let mut t = CKDTree { n, m, leafsize: leafsize as usize, data, maxes: maxes.clone(), mins: mins.clone(),
                              indices: (0..n).collect(), nodes: Vec::new() };
        let mut tmaxes = maxes;
        let mut tmins = mins;
        t.build(0, n, &mut tmaxes, &mut tmins, balanced_tree, compact_nodes);
        Ok(t)
    }

    fn build(&mut self, start_idx: usize, end_idx: usize, maxes: &mut [f64], mins: &mut [f64], median: bool, compact: bool) -> usize {
        let m = self.m;
        self.nodes.push(Node { split_dim: -1, split: 0.0, start_idx, end_idx, less: 0, greater: 0 });
        let node_index = self.nodes.len() - 1;
        if end_idx - start_idx <= self.leafsize { return node_index; }
        if compact {
            let p0 = self.indices[start_idx] * m;
            for i in 0..m { maxes[i] = self.data[p0 + i]; mins[i] = self.data[p0 + i]; }
            for j in start_idx + 1..end_idx {
                let pj = self.indices[j] * m;
                for i in 0..m {
                    let tmp = self.data[pj + i];
                    maxes[i] = if maxes[i] > tmp { maxes[i] } else { tmp };
                    mins[i] = if mins[i] < tmp { mins[i] } else { tmp };
                }
            }
        }
        let mut d = 0usize;
        let mut size = 0.0;
        for i in 0..m {
            if maxes[i] - mins[i] > size { d = i; size = maxes[i] - mins[i]; }
        }
        let (maxval, minval) = (maxes[d], mins[d]);
        if maxval == minval { return node_index; }

        let data = std::mem::take(&mut self.data);
        let key = |a: usize| data[a * m + d];
        let less = |a: usize, b: usize| key(a) < key(b);
        let mut split;
        let mut p;
        {
            let idx = &mut self.indices;
            let part = |idx: &mut [usize], first: usize, last: usize, pivot: f64| partition(idx, first, last, &|a: usize| !(key(a) >= pivot));
            if median {
                let n_points = end_idx - start_idx;
                let mid = start_idx + n_points / 2;
                nth_element(idx, start_idx, mid, end_idx, &less);
                split = key(idx[mid]);
                p = part(idx, start_idx, mid, split);
            } else {
                split = (maxval + minval) / 2.0;
                p = part(idx, start_idx, end_idx, split);
            }
            if p == start_idx {
                let min_idx = idx[min_element(idx, start_idx, end_idx, &less)];
                split = next_up(key(min_idx));
                p = part(idx, start_idx, end_idx, split);
            } else if p == end_idx {
                let max_idx = idx[max_element(idx, start_idx, end_idx, &less)];
                split = key(max_idx);
                p = part(idx, start_idx, end_idx, split);
            }
        }
        let fixed_val = data[self.indices[start_idx] * m + d];
        self.data = data;
        if p == start_idx || p == end_idx {
            // assert(!_compact) is compiled out in release builds; the bounds are collapsed and the node rebuilt.
            self.nodes.pop();
            let mut tmins = mins.to_vec();
            let mut tmaxes = maxes.to_vec();
            tmins[d] = fixed_val;
            tmaxes[d] = fixed_val;
            return self.build(start_idx, end_idx, &mut tmaxes, &mut tmins, median, compact);
        }
        let (less_i, greater_i);
        if compact {
            less_i = self.build(start_idx, p, maxes, mins, median, compact);
            greater_i = self.build(p, end_idx, maxes, mins, median, compact);
        } else {
            let mut mids = maxes.to_vec();
            mids[d] = split;
            less_i = self.build(start_idx, p, &mut mids, mins, median, compact);
            let mut mids = mins.to_vec();
            mids[d] = split;
            greater_i = self.build(p, end_idx, maxes, &mut mids, median, compact);
        }
        let n = &mut self.nodes[node_index];
        n.less = less_i;
        n.greater = greater_i;
        n.split_dim = d as isize;
        n.split = split;
        node_index
    }
}

// ---------------------------------------------------------------- query

#[derive(Clone, Copy)]
struct HeapItem { priority: f64, contents: usize }

/// `struct heap` of query.cxx: a binary min-heap on `priority`.
struct Heap { h: Vec<HeapItem>, n: usize }

impl Heap {
    fn new() -> Heap { Heap { h: Vec::new(), n: 0 } }
    fn push(&mut self, item: HeapItem) {
        self.n += 1;
        if self.h.len() < self.n { self.h.push(item) }
        let mut i = self.n - 1;
        self.h[i] = item;
        while i > 0 && self.h[i].priority < self.h[(i - 1) / 2].priority {
            self.h.swap(i, (i - 1) / 2);
            i = (i - 1) / 2;
        }
    }
    fn peek(&self) -> HeapItem { self.h[0] }
    fn remove(&mut self) {
        self.h[0] = self.h[self.n - 1];
        self.n -= 1;
        let nn = self.n;
        let (mut i, mut j, mut k) = (0usize, 1usize, 2usize);
        while (j < nn && self.h[i].priority > self.h[j].priority) || (k < nn && self.h[i].priority > self.h[k].priority) {
            let l = if k < nn && self.h[j].priority > self.h[k].priority { k } else { j };
            self.h.swap(l, i);
            i = l;
            j = 2 * i + 1;
            k = 2 * i + 2;
        }
    }
    fn pop(&mut self) -> HeapItem { let it = self.h[0]; self.remove(); it }
}

struct NodeInfo { node: usize, min_distance: f64, side: Vec<f64> }

impl NodeInfo {
    fn update_side_distance(&mut self, d: usize, new_side_distance: f64) {
        // p = 2 is finite: min_distance += new - old
        self.min_distance += new_side_distance - self.side[d];
        self.side[d] = new_side_distance;
    }
}

/// `sqeuclidean_distance_double` (distance.h): four accumulators, then the remainder added in order.
fn sqeuclidean(u: &[f64], v: &[f64]) -> f64 {
    let n = u.len();
    let mut acc = [0.0f64; 4];
    let mut i = 0;
    while i + 4 <= n {
        for q in 0..4 { let d = u[i + q] - v[i + q]; acc[q] += d * d; }
        i += 4;
    }
    let mut s = acc[0] + acc[1] + acc[2] + acc[3];
    while i < n { let d = u[i] - v[i]; s += d * d; i += 1; }
    s
}

fn side_distance_from_min_max(x: f64, min: f64, max: f64) -> f64 {
    let mut s = 0.0;
    let t = x - max;
    if t > s { s = t } else { let t = min - x; if t > s { s = t } }
    s
}

impl CKDTree {
    /// `query_single_point<MinkowskiDistP2>` for one point: `ks` are the 1-based neighbour ranks requested
    /// (`kmax = max(ks)`). Missing neighbours give index `n` and distance inf.
    pub fn query_point(&self, x: &[f64], ks: &[usize], kmax: usize, eps: f64, distance_upper_bound: f64) -> (Vec<f64>, Vec<usize>) {
        let m = self.m;
        let mut pool: Vec<NodeInfo> = Vec::new();
        let mut q = Heap::new();
        let mut neighbors = Heap::new();
        pool.push(NodeInfo { node: 0, min_distance: 0.0, side: vec![0.0; m] });
        let mut ni1 = 0usize;
        for i in 0..m {
            let sd = side_distance_from_min_max(x[i], self.mins[i], self.maxes[i]);
            let sd = sd * sd;
            pool[ni1].side[i] = 0.0;
            pool[ni1].update_side_distance(i, sd);
        }
        let epsfac = { let tmp = 1.0 + eps; 1.0 / (tmp * tmp) };
        let mut dub = { let tmp = distance_upper_bound; tmp * tmp };
        loop {
            let node = &self.nodes[pool[ni1].node];
            if node.split_dim == -1 {
                for i in node.start_idx..node.end_idx {
                    let pi = self.indices[i];
                    let d = sqeuclidean(&self.data[pi * m..pi * m + m], x);
                    if d < dub {
                        if neighbors.n == kmax { neighbors.remove(); }
                        neighbors.push(HeapItem { priority: -d, contents: pi });
                        if neighbors.n == kmax { dub = -neighbors.peek().priority; }
                    }
                }
                if q.n == 0 { break; }
                ni1 = q.pop().contents;
            } else {
                let split_dim = node.split_dim as usize;
                let split = node.split;
                if pool[ni1].min_distance > dub * epsfac { break; }
                let ni2 = pool.len();
                pool.push(NodeInfo { node: 0, min_distance: pool[ni1].min_distance, side: pool[ni1].side.clone() });
                let sd;
                if x[split_dim] < split {
                    pool[ni1].node = node.less;
                    pool[ni2].node = node.greater;
                    sd = split - x[split_dim];
                } else {
                    pool[ni1].node = node.greater;
                    pool[ni2].node = node.less;
                    sd = x[split_dim] - split;
                }
                pool[ni2].update_side_distance(split_dim, sd * sd);
                let (mut a, mut b) = (ni1, ni2);
                if pool[a].min_distance > pool[b].min_distance { std::mem::swap(&mut a, &mut b); }
                ni1 = a;
                if pool[b].min_distance <= dub * epsfac {
                    q.push(HeapItem { priority: pool[b].min_distance, contents: b });
                }
            }
        }
        let nnb = neighbors.n;
        let mut sorted = vec![HeapItem { priority: 0.0, contents: 0 }; kmax];
        for i in (0..nnb).rev() { sorted[i] = neighbors.pop(); }
        let mut dd = Vec::with_capacity(ks.len());
        let mut ii = Vec::with_capacity(ks.len());
        for &k in ks {
            if k - 1 >= nnb {
                ii.push(self.n);
                dd.push(f64::INFINITY);
            } else {
                let nb = sorted[k - 1];
                ii.push(nb.contents);
                dd.push((-nb.priority).sqrt());
            }
        }
        (dd, ii)
    }

    /// `cKDTree.query(x, k)` for `xs` (row-major, `m` columns) with p = 2 and scalar or list `k` (1-based ranks).
    pub fn query(&self, xs: &[f64], ks: &[usize], eps: f64, distance_upper_bound: f64) -> Result<(Vec<f64>, Vec<usize>), String> {
        if !xs.iter().all(|v| v.is_finite()) {
            return Err("ValueError: 'x' must be finite, check for nan or inf values".into());
        }
        let kmax = *ks.iter().max().ok_or("Unsupported: empty k")?;
        let npts = xs.len() / self.m.max(1);
        let mut dd = Vec::with_capacity(npts * ks.len());
        let mut ii = Vec::with_capacity(npts * ks.len());
        for r in 0..npts {
            let (d, i) = self.query_point(&xs[r * self.m..(r + 1) * self.m], ks, kmax, eps, distance_upper_bound);
            dd.extend(d);
            ii.extend(i);
        }
        Ok((dd, ii))
    }
}
