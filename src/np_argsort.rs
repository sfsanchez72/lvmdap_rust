//! `np.argsort(a)` (default kind) for float64 as NumPy 2.3.5 runs it on an AVX2 host without AVX-512
//! (reference host). The call dispatches to Intel x86-simd-sort (commit 6a7a01da, bundled by NumPy 2.3.5)
//! `avx2_argsort<double>(arr, arg, n, hasnan=true)`:
//! - arrays with NaN go to libstdc++ `std::sort` with the NaN-last comparator;
//! - already sorted arrays keep the identity permutation;
//! - otherwise, a quicksort with a sampled pivot and the AVX2 compress-store partition (4-way unrolled),
//!   with a 4-lane bitonic key/index network for ranges of at most 256 elements and a `std::sort`
//!   fallback when the depth limit is reached.
//! The vector instructions are emulated lane by lane. Only the resulting order of equal keys matters,
//! and it is reproduced exactly; the key values are compared as IEEE doubles, as in the intrinsics.
//! On hosts with AVX-512 (or without AVX2) NumPy takes other code paths with different tie orders.

type V = [f64; 4];
type I = [usize; 4];
type M = [bool; 4];

const SWAP2: [usize; 4] = [1, 0, 3, 2];
const SWAP4: [usize; 4] = [2, 3, 0, 1];
const REV: [usize; 4] = [3, 2, 1, 0];
const OXA: M = [false, true, false, true];
const OXC: M = [false, false, true, true];

#[inline] fn perm<T: Copy>(x: [T; 4], p: [usize; 4]) -> [T; 4] { [x[p[0]], x[p[1]], x[p[2]], x[p[3]]] }
/// `_mm256_min_pd(x, y)`: x < y ? x : y.
#[inline] fn vmin(x: V, y: V) -> V { std::array::from_fn(|i| if x[i] < y[i] { x[i] } else { y[i] }) }
/// `_mm256_max_pd(x, y)`: x > y ? x : y.
#[inline] fn vmax(x: V, y: V) -> V { std::array::from_fn(|i| if x[i] > y[i] { x[i] } else { y[i] }) }
/// `_mm256_blendv_pd(x, y, m)`: y where m is set.
#[inline] fn blend<T: Copy>(x: [T; 4], m: M, y: [T; 4]) -> [T; 4] { std::array::from_fn(|i| if m[i] { y[i] } else { x[i] }) }
#[inline] fn veq(x: V, y: V) -> M { std::array::from_fn(|i| x[i] == y[i]) }
#[inline] fn vge(x: V, y: V) -> M { std::array::from_fn(|i| x[i] >= y[i]) }

/// key-only `cmp_merge`: min(in2, in1) / max(in2, in1) selected by mask (1 -> max).
#[inline] fn cmp_merge(in1: V, in2: V, m: M) -> V { blend(vmin(in2, in1), m, vmax(in2, in1)) }

/// key/index `cmp_merge`.
#[inline] fn cmp_merge_kv(in1: V, in2: V, idx1: &mut I, idx2: I, m: M) -> V {
    let tmp = cmp_merge(in1, in2, m);
    *idx1 = blend(idx2, veq(tmp, in1), *idx1);
    tmp
}

fn sort_reg4(k: V) -> V {
    let k = cmp_merge(k, perm(k, SWAP2), OXA);
    let k = cmp_merge(k, perm(k, REV), OXC);
    cmp_merge(k, perm(k, SWAP2), OXA)
}

fn sort_reg4_kv(mut k: V, i: &mut I) -> V {
    let p = perm(*i, SWAP2); k = cmp_merge_kv(k, perm(k, SWAP2), i, p, OXA);
    let p = perm(*i, REV); k = cmp_merge_kv(k, perm(k, REV), i, p, OXC);
    let p = perm(*i, SWAP2); cmp_merge_kv(k, perm(k, SWAP2), i, p, OXA)
}

fn bitonic_merge_reg4_kv(mut k: V, i: &mut I) -> V {
    let p = perm(*i, SWAP4); k = cmp_merge_kv(k, perm(k, SWAP4), i, p, OXC);
    let p = perm(*i, SWAP2); cmp_merge_kv(k, perm(k, SWAP2), i, p, OXA)
}

/// key/index `COEX`: equal keys keep their indices in place.
#[inline] fn coex(k: &mut [V], v: &mut [I], a: usize, b: usize) {
    let (k1, k2, i1, i2) = (k[a], k[b], v[a], v[b]);
    let kt1 = vmin(k1, k2);
    let kt2 = vmax(k1, k2);
    let e = veq(kt1, k1);
    v[a] = blend(i2, e, i1);
    v[b] = blend(i1, e, i2);
    k[a] = kt1;
    k[b] = kt2;
}

fn bitonic_merge_n_vec(k: &mut [V], v: &mut [I], n: usize) {
    for i in 0..n / 2 {
        let j = n - i - 1;
        k[j] = perm(k[j], REV); v[j] = perm(v[j], REV);
        coex(k, v, i, j);
        k[j] = perm(k[j], REV); v[j] = perm(v[j], REV);
    }
    // bitonic_clean_n_vec
    let mut num = n / 2;
    while num >= 2 {
        let mut j = 0;
        while j < n {
            for i in 0..num / 2 { coex(k, v, i + j, i + j + num / 2); }
            j += num;
        }
        num /= 2;
    }
    for i in 0..n { let mut ii = v[i]; k[i] = bitonic_merge_reg4_kv(k[i], &mut ii); v[i] = ii; }
}

/// `argsort_n<avx2_vector<double>, avx2_vector<uint64_t>, 256>(arr, idx, N)` on `idx` (N <= 256).
fn argsort_n(arr: &[f64], idx: &mut [usize], n: usize) {
    let mut nv = 64usize;
    while nv > 1 && n * 2 <= nv * 4 { nv /= 2; }
    let mut keys: Vec<V> = vec![[0.0; 4]; nv];
    let mut vals: Vec<I> = vec![[0; 4]; nv];
    let mut nread = vec![0usize; nv];
    for i in 0..nv {
        if i < nv / 2 {
            vals[i] = std::array::from_fn(|l| idx[4 * i + l]);
            nread[i] = 4;
        } else {
            let r = (n as i64 - 4 * i as i64).clamp(0, 4) as usize;
            nread[i] = r;
            vals[i] = std::array::from_fn(|l| if l < r { idx[4 * i + l] } else { usize::MAX });
        }
        keys[i] = std::array::from_fn(|l| if l < nread[i] { arr[vals[i][l]] } else { f64::INFINITY });
    }
    for i in 0..nv { let mut ii = vals[i]; keys[i] = sort_reg4_kv(keys[i], &mut ii); vals[i] = ii; }
    let mut per = 2;
    while per <= nv {
        for i in 0..nv / per { bitonic_merge_n_vec(&mut keys[i * per..(i + 1) * per], &mut vals[i * per..(i + 1) * per], per); }
        per *= 2;
    }
    for i in 0..nv { for l in 0..nread[i] { idx[4 * i + l] = vals[i][l]; } }
}

#[inline] fn gather(arr: &[f64], arg: &[usize], at: usize) -> V { std::array::from_fn(|l| arr[arg[at + l]]) }
#[inline] fn loadu(arg: &[usize], at: usize) -> I { std::array::from_fn(|l| arg[at + l]) }

/// `partition_vec_avx2` + `avx2_double_compressstore64`: lanes below the pivot go first in lane order,
/// lanes >= pivot fill from lane 3 downwards; the permuted vector is stored at `left`, then at `right - 4`.
fn partition_vec(arg: &mut [usize], left: usize, right: usize, argv: I, cur: V, pivot: V, minv: &mut V, maxv: &mut V) -> usize {
    let ge = vge(cur, pivot);
    let mut temp = [0usize; 4];
    let (mut l, mut r) = (0usize, 3usize);
    for j in 0..4 {
        if ge[j] { temp[r] = argv[j]; r = r.wrapping_sub(1); } else { temp[l] = argv[j]; l += 1; }
    }
    arg[left..left + 4].copy_from_slice(&temp);
    arg[right - 4..right].copy_from_slice(&temp);
    *minv = vmin(cur, *minv);
    *maxv = vmax(cur, *maxv);
    ge.iter().filter(|&&b| b).count()
}

fn reducemin(v: V) -> f64 { v.iter().copied().fold(f64::INFINITY, |a, b| if b < a { b } else { a }) }
fn reducemax(v: V) -> f64 { v.iter().copied().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a }) }

fn shorten(arr: &[f64], arg: &mut [usize], left: &mut usize, right: &mut usize, rem: usize, pivot: f64, sm: &mut f64, bg: &mut f64) {
    for _ in 0..rem {
        let x = arr[arg[*left]];
        if x < *sm { *sm = x; }
        if *bg < x { *bg = x; }
        if !(x < pivot) { *right -= 1; arg.swap(*left, *right); } else { *left += 1; }
    }
}

fn argpartition(arr: &[f64], arg: &mut [usize], mut left: usize, mut right: usize, pivot: f64, sm: &mut f64, bg: &mut f64) -> usize {
    let rem = (right - left) % 4;
    shorten(arr, arg, &mut left, &mut right, rem, pivot, sm, bg);
    if left == right { return left; }
    let pv = [pivot; 4];
    let mut minv = [*sm; 4];
    let mut maxv = [*bg; 4];
    if right - left == 4 {
        let av = loadu(arg, left);
        let v = gather(arr, arg, left);
        let amt = partition_vec(arg, left, left + 4, av, v, pv, &mut minv, &mut maxv);
        *sm = reducemin(minv); *bg = reducemax(maxv);
        return left + (4 - amt);
    }
    let (avl, vl) = (loadu(arg, left), gather(arr, arg, left));
    let (avr, vr) = (loadu(arg, right - 4), gather(arr, arg, right - 4));
    let mut r_store = right - 4;
    let mut l_store = left;
    left += 4;
    right -= 4;
    while right != left {
        let (av, cv);
        if (r_store + 4) - right < left - l_store {
            right -= 4;
            av = loadu(arg, right); cv = gather(arr, arg, right);
        } else {
            av = loadu(arg, left); cv = gather(arr, arg, left);
            left += 4;
        }
        let amt = partition_vec(arg, l_store, r_store + 4, av, cv, pv, &mut minv, &mut maxv);
        r_store -= amt;
        l_store += 4 - amt;
    }
    let amt = partition_vec(arg, l_store, r_store + 4, avl, vl, pv, &mut minv, &mut maxv);
    l_store += 4 - amt;
    let amt = partition_vec(arg, l_store, l_store + 4, avr, vr, pv, &mut minv, &mut maxv);
    l_store += 4 - amt;
    *sm = reducemin(minv); *bg = reducemax(maxv);
    l_store
}

fn argpartition_unrolled(arr: &[f64], arg: &mut [usize], mut left: usize, mut right: usize, pivot: f64, sm: &mut f64, bg: &mut f64) -> usize {
    const U: usize = 4;
    if right - left <= 8 * U * 4 { return argpartition(arr, arg, left, right, pivot, sm, bg); }
    let rem = (right - left) % (U * 4);
    shorten(arr, arg, &mut left, &mut right, rem, pivot, sm, bg);
    if left == right { return left; }
    let pv = [pivot; 4];
    let mut minv = [*sm; 4];
    let mut maxv = [*bg; 4];
    let mut avl = [[0usize; 4]; U]; let mut vl = [[0.0f64; 4]; U];
    let mut avr = [[0usize; 4]; U]; let mut vr = [[0.0f64; 4]; U];
    for ii in 0..U {
        avl[ii] = loadu(arg, left + 4 * ii); vl[ii] = gather(arr, arg, left + 4 * ii);
        avr[ii] = loadu(arg, right - 4 * (U - ii)); vr[ii] = gather(arr, arg, right - 4 * (U - ii));
    }
    let mut r_store = right - 4;
    let mut l_store = left;
    left += U * 4;
    right -= U * 4;
    while right != left {
        let mut av = [[0usize; 4]; U]; let mut cv = [[0.0f64; 4]; U];
        if (r_store + 4) - right < left - l_store {
            right -= U * 4;
            for ii in 0..U { av[ii] = loadu(arg, right + 4 * ii); cv[ii] = gather(arr, arg, right + 4 * ii); }
        } else {
            for ii in 0..U { av[ii] = loadu(arg, left + 4 * ii); cv[ii] = gather(arr, arg, left + 4 * ii); }
            left += U * 4;
        }
        for ii in 0..U {
            let amt = partition_vec(arg, l_store, r_store + 4, av[ii], cv[ii], pv, &mut minv, &mut maxv);
            l_store += 4 - amt;
            r_store -= amt;
        }
    }
    for ii in 0..U {
        let amt = partition_vec(arg, l_store, r_store + 4, avl[ii], vl[ii], pv, &mut minv, &mut maxv);
        l_store += 4 - amt;
        r_store -= amt;
    }
    for ii in 0..U {
        let amt = partition_vec(arg, l_store, r_store + 4, avr[ii], vr[ii], pv, &mut minv, &mut maxv);
        l_store += 4 - amt;
        r_store -= amt;
    }
    *sm = reducemin(minv); *bg = reducemax(maxv);
    l_store
}

fn get_pivot(arr: &[f64], arg: &[usize], left: usize, right: usize) -> f64 {
    if right - left >= 4 {
        let s = (right - left) / 4;
        let v = [arr[arg[left + 4 * s]], arr[arg[left + 3 * s]], arr[arg[left + 2 * s]], arr[arg[left + s]]];
        sort_reg4(v)[2]
    } else {
        arr[arg[right]]
    }
}

/// Number of depth-limit `std::sort` fallbacks taken (diagnostics for the replay tests).
pub static DEPTH_FALLBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn argsort_rec(arr: &[f64], arg: &mut [usize], left: usize, right: usize, max_iters: usize) {
    if max_iters == 0 {
        DEPTH_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        libstdcxx_sort(&mut arg[left..right + 1], &|a: usize, b: usize| arr[a] < arr[b]);
        return;
    }
    if right + 1 - left <= 256 {
        argsort_n(arr, &mut arg[left..], right + 1 - left);
        return;
    }
    let pivot = get_pivot(arr, arg, left, right);
    let (mut sm, mut bg) = (f64::INFINITY, f64::NEG_INFINITY);
    let pi = argpartition_unrolled(arr, arg, left, right + 1, pivot, &mut sm, &mut bg);
    if pivot != sm { argsort_rec(arr, arg, left, pi - 1, max_iters - 1); }
    if pivot != bg { argsort_rec(arr, arg, pi, right, max_iters - 1); }
}

// ---------------------------------------------------------------- libstdc++ std::sort (GCC)

fn lg(n: usize) -> usize { (usize::BITS - 1 - n.leading_zeros()) as usize }

/// `std::sort(first, last, comp)` from libstdc++: introsort (threshold 16, depth 2*lg(n), median of three
/// moved to the front, unguarded partition, heapsort on depth exhaustion) followed by the final insertion sort.
pub fn libstdcxx_sort(a: &mut [usize], comp: &dyn Fn(usize, usize) -> bool) {
    let n = a.len();
    if n == 0 { return; }
    introsort_loop(a, 0, n, 2 * lg(n), comp);
    final_insertion_sort(a, 0, n, comp);
}

fn introsort_loop(a: &mut [usize], first: usize, mut last: usize, mut depth: usize, comp: &dyn Fn(usize, usize) -> bool) {
    while last - first > 16 {
        if depth == 0 {
            make_heap(a, first, last, comp);
            let mut l = last;
            while l - first > 1 { l -= 1; pop_heap(a, first, l, l, comp); }
            return;
        }
        depth -= 1;
        let cut = unguarded_partition_pivot(a, first, last, comp);
        introsort_loop(a, cut, last, depth, comp);
        last = cut;
    }
}

fn unguarded_partition_pivot(a: &mut [usize], first: usize, last: usize, comp: &dyn Fn(usize, usize) -> bool) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(a, first, first + 1, mid, last - 1, comp);
    let (mut f, mut l) = (first + 1, last);
    loop {
        while comp(a[f], a[first]) { f += 1; }
        l -= 1;
        while comp(a[first], a[l]) { l -= 1; }
        if f >= l { return f; }
        a.swap(f, l);
        f += 1;
    }
}

fn move_median_to_first(a: &mut [usize], result: usize, x: usize, y: usize, z: usize, comp: &dyn Fn(usize, usize) -> bool) {
    let c = |i: usize, j: usize, a: &[usize]| comp(a[i], a[j]);
    let pick = if c(x, y, a) {
        if c(y, z, a) { y } else if c(x, z, a) { z } else { x }
    } else if c(x, z, a) { x } else if c(y, z, a) { z } else { y };
    a.swap(result, pick);
}

fn final_insertion_sort(a: &mut [usize], first: usize, last: usize, comp: &dyn Fn(usize, usize) -> bool) {
    if last - first > 16 {
        insertion_sort(a, first, first + 16, comp);
        for i in first + 16..last { unguarded_linear_insert(a, i, comp); }
    } else {
        insertion_sort(a, first, last, comp);
    }
}

fn insertion_sort(a: &mut [usize], first: usize, last: usize, comp: &dyn Fn(usize, usize) -> bool) {
    if first == last { return; }
    for i in first + 1..last {
        if comp(a[i], a[first]) {
            let v = a[i];
            a.copy_within(first..i, first + 1);
            a[first] = v;
        } else {
            unguarded_linear_insert(a, i, comp);
        }
    }
}

fn unguarded_linear_insert(a: &mut [usize], mut last: usize, comp: &dyn Fn(usize, usize) -> bool) {
    let v = a[last];
    let mut next = last - 1;
    while comp(v, a[next]) {
        a[last] = a[next];
        last = next;
        next = next.wrapping_sub(1);
    }
    a[last] = v;
}

fn adjust_heap(a: &mut [usize], first: usize, mut hole: usize, len: usize, value: usize, comp: &dyn Fn(usize, usize) -> bool) {
    let top = hole;
    let mut second = hole;
    while second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if comp(a[first + second], a[first + second - 1]) { second -= 1; }
        a[first + hole] = a[first + second];
        hole = second;
    }
    if len & 1 == 0 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        a[first + hole] = a[first + second - 1];
        hole = second - 1;
    }
    // __push_heap
    let mut parent = hole.wrapping_sub(1) / 2;
    while hole > top && comp(a[first + parent], value) {
        a[first + hole] = a[first + parent];
        hole = parent;
        parent = hole.wrapping_sub(1) / 2;
    }
    a[first + hole] = value;
}

fn make_heap(a: &mut [usize], first: usize, last: usize, comp: &dyn Fn(usize, usize) -> bool) {
    let len = last - first;
    if len < 2 { return; }
    let mut parent = (len - 2) / 2;
    loop {
        let v = a[first + parent];
        adjust_heap(a, first, parent, len, v, comp);
        if parent == 0 { return; }
        parent -= 1;
    }
}

fn pop_heap(a: &mut [usize], first: usize, last: usize, result: usize, comp: &dyn Fn(usize, usize) -> bool) {
    let v = a[result];
    a[result] = a[first];
    adjust_heap(a, first, 0, last - first, v, comp);
}

/// `np.argsort(a)` for a 1-D float64 array (NumPy 2.3.5, AVX2 dispatch; see the module notes).
pub fn np_argsort_f64(arr: &[f64]) -> Vec<usize> {
    let n = arr.len();
    let mut arg: Vec<usize> = (0..n).collect();
    if n <= 1 { return arg; }
    if arr.iter().any(|x| x.is_nan()) {
        libstdcxx_sort(&mut arg, &|a: usize, b: usize| {
            let (x, y) = (arr[a], arr[b]);
            if !x.is_nan() && !y.is_nan() { x < y } else { !x.is_nan() }
        });
        return arg;
    }
    if arr.windows(2).all(|w| !(w[1] < w[0])) { return arg; }
    argsort_rec(arr, &mut arg, 0, n - 1, 2 * ((n as f64).log2() as usize));
    arg
}
