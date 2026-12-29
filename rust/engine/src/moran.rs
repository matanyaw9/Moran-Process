//! Moran process on a weighted, possibly directed graph.
//!
//! W[i, j] > 0 means i can place offspring on j. Type 0 is the wild type (fitness 1);
//! type 1 is the mutant (fitness r).

use std::ops::Range;

pub const EXTINCT: i8 = 0;
pub const FIXED: i8 = 1;
pub const CENSORED: i8 = -1;

/// One run: outcome, Moran steps, and n_changes, the
/// steps in which a node changed type. Both engines give all three the same distribution.
pub(crate) type Outcome = (i8, u64, u64);

/// Outcomes of all runs, one column each, so they map straight onto numpy arrays.
#[derive(Default)]
pub struct Runs {
    pub outcome: Vec<i8>,
    pub steps: Vec<u64>,
    pub n_changes: Vec<u64>,
}

impl Runs {
    pub(crate) fn push(&mut self, (outcome, steps, n_changes): Outcome) {
        self.outcome.push(outcome);
        self.steps.push(steps);
        self.n_changes.push(n_changes);
    }
}

#[derive(Clone, Copy)]
pub enum Rule {
    Bd,
    Db,
    /// Edge j -> i (j replaces i) drawn with probability f_j W[j, i] over all edges: the general setting of
    /// Lieberman et al. 2005, which gives the Moran fixation probability on every undirected graph.
    Link,
    /// Each step is Bd with probability q, else dB: the delta-dB process of Tkadlec et al. 2020, delta = 1 - q.
    Mixed(f64),
}

/// xoshiro256++ seeded through splitmix64, as in the v1 C++ engine.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut s = seed;
        let mut splitmix = || {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Rng([splitmix(), splitmix(), splitmix(), splitmix()])
    }

    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Unbiased integer in [0, n), Lemire's method.
    fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let mut m = self.next() as u128 * n as u128;
        if (m as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (m as u64) < threshold {
                m = self.next() as u128 * n as u128;
            }
        }
        (m >> 64) as usize
    }

    /// Trials up to and including the first success, success probability p.
    fn geometric(&mut self, p: f64) -> f64 {
        if p >= 1.0 {
            return 1.0;
        }
        1.0 + ((1.0 - self.uniform()).ln() / (-p).ln_1p()).floor()
    }

    /// Index k drawn with probability weight(k) / total.
    fn pick(&mut self, len: usize, total: f64, weight: impl Fn(usize) -> f64) -> usize {
        let mut u = self.uniform() * total;
        let mut last = 0;
        for k in 0..len {
            let w = weight(k);
            if w > 0.0 {
                if u < w {
                    return k;
                }
                u -= w;
                last = k;
            }
        }
        last // only reached through float round-off
    }
}

/// CSR adjacency, either out-neighbors or in-neighbors (the transpose). Zero-weight
/// edges are dropped. `w` is None when all weights are equal (the unweighted case).
struct Adj {
    ptr: Vec<u32>,
    idx: Vec<u32>,
    w: Option<Vec<f32>>,
}

impl Adj {
    fn new(indptr: &[i32], indices: &[i32], weights: &[f64], transpose: bool) -> Self {
        let n = indptr.len() - 1;
        let edges = || {
            (0..n)
                .flat_map(|i| (indptr[i] as usize..indptr[i + 1] as usize).map(move |k| (i, k)))
                .filter(|&(_, k)| weights[k] > 0.0)
                .map(|(i, k)| {
                    let j = indices[k] as usize;
                    if transpose {
                        (j, i, weights[k])
                    } else {
                        (i, j, weights[k])
                    }
                })
        };
        let mut ptr = vec![0u32; n + 1];
        for (row, _, _) in edges() {
            ptr[row + 1] += 1;
        }
        for i in 0..n {
            ptr[i + 1] += ptr[i];
        }
        let mut next: Vec<usize> = ptr.iter().map(|&p| p as usize).collect();
        let mut idx = vec![0; ptr[n] as usize];
        let mut w = vec![0.0; ptr[n] as usize];
        for (row, col, x) in edges() {
            idx[next[row]] = col as u32;
            w[next[row]] = x as f32;
            next[row] += 1;
        }
        let weighted = w.windows(2).any(|p| p[0] != p[1]);
        Adj {
            ptr,
            idx,
            w: weighted.then_some(w),
        }
    }

    /// Replaces each row's weights by their running sum, for binary-search draws.
    fn cumulative(mut self) -> Self {
        if let Some(w) = &mut self.w {
            for row in self.ptr.windows(2) {
                let mut acc = 0.0f64; // f64 so long rows do not drift
                for k in row[0] as usize..row[1] as usize {
                    acc += w[k] as f64;
                    w[k] = acc as f32;
                }
            }
        }
        self
    }

    fn range(&self, i: usize) -> Range<usize> {
        self.ptr[i] as usize..self.ptr[i + 1] as usize
    }

    fn weight(&self, k: usize) -> f64 {
        self.w.as_ref().map_or(1.0, |w| w[k] as f64)
    }
}

/// Nodes grouped by type, so drawing a reproducer by fitness costs O(types), not O(n).
struct Population {
    kind: Vec<u8>,
    pools: Vec<Vec<u32>>,
    slot: Vec<u32>, // position of each node inside its pool
}

impl Population {
    fn new(n: usize, n_types: usize) -> Self {
        Population {
            kind: vec![0; n],
            pools: vec![Vec::new(); n_types],
            slot: vec![0; n],
        }
    }

    fn place(&mut self, initial: &[bool]) {
        let n = self.kind.len();
        self.kind.fill(0);
        for pool in &mut self.pools {
            pool.clear();
        }
        self.pools[0].extend(0..n as u32);
        self.slot
            .iter_mut()
            .enumerate()
            .for_each(|(i, s)| *s = i as u32);
        for (node, &mutant) in initial.iter().enumerate() {
            if mutant {
                self.set(node, 1);
            }
        }
    }

    fn set(&mut self, node: usize, t: u8) {
        let s = self.slot[node] as usize;
        let old = &mut self.pools[self.kind[node] as usize];
        old.swap_remove(s);
        if let Some(&moved) = old.get(s) {
            self.slot[moved as usize] = s as u32;
        }
        let new = &mut self.pools[t as usize];
        self.slot[node] = new.len() as u32;
        new.push(node as u32);
        self.kind[node] = t;
    }

    fn fixed(&self) -> Option<usize> {
        self.pools.iter().position(|p| p.len() == self.kind.len())
    }
}

/// One run from the current placement, Bd steps on `out` (cumulative weights) and dB steps on
/// `inc`. A step whose reproducer has no out-neighbors (Bd) or whose dying node has no
/// in-neighbors (dB) changes nothing but still counts.
fn run(
    out: &Adj,
    inc: &Adj,
    rule: Rule,
    fitness: &[f64],
    pop: &mut Population,
    rng: &mut Rng,
    max_steps: u64,
) -> Outcome {
    let n = pop.kind.len();
    if let Some(t) = pop.fixed() {
        return (if t == 1 { FIXED } else { EXTINCT }, 0, 0);
    }
    let mut changes = 0;
    for step in 1..=max_steps {
        let total: f64 = pop
            .pools
            .iter()
            .zip(fitness)
            .map(|(p, f)| p.len() as f64 * f)
            .sum();
        if total == 0.0 {
            return (CENSORED, max_steps, changes); // only fitness-0 types left, nothing can ever change
        }
        let birth_first = match rule {
            Rule::Bd => true,
            Rule::Db => false,
            Rule::Mixed(q) => rng.uniform() < q,
            Rule::Link => unreachable!("link runs in run_skipping only"),
        };
        let replaced = if birth_first {
            bd_step(out, fitness, pop, rng, total)
        } else {
            db_step(inc, fitness, pop, rng)
        };
        let Some((target, t)) = replaced else {
            continue;
        };
        if pop.kind[target] != t {
            pop.set(target, t);
            changes += 1;
            if pop.pools[t as usize].len() == n {
                return (if t == 1 { FIXED } else { EXTINCT }, step, changes);
            }
        }
    }
    (CENSORED, max_steps, changes)
}

/// Reproducer by fitness (`total` is the total fitness), then the node it replaces by its W row.
/// Returns that node and the reproducer's type, or None when the reproducer has no out-edges.
fn bd_step(
    out: &Adj,
    fitness: &[f64],
    pop: &Population,
    rng: &mut Rng,
    total: f64,
) -> Option<(usize, u8)> {
    let t = rng.pick(fitness.len(), total, |k| {
        pop.pools[k].len() as f64 * fitness[k]
    });
    let parent = pop.pools[t][rng.below(pop.pools[t].len())] as usize;
    let r = out.range(parent);
    if r.is_empty() {
        return None;
    }
    let k = match &out.w {
        None => rng.below(r.len()),
        Some(cum) => {
            let cum = &cum[r.clone()];
            let row_total = cum[cum.len() - 1] as f64;
            if row_total == 0.0 {
                return None;
            }
            let u = rng.uniform() * row_total;
            cum.partition_point(|&c| c as f64 <= u).min(r.len() - 1)
        }
    };
    Some((out.idx[r.start + k] as usize, t as u8))
}

/// Dying node i drawn uniformly, then its parent j with probability f_j W[j, i] / sum_k f_k W[k, i].
/// Returns i and the parent's type, or None when i has no in-edges.
fn db_step(inc: &Adj, fitness: &[f64], pop: &Population, rng: &mut Rng) -> Option<(usize, u8)> {
    let dead = rng.below(pop.kind.len());
    let r = inc.range(dead);
    let weight = |k: usize| {
        fitness[pop.kind[inc.idx[r.start + k] as usize] as usize] * inc.weight(r.start + k)
    };
    let in_total: f64 = (0..r.len()).map(weight).sum();
    if in_total == 0.0 {
        return None;
    }
    let parent = inc.idx[r.start + rng.pick(r.len(), in_total, weight)] as usize;
    Some((dead, pop.kind[parent]))
}

/// Fenwick tree over per-node rates: O(log n) update and weighted draw.
struct Fenwick {
    tree: Vec<f64>,
    total: f64,
}

impl Fenwick {
    fn build(&mut self, vals: &[f64]) {
        let n = vals.len();
        self.tree.clear();
        self.tree.push(0.0);
        self.tree.extend_from_slice(vals);
        for i in 1..=n {
            let j = i + (i & i.wrapping_neg());
            if j <= n {
                self.tree[j] += self.tree[i];
            }
        }
        self.total = vals.iter().sum();
    }

    fn add(&mut self, i: usize, delta: f64) {
        self.total += delta;
        let mut i = i + 1;
        while i < self.tree.len() {
            self.tree[i] += delta;
            i += i & i.wrapping_neg();
        }
    }

    /// The i with prefix(i) <= u < prefix(i + 1).
    fn find(&self, mut u: f64) -> usize {
        let n = self.tree.len() - 1;
        let (mut pos, mut step) = (0, 1 << n.ilog2());
        while step > 0 {
            if pos + step <= n && self.tree[pos + step] <= u {
                pos += step;
                u -= self.tree[pos];
            }
            step >>= 1;
        }
        pos.min(n - 1)
    }
}

/// Bookkeeping for Bd and link with null steps skipped. Edge i -> j is active when i and j
/// differ in type. Node i's rate, divided by the total step rate, is the chance that a step
/// picks i as the parent and changes something. Bd: rate f_i * (active out-weight) / (total
/// out-weight), total step rate the total fitness. Link: rate f_i * (active out-weight), total
/// step rate the sum of f_i * (total out-weight).
struct Active {
    inc: Adj, // in-neighbors: who is affected when a node flips
    link: bool,
    row_total: Vec<f64>, // total out-weight of each node
    count: Vec<u32>,     // active out-edges, exact, so "none left" never drifts
    weight: Vec<f64>,    // active out-weight
    rate: Vec<f64>,
    tree: Fenwick,
    mass: Vec<f64>, // per type, the sum of parent_weight over its nodes
    n_live: usize,  // nodes with rate > 0; 0 means the process is stuck
    flips: usize,
}

impl Active {
    fn new(out: &Adj, indptr: &[i32], indices: &[i32], weights: &[f64], link: bool) -> Self {
        let n = indptr.len() - 1;
        Active {
            inc: Adj::new(indptr, indices, weights, true),
            link,
            row_total: (0..n)
                .map(|i| out.range(i).map(|k| out.weight(k)).sum())
                .collect(),
            count: vec![0; n],
            weight: vec![0.0; n],
            rate: vec![0.0; n],
            tree: Fenwick {
                tree: Vec::with_capacity(n + 1),
                total: 0.0,
            },
            mass: Vec::new(),
            n_live: 0,
            flips: 0,
        }
    }

    fn reset(&mut self, out: &Adj, fitness: &[f64], kind: &[u8]) {
        for i in 0..kind.len() {
            self.recount(i, out, kind);
            self.rate[i] = self.rate_of(i, fitness, kind);
        }
        self.n_live = self.rate.iter().filter(|&&r| r > 0.0).count();
        self.mass.resize(fitness.len(), 0.0);
        self.rebuild(kind);
    }

    /// Recomputes the sums kept incrementally, which drops their round-off.
    fn rebuild(&mut self, kind: &[u8]) {
        self.tree.build(&self.rate);
        self.mass.fill(0.0);
        for (i, &t) in kind.iter().enumerate() {
            let w = self.parent_weight(i);
            self.mass[t as usize] += w;
        }
        self.flips = 0;
    }

    /// Node i's share of the total step rate per unit fitness: 1 under Bd, its out-weight under link.
    /// Under Bd a mass is then a node count, exact in f64, so total_rate equals the total fitness.
    fn parent_weight(&self, i: usize) -> f64 {
        if self.link { self.row_total[i] } else { 1.0 }
    }

    fn total_rate(&self, fitness: &[f64]) -> f64 {
        self.mass.iter().zip(fitness).map(|(m, f)| m * f).sum()
    }

    fn recount(&mut self, i: usize, out: &Adj, kind: &[u8]) {
        let (mut c, mut w) = (0, 0.0);
        for k in out.range(i) {
            if kind[out.idx[k] as usize] != kind[i] {
                c += 1;
                w += out.weight(k);
            }
        }
        self.count[i] = c;
        self.weight[i] = w;
    }

    fn rate_of(&self, i: usize, fitness: &[f64], kind: &[u8]) -> f64 {
        if self.count[i] == 0 {
            return 0.0;
        }
        let rate = fitness[kind[i] as usize] * self.weight[i];
        if self.link {
            rate
        } else {
            rate / self.row_total[i]
        }
    }

    fn update_rate(&mut self, i: usize, fitness: &[f64], kind: &[u8]) {
        let (old, new) = (self.rate[i], self.rate_of(i, fitness, kind));
        self.n_live = self.n_live + (new > 0.0) as usize - (old > 0.0) as usize;
        self.tree.add(i, new - old);
        self.rate[i] = new;
    }

    /// Node j has just changed from type `old` to kind[j].
    fn flip(&mut self, j: usize, old: u8, out: &Adj, fitness: &[f64], kind: &[u8]) {
        let moved = self.parent_weight(j);
        self.mass[old as usize] -= moved;
        self.mass[kind[j] as usize] += moved;
        self.recount(j, out, kind);
        self.update_rate(j, fitness, kind);
        for k in self.inc.range(j) {
            let src = self.inc.idx[k] as usize;
            let (was, now) = (kind[src] != old, kind[src] != kind[j]);
            if src == j || was == now {
                continue;
            }
            let w = self.inc.weight(k);
            if now {
                self.count[src] += 1;
                self.weight[src] += w;
            } else {
                self.count[src] -= 1;
                self.weight[src] = if self.count[src] == 0 {
                    0.0
                } else {
                    self.weight[src] - w
                };
            }
            self.update_rate(src, fitness, kind);
        }
        // Incremental updates accumulate round-off; a rebuild every n flips is O(1) amortized.
        self.flips += 1;
        if self.flips >= kind.len() {
            self.rebuild(kind);
        }
    }

    fn draw(&mut self, rng: &mut Rng) -> usize {
        loop {
            let i = self.tree.find(rng.uniform() * self.tree.total);
            if self.rate[i] > 0.0 {
                return i;
            }
            self.tree.build(&self.rate); // round-off landed on a zero-rate node
        }
    }
}

/// Bd or link, simulating only the steps that change the population. The null steps in between
/// are geometric with success probability (sum of rates) / (total step rate), so `steps` has the
/// same distribution as in `run`, and censoring at max_steps is unchanged.
fn run_skipping(
    out: &Adj,
    act: &mut Active,
    fitness: &[f64],
    pop: &mut Population,
    rng: &mut Rng,
    max_steps: u64,
) -> Outcome {
    let n = pop.kind.len();
    if let Some(t) = pop.fixed() {
        return (if t == 1 { FIXED } else { EXTINCT }, 0, 0);
    }
    act.reset(out, fitness, &pop.kind);
    let (mut steps, mut changes) = (0u64, 0u64);
    loop {
        if act.n_live == 0 {
            return (CENSORED, max_steps, changes); // no step can ever change anything again
        }
        let gap = rng.geometric(act.tree.total / act.total_rate(fitness));
        if gap > (max_steps - steps) as f64 {
            return (CENSORED, max_steps, changes);
        }
        steps += gap as u64;

        let parent = act.draw(rng);
        let t = pop.kind[parent];
        let r = out.range(parent);
        let differs = |k: usize| {
            if pop.kind[out.idx[r.start + k] as usize] != t {
                out.weight(r.start + k)
            } else {
                0.0
            }
        };
        let target = out.idx[r.start + rng.pick(r.len(), act.weight[parent], differs)] as usize;
        let old = pop.kind[target];
        pop.set(target, t);
        changes += 1;
        if pop.pools[t as usize].len() == n {
            return (if t == 1 { FIXED } else { EXTINCT }, steps, changes);
        }
        act.flip(target, old, out, fitness, &pop.kind);
    }
}

/// One run per seed on the CSR graph, each from `initial` (true = mutant, fitness r). Run k uses
/// its own generator, Rng::new(seeds[k]), so its result depends only on its seed: splitting the
/// seeds over several calls gives identical runs.
/// `skip_null` (Bd and link; link has no other engine) uses `run_skipping`: same output
/// distribution, fewer steps simulated.
#[allow(clippy::too_many_arguments)]
pub fn simulate(
    indptr: &[i32],
    indices: &[i32],
    weights: &[f64],
    initial: &[bool],
    r: f64,
    rule: Rule,
    skip_null: bool,
    seeds: &[u64],
    max_steps: u64,
) -> Runs {
    assert!(
        !skip_null || matches!(rule, Rule::Bd | Rule::Link),
        "null-step skipping is Bd and link only"
    );
    assert!(
        skip_null || !matches!(rule, Rule::Link),
        "link runs with null-step skipping only"
    );
    let out = Adj::new(indptr, indices, weights, false);
    let fitness = [1.0, r];
    let mut pop = Population::new(indptr.len() - 1, fitness.len());
    let mut runs = Runs::default();
    if skip_null {
        let mut act = Active::new(&out, indptr, indices, weights, matches!(rule, Rule::Link));
        for &seed in seeds {
            let mut rng = Rng::new(seed);
            pop.place(initial);
            runs.push(run_skipping(
                &out, &mut act, &fitness, &mut pop, &mut rng, max_steps,
            ));
        }
    } else {
        // Both directions for every rule: O(edges), small next to the runs.
        let (out, inc) = (out.cumulative(), Adj::new(indptr, indices, weights, true));
        for &seed in seeds {
            let mut rng = Rng::new(seed);
            pop.place(initial);
            runs.push(run(
                &out, &inc, rule, &fitness, &mut pop, &mut rng, max_steps,
            ));
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr(n: usize, edges: &[(usize, usize)]) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        let mut sorted = edges.to_vec();
        sorted.sort();
        let mut indptr = vec![0i32; n + 1];
        for &(i, _) in &sorted {
            indptr[i + 1] += 1;
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        let indices = sorted.iter().map(|&(_, j)| j as i32).collect();
        (indptr, indices, vec![1.0; sorted.len()])
    }

    fn undirected(edges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        edges.iter().flat_map(|&(i, j)| [(i, j), (j, i)]).collect()
    }

    fn complete(n: usize) -> Vec<(usize, usize)> {
        (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .collect()
    }

    fn star(n: usize) -> Vec<(usize, usize)> {
        (1..n).map(|j| (0, j)).collect()
    }

    /// A hub with 4 leaves, one leaf carrying a pendant node.
    fn broom() -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        csr(6, &undirected(&[(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)]))
    }

    /// Edges i -> i+1 and i -> i+2 (mod 5) of weights 1 to 3; in-weight differs from out-weight at nodes 0, 1 and 4.
    fn weighted_directed() -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        let mut graph = csr(
            5,
            &(0..5)
                .flat_map(|i| [(i, (i + 1) % 5), (i, (i + 2) % 5)])
                .collect::<Vec<_>>(),
        );
        for k in 0..graph.2.len() {
            graph.2[k] = 1.0 + (k % 3) as f64;
        }
        graph
    }

    fn moran_fixation_prob(n: usize, r: f64) -> f64 {
        (1.0 - 1.0 / r) / (1.0 - r.powi(-(n as i32)))
    }

    type Engine = (Rule, bool);
    // Engines that give the Moran formula on circulations such as the complete graph and the directed cycle.
    const MORAN: [Engine; 3] = [(Rule::Bd, false), (Rule::Bd, true), (Rule::Link, true)];
    const ALL: [Engine; 5] = [
        (Rule::Bd, false),
        (Rule::Bd, true),
        (Rule::Db, false),
        (Rule::Link, true),
        (Rule::Mixed(0.5), false),
    ];

    fn initial(n: usize, mutant: usize) -> Vec<bool> {
        (0..n).map(|i| i == mutant).collect()
    }

    fn seeds(n: usize, seed: u64) -> Vec<u64> {
        (0..n).map(|i| seed + i as u64).collect()
    }

    /// Fraction of runs fixed by a single mutant on node `mutant`, asserting nothing was censored.
    fn fixation_prob(
        (p, i, w): &(Vec<i32>, Vec<i32>, Vec<f64>),
        mutant: usize,
        r: f64,
        (rule, skip): Engine,
        repeats: usize,
    ) -> f64 {
        let outcome = simulate(
            p,
            i,
            w,
            &initial(p.len() - 1, mutant),
            r,
            rule,
            skip,
            &seeds(repeats, 42),
            1_000_000,
        )
        .outcome;
        assert!(outcome.iter().all(|&x| x != CENSORED));
        outcome.iter().filter(|&&x| x == FIXED).count() as f64 / repeats as f64
    }

    fn assert_close(got: f64, want: f64, repeats: usize) {
        let se = (want * (1.0 - want) / repeats as f64).sqrt();
        assert!(
            (got - want).abs() < 4.0 * se,
            "got {got}, want {want} +- {se}"
        );
    }

    #[test]
    fn complete_graph_matches_moran_formula() {
        let (n, r, reps) = (10, 2.0_f64, 20_000);
        for e in MORAN {
            assert_close(
                fixation_prob(&csr(n, &complete(n)), 0, r, e, reps),
                moran_fixation_prob(n, r),
                reps,
            );
        }
    }

    #[test]
    fn directed_cycle_matches_moran_formula() {
        let (n, r, reps) = (8, 1.5_f64, 20_000);
        let cycle: Vec<_> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        for e in MORAN {
            assert_close(
                fixation_prob(&csr(n, &cycle), 0, r, e, reps),
                moran_fixation_prob(n, r),
                reps,
            );
        }
    }

    /// Every run from `mutant` must end in `expected`, for every engine.
    fn assert_always(graph: &(Vec<i32>, Vec<i32>, Vec<f64>), mutant: usize, expected: i8) {
        let (p, i, w) = graph;
        for (rule, skip) in ALL {
            let outcome = simulate(
                p,
                i,
                w,
                &initial(p.len() - 1, mutant),
                3.0,
                rule,
                skip,
                &seeds(200, 3),
                1_000_000,
            )
            .outcome;
            assert!(
                outcome.iter().all(|&x| x == expected),
                "mutant on {mutant}: expected {expected}"
            );
        }
    }

    // Undirected star whose leaf -> hub edges weigh 0 acts as the directed star: a mutant hub
    // always fixes and a mutant leaf never spreads. Ignoring weights would let leaves reproduce.
    #[test]
    fn zero_weight_edges_are_never_used() {
        let (p, i, mut w) = csr(5, &undirected(&star(5)));
        for k in 0..w.len() {
            w[k] = if (p[0] as usize..p[1] as usize).contains(&k) {
                i[k] as f64
            } else {
                0.0
            };
        }
        let graph = (p, i, w);
        assert_always(&graph, 0, FIXED);
        assert_always(&graph, 1, EXTINCT);
    }

    // Neutral drift: exactly one start node's lineage takes over, so the fixation
    // probabilities from all start nodes sum to 1 on any graph, also where they differ (star).
    #[test]
    fn neutral_fixation_probs_sum_to_one() {
        let star = csr(6, &undirected(&star(6)));
        for e in ALL {
            let mean = (0..6)
                .map(|m| fixation_prob(&star, m, 1.0, e, 10_000))
                .sum::<f64>()
                / 6.0;
            assert_close(mean, 1.0 / 6.0, 60_000);
        }
    }

    // Hub -> leaves: the hub is the only source, so a mutant fixes iff it starts there,
    // whatever r is. Reading W in the wrong direction would never fix (censored).
    #[test]
    fn directed_star_fixes_only_from_hub() {
        let graph = csr(5, &star(5));
        assert_always(&graph, 0, FIXED);
        assert_always(&graph, 1, EXTINCT);
    }

    // Each node has a single in-neighbor, so under dB the parent is forced and fitness
    // never matters. Reading in-neighbors as out-neighbors would also give this, but the
    // directed star test above would then fail.
    #[test]
    fn db_directed_cycle_is_neutral() {
        let cycle: Vec<_> = (0..8).map(|i| (i, (i + 1) % 8)).collect();
        assert_close(
            fixation_prob(&csr(8, &cycle), 0, 3.0, (Rule::Db, false), 20_000),
            1.0 / 8.0,
            20_000,
        );
    }

    /// Exact fixation probability of one mutant with fitness r from each start node. A state is a
    /// bitmask of mutant nodes; fixes[state] solves the absorption equations by Gauss-Seidel over
    /// all 2^n states, so small n only. A step copies j's type onto i along an edge j -> i, with the
    /// probability that `rule` gives that edge; steps that change nothing drop out of the equations.
    fn exact((p, i, w): &(Vec<i32>, Vec<i32>, Vec<f64>), r: f64, rule: Rule) -> Vec<f64> {
        let n = p.len() - 1;
        let edges: Vec<(usize, usize, f64)> = (0..n)
            .flat_map(|j| (p[j] as usize..p[j + 1] as usize).map(move |k| (j, i[k] as usize, w[k])))
            .filter(|&(_, _, weight)| weight > 0.0)
            .collect();
        let mut out_weight = vec![0.0; n];
        for &(j, _, weight) in &edges {
            out_weight[j] += weight;
        }
        let all_mutant = (1usize << n) - 1;
        let mut fixes = vec![0.0; all_mutant + 1];
        fixes[all_mutant] = 1.0;
        let mut in_total = vec![0.0; n]; // sum_k f_k W[k, i] for each node i
        for _ in 0..5_000 {
            for state in 1..all_mutant {
                let is_mutant = |j: usize| state >> j & 1 == 1;
                let fitness = |j: usize| if is_mutant(j) { r } else { 1.0 };
                let total_fitness: f64 = (0..n).map(fitness).sum();
                in_total.fill(0.0);
                for &(j, dead, weight) in &edges {
                    in_total[dead] += fitness(j) * weight;
                }
                let link_total: f64 = in_total.iter().sum();
                let bd =
                    |j: usize, weight: f64| fitness(j) / total_fitness * weight / out_weight[j];
                let db = |j: usize, dead: usize, weight: f64| {
                    fitness(j) * weight / in_total[dead] / n as f64
                };
                let (mut p_move, mut p_fix_after_move) = (0.0, 0.0);
                for &(j, dead, weight) in &edges {
                    if is_mutant(j) == is_mutant(dead) {
                        continue;
                    }
                    let p_step = match rule {
                        Rule::Bd => bd(j, weight),
                        Rule::Db => db(j, dead, weight),
                        Rule::Link => fitness(j) * weight / link_total,
                        Rule::Mixed(q) => q * bd(j, weight) + (1.0 - q) * db(j, dead, weight),
                    };
                    p_move += p_step;
                    p_fix_after_move += p_step * fixes[state ^ 1 << dead];
                }
                fixes[state] = p_fix_after_move / p_move;
            }
        }
        (0..n).map(|j| fixes[1 << j]).collect()
    }

    fn mean_exact(graph: &(Vec<i32>, Vec<i32>, Vec<f64>), r: f64, rule: Rule) -> f64 {
        let per_node = exact(graph, r, rule);
        per_node.iter().sum::<f64>() / per_node.len() as f64
    }

    // dB on the complete graph is a birth-death chain whose ratios telescope to
    // fixation_prob = (N-1)/N * (1 - 1/r) / (1 - r^-(N-1)). Checks `exact` itself, then the engine.
    #[test]
    fn db_complete_graph_matches_formula() {
        let (n, r, reps) = (8, 2.0_f64, 20_000);
        let want = (n - 1) as f64 / n as f64 * (1.0 - 1.0 / r) / (1.0 - r.powi(1 - n as i32));
        let graph = csr(n, &complete(n));
        assert!((mean_exact(&graph, r, Rule::Db) - want).abs() < 1e-9);
        assert_close(
            fixation_prob(&graph, 0, r, (Rule::Db, false), reps),
            want,
            reps,
        );
    }

    // On the broom raw weights, used here, give fixation_prob 0.296 at r=2 and row-normalized
    // weights 0.317. At 200k runs the tolerance is 4 SE = 0.004, so this test tells the two apart.
    // The plain star cannot: there, every dying node's candidate parents have the same out-degree.
    #[test]
    fn db_matches_exact_on_broom_and_weighted_directed() {
        let reps = 200_000;
        for (graph, r) in [(broom(), 2.0), (weighted_directed(), 1.5)] {
            let n = graph.0.len() - 1;
            let mean = (0..n)
                .map(|m| fixation_prob(&graph, m, r, (Rule::Db, false), reps / n))
                .sum::<f64>()
                / n as f64;
            assert_close(mean, mean_exact(&graph, r, Rule::Db), reps);
        }
    }

    // Link on an undirected graph, weighted or not: each mutant-resident edge pushes the mutant count
    // up with weight r w and down with weight w, so fixation_prob is Moran's from every start node.
    // Under Bd the star's hub and leaf differ a lot, so this also checks that link does not normalize rows.
    #[test]
    fn link_is_moran_on_undirected_graphs() {
        let mut weighted = csr(
            6,
            &undirected(&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)]),
        );
        for row in 0..6 {
            for k in weighted.0[row] as usize..weighted.0[row + 1] as usize {
                weighted.2[k] = 1.0 + ((row + weighted.1[k] as usize) % 3) as f64; // symmetric: W[i, j] = W[j, i]
            }
        }
        let reps = 20_000;
        for (graph, r) in [(csr(8, &undirected(&star(8))), 2.0), (weighted, 1.5)] {
            let want = moran_fixation_prob(graph.0.len() - 1, r);
            for (node, prob) in exact(&graph, r, Rule::Link).into_iter().enumerate() {
                assert!(
                    (prob - want).abs() < 1e-9,
                    "exact link from node {node}: {prob}, Moran {want}"
                );
            }
            for mutant in [0, 1] {
                assert_close(
                    fixation_prob(&graph, mutant, r, (Rule::Link, true), reps),
                    want,
                    reps,
                );
            }
        }
    }

    // weighted_directed is not balanced, so link is not Moran there. From node 1 at r = 1.5 the exact
    // fixation_prob is 0.544, against Moran's 0.384 and 0.262 with W read backwards.
    #[test]
    fn link_matches_exact_on_weighted_directed() {
        let (graph, r, reps) = (weighted_directed(), 1.5, 20_000);
        let want = exact(&graph, r, Rule::Link);
        for mutant in [0, 1] {
            assert_close(
                fixation_prob(&graph, mutant, r, (Rule::Link, true), reps),
                want[mutant],
                reps,
            );
        }
    }

    // On the broom at r = 2 the exact means are Bd 0.569, dB 0.296, mixed 0.5 0.421 and mixed 0.2 0.348,
    // all further apart than the 0.004 tolerance. At q = 0.5 the edge weight 1/d_i + 1/d_j is symmetric,
    // so neutral fixation_prob is 1/N from every node (Bd gives the star's hub 1/26, dB 1/2).
    #[test]
    fn mixed_matches_exact() {
        let (graph, reps) = (broom(), 200_000);
        for q in [0.5, 0.2] {
            let mean = (0..6)
                .map(|m| fixation_prob(&graph, m, 2.0, (Rule::Mixed(q), false), reps / 6))
                .sum::<f64>()
                / 6.0;
            assert_close(mean, mean_exact(&graph, 2.0, Rule::Mixed(q)), reps);
        }
        let star = csr(6, &undirected(&star(6)));
        for (node, prob) in exact(&star, 1.0, Rule::Mixed(0.5)).into_iter().enumerate() {
            assert!(
                (prob - 1.0 / 6.0).abs() < 1e-9,
                "exact mixed 0.5 from node {node}: {prob}"
            );
        }
        assert_close(
            fixation_prob(&star, 0, 1.0, (Rule::Mixed(0.5), false), 20_000),
            1.0 / 6.0,
            20_000,
        );
    }

    // Bd and dB must keep drawing random numbers exactly as before, so that a saved run reruns
    // identically: (runs fixed, total steps, total n_changes) over seeds 0..100, recorded at commit 0a5680e.
    #[test]
    fn bd_and_db_runs_are_unchanged() {
        let recorded = [
            (
                broom(),
                2.0,
                [(27, 2394, 762), (21, 2004, 630), (62, 1623, 542)],
            ),
            (
                weighted_directed(),
                1.5,
                [(33, 850, 429), (29, 874, 437), (24, 978, 456)],
            ),
        ];
        for ((p, i, w), r, want) in recorded {
            for ((rule, skip), want) in ALL[..3].iter().zip(want) {
                let runs = simulate(
                    &p,
                    &i,
                    &w,
                    &initial(p.len() - 1, 0),
                    r,
                    *rule,
                    *skip,
                    &seeds(100, 0),
                    1_000_000,
                );
                let fixed = runs.outcome.iter().filter(|&&x| x == FIXED).count();
                assert_eq!(
                    (
                        fixed,
                        runs.steps.iter().sum::<u64>(),
                        runs.n_changes.iter().sum::<u64>()
                    ),
                    want
                );
            }
        }
    }

    #[test]
    fn zero_fitness_mutant_never_wins() {
        let (p, i, w) = csr(10, &complete(10));
        for (rule, skip) in ALL {
            let outcome = simulate(
                &p,
                &i,
                &w,
                &initial(10, 0),
                0.0,
                rule,
                skip,
                &seeds(5_000, 7),
                1_000_000,
            )
            .outcome;
            assert!(outcome.iter().all(|&x| x == EXTINCT));
        }
    }

    #[test]
    fn censored_when_max_steps_hit() {
        let (p, i, w) = csr(50, &complete(50));
        let two_mutants: Vec<bool> = (0..50).map(|node| node < 2).collect(); // absorbing takes >= 2 steps
        for (rule, skip) in ALL {
            let runs = simulate(&p, &i, &w, &two_mutants, 1.0, rule, skip, &seeds(100, 0), 1);
            assert!(runs.outcome.iter().all(|&x| x == CENSORED));
            assert!(
                runs.steps
                    .iter()
                    .zip(&runs.n_changes)
                    .all(|(&s, &c)| s == 1 && c <= 1)
            );
        }
    }

    #[test]
    fn splitting_seeds_preserves_runs() {
        let (p, i, w) = csr(8, &complete(8));
        let initial = initial(8, 0);
        let seeds = seeds(40, 99);
        for (rule, skip) in ALL {
            let whole = simulate(&p, &i, &w, &initial, 1.7, rule, skip, &seeds, 100_000);
            let first = simulate(&p, &i, &w, &initial, 1.7, rule, skip, &seeds[..17], 100_000);
            let second = simulate(&p, &i, &w, &initial, 1.7, rule, skip, &seeds[17..], 100_000);
            assert_eq!(
                whole.outcome,
                first
                    .outcome
                    .iter()
                    .chain(&second.outcome)
                    .copied()
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                whole.steps,
                first
                    .steps
                    .iter()
                    .chain(&second.steps)
                    .copied()
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                whole.n_changes,
                first
                    .n_changes
                    .iter()
                    .chain(&second.n_changes)
                    .copied()
                    .collect::<Vec<_>>()
            );
        }
    }

    /// (steps, n_changes) of the runs that ended with `outcome`.
    fn ending_in(runs: &Runs, outcome: i8) -> (Vec<u64>, Vec<u64>) {
        let keep = |col: &[u64]| -> Vec<u64> {
            runs.outcome
                .iter()
                .zip(col)
                .filter(|(w, _)| **w == outcome)
                .map(|(_, &x)| x)
                .collect()
        };
        (keep(&runs.steps), keep(&runs.n_changes))
    }

    fn mean(x: &[u64]) -> f64 {
        x.iter().sum::<u64>() as f64 / x.len() as f64
    }

    /// Two-sample Kolmogorov-Smirnov statistic: the largest gap between the empirical CDFs.
    fn ks(a: &[u64], b: &[u64]) -> f64 {
        let (mut a, mut b) = (a.to_vec(), b.to_vec());
        a.sort_unstable();
        b.sort_unstable();
        let (mut i, mut j, mut d) = (0, 0, 0.0f64);
        while i < a.len() && j < b.len() {
            let x = a[i].min(b[j]);
            while i < a.len() && a[i] == x {
                i += 1;
            }
            while j < b.len() && b[j] == x {
                j += 1;
            }
            d = d.max((i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs());
        }
        d
    }

    /// Asserts that two sets of runs agree on the whole distribution of steps and n_changes,
    /// separately for runs ending in fixation and in extinction, and on fixation_prob. KS limit is
    /// the 0.001 significance level. Prints a table row per ending.
    fn assert_agree(name: &str, r: f64, a: &Runs, b: &Runs) {
        for (ending, who) in [("fixation", FIXED), ("extinction", EXTINCT)] {
            let ((sa, ca), (sb, cb)) = (ending_in(a, who), ending_in(b, who));
            let limit = 1.95 * ((sa.len() + sb.len()) as f64 / (sa.len() * sb.len()) as f64).sqrt();
            let (ks_steps, ks_changes) = (ks(&sa, &sb), ks(&ca, &cb));
            println!(
                "{name:<22} {r:>4} {ending:<10} {:>6} / {:<6} {:>9.1} / {:<9.1} {:>8.2} / {:<8.2} {ks_steps:>9.4} {ks_changes:>9.4} {limit:>7.4}",
                sa.len(),
                sb.len(),
                mean(&sa),
                mean(&sb),
                mean(&ca),
                mean(&cb)
            );
            assert!(
                ks_steps < limit && ks_changes < limit,
                "{name}, {ending}: distributions differ"
            );
        }
        let reps = a.outcome.len();
        let (pa, pb) = [a, b]
            .map(|x| x.outcome.iter().filter(|&&w| w == FIXED).count() as f64 / reps as f64)
            .into();
        let se = (2.0 * pa * (1.0 - pa) / reps as f64).sqrt();
        assert!(
            (pa - pb).abs() < 4.0 * se,
            "{name}: fixation_prob {pa} vs {pb}"
        );
    }

    fn weighted_directed_8() -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        let mut graph = csr(
            8,
            &(0..8)
                .flat_map(|i| [(i, (i + 1) % 8), (i, (i + 3) % 8)])
                .collect::<Vec<_>>(),
        );
        for k in 0..graph.2.len() {
            graph.2[k] = 1.0 + (k % 3) as f64;
        }
        graph
    }

    // Plain and skipping Bd must agree on the whole distribution of steps and n_changes. Print the table with:
    //   cargo test engines_agree -- --nocapture
    #[test]
    fn engines_agree_on_distributions() {
        let tree: Vec<_> = (1..15).map(|j| ((j - 1) / 2, j)).collect();
        let graphs = [
            ("undirected star N=10", csr(10, &undirected(&star(10))), 2.0),
            ("binary tree N=15", csr(15, &undirected(&tree)), 1.2),
            ("weighted directed N=8", weighted_directed_8(), 1.5),
        ];
        let reps = 20_000;
        println!(
            "\n{:<22} {:>4} {:<10} {:>13} {:>21} {:>19} {:>9} {:>9} {:>7}",
            "graph",
            "r",
            "ending",
            "runs",
            "mean steps",
            "mean n_changes",
            "KS steps",
            "KS chg",
            "limit"
        );
        println!(
            "{:<42} {:>13} {:>21} {:>19}",
            "", "plain / skip", "plain / skip", "plain / skip"
        );
        for (name, (p, i, w), r) in graphs {
            let [plain, skip] = [false, true].map(|s| {
                simulate(
                    &p,
                    &i,
                    &w,
                    &initial(p.len() - 1, 0),
                    r,
                    Rule::Bd,
                    s,
                    &seeds(reps, 11),
                    1 << 40,
                )
            });
            assert_agree(name, r, &plain, &skip);
        }
    }

    // With every out-weight 1 (W row-normalized), link draws edge j -> i with probability f_j W[j, i] / F,
    // exactly as Bd does: the same distribution of outcomes, steps and n_changes. This checks link's
    // step count, which skipping must scale by the total edge rate rather than the total fitness.
    #[test]
    fn link_on_row_normalized_w_is_bd() {
        let reps = 20_000;
        for (name, (p, i, mut w), r) in [
            ("undirected star N=10", csr(10, &undirected(&star(10))), 2.0),
            ("weighted directed N=8", weighted_directed_8(), 1.5),
        ] {
            for row in 0..p.len() - 1 {
                let range = p[row] as usize..p[row + 1] as usize;
                let row_total: f64 = w[range.clone()].iter().sum();
                w[range].iter_mut().for_each(|x| *x /= row_total);
            }
            let [bd, link] = [Rule::Bd, Rule::Link].map(|rule| {
                simulate(
                    &p,
                    &i,
                    &w,
                    &initial(p.len() - 1, 1),
                    r,
                    rule,
                    true,
                    &seeds(reps, 5),
                    1 << 40,
                )
            });
            assert_agree(name, r, &bd, &link);
        }
    }
}
