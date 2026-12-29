//! Demes based Evolutionary Graph Theory Simulation
//! from Abbara & Bitbol 2023, PNAS Nexus 2:pgad392 (local binomial variant).

use crate::moran;
use rand_distr::{Binomial, Distribution};
use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::SeedableRng;

fn run(
    migration: &MigrationMatrix,
    initial_mutants: &[u64],
    deme_size: u64,
    r: f64,
    rng: &mut Xoshiro256PlusPlus,
    max_steps: u64,
) -> moran::Outcome {
    let n_demes = migration.n_demes();
    let mut mutants = initial_mutants.to_vec();
    let mut grown_share = vec![0.0; n_demes];
    let mut n_changes = 0;
    let total_cells = deme_size * n_demes as u64;

    let start_mutants: u64 = mutants.iter().sum();
    if start_mutants == 0 {
        return (moran::EXTINCT, 0, 0);
    }
    if start_mutants == total_cells {
        return (moran::FIXED, 0, 0);
    }

    for step in 1..=max_steps {
        // Per Deme Growth
        for j in 0..n_demes {
            let mutant_growth = r * mutants[j] as f64;
            let wt_growth = (deme_size - mutants[j]) as f64;
            grown_share[j] = mutant_growth / (mutant_growth + wt_growth);
        }

        let mut changed = false;
        let mut total_mutants = 0;
        // Migration + Bottleneck random picking
        for i in 0..n_demes {
            let mut mixed = 0.0;
            let mut total_share = 0.0;
            for &(source, share) in migration.sources_of(i) {
                mixed += share * grown_share[source];
                total_share += share;
            }
            // Dividing by the shares' own total keeps an all-mutant neighborhood exactly 1, despite round-off.
            let next_gen_mutants = Binomial::new(deme_size, mixed / total_share)
                .unwrap()
                .sample(rng);
            changed |= next_gen_mutants != mutants[i];
            mutants[i] = next_gen_mutants;
            total_mutants += next_gen_mutants;
        }
        if changed {
            n_changes += 1;
        }
        if total_mutants == 0 {
            return (moran::EXTINCT, step, n_changes);
        }
        if total_mutants == total_cells {
            return (moran::FIXED, step, n_changes);
        }
    }
    (moran::CENSORED, max_steps, n_changes)
}

/// One run per seed from `initial_mutants` (mutant count per deme), with migration between demes as in `migration`.
pub fn simulate(
    migration: &MigrationMatrix,
    initial_mutants: &[u64],
    deme_size: u64,
    r: f64,
    seeds: &[u64],
    max_steps: u64,
) -> moran::Runs {
    assert_eq!(
        initial_mutants.len(),
        migration.n_demes(),
        "one mutant count per deme"
    );
    assert!(
        initial_mutants.iter().all(|&count| count <= deme_size),
        "a deme cannot hold more than K mutants"
    );

    let mut runs = moran::Runs::default();
    for &seed in seeds {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        runs.push(run(
            migration,
            initial_mutants,
            deme_size,
            r,
            &mut rng,
            max_steps,
        ));
    }
    runs
}

/// For each deme, the demes that supply its founders and their shares (the nonzeros of M's column).
pub struct MigrationMatrix {
    sources: Vec<Vec<(usize, f64)>>,
}

impl MigrationMatrix {
    /// M as CSR with row j = source deme j: entry k says that a share shares[k] of deme indices[k]'s
    /// founders come from deme j. Reads only the stored entries, O(edges): hpc.py calls simulate once
    /// per start node, about D times per block.
    pub fn from_csr(indptr: &[i32], indices: &[i32], shares: &[f64]) -> Self {
        let n_demes = indptr.len() - 1;
        let mut sources = vec![Vec::new(); n_demes];
        for j in 0..n_demes {
            for k in indptr[j] as usize..indptr[j + 1] as usize {
                if shares[k] > 0.0 {
                    sources[indices[k] as usize].push((j, shares[k]));
                }
            }
        }
        MigrationMatrix { sources }
    }

    pub fn n_demes(&self) -> usize {
        self.sources.len()
    }
    
    /// The demes that supply deme i's founders, with their shares: the nonzeros of M's column i.
    pub fn sources_of(&self, deme: usize) -> &[(usize, f64)] {
        &self.sources[deme]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P(k successes in n trials) for every k, from log-factorials so that p near 0 or 1 does not underflow.
    fn binomial_pmf(n: usize, p: f64) -> Vec<f64> {
        let mut ln_factorial = vec![0.0; n + 1];
        for i in 1..=n {
            ln_factorial[i] = ln_factorial[i - 1] + (i as f64).ln();
        }
        (0..=n)
            .map(|k| {
                let ln_choose = ln_factorial[n] - ln_factorial[k] - ln_factorial[n - k];
                (ln_choose + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
            })
            .collect()
    }

    fn assert_frequency(count: u64, want: f64, draws: u64, label: &str) {
        let got = count as f64 / draws as f64;
        let se = (want * (1.0 - want) / draws as f64).sqrt();
        assert!(
            (got - want).abs() <= 5.0 * se,
            "{label}: got {got}, want {want} +- {se}"
        );
    }

    #[test]
    fn binomial_matches_exact_pmf() {
        let draws = 200_000;
        // p near 0, near 1 and above 0.5, through both of rand_distr's algorithms (BINV below n*p = 10, BTPE above).
        for (n, p) in [
            (10, 0.5),
            (100, 0.003),
            (100, 0.997),
            (100, 0.7),
            (1000, 0.02),
            (1000, 0.5),
        ] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
            let binomial = Binomial::new(n as u64, p).unwrap();
            let mut counts = vec![0u64; n + 1];
            for _ in 0..draws {
                counts[binomial.sample(&mut rng) as usize] += 1;
            }
            // Values expected at least 5 times are checked one by one, the rest pooled.
            let (mut rare_want, mut rare_count) = (0.0, 0);
            for (k, &want) in binomial_pmf(n, p).iter().enumerate() {
                if want * draws as f64 >= 5.0 {
                    assert_frequency(counts[k], want, draws, &format!("n={n} p={p} k={k}"));
                } else {
                    rare_want += want;
                    rare_count += counts[k];
                }
            }
            assert_frequency(
                rare_count,
                rare_want,
                draws,
                &format!("n={n} p={p} rare values"),
            );
        }
    }

    /// Solves A x = b by Gaussian elimination with partial pivoting.
    fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
                .unwrap();
            a.swap(col, pivot);
            b.swap(col, pivot);
            for row in col + 1..n {
                let factor = a[row][col] / a[col][col];
                for k in col..n {
                    a[row][k] -= factor * a[col][k];
                }
                b[row] -= factor * b[col];
            }
        }
        let mut x = vec![0.0; n];
        for row in (0..n).rev() {
            let tail: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
            x[row] = (b[row] - tail) / a[row][row];
        }
        x
    }

    /// Fixation probability u and mean fixation time T (conditional on fixation) of one Wright-Fisher deme
    /// from one mutant, from the exact absorbing chain. With P the transition matrix on the transient states
    /// 1..K-1: (I - P) u = P[., K], and v = u T solves (I - P) v = u.
    fn one_deme_exact(deme_size: usize, r: f64) -> (f64, f64) {
        let transient = 1..deme_size;
        let rows: Vec<Vec<f64>> = transient
            .clone()
            .map(|a| {
                let x = a as f64 / deme_size as f64;
                binomial_pmf(deme_size, r * x / (1.0 + (r - 1.0) * x))
            })
            .collect();
        let i_minus_p: Vec<Vec<f64>> = rows
            .iter()
            .enumerate()
            .map(|(row, pmf)| {
                transient
                    .clone()
                    .map(|b| f64::from(row + 1 == b) - pmf[b])
                    .collect()
            })
            .collect();
        let u = solve(
            i_minus_p.clone(),
            rows.iter().map(|pmf| pmf[deme_size]).collect(),
        );
        let v = solve(i_minus_p, u.clone());
        (u[0], v[0] / u[0])
    }

    fn assert_mean_close(values: &[u64], want: f64, label: &str) {
        let n = values.len() as f64;
        let mean = values.iter().sum::<u64>() as f64 / n;
        let variance = values
            .iter()
            .map(|&t| (t as f64 - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0);
        let se = (variance / n).sqrt();
        assert!(
            (mean - want).abs() <= 5.0 * se,
            "{label}: got {mean}, want {want} +- {se}"
        );
    }

    /// M through MigrationMatrix::from_csr, as the Python binding builds it. m[j][i] is the share of deme i's
    /// founders that come from deme j (source row, destination column).
    fn migration(m: &[Vec<f64>]) -> MigrationMatrix {
        let (mut indptr, mut indices, mut shares) = (vec![0], Vec::new(), Vec::new());
        for row in m {
            for (i, &share) in row.iter().enumerate() {
                if share > 0.0 {
                    indices.push(i as i32);
                    shares.push(share);
                }
            }
            indptr.push(indices.len() as i32);
        }
        MigrationMatrix::from_csr(&indptr, &indices, &shares)
    }

    /// Runs with seeds 0..repeats from one mutant cell in `start_deme`, asserting none was censored.
    fn run_all(
        m: &[Vec<f64>],
        start_deme: usize,
        deme_size: u64,
        r: f64,
        repeats: u64,
    ) -> moran::Runs {
        let initial: Vec<u64> = (0..m.len()).map(|i| u64::from(i == start_deme)).collect();
        let seeds: Vec<u64> = (0..repeats).collect();
        let runs = simulate(&migration(m), &initial, deme_size, r, &seeds, 1_000_000);
        assert!(runs.outcome.iter().all(|&x| x != moran::CENSORED));
        assert!(runs.steps.iter().zip(&runs.n_changes).all(|(s, c)| c <= s));
        runs
    }

    fn count_fixed(runs: &moran::Runs) -> u64 {
        runs.outcome.iter().filter(|&&x| x == moran::FIXED).count() as u64
    }

    // Neutral: sum_i pi_i x_i is a martingale, where pi = M pi (pi_j = sum_i M[j][i] pi_i: a lineage in deme
    // i came from deme j with probability M[j][i]). So from one cell in deme i, fixation_prob = pi_i / K.
    // This M is unbalanced, with pi proportional to (0.6, 1.5, 1). Read transposed, M has uniform pi
    // (its columns sum to 1), which gives 1 / (D K) from every deme: 0.033 against 0.019 from deme 0.
    #[test]
    fn neutral_fixation_prob_follows_lineages() {
        let m = vec![
            vec![0.5, 0.0, 0.3],
            vec![0.5, 0.8, 0.0],
            vec![0.0, 0.2, 0.7],
        ];
        let (deme_size, repeats) = (10, 100_000);
        let pi = [0.6 / 3.1, 1.5 / 3.1, 1.0 / 3.1];
        for start_deme in 0..3 {
            let runs = run_all(&m, start_deme, deme_size, 1.0, repeats);
            let want = pi[start_deme] / deme_size as f64;
            assert_frequency(
                count_fixed(&runs),
                want,
                repeats,
                &format!("start deme {start_deme}"),
            );
        }
    }

    // The hub supplies 30% of every leaf's founders and receives nothing back. A mutant in a leaf can
    // never reach the hub, which keeps exporting residents, so it always goes extinct; from the hub it
    // can fix. Reading m transposed would let leaf mutants reach the hub.
    #[test]
    fn directed_star_fixes_only_from_hub() {
        let mut m = vec![vec![0.0; 4]; 4];
        m[0][0] = 1.0;
        for leaf in 1..4 {
            m[0][leaf] = 0.3;
            m[leaf][leaf] = 0.7;
        }
        assert!(
            run_all(&m, 0, 10, 2.0, 2_000)
                .outcome
                .contains(&moran::FIXED)
        );
        assert!(
            run_all(&m, 1, 10, 2.0, 2_000)
                .outcome
                .iter()
                .all(|&x| x == moran::EXTINCT)
        );
    }

    #[test]
    fn one_deme_matches_exact_chain() {
        let repeats = 100_000;
        for (deme_size, r) in [(100, 1.0), (100, 1.1), (20, 1.5), (20, 0.9)] {
            let runs = run_all(&[vec![1.0]], 0, deme_size, r, repeats);
            let fixation_times: Vec<u64> = (0..runs.outcome.len())
                .filter(|&k| runs.outcome[k] == moran::FIXED)
                .map(|k| runs.steps[k])
                .collect();
            let fixed = fixation_times.len() as u64;
            let (fixation_prob, mean_fixation_time) = one_deme_exact(deme_size as usize, r);
            let label = format!("K={deme_size} r={r}");
            if r == 1.0 {
                assert!(
                    (fixation_prob - 1.0 / deme_size as f64).abs() < 1e-9,
                    "{label}: neutral chain gives {fixation_prob}"
                );
            }
            assert_frequency(
                fixed,
                fixation_prob,
                repeats,
                &format!("{label} fixation_prob"),
            );
            assert_mean_close(
                &fixation_times,
                mean_fixation_time,
                &format!("{label} mean_fixation_time"),
            );
        }
    }

    // A start that is already all mutant or all resident ends before the first generation, as in moran.rs.
    #[test]
    fn absorbed_start_ends_at_step_zero() {
        let two_demes = migration(&[vec![0.9, 0.1], vec![0.1, 0.9]]);
        for (initial, outcome) in [([10, 10], moran::FIXED), ([0, 0], moran::EXTINCT)] {
            let runs = simulate(&two_demes, &initial, 10, 1.5, &[0, 1, 2], 1_000);
            assert_eq!(runs.outcome, vec![outcome; 3]);
            assert_eq!(runs.steps, vec![0; 3]);
        }
    }

    #[test]
    fn pure_demes_stay_pure() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        assert_eq!(Binomial::new(100, 0.0).unwrap().sample(&mut rng), 0);
        assert_eq!(Binomial::new(100, 1.0).unwrap().sample(&mut rng), 100);
    }
}
