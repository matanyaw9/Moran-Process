//! Demes based Evolutionary Graph Theory Simulation
//! from Abbara & Bitbol 2023, PNAS Nexus 2:pgad392 (local binomial variant).

use crate::moran;
use rand_distr::{Binomial, Distribution};
use rand_xoshiro::Xoshiro256PlusPlus;

fn run(deme_size: u64, r: f64, rng: &mut Xoshiro256PlusPlus, max_steps: u64) -> moran::Outcome {
    // Currently assuming constant deme population size.

    // initial state
    let mut mutants = 1;
    let mut n_changes = 0;

    if mutants == deme_size {
        return (moran::FIXED, 0, 0);
    }

    for step in 1..=max_steps {
        let mutants_growth = r * mutants as f64;
        let wt_growth = (deme_size - mutants) as f64; // wild type has fitness 1
        let mutants_share = mutants_growth / (mutants_growth + wt_growth);

        // In the next generation we will have K individuals. "Who is their father" is like a biased coinflip per individual.
        let next_gen_mutants = Binomial::new(deme_size, mutants_share).unwrap().sample(rng);

        if next_gen_mutants != mutants {
            n_changes += 1;
        }
        mutants = next_gen_mutants;
        if mutants == 0 {
            return (moran::EXTINCT, step, n_changes);
        }
        if mutants == deme_size {
            return (moran::FIXED, step, n_changes);
        }
    }

    return (moran::CENSORED, max_steps, n_changes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_xoshiro::rand_core::SeedableRng;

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

    #[test]
    fn one_deme_matches_exact_chain() {
        let repeats = 100_000;
        for (deme_size, r) in [(100, 1.0), (100, 1.1), (20, 1.5), (20, 0.9)] {
            let (mut fixed, mut fixation_times) = (0, Vec::new());
            for seed in 0..repeats {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                let (outcome, steps, n_changes) = run(deme_size, r, &mut rng, 1_000_000);
                assert_ne!(outcome, moran::CENSORED);
                assert!(n_changes <= steps);
                if outcome == moran::FIXED {
                    fixed += 1;
                    fixation_times.push(steps);
                }
            }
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

    #[test]
    fn pure_demes_stay_pure() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        assert_eq!(Binomial::new(100, 0.0).unwrap().sample(&mut rng), 0);
        assert_eq!(Binomial::new(100, 1.0).unwrap().sample(&mut rng), 100);
    }
}
