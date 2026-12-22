//! Demes based Evolutionary Graph Theory Simulation 
//! from Abbara & Bitbol 2023, PNAS Nexus 2:pgad392 (local binomial variant).

use crate::{deme, moran};
use rand_distr::{Binomial, Distribution};
use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::SeedableRng;



fn run(deme_size: u64, r: f64, rng: &mut Xoshiro256PlusPlus, max_steps: u64) -> moran::Outcome {
    
    // initial state
    let mut mutants: u32  = 1;
    let mut n_changes: u32 = 0;

    for steps in 1..=max_steps{
        let x = mutants as f64  / deme_size as f64;
        let grown = r * x / (1.0 + (r - 1.0) * x);
        let next = Binomial::new(deme_size, grown).unwrap().sample(rng);
        if next != mutants{
            n_changes += 1;
        }

    };
    
    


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
        assert!((got - want).abs() <= 5.0 * se, "{label}: got {got}, want {want} +- {se}");
    }

    #[test]
    fn binomial_matches_exact_pmf() {
        let draws = 200_000;
        // p near 0, near 1 and above 0.5, through both of rand_distr's algorithms (BINV below n*p = 10, BTPE above).
        for (n, p) in [(10, 0.5), (100, 0.003), (100, 0.997), (100, 0.7), (1000, 0.02), (1000, 0.5)] {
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
            assert_frequency(rare_count, rare_want, draws, &format!("n={n} p={p} rare values"));
        }
    }

    #[test]
    fn pure_demes_stay_pure() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        assert_eq!(Binomial::new(100, 0.0).unwrap().sample(&mut rng), 0);
        assert_eq!(Binomial::new(100, 1.0).unwrap().sample(&mut rng), 100);
    }
}