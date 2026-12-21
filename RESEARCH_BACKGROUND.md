# Research background

The theory this project rests on, the model as implemented, and what the data show so far.
The long versions, with every citation checked, are the four notes in
`~/lung-selection-paper/research_notes/Respiratory topologies Moran literature/`.
Last updated 2026-12-14.

## 1. The question

Does the architecture of a respiratory organ change how pathogens evolve inside a host? The
organs: mammalian bronchial trees (symmetric, and the asymmetric human tree), avian
parabronchial lungs, fish gills. One new pathogen variant with relative fitness r appears in the
organ: how likely is it to take over (fixation probability, `fixation_prob`), and how long does
that take (mean fixation time, `mean_fixation_time`), compared with random graphs of the same
size?

Framing: within-host evolution of bacteria and viruses in the respiratory tract. Not cancer:
tumours are not confined to move along the airways, pathogens are. Tissue papers that read
anatomy as a graph (Kuo et al. 2024, bone marrow niches) are method precedents only.

Careful wording: the model can test what an architecture does to pathogen evolution, not why
the architecture evolved. Airway shape is driven by gas exchange; a cost or benefit for
pathogen evolution would be a side effect (compare Mauroy et al. 2004, "An optimal bronchial
tree may be dangerous").

## 2. The model as implemented

N individuals, one per node. Mutant fitness r, resident fitness 1. `W[j, i] > 0` means j's
offspring can replace i. Unweighted means every weight is 1; directed means W is not symmetric.
Each step replaces one node (`engine.simulate`):

| update rule | one step | selection acts on |
|---|---|---|
| `Bd` | reproducer j drawn with probability ∝ f_j; its offspring replaces i with probability W[j, i] / Σ_k W[j, k] | who reproduces |
| `dB` | dying node i drawn uniformly; parent j drawn with probability f_j W[j, i] / Σ_k f_k W[k, i] | who fills a vacancy |
| `mixed:q` | Bd with probability q, else dB (the δ-dB process with δ = 1 - q; Zukewich et al. 2013, Tkadlec et al. 2020) | both |
| `link` | edge j → i drawn with probability ∝ f_j W[j, i] over all edges (the general setting of Lieberman et al. 2005) | which edges carry offspring |

The pure rules are one process with three normalizations of W. Bd normalizes rows (every node
sends the same total), dB normalizes columns (every node receives the same total), link uses
the raw weights (every edge carries its own weight). Only link reads edge weights as fluxes.

Conventions:
- The first mutant starts on a uniformly random node.
- Out-degree 0 is a wasted step, not an error.
- A run that reaches `max_steps` is CENSORED (outcome -1), never an extinction.
- Times are in Moran steps; N steps are about one generation.
- `mean_fixation_time` is conditional on fixation. The absorption time is unconditional:
  AT = P_fix T_fix + (1 - P_fix) T_ext.

## 3. Theory we rely on

Well-mixed population (the complete graph): P_fix = (1 - 1/r) / (1 - 1/r^N), and 1/N at r = 1.
An amplifier has P_fix above this for r > 1, and a suppressor has it below. "Amplifier" is kept
for beating the well-mixed population; a ratio over random graphs is not amplification.

1. **Circulation theorems.**
   - Bd: P_fix equals the well-mixed value if and only if the row-normalized W has every column
     sum equal to 1 (Lieberman et al. 2005). Every regular graph qualifies. Row normalization
     alone does not.
   - link: P_fix equals the well-mixed value if and only if in-weight equals out-weight at every
     node. Every undirected graph qualifies, with any weights. Our link runs confirm it: 5,287
     undirected cells, z-scores with mean -0.02 and SD 0.98.
   - dB (selection on birth, as in our engine): no such theorem, and even regular graphs depart
     from the well-mixed value. The theorem holds under dB only for mutants that differ in death
     rate (Kaveh, Komarova & Kohandel 2015).
2. **Neutral reproductive value.** At r = 1 on an undirected graph, a mutant starting on node i
   fixes with probability ∝ 1/degree(i) under Bd and ∝ degree(i) under dB. It is 1/N under link,
   and also under mixed:0.5 (brute force, 2026-11-24). Hubs lose under Bd and win under dB. This
   explains the start-site effects and why hub-rich graphs flip verdicts between rules.
3. **Random graphs.** Almost all small undirected random graphs are weak amplifiers under Bd and
   weak suppressors under dB. Under Bd, regular graphs are the exception (Hindersin & Traulsen 2015).
4. **Limits.**
   - Under dB, amplification is bounded and transient: above some r* every structure stops
     amplifying. This holds for any mix with dB steps, so pure Bd is a singular limit (Tkadlec
     et al. 2020).
   - Our exact star calculation (N = 1023, r = 1.1): 1% dB steps cut the star's 1.91x to 1.08x.
   - Graphs that amplify under both rules exist, but they need edge weights and r in (1, 1.2)
     (Svoboda et al. 2024).
5. **Probability and time.**
   - Amplifiers usually slow fixation, and no amplifier is asymptotically faster than the
     well-mixed population (Tkadlec, Pavlogiannis, Chatterjee & Nowak 2019).
   - "Same probability, different time" is generic: the cycle and the complete graph share
     P_fix under Bd but differ widely in time.
   - In the r → ∞ limit (colonization), time is at most cubic in N on any directed graph and
     smallest on regular graphs (Kopfová & Tkadlec 2025).
6. **Directed graphs.**
   - With a single source (an out-tree), only a mutant at the source can fix, so P_fix = 1/N at
     every r: position replaces fitness.
   - Directed graphs can have exponentially long absorption times (Díaz et al. 2014).

## 4. Deme-structured populations

One individual per node is an abstraction. For a pathogen, a node is an airway region holding a
large population (a deme), and migration between regions is physical transport. Deme models make
birth, death and migration separate processes, so no update rule has to be chosen (Yagoobi &
Traulsen 2021; Marrec, Lamberti & Bitbol 2021; Abbara & Bitbol 2023; Abbara et al. 2024).
Parameters: D demes (the nodes), deme size K, migration rates m_ij, and the advantage s
(r = 1 + s).

- **Balanced (circulation) migration** leaves P_fix at the well-mixed value of the whole
  population (Maruyama 1970, 1974; Whitlock 2003; Abbara & Bitbol 2023).
- **Rare migration.** Each deme settles (all mutant or all resident) before its next migrant
  arrives.
  - Demes then behave like individuals: the deme-level process is link dynamics on m, with
    effective fitness r^(K - 1) for equal demes (Marrec et al. 2021, Eq. 1).
  - Classical graph effects survive only for tiny advantages (s below about 1/K).
  - For real advantages, the variant's fate is decided in its first deme, and the graph sets
    how fast it spreads.
  - Bd and dB are particular migration asymmetries: every deme sends the same total, or every
    deme receives the same total. Tuning the asymmetry moves the star from amplifier to
    suppressor.
- **Frequent migration.** Many migrants arrive per deme per generation.
  - Structure can only suppress selection. Circulations are neutral, and suppression grows with
    the imbalance between incoming and outgoing migration (Abbara & Bitbol 2023).
  - Very strong migration collapses the structure into one well-mixed population with an
    effective size (Nagylaki 1980).
- **Unequal deme sizes** also suppress at low migration (Yagoobi & Traulsen 2021).
- **Flow.** In a gut model with flow and nutrient gradients, the neutral fixation probability
  rises, because flow makes fate depend on position (Labavić, Loverdo & Bitbol 2022).

### The deme model as implemented

Decided 2026-12-15 to 12-21 (branch `deme-engine`). It follows the "local binomial" variant of
Abbara & Bitbol 2023 (Supplement §5), which gives the same results as their main model (Fig. S5).

- **Generation.** Each deme holds exactly K cells at the bottleneck. Grow, migrate, then sample:
  - growth: x' = r·x / (1 + (r - 1)·x), the paper's Eq. S1 with e^(st) = r;
  - migration (soft selection: a deme's export does not depend on its fitness):
    x̃_i = Σ_j M[j,i]·x'_j;
  - bottleneck: Binomial(K, x̃_i) mutants, the rest residents.
  - With one deme this is the Wright-Fisher model.
- **Migration matrix.** M[j,i] is the share of deme i's founders that come from deme j, so every
  column sums to 1. Built in Python from W and m:
  - `flux` (default, physical): M[j,i] = m·W[j,i] off the diagonal, M[i,i] = 1 - m·Σ_j W[j,i]. This
    is the paper's own parametrization (m per unit weight). It is an error if m·max_i Σ_j W[j,i] > 1.
    Every undirected graph, and every directed graph that conserves flow, is a circulation, so at
    frequent migration its fixation probability is near the well-mixed value.
  - Controls: `receive` (every deme receives a share m, dB-like), M[j,i] = m·W[j,i] / Σ_k W[k,i];
    `send` (every deme sends a share m, Bd-like), M[j,i] = m·W[j,i] / Σ_k W[j,k].
- **Start.** One mutant cell in the deme marked by `initial`; start demes uniform, as for the other
  rules.
- **Outcome.** FIXED: every deme all mutant. EXTINCT: no mutant left. CENSORED: `max_steps`
  generations reached. `steps` counts generations (times are in generations, not Moran steps);
  `n_changes` counts the generations in which any deme's mutant count changed.
- **Integration.** `update_rule="deme:K=100,m=0.01,migration=flux"`, every key required, because
  the string is part of the results key. `engine.py` parses it and builds M; the Rust engine takes
  M, the start deme, K, r, seeds and `max_steps`.
- **Random numbers.** `rand_distr::Binomial` (exact, O(1) per draw) on
  `rand_xoshiro::Xoshiro256PlusPlus`, seeded per run with `seed_from_u64(seed)`, so every draw
  traces back to the run's seed.
- **Sweep grid** (provisional, settled after benchmarking). K = 100, and 1000 if affordable; r as in
  the other runs; m on a log grid from about 1e-5 (rare migration) to about 0.3 (frequent).

## 5. The graphs

Factories in `PopulationGraph.py`. The kwargs are the recipe.

| category | factory | structure | N |
|---|---|---|---|
| Mammalian lung | `mammalian_lung_graph(depth, branching_factor=2)` | balanced tree, root = trachea | 2^(depth+1) - 1 |
| Asymmetric lung | `asymmetric_lung_graph(flow_ratio=0.326, n_nodes or cutoff_diameter)` | each bronchiole splits into daughters carrying 1 - flow_ratio and flow_ratio of its flow (Kundu & Panchagnula 2023); 0.326 is human, 0.5 is symmetric | set by the cut-off |
| Avian lung | `avian_graph(n_parabronchi, l_parabronchi)` | parallel parabronchi from the posterior to the anterior air sac; the trachea closes the loop | n_parabronchi l_parabronchi + 3 |
| Fish gill | `fish_graph(n_rods, l_rod, lamellae=2)` | an arch; filaments of l_rod centre nodes, each with `lamellae` leaves | n_rods (1 + l_rod (1 + lamellae)) |

- `directed=True` gives one-way versions:
  - lungs: trachea → leaves;
  - avian lung: around the loop;
  - fish gill: outward from the middle of the arch.
- The one-way arcs are unweighted, so the avian air sacs are unbalanced: the posterior sac sends
  n_parabronchi arcs and receives one.
- The size sweep grows the avian lung by adding parabronchi (510 of length 2 at N = 1023), so its
  air sacs become hubs.
- Controls: the complete graph (well-mixed, same N), the grid (same N), the cycle, the star and
  the line.
- **The random graphs ensemble** is the null: 100 distinct graphs drawn uniformly from the
  connected labeled graphs with the same N and E (`random_graph`, exact sampling).
  - A graph is compared as a ratio over the ensemble mean, and the band is the middle 95%.
  - Labeled was chosen on 2026-11-16, because no uniform sampler of unlabeled graphs with loops
    exists.
  - For trees, the unlabeled ensemble raises `fixation_prob` by 2 to 3.5%, so any small-N
    probability claim about mammalian lungs must name the null.

## 6. Biology anchors

- **What a node is.** Lungs are partitioned habitats, which points to restricted (rare)
  migration between regions:
  - *P. aeruginosa* diversifies by region in cystic fibrosis lungs (Jorth et al. 2015;
    Markussen et al. 2014);
  - TB sublineages occupy different lung sites, and most lesions are founded by one bacterium
    (Lieberman et al. 2016; Lin et al. 2014);
  - influenza forms per-lobe islands, shaped by founder effects with little positive selection
    (Amato et al. 2022).
- **Birds.**
  - Air crosses the parabronchi in one direction during both inspiration and expiration.
  - Particles there are taken up by the epithelium, and free macrophages are few.
  - The caudal air sacs are infection hot spots because of the flow path (Fedde 1998; Reese,
    Dalamani & Kaspers 2006).
  - Whether birds are more susceptible overall is disputed. Susceptibility to infection is a
    different question from within-host evolution.
- **Mammals.** Airflow is tidal: in and out along the same airways. Mucociliary clearance
  carries particles up to the trachea and out of the lung.
- **Suppression is not automatically good for the host.**
  - Suppressors also raise the fixation of deleterious variants, for example costly resistance
    mutations.
  - The best structure depends on the distribution of fitness effects (Hindersin et al. 2016;
    Sharma & Traulsen 2022).

## 7. What the data show

Mostly at r = 1.1, N up to about 1023. Ratios are over the random graphs ensemble mean.

**Robust under all six rules** (Bd, dB, mixed 0.2, 0.5 and 0.8, link):
- **Mammalian lungs: the same odds, but faster.**
  - `fixation_prob` is 0.96 to 1.09.
  - `mean_fixation_time` is 0.42 to 0.46 at N ≈ 1023, and 0.8 to 0.9 at N = 31.
  - Depth explains it. The mean path is 14 in the lung against 38 in random trees (N ≈ 1023).
    Within random trees, Spearman(time, mean path) is 0.95 to 0.99 under dB and 0.81 to 0.85
    under Bd.
  - The human asymmetric lung behaves the same: under Bd and dB, P 1.01 and 1.05, T 0.45 and 0.43.
- **One-way flow** lowers `fixation_prob` *and* shortens `mean_fixation_time` relative to the
  two-way avian lung, under every rule: fewer variants win, and the winners win faster.
- **One-way trees** have `fixation_prob` = 1/N exactly.

**Rule-dependent** (hubs):
- **Two-way avian lung at N ≈ 1023.**
  - `fixation_prob` ranges from 0.03 (dB) to 1.17 (Bd), ordered by the Bd share, and is 1.00
    under link.
  - Time ranges from 0.14 (dB) to 47 (Bd).
  - Across 56 avian shapes, Spearman(max_degree / N, log probability ratio) is +0.95 under Bd and
    -0.86 under dB.
- **Fish gill.** `fixation_prob` ranges from 0.68 (dB) to 1.19 (Bd), and the lamellae count
  orders it in opposite directions under the two rules.
- **One-way avian "lower probability and longer time"** holds only under pure Bd (time 37x
  random). With 20% dB steps it fixes 5.5x faster than random.
- **Start site** (Bd): a mutant in an alveolus fixes at 1.47x the organ mean, one in an airway at
  0.53x. dB reverses this. Conditional time barely moves (within about 10%), except for the fish
  gill's per-node gradient (0.84 near the arch, 1.2 at the filament tips).

**Checks:**
- A closed one-way avian loop with flux weights (each parabronchus carries 1/n of the flow, so
  in = out everywhere) is exactly well-mixed under link. This was an exact solve at N = 7, 9 and 11.
- Bd and dB do not change with flux weights.
- So any probability effect of one-way flow needs an open flow or unbalanced transport.

Data: zoo 2026-12-02-respiratory-size-sweep (Bd, dB) and 2026-12-08-update-rules-size-sweep
(link, mixed) on the same graphs; start sites in 2026-12-02-start-site; the paper figures use
the 2026-11-25 sweep, which replicated the 2026-11-18 sweep (since deleted) within a few %.

## 8. Open questions

- **Which transport regime fits each organ?** That means rare or frequent migration, how open
  the flow is, and the deme sizes. Two routes:
  - The rare-migration limit is link dynamics on a flux-weighted W, so the existing engine can
    run it.
  - The frequent and intermediate regimes need a deme engine (Abbara & Bitbol 2023).
- **Deleterious variants** (r < 1): planned in `plans/2026-12-02-deleterious-size-sweep.py`,
  not yet run. This tests whether one-way flow also helps costly variants fix.
- **Exact solver against simulation** at small N, as a supplement.
- **The unlabeled tree null** (deferred).

## 9. Key references

- Abbara A, Bitbol AF (2023). PNAS Nexus 2:pgad392. doi:10.1093/pnasnexus/pgad392
- Abbara A, Pagani L, García-Pareja C, Bitbol AF (2024). PLoS Comput Biol 20:e1012424. doi:10.1371/journal.pcbi.1012424
- Amato KA et al. (2022). Nat Commun 13:3416. doi:10.1038/s41467-022-31147-0
- Fedde MR (1998). Poult Sci 77:1130-1138. doi:10.1093/ps/77.8.1130
- Hindersin L, Traulsen A (2015). PLoS Comput Biol 11:e1004437. doi:10.1371/journal.pcbi.1004437
- Hindersin L, Werner B, Dingli D, Traulsen A (2016). Biol Direct 11:41. doi:10.1186/s13062-016-0140-7
- Jorth P et al. (2015). Cell Host Microbe 18:307-319. doi:10.1016/j.chom.2015.07.006
- Kaveh K, Komarova NL, Kohandel M (2015). R Soc Open Sci 2:140465. doi:10.1098/rsos.140465
- Kopfová L, Tkadlec J (2025). PLoS Comput Biol 21:e1012868. doi:10.1371/journal.pcbi.1012868
- Kuo et al. (2024). Nat Commun. doi:10.1038/s41467-024-48617-2
- Kundu & Panchagnula (2023). Sci Rep 13:9040.
- Labavić D, Loverdo C, Bitbol AF (2022). PNAS 119:e2108671119. doi:10.1073/pnas.2108671119
- Lieberman E, Hauert C, Nowak MA (2005). Nature 433:312-316. doi:10.1038/nature03204
- Lieberman TD et al. (2016). Nat Med 22:1470-1474. doi:10.1038/nm.4205
- Lin PL et al. (2014). Nat Med 20:75-79. doi:10.1038/nm.3412
- Markussen T et al. (2014). mBio 5:e01592-14. doi:10.1128/mBio.01592-14
- Marrec L, Lamberti I, Bitbol AF (2021). Phys Rev Lett 127:218102. doi:10.1103/PhysRevLett.127.218102
- Nagylaki T (1980). J Math Biol 9:101-114. doi:10.1007/BF00275916
- Reese S, Dalamani G, Kaspers B (2006). Vet Res 37:311-324. doi:10.1051/vetres:2006003
- Sharma N, Traulsen A (2022). PNAS 119:e2205424119. doi:10.1073/pnas.2205424119
- Svoboda J, Joshi S, Tkadlec J, Chatterjee K (2024). PLoS Comput Biol 20:e1012008. doi:10.1371/journal.pcbi.1012008
- Tkadlec J, Pavlogiannis A, Chatterjee K, Nowak MA (2019). Commun Biol 2:138. doi:10.1038/s42003-019-0373-y
- Tkadlec J, Pavlogiannis A, Chatterjee K, Nowak MA (2020). PLoS Comput Biol 16:e1007494. doi:10.1371/journal.pcbi.1007494
- Whitlock MC (2003). Genetics 164:767-779. doi:10.1093/genetics/164.2.767
- Yagoobi S, Traulsen A (2021). Sci Rep 11:17979. doi:10.1038/s41598-021-97187-6
