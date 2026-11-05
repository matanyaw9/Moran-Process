# Respiratory graphs across sizes (retry of the v1 scaling batches).
# Reruns 2026_08_31-scaling-{lung-2,avian,gills} and 2026_09_02-scaling-more-shapes in one
# batch, so every graph shares an engine and seeds.
# Question: does fixation time keep the order fish > mammal > avian > complete as N grows
# from 15 to 1023?
# - mammal: complete binary tree, depth 3 to 9, N = 15 ... 1023.
# - avian: parabronchi of length 2, N = 2 n + 3 = 15 ... 1023.
# - fish: filaments of 3 center nodes; 4 lamellae each at N = 16, then 10 lamellae (34 nodes
#   per rod), N = 34 ... 1020.
# - references: complete, grid, cycle, line, star at about the same N.
# - every shape except complete and grid also runs directed (no random matches: random_graph
#   is undirected).
# - each undirected shape except complete gets 100 random graphs of its own N and E (shapes of
#   the same N and E share them).
from pathlib import Path

from moran_graphs.plan import describe, make_plan, save_plan, spec

BATCH = Path(__file__).stem

N_RANDOM = 100  # random graphs per (N, E)
SKIP = True  # Bd null-step skipping: same distribution, faster; random matches inherit it
# Undirected stars run without skipping: every hub flip costs O(N) there, so skipping took
# ~2 days per chunk at N = 1023 in 2026-10-12-respiratory-size-sweep.
# Fish: one rod of length 3 with 10 lamellae is already 34 nodes, so N = 15 uses 4 lamellae.
sizes = [  # N, grid side, lung depth, n_parabronchi, fish n_rods, fish lamellae
    (15, 4, 3, 6, 1, 4),
    (31, 6, 4, 14, 1, 10),
    (63, 8, 5, 30, 2, 10),
    (127, 11, 6, 62, 4, 10),
    (255, 16, 7, 126, 8, 10),
    (511, 23, 8, 254, 15, 10),
    (1023, 32, 9, 510, 30, 10),
]
specs = []
for N, side, depth, n_parabronchi, n_rods, lamellae in sizes:
    specs += [
        spec("complete_graph", n_nodes=N, skip_null_steps=SKIP),
        spec("grid_graph", width=side, height=side, skip_null_steps=SKIP, random_matches=N_RANDOM),
        spec("cycle_graph", n_nodes=N, skip_null_steps=SKIP, random_matches=N_RANDOM),
        spec("cycle_graph", n_nodes=N, directed=True, skip_null_steps=SKIP),
        spec("line_graph", n_nodes=N, skip_null_steps=SKIP, random_matches=N_RANDOM),
        spec("line_graph", n_nodes=N, directed=True, skip_null_steps=SKIP),
        spec("star_graph", n_nodes=N, skip_null_steps=False, random_matches=N_RANDOM),
        spec("star_graph", n_nodes=N, directed=True, skip_null_steps=SKIP),
        spec("mammalian_lung_graph", depth=depth, skip_null_steps=SKIP, random_matches=N_RANDOM),
        spec("mammalian_lung_graph", depth=depth, directed=True, skip_null_steps=SKIP),
        spec("avian_graph", n_parabronchi=n_parabronchi, l_parabronchi=2, skip_null_steps=SKIP, random_matches=N_RANDOM),
        spec("avian_graph", n_parabronchi=n_parabronchi, l_parabronchi=2, directed=True, skip_null_steps=SKIP),
        spec("fish_graph", n_rods=n_rods, l_rod=3, lamellae=lamellae, skip_null_steps=SKIP, random_matches=N_RANDOM),
        spec("fish_graph", n_rods=n_rods, l_rod=3, lamellae=lamellae, directed=True, skip_null_steps=SKIP),
    ]

plan = make_plan(BATCH, specs, r_values=[1.1], n_repeats=100_000,
                 zoo_seed=4, batch_seed=4, n_workers=950, queue="gsla-cpu",
                 description="complete, grid, cycle, line, star, mammal, avian, fish (+ directed) and random matches, N 15 to 1023")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 10 uv run python -m moran_graphs.hpc status {BATCH}")
