import inspect
from collections import Counter
from math import comb

import networkx as nx
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

TRACHEA_DIAMETER_MM = 20.0  # Kundu & Panchagnula 2023, Methods


def _bronchiole_diameter(n_major, n_minor, flow_ratio):
    """Diameter after n_major major and n_minor minor branchings (Kundu & Panchagnula
    2023, Eq. 8 with Hess-Murray n = 3). Every bronchiole with the same counts has
    the same diameter, whatever the order of the branchings.

    Computed from the counts rather than multiplied down the path, and rounded, so
    equal counts give identical floats and ties (all of them at flow_ratio = 0.5)
    fall on the same side of the cut-off.
    """
    diameter = (
        TRACHEA_DIAMETER_MM
        * (1 - flow_ratio) ** (n_major / 3)
        * flow_ratio ** (n_minor / 3)
    )
    return round(diameter, 9)


def _count_by_diameter(flow_ratio):
    """Number of bronchioles of each diameter: C(a + b, a) of them have a major and
    b minor branchings."""
    floor = TRACHEA_DIAMETER_MM * 1e-4  # far below any tree size we simulate
    count_by_diameter = Counter()
    n_major = 0
    while _bronchiole_diameter(n_major, 0, flow_ratio) >= floor:
        n_minor = 0
        while (diameter := _bronchiole_diameter(n_major, n_minor, flow_ratio)) >= floor:
            count_by_diameter[diameter] += comb(n_major + n_minor, n_major)
            n_minor += 1
        n_major += 1
    return count_by_diameter


def _cutoff_for_size(flow_ratio, n_nodes):
    """The cut-off diameter whose tree has the node count closest to n_nodes.

    The tree keeps every bronchiole with diameter >= cut-off. Lowering the cut-off
    past a diameter adds all bronchioles of that diameter at once, so N grows in
    jumps and n_nodes itself may be unreachable.
    """
    count_by_diameter = _count_by_diameter(flow_ratio)
    total, best_cutoff, best_total = 0, None, None
    for diameter in sorted(count_by_diameter, reverse=True):
        total += count_by_diameter[diameter]
        if best_total is None or abs(total - n_nodes) < abs(best_total - n_nodes):
            best_cutoff, best_total = diameter, total
        if total > n_nodes:
            return best_cutoff
    raise ValueError(f"no tree with flow_ratio={flow_ratio} reaches {n_nodes} nodes")

class PopulationGraph:
    "Container of networkx graph. Used for respiratory graph factories."

    def __init__(self, graph:nx.Graph, name:str, category):
        self.name = name
        self.graph = graph
        self.category = category

    
    @classmethod    
    def complete_graph(cls, n_nodes: int) -> "PopulationGraph":
        """
        Creates a Fully Connected graph (everyone connected to everyone).
        """
        name = f"complete_n{n_nodes}"
        return cls(
            nx.complete_graph(n_nodes),
            name=name,
            category="Complete",
        )

    @classmethod
    def cycle_graph(cls, n_nodes: int, directed: bool = False)-> "PopulationGraph":
        """
        Creates a ring graph.

        Args:
            n_nodes (int): Number of nodes in the ring.
            directed (bool): If True, returns a DiGraph circulating one way.
        """
        G = nx.cycle_graph(n_nodes, create_using=nx.DiGraph if directed else None)

        angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
        pos = {i: np.array([np.cos(a), np.sin(a)]) for i, a in enumerate(angles)}
        nx.set_node_attributes(G, pos, "pos")

        name = f"directed_cycle_n{n_nodes}" if directed else f"cycle_n{n_nodes}"
        return cls(
            G,
            name=name,
            category="Cycle",
        )

    @classmethod
    def line_graph(cls, n_nodes: int, directed: bool = False)-> "PopulationGraph":
        """
        Args:
            n_nodes (int): Number of nodes in the chain.
            directed (bool): If True, returns a DiGraph flowing one way.
        """
        G = nx.path_graph(n_nodes, create_using=nx.DiGraph if directed else None)

        pos = {i: np.array([float(i), 0.0]) for i in range(n_nodes)}
        nx.set_node_attributes(G, pos, "pos")

        name = f"directed_line_n{n_nodes}" if directed else f"line_n{n_nodes}"
        return cls(
            G,
            name=name,
            category="Line",
        )

    @classmethod
    def star_graph(
        cls, n_nodes: int, directed: bool = False)-> "PopulationGraph":
        """
        Args:
            n_nodes (int): Total nodes (1 hub + n_nodes-1 leaves).
            directed (bool): If True, returns a DiGraph with edges hub -> leaf.
        """
        # nx.star_graph(k) produces k+1 nodes (hub + k leaves), so pass n_nodes-1.
        # create_using=DiGraph emits exactly the (0, i) edges, i.e. hub -> leaf.    
        G = nx.star_graph(n_nodes - 1, create_using=nx.DiGraph if directed else None)

        # Layout: hub at center, leaves on a unit circle
        angles = np.linspace(0, 2 * np.pi, n_nodes - 1, endpoint=False)
        pos = {0: np.array([0.0, 0.0])}
        for i, angle in enumerate(angles):
            pos[i + 1] = np.array([np.cos(angle), np.sin(angle)])
        nx.set_node_attributes(G, pos, "pos")

        name = f"directed_star_n{n_nodes}" if directed else f"star_n{n_nodes}"
        return cls(
            G,
            name=name,
            category="Star",
        )


    @classmethod
    def grid_graph(cls, width: int, height: int, n_nodes: int | None = None)-> "PopulationGraph":
        """
        Creates a rectangular grid (2D lattice) of size width x height.

        Every node is connected to its left/right and top/bottom neighbors only
        (4-connectivity).

        Args:
            width (int): Number of columns.
            height (int): Number of rows.
            n_nodes (int): Keep only the first n_nodes, row by row, so the last row may be
                partial. A full rectangle of N nodes is a line when N is prime (13, 31, 127).
        """
        if width < 1 or height < 1:
            raise ValueError("width and height must both be at least 1")
        if n_nodes is None:
            n_nodes = width * height
        if not width * (height - 1) < n_nodes <= width * height:
            raise ValueError(f"n_nodes={n_nodes} must end in the last row of a {width} x {height} grid")

        G = nx.grid_2d_graph(height, width)
        G.remove_nodes_from([(height - 1, c) for c in range(n_nodes - width * (height - 1), width)])

        # Layout: column -> x, row -> -y so row 0 sits at the top, matching the
        # screen-oriented convention used by mammalian_lung_graph.
        pos = {(r, c): np.array([float(c), -float(r)]) for r, c in G.nodes()}
        nx.set_node_attributes(G, pos, "pos")

        # Compact integer labels (and keep pos) for hashing/simulation layers.
        G = nx.convert_node_labels_to_integers(G)
        name = f"grid_w{width}_h{height}" if n_nodes == width * height else f"grid_w{width}_h{height}_n{n_nodes}"
        return cls(
            G,
            name=name,
            category="Grid",
        )

    @classmethod
    def mammalian_lung_graph(
        cls,
        depth: int,
        branching_factor: int = 2,
        directed: bool = False,
        name=None,
    )-> "PopulationGraph":
        """Generates a tree shaped population graph mimicking mammalian lung topology.

        With directed=True every edge points parent -> child, i.e. The root is then the only source.

        Args:
            branching_factor (int): Children per internal node.
            depth (int): Levels below the root.
            directed (bool): If True, returns a DiGraph flowing root -> leaves.
        """
        G = nx.balanced_tree(
            branching_factor, depth, create_using=nx.DiGraph if directed else None
        )
        if name is None:
            name = f"{'directed_' if directed else ''}mammalian_b{branching_factor}_d{depth}"

        pos = {}
        def assign_pos(node, x_min, x_max, cur_depth):
            x = (x_min + x_max) / 2
            y = -cur_depth
            pos[node] = np.array([x, y])

            children = [n for n in G.neighbors(node) if n > node]
            if not children:
                return

            width = (x_max - x_min) / len(children)
            for i, child in enumerate(children):
                assign_pos(
                    child, x_min + i * width, x_min + (i + 1) * width, cur_depth + 1
                )

        assign_pos(0, 0, 100, 0)
        nx.set_node_attributes(G, pos, "pos")
        return cls(
            G,
            name=name,
            category="Mammalian lung",
        )

    @classmethod
    def asymmetric_lung_graph(
        cls,
        flow_ratio: float = 0.326,
        cutoff_diameter: float | None = None,
        n_nodes: int | None = None,
        directed: bool = False,
    ) -> "PopulationGraph":
        """Asymmetric bronchial tree of Kundu & Panchagnula 2023 (Sci Rep 13:9040).

        Every bronchiole splits into a major and a minor daughter, which carry
        1 - flow_ratio and flow_ratio of its air flow. A bronchiole narrower than
        cutoff_diameter is not added, so the tree ends where the airways get too thin
        and the major side reaches deeper generations than the minor side.
        flow_ratio = 0.5 is symmetric and gives a complete binary tree, the same graph
        as mammalian_lung_graph(depth); the default 0.326 is the human value.

        Give either cutoff_diameter (mm, trachea = 20 mm) or n_nodes, which picks the
        cut-off whose tree size is closest; the result may miss n_nodes because N
        grows in jumps (see _cutoff_for_size).

        Nodes are bronchioles, node 0 is the trachea, and each stores its diameter.
        With directed=True edges point parent -> child, as in mammalian_lung_graph.
        """
        if (cutoff_diameter is None) == (n_nodes is None):
            raise ValueError("pass exactly one of cutoff_diameter, n_nodes")
        if not 0 < flow_ratio <= 0.5:
            raise ValueError(f"flow_ratio must be in (0, 0.5], got {flow_ratio}")
        if n_nodes is not None:
            cutoff_diameter = _cutoff_for_size(flow_ratio, n_nodes)

        G = nx.DiGraph() if directed else nx.Graph()
        G.add_node(0, diameter=TRACHEA_DIAMETER_MM, pos=np.array([50.0, 0.0]))
        # Depth-first build. Each entry is a node, its branching counts and its slice
        # of the x axis for drawing, which its two daughters split in half.
        stack = [(0, 0, 0, 0.0, 100.0)]
        while stack:
            parent, n_major, n_minor, x_min, x_max = stack.pop()
            x_mid = (x_min + x_max) / 2
            daughters = [
                (n_major + 1, n_minor, x_min, x_mid),
                (n_major, n_minor + 1, x_mid, x_max),
            ]
            for child_major, child_minor, child_x_min, child_x_max in daughters:
                diameter = _bronchiole_diameter(child_major, child_minor, flow_ratio)
                if diameter < cutoff_diameter:
                    continue
                child = G.number_of_nodes()
                generation = child_major + child_minor
                pos = np.array([(child_x_min + child_x_max) / 2, -generation])
                G.add_node(child, diameter=diameter, pos=pos)
                G.add_edge(parent, child)
                stack.append((child, child_major, child_minor, child_x_min, child_x_max))

        prefix = "directed_asymmetric_lung" if directed else "asymmetric_lung"
        name = f"{prefix}_f{flow_ratio}_n{G.number_of_nodes()}"
        return cls(G, name=name, category="Asymmetric lung")

    @classmethod
    def avian_graph(
        cls,
        n_parabronchi: int,
        l_parabronchi: int,
        directed: bool = False,
        name="avian",
    )-> "PopulationGraph": 
        """
        Generates a graph mimicking Avian Lungs topology.

        Structure:
        - n_parabronchi: Number of parallel 'parabronchi' (linear paths).
        - l_parabronchi: Number of nodes in each parabronchi.
        - Connectivity: every parabronchus runs from the posterior air sac to the
          anterior air sac; the trachea closes the loop from anterior back to
          posterior.

        With directed=True every edge points downstream, so air (and offspring)
        flow one way only: posterior air sac -> parabronchi -> anterior air sac
        -> trachea -> posterior air sac. Node identifiers are anatomical and are
        preserved as a 'label' node attribute after the integer relabelling, so
        draw(with_labels=True) shows them.

        Args:
            n_parabronchi (int): Number of parallel paths.
            l_parabronchi (int): Number of nodes per path.
            directed (bool): If True, returns a DiGraph (unidirectional flow).
        """
        G = nx.DiGraph() if directed else nx.Graph()

        inlet, outlet, circuit = "posterior-air-sac", "anterior-air-sac", "trachea"
        G.add_nodes_from([inlet, outlet, circuit])

        # 1. Define Macro Layout
        pos = {}
        x_start, x_end = 0, l_parabronchi + 1
        y_center = 0

        pos[inlet] = np.array([x_start - 1, y_center])
        pos[outlet] = np.array([x_end + 1, y_center])
        pos[circuit] = np.array(
            [(x_start + x_end) / 2, y_center - (n_parabronchi / 2) - 2]
        )  # Loop below

        # Connect the loop
        G.add_edge(outlet, circuit)
        G.add_edge(circuit, inlet)

        # 2. Generate Parallel Rods
        for i in range(n_parabronchi):
            # Center rods around Y=0
            y = (i - (n_parabronchi - 1) / 2) * 1.0

            rod = [f"parabronchus_{i}_{j}" for j in range(l_parabronchi)]
            for j, node_id in enumerate(rod):
                pos[node_id] = np.array([x_start + j + 0.5, y])

            # inlet -> rod[0] -> ... -> rod[-1] -> outlet; follows G's directedness
            nx.add_path(G, [inlet, *rod, outlet])

        # 3. Store pos & Convert labels
        # The simulation layer indexes nodes as range(n) (see to_simulation_struct),
        # so the anatomical identifiers cannot survive as node keys. label_attribute
        # keeps them as a node attribute instead, which draw() picks up and which the
        # WL hash ignores (weisfeiler_lehman_graph_hash reads node attrs only when
        # node_attr is passed), so relabelling does not invalidate any existing batch.
        nx.set_node_attributes(G, pos, "pos")
        G = nx.convert_node_labels_to_integers(G, label_attribute="label")
        prefix = "directed_avian" if directed else "avian"
        name = f"{prefix}_r{n_parabronchi}_l{l_parabronchi}"
        return cls(
            G,
            name,
            category="Avian lung",
        )

    @classmethod
    def fish_graph(
        cls,
        n_rods: int,
        l_rod: int,
        lamellae: int = 2,
        directed: bool = False,
        name="fish",
    )-> "PopulationGraph":
        """Generates a 'Comb' structure: Vertical arch, horizontal filaments.

        Each of the n_rods gill filaments hangs off the vertical arch as a chain of
        l_rod center nodes, and every center node carries `lamellae` lamellae (leaf nodes)
        split between its two sides (the upper side takes the extra one when the
        count is odd). lamellae=2 is the original one-up-one-down comb, so the
        default reproduces graphs built before this parameter existed, wl_hash
        included; only an explicit value creates a new topology.

        N = n_rods * (1 + l_rod * (1 + lamellae))

        Args:
            n_rods (int): Number of filaments along the arch.
            l_rod (int): Center nodes per filament.
            lamellae (int): Lamellae per center node, TOTAL across both sides.
            directed (bool): If True, returns a DiGraph flowing out from the root,
                the middle arch node (main_{(n_rods - 1) // 2}): along the arch
                away from the root, main -> filament tip, and filament node ->
                its lamellae.
        """
        G = nx.DiGraph() if directed else nx.Graph()
        pos = {}

        main_rod_x = 0
        n_up = (lamellae + 1) // 2  # odd counts put the extra lamella on top
        n_down = lamellae // 2

        # Lamellae fan out from their center node instead of stacking on one
        # vertical line. They all attach to that single node, so drawn colinear
        # their edges would overlap and a star would read as a path.
        def lamella_offsets(count, sign):
            if count == 0:
                return []
            radius = max(0.5, 0.18 * count)
            angles = (
                np.array([np.pi / 2])
                if count == 1
                else np.linspace(np.pi / 2 - 0.55, np.pi / 2 + 0.55, count)
            )
            return [
                np.array([radius * np.cos(a), sign * radius * np.sin(a)])
                for a in angles
            ]

        up_offsets = lamella_offsets(n_up, 1.0)
        down_offsets = lamella_offsets(n_down, -1.0)

        # Vertical distance between filaments, widened so tall fans on adjacent
        # rods do not collide (4.0 is the historical spacing, kept as the floor).
        reach = max([abs(o[1]) for o in up_offsets + down_offsets], default=0.5)
        rod_spacing_y = max(4.0, 2 * reach + 2.0)

        # Same idea along the filament: a wide fan is wider than the historical
        # 1.0 gap between center nodes, and neighbouring fans would interleave.
        # Collapses back to exactly 1.0 for one lamella per side.
        span = max([abs(o[0]) for o in up_offsets + down_offsets], default=0.0)
        c_spacing = max(1.0, 3.0 * span)

        main_nodes = [f"main_{i}" for i in range(n_rods)]

        for i in range(n_rods):
            # Main Arch Node
            main_id = main_nodes[i]
            y_base = i * rod_spacing_y
            pos[main_id] = np.array([main_rod_x, y_base])

            # Filament backbone (c); lamellae hang off each of its nodes
            c_nodes = [f"r{i}c{j}" for j in range(l_rod)]

            # Connect Main -> First Filament Node
            G.add_edge(main_id, c_nodes[0])

            for j, c_node in enumerate(c_nodes):
                center = np.array([main_rod_x + (j + 1) * c_spacing, y_base])
                pos[c_node] = center

                lamella_nodes = [f"r{i}u{j}_{m}" for m in range(n_up)] + [
                    f"r{i}d{j}_{m}" for m in range(n_down)
                ]
                for node_id, offset in zip(lamella_nodes, up_offsets + down_offsets):
                    pos[node_id] = center + offset
                nx.add_star(G, [c_node, *lamella_nodes])

            nx.add_path(G, c_nodes)  # Linear filament

        # Connect Main Arch vertically
        if directed:
            # Two paths out of the middle node, so the arch flows up and down from it
            root = (n_rods - 1) // 2
            nx.add_path(G, main_nodes[root::-1])
            nx.add_path(G, main_nodes[root:])
        else:
            nx.add_path(G, main_nodes)

        nx.set_node_attributes(G, pos, "pos")
        G = nx.convert_node_labels_to_integers(G)
        prefix = "directed_fish" if directed else "fish"
        name = f"{prefix}_r{n_rods}_l{l_rod}_f{lamellae}"
        return cls(
            G,
            name,
            category="Fish gill",
        )

    @classmethod
    def random_graph(
        cls,
        n_nodes: int,
        n_edges: int,
        seed=None,
    )-> "PopulationGraph":
        """
        Samples a graph uniformly from all CONNECTED labeled graphs with N nodes
        and E edges (a disconnected population can never fixate). Every case is exact.

        - E = N - 1: a tree, from a random Pruefer sequence.
        - E = N: one cycle, see _unicyclic_graph.
        - Sparse E: G(N, E) is almost never connected (N=60, E=64 connects ~0
          times in 2000), see _largest_component_graph.
        - Otherwise: draw G(N, E) and reject until connected.

        Args:
            n_nodes (int): Number of nodes N.
            n_edges (int): Number of edges E, with N - 1 <= E <= N(N - 1) / 2.
            seed: None, an int or a np.random.Generator (pass a Generator to draw
                several independent graphs from one stream).
        """
        max_edges = n_nodes * (n_nodes - 1) // 2
        if not n_nodes - 1 <= n_edges <= max_edges:
            raise ValueError(
                f"a connected graph on {n_nodes} nodes needs "
                f"{n_nodes - 1} <= n_edges <= {max_edges}, got {n_edges}"
            )
        rng = np.random.default_rng(seed)

        if n_edges == n_nodes - 1:
            G = nx.random_labeled_tree(n_nodes, seed=rng)
        elif n_edges == n_nodes:
            G = cls._unicyclic_graph(n_nodes, rng)
        elif n_nodes * np.exp(-2 * n_edges / n_nodes) > 1:
            # G(N, E) has more than one isolated node on average, so its draws are rarely connected.
            G = cls._largest_component_graph(n_nodes, n_edges, rng)
        else:
            G = nx.gnm_random_graph(n_nodes, n_edges, seed=rng)
            while not nx.is_connected(G):
                G = nx.gnm_random_graph(n_nodes, n_edges, seed=rng)

        return cls(G, f"random_n{n_nodes}_e{n_edges}", category="Random")

    @staticmethod
    def _unicyclic_graph(n_nodes, rng):
        """Uniform connected graph with N nodes and N edges, i.e. exactly one cycle.

        A random tree plus a random non-edge gives each such graph once for every
        edge of its cycle (deleting any of them leaves a spanning tree), so with
        probability proportional to the cycle length L. Keeping it with probability
        3 / L (3 is the shortest cycle) makes every graph equally likely.
        """
        while True:
            G = nx.random_labeled_tree(n_nodes, seed=rng)
            u, v = rng.choice(n_nodes, size=2, replace=False).tolist()
            cycle_length = nx.shortest_path_length(G, u, v) + 1
            if cycle_length > 2 and rng.random() < 3 / cycle_length:  # 2: (u, v) is already an edge
                G.add_edge(u, v)
                return G

    @staticmethod
    def _largest_component_graph(n_nodes, n_edges, rng):
        """Uniform connected graph with N nodes and E > N edges, for sparse E.

        Draws random graphs on n_drawn > N nodes until the largest component has exactly
        N nodes and E edges. Given its nodes and edge count, that component is
        equally likely to be any connected graph on them (how they are wired does
        not change the chance that they form the largest component), so the result
        is exact. n_drawn (the size drawn, not N) and the edge probability give the largest
        component N nodes and E edges on average.
        """
        # In G(n, c / n) the largest component holds a fraction rho = 1 - exp(-c rho) of the
        # nodes and (c / 2)(2 - rho) edges per node; with c = -log(1 - rho) / rho, both depend
        # on rho alone.
        rho = brentq(lambda rho: -np.log1p(-rho) * (2 - rho) / (2 * rho) - n_edges / n_nodes,
                     1e-9, 1 - 1e-12)
        n_drawn = round(n_nodes / rho)
        edge_prob = -np.log1p(-rho) / rho / n_drawn
        while True:
            # Pairs drawn with repeats, then self-loops and duplicates dropped: given how many
            # distinct pairs are left, every set of that many is equally likely, which is all
            # exactness needs.
            n_pairs = rng.binomial(n_drawn * (n_drawn - 1) // 2, edge_prob)
            ends = np.sort(rng.integers(n_drawn, size=(n_pairs, 2)), axis=1)
            ends = ends[ends[:, 0] != ends[:, 1]]
            u, v = np.divmod(np.unique(ends[:, 0] * n_drawn + ends[:, 1]), n_drawn)
            W = csr_array((np.ones(len(u)), (u, v)), shape=(n_drawn, n_drawn))
            _, component = connected_components(W, directed=False)
            sizes = np.bincount(component)
            largest = sizes.argmax()
            inside = component[u] == largest
            if sizes[largest] == n_nodes and inside.sum() == n_edges:
                index = np.cumsum(component == largest) - 1  # the component's nodes renumbered 0..N-1
                G = nx.empty_graph(n_nodes)
                G.add_edges_from(zip(index[u[inside]].tolist(), index[v[inside]].tolist()))
                return G

    @classmethod
    def sample_random_graphs(
        cls, n_nodes: int, n_edges: int, M: int, seed=None, distinct=True, **kwargs
    ):
        """
        Samples M random connected graphs with N nodes and E edges (see random_graph).

        With distinct=True no two returned graphs are isomorphic. Candidates are
        bucketed by Weisfeiler-Lehman hash and only same-bucket graphs are compared
        with a full isomorphism test. Raises if M distinct graphs are not found
        within 100 * M draws (e.g. there are only 2 trees on 4 nodes).

        Extra kwargs are passed to random_graph.
        """
        rng = np.random.default_rng(seed)
        graphs = []
        buckets = {}  # WL hash -> graphs already kept with that hash

        for _ in range(100 * M):
            if len(graphs) == M:
                break
            pg = cls.random_graph(n_nodes, n_edges, seed=rng, **kwargs)
            if distinct:
                bucket = buckets.setdefault(nx.weisfeiler_lehman_graph_hash(pg.graph), [])
                if any(nx.is_isomorphic(pg.graph, h) for h in bucket):
                    continue
                bucket.append(pg.graph)
            pg.name = f"{pg.name}_i{len(graphs)}"
            graphs.append(pg)
        else:
            if len(graphs) < M:
                raise RuntimeError(
                    f"found only {len(graphs)} of {M} distinct graphs with "
                    f"{n_nodes} nodes and {n_edges} edges"
                )
        return graphs

    def draw(
            self,
            ax=None,
            descriptive=True,
            with_labels=False,
            title=None,
            node_color="skyblue",
            node_size=50,
        ):
            """Draws the graph using its stored biological layout and returns the Axes.

            Draws onto ``ax`` if given, otherwise onto a new figure. Showing or
            saving is left to the caller (``ax.figure.savefig(...)``).
            ``node_color`` and ``node_size`` go straight to ``nx.draw``.
            """
            import matplotlib.pyplot as plt  # lazy: keep matplotlib off the module-import path

            if self.graph is None:
                return

            # 1. Coordinate Retrieval
            pos = nx.get_node_attributes(self.graph, "pos")
            if not pos:
                pos = nx.spring_layout(self.graph, seed=42)

            # 2. Canvas Setup
            if ax is None:
                _, ax = plt.subplots(figsize=(10, 8))

            # with_edge_labels = self.labeled_edges

            # # Node keys are integers after convert_node_labels_to_integers, so factories
            # # that carry meaningful names (avian: parabronchi, air sacs, trachea) stash
            # # them in a 'label' node attribute. Prefer those over the integer keys;
            # # graphs without the attribute fall back to the keys as before.
            # label_kwargs = {}
            # if with_labels:
            #     node_labels = nx.get_node_attributes(self.graph, "label")
            #     if node_labels:
            #         label_kwargs = {
            #             "labels": node_labels,
            #             "font_size": 8,
            #             # names are far wider than the 50pt markers. Sit them above the
            #             # node rather than on it, so they do not cover the edges (and,
            #             # on the directed variant, the arrowheads); the translucent box
            #             # keeps them readable where rods run close together.
            #             "verticalalignment": "bottom",
            #             "bbox": dict(
            #                 boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7
            #             ),
            #         }

            # 3. Drawing
            nx.draw(
                self.graph,
                pos=pos,
                ax=ax,
                node_size=node_size,
                node_color=node_color,
                with_labels=with_labels,
                edge_color="#555555",
                width=1.5,
                # **label_kwargs,
            )

            # if with_edge_labels:
            #     edge_labels = nx.get_edge_attributes(self.graph, "label")
            #     nx.draw_networkx_edge_labels(
            #         self.graph, pos, edge_labels, ax=ax, font_size=8
            #     )

            if title:
                ax.set_title(title, fontsize=14)
            else:
                ax.set_title(self.name, fontsize=14)

            # --- ADDED: Descriptive Stats ---
            if descriptive:
                n_nodes = self.graph.number_of_nodes()
                n_edges = self.graph.number_of_edges()
                stats_text = f"Nodes (N): {n_nodes}\nEdges (E): {n_edges}"

                # Place text in bottom-right corner (0.98, 0.02) relative to axes
                ax.text(
                    0.98,
                    0.02,
                    stats_text,
                    transform=ax.transAxes,
                    horizontalalignment="right",
                    verticalalignment="bottom",
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
                )
            # --------------------------------

            ax.axis("off")
            return ax

    def csr(self):
        """W[i, j] = weight of edge i -> j (1 if unweighted); row i is node i."""
        return nx.to_scipy_sparse_array(self.graph, format="csr")


def graph_size(factory: str, **kwargs) -> tuple[int, int]:
    """(N, E) of PopulationGraph.<factory>(**kwargs), without building it.

    Defaults come from the factory's signature, so they cannot drift; the formulas can,
    and test_graph_size checks them against built graphs. E counts arcs on directed
    graphs, as nx does; no factory adds both u -> v and v -> u, so E is the same either way.
    """
    bound = inspect.signature(getattr(PopulationGraph, factory)).bind(**kwargs)
    bound.apply_defaults()
    a = bound.arguments
    match factory:
        case "complete_graph":
            return a["n_nodes"], comb(a["n_nodes"], 2)
        case "cycle_graph":
            return a["n_nodes"], a["n_nodes"]
        case "line_graph" | "star_graph":
            return a["n_nodes"], a["n_nodes"] - 1
        case "grid_graph":
            w, h = a["width"], a["height"]
            n = w * h if a["n_nodes"] is None else a["n_nodes"]
            # every row is a path (n - h edges); every node below the first row has one edge up
            return n, (n - h) + (n - min(n, w))
        case "avian_graph":
            n, l = a["n_parabronchi"], a["l_parabronchi"]
            return n * l + 3, n * (l + 1) + 2  # each rod is a path of l + 1 edges, plus the 2-edge loop
        case "random_graph":
            return a["n_nodes"], a["n_edges"]
        case "mammalian_lung_graph":
            n = sum(a["branching_factor"] ** k for k in range(a["depth"] + 1))
        case "fish_graph":
            n = a["n_rods"] * (1 + a["l_rod"] * (1 + a["lamellae"]))
        case "asymmetric_lung_graph":
            cutoff = a["cutoff_diameter"]
            if a["n_nodes"] is not None:
                cutoff = _cutoff_for_size(a["flow_ratio"], a["n_nodes"])
            # diameters shrink along every path, so the tree is every bronchiole >= cutoff
            n = sum(count for d, count in _count_by_diameter(a["flow_ratio"]).items() if d >= cutoff)
        case _:
            raise ValueError(f"no size formula for {factory!r}")
    return n, n - 1  # the last three are trees
