"""Rooted tree operations for Asynchronous Tree Semantic Agreement (ATSA)."""

from __future__ import annotations

from collections import deque
import random
from typing import Any, Hashable, Iterable, Mapping, Sequence, TypeVar

Vertex = TypeVar("Vertex", bound=Hashable)


def is_strict_tree(
    vertices: Iterable[Vertex] | "RootedTree",
    edges: Iterable[tuple[Vertex, Vertex]] | None = None,
    root: Vertex | None = None,
) -> bool:
    """Return True iff the input defines a valid finite strict (acyclic, connected) tree.

    Accepts either an existing :class:`RootedTree` instance or ``(vertices, edges, root)``.
    """
    if isinstance(vertices, RootedTree):
        return vertices._verify_invariants()

    if edges is None:
        return False

    try:
        v_list = list(vertices)
        e_list = list(edges)
    except TypeError:
        return False

    if not v_list:
        return False

    try:
        v_set = set(v_list)
    except TypeError:
        return False

    if len(v_set) != len(v_list):
        return False

    if root is not None:
        try:
            if root not in v_set:
                return False
        except TypeError:
            return False

    if len(e_list) != len(v_set) - 1:
        return False

    adj: dict[Any, list[Any]] = {u: [] for u in v_set}
    seen_edges: set[frozenset[Any]] = set()

    for edge in e_list:
        try:
            u, v = edge
        except (TypeError, ValueError):
            return False
        try:
            if u not in v_set or v not in v_set or u == v:
                return False
            ek = frozenset((u, v))
        except TypeError:
            return False
        if ek in seen_edges:
            return False
        seen_edges.add(ek)
        adj[u].append(v)
        adj[v].append(u)

    start = root if root is not None else v_list[0]
    visited = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)

    return len(visited) == len(v_set)


class RootedTree:
    """Rooted tree T = (U, E, r) with precomputed O(log |U|) LCA and O(|U|) post-order DFS."""

    def __init__(
        self,
        vertices: Iterable[Vertex],
        edges: Iterable[tuple[Vertex, Vertex]],
        root: Vertex,
    ) -> None:
        if root is None:
            raise ValueError("Root vertex must not be None.")

        v_tuple = tuple(vertices)
        e_tuple = tuple((u, v) for u, v in edges)

        if not is_strict_tree(v_tuple, e_tuple, root):
            raise ValueError("Provided (vertices, edges, root) does not form a strict rooted tree.")

        self.vertices: tuple[Vertex, ...] = v_tuple
        self.edges: tuple[tuple[Vertex, Vertex], ...] = e_tuple
        self.root: Vertex = root
        self.num_vertices: int = len(v_tuple)

        self._v2i: dict[Vertex, int] = {v: i for i, v in enumerate(v_tuple)}
        self._i2v: tuple[Vertex, ...] = v_tuple
        self._root_idx: int = self._v2i[root]

        adj_lists: list[list[int]] = [[] for _ in range(self.num_vertices)]
        for u, v in e_tuple:
            ui = self._v2i[u]
            vi = self._v2i[v]
            adj_lists[ui].append(vi)
            adj_lists[vi].append(ui)

        self._adj_idx: tuple[tuple[int, ...], ...] = tuple(tuple(nbrs) for nbrs in adj_lists)
        self.adj: dict[Vertex, tuple[Vertex, ...]] = {
            v_tuple[i]: tuple(v_tuple[j] for j in nbrs) for i, nbrs in enumerate(adj_lists)
        }

        parent_idx = [-1] * self.num_vertices
        depth_idx = [0] * self.num_vertices
        children_lists: list[list[int]] = [[] for _ in range(self.num_vertices)]

        # BFS from root to establish parent, children, and depth without recursion.
        queue = deque([self._root_idx])
        while queue:
            u = queue.popleft()
            p = parent_idx[u]
            for w in self._adj_idx[u]:
                if w != p:
                    parent_idx[w] = u
                    depth_idx[w] = depth_idx[u] + 1
                    children_lists[u].append(w)
                    queue.append(w)

        self._parent_idx: tuple[int, ...] = tuple(parent_idx)
        self._children_idx: tuple[tuple[int, ...], ...] = tuple(
            tuple(ch) for ch in children_lists
        )
        self._depth_idx: tuple[int, ...] = tuple(depth_idx)
        self.height: int = max(depth_idx)

        self.parent: dict[Vertex, Vertex | None] = {
            v_tuple[i]: (None if parent_idx[i] == -1 else v_tuple[parent_idx[i]])
            for i in range(self.num_vertices)
        }
        self.children: dict[Vertex, tuple[Vertex, ...]] = {
            v_tuple[i]: tuple(v_tuple[c] for c in children_lists[i])
            for i in range(self.num_vertices)
        }
        self.depth_map: dict[Vertex, int] = {
            v_tuple[i]: depth_idx[i] for i in range(self.num_vertices)
        }

        # Iterative Euler tour for O(1) ancestor checks and post-order traversal.
        tin = [0] * self.num_vertices
        tout = [0] * self.num_vertices
        postorder: list[int] = []
        timer = 0
        tin[self._root_idx] = timer
        timer += 1
        dfs_stack: list[tuple[int, int]] = [(self._root_idx, 0)]
        while dfs_stack:
            u, pos = dfs_stack[-1]
            ch = self._children_idx[u]
            if pos < len(ch):
                dfs_stack[-1] = (u, pos + 1)
                c = ch[pos]
                tin[c] = timer
                timer += 1
                dfs_stack.append((c, 0))
            else:
                dfs_stack.pop()
                tout[u] = timer - 1
                postorder.append(u)

        self._tin: tuple[int, ...] = tuple(tin)
        self._tout: tuple[int, ...] = tuple(tout)
        self._postorder_idx: tuple[int, ...] = tuple(postorder)

        # Binary lifting table for O(log |U|) LCA queries.
        log_n = max(1, (self.num_vertices - 1).bit_length())
        self._log_n: int = log_n
        up: list[list[int]] = [
            [
                self._root_idx if parent_idx[i] == -1 else parent_idx[i]
                for i in range(self.num_vertices)
            ]
        ]
        for k in range(1, log_n):
            prev = up[k - 1]
            up.append([prev[prev[i]] for i in range(self.num_vertices)])
        self._up: tuple[tuple[int, ...], ...] = tuple(tuple(row) for row in up)

        # Precompute full-tree diameter via 2-BFS.
        self._diameter: int = self._compute_full_diameter()

    @classmethod
    def from_parents(
        cls,
        parent_map: Mapping[Vertex, Vertex | None],
        root: Vertex,
    ) -> "RootedTree":
        """Construct a RootedTree from a mapping ``vertex -> parent`` (``None`` for root)."""
        if root not in parent_map or parent_map[root] is not None:
            raise ValueError("Root must appear in parent_map with parent None.")
        vertices = tuple(parent_map.keys())
        edges = [(p, u) for u, p in parent_map.items() if p is not None]
        return cls(vertices, edges, root)

    def _verify_invariants(self) -> bool:
        return is_strict_tree(self.vertices, self.edges, self.root)

    def _farthest_idx(self, start_idx: int) -> tuple[int, int]:
        dist = [-1] * self.num_vertices
        dist[start_idx] = 0
        q = deque([start_idx])
        far_idx = start_idx
        far_dist = 0
        adj_idx = self._adj_idx
        while q:
            u = q.popleft()
            du = dist[u]
            if du > far_dist:
                far_dist = du
                far_idx = u
            for w in adj_idx[u]:
                if dist[w] == -1:
                    dist[w] = du + 1
                    q.append(w)
        return far_idx, far_dist

    def _compute_full_diameter(self) -> int:
        if self.num_vertices <= 1:
            return 0
        u0, _ = self._farthest_idx(self._root_idx)
        _, diam = self._farthest_idx(u0)
        return diam

    def __contains__(self, vertex: object) -> bool:
        try:
            return vertex in self._v2i
        except TypeError:
            return False

    def __len__(self) -> int:
        return self.num_vertices

    def is_ancestor(self, u: Vertex, v: Vertex) -> bool:
        """Return True iff ``u`` is an ancestor of ``v`` in O(1) time."""
        ui = self._v2i[u]
        vi = self._v2i[v]
        return self._tin[ui] <= self._tin[vi] <= self._tout[ui]

    def _lca_idx(self, ui: int, vi: int) -> int:
        depth_idx = self._depth_idx
        up = self._up
        if depth_idx[ui] < depth_idx[vi]:
            ui, vi = vi, ui
        diff = depth_idx[ui] - depth_idx[vi]
        bit = 0
        while diff:
            if diff & 1:
                ui = up[bit][ui]
            diff >>= 1
            bit += 1
        if ui == vi:
            return ui
        for k in range(self._log_n - 1, -1, -1):
            pu = up[k][ui]
            pv = up[k][vi]
            if pu != pv:
                ui = pu
                vi = pv
        return up[0][ui]

    def depth(self, u: Vertex) -> int:
        return depth(self, u)

    def lca(self, u: Vertex, v: Vertex) -> Vertex:
        return lca(self, u, v)

    def distance(self, u: Vertex, v: Vertex) -> int:
        return distance(self, u, v)

    def diameter(self, subset: Iterable[Vertex] | None = None) -> int:
        return diameter(self, subset)

    def convex_hull(self, vertices: Iterable[Vertex]) -> set[Vertex]:
        return tree_convex_hull(self, vertices)

    def safe_area(
        self,
        M: Iterable[tuple[Hashable, Vertex]] | Mapping[Hashable, Vertex],
        f: int,
    ) -> set[Vertex]:
        return safe_area(self, M, f)

    def project(self, v: Vertex, H: Iterable[Vertex]) -> Vertex:
        return project(self, v, H)

    def shallow_center(self, H: Iterable[Vertex]) -> Vertex:
        return shallow_center(self, H)


def depth(tree: RootedTree, u: Vertex) -> int:
    """Return the distance from ``tree.root`` to ``u``."""
    ui = tree._v2i.get(u)
    if ui is None:
        raise ValueError(f"Vertex {u!r} does not belong to tree.")
    return tree._depth_idx[ui]


def lca(tree: RootedTree, u: Vertex, v: Vertex) -> Vertex:
    """Return the lowest common ancestor of ``u`` and ``v`` in ``tree``."""
    ui = tree._v2i.get(u)
    vi = tree._v2i.get(v)
    if ui is None or vi is None:
        raise ValueError(f"Vertices ({u!r}, {v!r}) must belong to tree.")
    return tree._i2v[tree._lca_idx(ui, vi)]


def lca_set(tree: RootedTree, vertices: Iterable[Vertex]) -> Vertex:
    """Return the lowest common ancestor of a non-empty collection of vertices."""
    it = iter(vertices)
    try:
        first = next(it)
    except StopIteration as exc:
        raise ValueError("Cannot compute LCA of an empty vertex set.") from exc

    acc = tree._v2i.get(first)
    if acc is None:
        raise ValueError(f"Vertex {first!r} does not belong to tree.")
    v2i = tree._v2i
    lca_idx_fn = tree._lca_idx
    for v in it:
        vi = v2i.get(v)
        if vi is None:
            raise ValueError(f"Vertex {v!r} does not belong to tree.")
        if acc != vi:
            acc = lca_idx_fn(acc, vi)
    return tree._i2v[acc]


def distance(tree: RootedTree, u: Vertex, v: Vertex) -> int:
    """Return the shortest-path hop distance d_T(u, v)."""
    ui = tree._v2i.get(u)
    vi = tree._v2i.get(v)
    if ui is None or vi is None:
        raise ValueError(f"Vertices ({u!r}, {v!r}) must belong to tree.")
    if ui == vi:
        return 0
    anc = tree._lca_idx(ui, vi)
    d = tree._depth_idx
    return d[ui] + d[vi] - 2 * d[anc]


def is_connected_subtree(tree: RootedTree, H: Iterable[Vertex]) -> bool:
    """Return True iff ``H`` is a non-empty connected subtree of ``tree``."""
    h_set = set(H) if not isinstance(H, set) else H
    if not h_set:
        return False
    v2i = tree._v2i
    depth_idx = tree._depth_idx
    parent_idx = tree._parent_idx

    idx_set: set[int] = set()
    shallowest_idx = -1
    shallowest_depth = tree.num_vertices + 1
    for u in h_set:
        ui = v2i.get(u)
        if ui is None:
            return False
        idx_set.add(ui)
        du = depth_idx[ui]
        if du < shallowest_depth:
            shallowest_depth = du
            shallowest_idx = ui

    for ui in idx_set:
        if ui != shallowest_idx and parent_idx[ui] not in idx_set:
            return False
    return True


def _validate_subtree(tree: RootedTree, H: Iterable[Vertex]) -> tuple[set[int], int]:
    """Validate that ``H`` is a non-empty connected subtree and return ``(idx_set, r_H_idx)``."""
    h_set = set(H) if not isinstance(H, set) else H
    if not h_set:
        raise ValueError("Subtree H must not be empty.")
    v2i = tree._v2i
    depth_idx = tree._depth_idx
    parent_idx = tree._parent_idx

    idx_set: set[int] = set()
    r_h_idx = -1
    min_d = tree.num_vertices + 1
    for u in h_set:
        ui = v2i.get(u)
        if ui is None:
            raise ValueError(f"Vertex {u!r} in H does not belong to tree.")
        idx_set.add(ui)
        du = depth_idx[ui]
        if du < min_d:
            min_d = du
            r_h_idx = ui

    for ui in idx_set:
        if ui != r_h_idx and parent_idx[ui] not in idx_set:
            raise ValueError("Subset H is not a connected subtree of T.")

    return idx_set, r_h_idx


def diameter(tree: RootedTree, subset: Iterable[Vertex] | None = None) -> int:
    """Return the graph diameter of ``tree`` or of a connected subtree ``subset``."""
    if subset is None:
        return tree._diameter

    idx_set, r_h_idx = _validate_subtree(tree, subset)
    if len(idx_set) <= 1:
        return 0
    adj_idx = tree._adj_idx

    def bfs(start: int) -> tuple[int, int]:
        dist = {start: 0}
        q = deque([start])
        far = start
        far_d = 0
        while q:
            u = q.popleft()
            du = dist[u]
            if du > far_d:
                far_d = du
                far = u
            for w in adj_idx[u]:
                if w in idx_set and w not in dist:
                    dist[w] = du + 1
                    q.append(w)
        return far, far_d

    u0, _ = bfs(r_h_idx)
    _, diam = bfs(u0)
    return diam


def tree_convex_hull(tree: RootedTree, vertices: Iterable[Vertex]) -> set[Vertex]:
    """Return the tree convex hull conv_T(S) of a non-empty vertex collection."""
    v_list = list(vertices)
    if not v_list:
        raise ValueError("Cannot compute tree convex hull of an empty set.")

    v2i = tree._v2i
    parent_idx = tree._parent_idx
    lca_idx_fn = tree._lca_idx

    indices: list[int] = []
    anc = -1
    for v in v_list:
        vi = v2i.get(v)
        if vi is None:
            raise ValueError(f"Vertex {v!r} does not belong to tree.")
        indices.append(vi)
        anc = vi if anc == -1 else (anc if anc == vi else lca_idx_fn(anc, vi))

    hull_idx: set[int] = {anc}
    for vi in indices:
        cur = vi
        while cur not in hull_idx:
            hull_idx.add(cur)
            cur = parent_idx[cur]

    i2v = tree._i2v
    return {i2v[i] for i in hull_idx}


def safe_area(
    tree: RootedTree,
    M: Iterable[tuple[Hashable, Vertex]] | Mapping[Hashable, Vertex],
    f: int,
) -> set[Vertex]:
    """Compute SafeArea(T, M, f) via O(|U| + m) post-order DFS using Tukey depth on trees.

    A vertex w belongs to H_i iff every connected component (branch) of T \\ {w}
    contains at most ``m - f - 1`` votes of ``M``, where ``m = |M| >= 2f + 1``
    from distinct senders.
    """
    if f < 0:
        raise ValueError(f"Fault bound f must be non-negative, got {f}.")

    items = M.items() if isinstance(M, Mapping) else M
    v2i = tree._v2i
    local_count = [0] * tree.num_vertices
    seen_senders: set[Hashable] = set()

    for sender_id, vertex in items:
        if sender_id in seen_senders:
            raise ValueError(f"Duplicate sender_id {sender_id!r} in SafeArea multiset M.")
        seen_senders.add(sender_id)
        vi = v2i.get(vertex)
        if vi is None:
            raise ValueError(f"Vertex {vertex!r} does not belong to tree.")
        local_count[vi] += 1

    m = len(seen_senders)
    if m < 2 * f + 1:
        raise ValueError(f"SafeArea requires m >= 2f + 1 votes; got m={m}, f={f}.")

    limit = m - f - 1
    sub_count = local_count[:]
    children_idx = tree._children_idx
    i2v = tree._i2v
    result: set[Vertex] = set()

    for u in tree._postorder_idx:
        total = local_count[u]
        ok = True
        for c in children_idx[u]:
            sc = sub_count[c]
            total += sc
            if sc > limit:
                ok = False
        sub_count[u] = total
        if ok and (m - total) <= limit:
            result.add(i2v[u])

    return result


def project(tree: RootedTree, v: Vertex, H: Iterable[Vertex]) -> Vertex:
    """Return the unique vertex u in connected subtree H minimizing d_T(v, u)."""
    vi = tree._v2i.get(v)
    if vi is None:
        raise ValueError(f"Vertex {v!r} does not belong to tree.")

    idx_set, r_h_idx = _validate_subtree(tree, H)
    if vi in idx_set:
        return v

    tin = tree._tin
    tout = tree._tout
    if tin[r_h_idx] <= tin[vi] <= tout[r_h_idx]:
        parent_idx = tree._parent_idx
        cur = parent_idx[vi]
        while cur not in idx_set:
            cur = parent_idx[cur]
        return tree._i2v[cur]

    return tree._i2v[r_h_idx]


def shallow_center(tree: RootedTree, H: Iterable[Vertex]) -> Vertex:
    """Return the center of connected subtree H, tie-breaking odd diameter by smallest depth."""
    idx_set, r_h_idx = _validate_subtree(tree, H)
    i2v = tree._i2v
    if len(idx_set) == 1:
        return i2v[r_h_idx]

    adj_idx = tree._adj_idx

    # BFS 1 from r_h_idx to find one endpoint u_0 of a longest path in H.
    dist1 = {r_h_idx: 0}
    q = deque([r_h_idx])
    u0 = r_h_idx
    max_d1 = 0
    while q:
        u = q.popleft()
        du = dist1[u]
        if du > max_d1:
            max_d1 = du
            u0 = u
        for w in adj_idx[u]:
            if w in idx_set and w not in dist1:
                dist1[w] = du + 1
                q.append(w)

    # BFS 2 from u_0 to find farthest endpoint u_L and reconstruct path (u_0, ..., u_L).
    dist2 = {u0: 0}
    bfs_parent = {u0: -1}
    q = deque([u0])
    u_last = u0
    length = 0
    while q:
        u = q.popleft()
        du = dist2[u]
        if du > length:
            length = du
            u_last = u
        for w in adj_idx[u]:
            if w in idx_set and w not in dist2:
                dist2[w] = du + 1
                bfs_parent[w] = u
                q.append(w)

    path: list[int] = []
    cur = u_last
    while cur != -1:
        path.append(cur)
        cur = bfs_parent[cur]
    path.reverse()

    if length % 2 == 0:
        return i2v[path[length // 2]]

    a = path[length // 2]
    b = path[length // 2 + 1]
    depth_idx = tree._depth_idx
    chosen = a if depth_idx[a] < depth_idx[b] else b
    return i2v[chosen]


def subtree_leaves(tree: RootedTree, H: Iterable[Vertex]) -> set[Vertex]:
    """Return depth-maximal vertices (leaves) of a non-empty connected subtree H."""
    idx_set, _ = _validate_subtree(tree, H)
    children_idx = tree._children_idx
    i2v = tree._i2v
    leaves: set[Vertex] = set()
    for ui in idx_set:
        if not any(c in idx_set for c in children_idx[ui]):
            leaves.add(i2v[ui])
    return leaves


def generate_random_tree(
    height: int,
    rng: random.Random,
    min_nodes: int | None = None,
    max_nodes: int | None = None,
) -> RootedTree:
    """Generate a deterministic random rooted tree of exact height >= 0."""
    if height < 0:
        raise ValueError(f"Tree height must be >= 0, got {height}.")

    if height == 0:
        if min_nodes is not None and min_nodes > 1:
            raise ValueError("A tree of height 0 must have exactly 1 vertex.")
        return RootedTree([0], [], root=0)

    if min_nodes is None:
        min_nodes = height + 3
    if max_nodes is None:
        max_nodes = max(min_nodes, min(32, max(12, 6 * height)))
    if min_nodes < height + 1:
        raise ValueError(f"min_nodes={min_nodes} must be at least height+1={height + 1}.")
    if max_nodes < min_nodes:
        raise ValueError(f"max_nodes={max_nodes} must be >= min_nodes={min_nodes}.")

    target_nodes = rng.randint(min_nodes, max_nodes)
    vertices = list(range(target_nodes))
    edges: list[tuple[int, int]] = []
    depths = [0] * target_nodes

    # Spine of length `height` guarantees exact target height.
    for v in range(1, height + 1):
        edges.append((v - 1, v))
        depths[v] = v

    # Candidate parents have depth strictly less than `height`.
    attachable = [v for v in range(height)]
    for v in range(height + 1, target_nodes):
        p = rng.choice(attachable)
        edges.append((p, v))
        depths[v] = depths[p] + 1
        if depths[v] < height:
            attachable.append(v)

    return RootedTree(vertices, edges, root=0)
