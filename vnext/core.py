"""Strict, opt-in ATSA profile on the unmodified v1.6 witness/RB engines."""

import math
from collections import Counter
from dataclasses import dataclass

from src import (
    HonestATSANode,
    InitMessage,
    RBMessage,
    WitnessMessage,
    filter_safe_evidence,
)

MAX_EVIDENCE = 1024
MAX_FRAME = 65536
PROFILES = {
    "anchored",
    "safe",
    "nr",
    "center",
    "medoid",
    "no_projection",
    "no_trigger",
    "no_evidence",
    "majority",
    "mad",
    "mad_phase2",
    "sac",
    "krum",
    "tm",
    "bla",
    "rb_llm",
}


@dataclass(frozen=True)
class Case:
    n: int = 5
    f: int = 1
    diameter: int = 8
    seed: int = 17
    delay: float = 2
    jitter: float = 1
    fault: str = "silent"
    variant: str = "anchored"
    tau: int = 2

    def __post_init__(self):
        if not all(
            type(v) is int for v in (self.n, self.f, self.diameter, self.seed, self.tau)
        ):
            raise ValueError("integer parameters required")
        if not (
            0 <= 3 * self.f < self.n <= 100
            and 0 <= self.diameter <= 1024
            and self.tau >= 0
        ):
            raise ValueError("unsupported size or fault budget")
        if not all(
            type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 60000
            for v in (self.delay, self.jitter)
        ):
            raise ValueError("delay/jitter in ms")
        if (
            self.fault not in {"silent", "split", "lure", "spam"}
            or self.variant not in PROFILES
        ):
            raise ValueError("unknown profile")
        if self.variant == "krum" and self.n - self.f <= 2 * self.f + 2:
            raise ValueError("insufficient received vectors for Krum")

    @property
    def h(self):
        return self.n - self.f


def region(tree, votes, f, anchor):
    if not valid_vertex(tree, anchor):
        raise ValueError("invalid anchor")
    safe = tree.safe_area(votes, f)
    return safe, tree.convex_hull(safe | {anchor})


def valid_vertex(tree, v):
    return type(v) in (str, int) and v in tree


def acceptable(tree, n, f, rounds, sender, msg):
    """Closed message alphabet. Check before any instance allocation."""

    def pid(x):
        return type(x) is int and 0 <= x < n

    def tag(x):
        return type(x) is int and 1 <= x <= rounds

    if not pid(sender):
        return False
    if type(msg) is InitMessage:
        e = msg.evidence
        if (
            type(e) is not str
            or len(e) > MAX_EVIDENCE
            or not valid_vertex(tree, msg.vertex)
        ):
            return False
        try:
            return len(e.encode()) <= MAX_EVIDENCE
        except UnicodeError:
            return False
    if type(msg) is RBMessage:
        return (
            tag(msg.tag)
            and pid(msg.broadcaster)
            and type(msg.kind) is str
            and msg.kind in ("VAL", "ECHO", "READY")
            and (msg.kind != "VAL" or sender == msg.broadcaster)
            and valid_vertex(tree, msg.value)
        )
    if type(msg) is WitnessMessage:
        w = msg.witness
        return (
            tag(msg.round_idx)
            and type(w) is tuple
            and n - f <= len(w) <= n
            and all(
                type(t) is tuple
                and len(t) == 2
                and pid(t[0])
                and valid_vertex(tree, t[1])
                for t in w
            )
            and len({t[0] for t in w}) == len(w)
        )
    return False


def plurality(tree, votes):
    counts = Counter(votes)
    return max(tree.vertices, key=lambda v: (counts[v], tree.depth(v)))


def sac_filter(peers, scores, me, f):
    lower = sorted((scores[j], j) for j in peers if j != me and scores[j] < scores[me])
    drop = {j for _, j in lower[:f]}
    return {j: (*p, scores[j]) for j, p in peers.items() if j not in drop}


def vector_pick(tree, peers, f, kind):
    # Root-to-vertex indicators. Shared tree, no ground-truth embeddings.
    import numpy as np

    from src.baselines import _krum_and_trimmed_mean

    ids = sorted(peers)
    vectors = np.array(
        [[float(tree.is_ancestor(u, peers[i][0])) for u in tree.vertices] for i in ids]
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    stats = _krum_and_trimmed_mean(vectors, ids, set(ids), f)
    key = "krum_selected_node" if kind == "krum" else "trimmed_mean_nearest_node"
    return peers[stats[key]][0]


class Node(HonestATSANode):
    """Trusted local code. The only external model boundary returns JSON scalars."""

    def __init__(self, case, tree, network, i, x, evidence="", oracle=None):
        from src import ATSAConfig

        cfg = ATSAConfig(case.n, case.f, tau=case.tau, use_phase1=case.variant != "nr")
        if not valid_vertex(tree, x) or not acceptable(
            tree, case.n, case.f, 0, i, InitMessage(x, evidence)
        ):
            raise ValueError("invalid initial data")
        super().__init__(i, tree, cfg, network, x, evidence)
        self.case = case
        if case.variant in {"majority", "mad", "sac", "krum", "tm"}:
            # A one-round comparator never participates in a Byzantine RB instance.
            self.R = 0
        self.oracle = oracle
        self.rejected = self.errors = self.scores = 0
        self.area = None
        self.started = False
        self.history = [x]

    def start(self):
        if self.started:
            return
        self.started = True
        if self.case.variant == "rb_llm":
            self.rb.rb_broadcast(self.R + 1, self.x_i)
        else:
            super().start()

    def _on_rb_deliver(self, tag, broadcaster, value):
        if self.case.variant == "rb_llm" and tag == self.R + 1:
            self._handle_init(broadcaster, InitMessage(value, ""))
        else:
            super()._on_rb_deliver(tag, broadcaster, value)

    def on_message(self, sender, msg):
        if self.case.variant == "rb_llm":
            if type(msg) is InitMessage:
                self.rejected += 1
                return
            if (
                type(msg) is RBMessage
                and acceptable(
                    self.tree, self.case.n, self.case.f, self.R + 1, sender, msg
                )
                and msg.tag == self.R + 1
            ):
                self.rb.handle_message(sender, msg)
                return
        if not acceptable(self.tree, self.config.n, self.config.f, self.R, sender, msg):
            self.rejected += 1
            return
        super().on_message(sender, msg)

    def _ask(self, kind, peers, options):
        if kind == "score":
            self.scores += 1
        else:
            self.refine_calls += 1
        try:
            if self.oracle is not None:
                return self.oracle(kind, self.node_id, peers, options)
            if kind == "score":
                return 1 / (
                    1 + self.tree.distance(self.x_i, next(iter(peers.values()))[0])
                )
            if kind == "sac":
                return max(
                    self.tree.vertices,
                    key=lambda v: sum(s for x, _, s in peers.values() if x == v),
                )
            return (
                plurality(self.tree, [x[0] for x in peers.values()])
                if peers
                else self.x_i
            )
        except (OSError, ValueError, RuntimeError, TimeoutError):
            return None

    def _finalize_phase1(self):
        if self._phase1_done:
            return
        self._phase1_done = True
        t, me, c, x = self.tree, self.node_id, self.case, self.x_i
        m = c.variant
        peers = {i: (v, e) for i, v, e in sorted(self._phase1_items.values())}
        if m == "majority":
            y = plurality(t, self.phase1_multiset.values())
        elif m in ("krum", "tm"):
            y = vector_pick(t, peers, c.f, m)
        elif m in ("mad", "mad_phase2", "sac", "rb_llm"):
            peers[me] = (x, self.evidence)
            if m == "sac":
                scores = {}
                for j, p in peers.items():
                    s = self._ask("score", {j: p}, ())
                    if type(s) not in (float, int) or not 0 <= s <= 1:
                        self.errors += 1
                        s = 0
                    scores[j] = s
                peers = sac_filter(peers, scores, me, c.f)
            y = self._ask("sac" if m == "sac" else "mad", peers, t.vertices)
            if not valid_vertex(t, y):
                self.errors += 1
                y = x
        else:
            safe, anchored = region(t, self.phase1_multiset, c.f, x)
            self.safe_area_phase1 = safe
            a = self.area = safe if m == "safe" else anchored
            self.triggered = (
                len(a) > 1 and min(map(t.depth, a)) < c.tau
            ) or m == "no_trigger"
            y = x
            if self.triggered:
                if m == "center":
                    y = t.shallow_center(a)
                elif m == "medoid":
                    y = min(
                        (v for v in t.vertices if v in a),
                        key=lambda v: sum(
                            t.distance(v, z) for z in self.phase1_multiset.values()
                        ),
                    )
                else:
                    # Evidence corroboration uses S only. The extra path is not a certificate of peer support.
                    self.e_safe = filter_safe_evidence(
                        t, safe, self._phase1_items.values(), f=c.f
                    )
                    filtered = {
                        p.sender_id: (p.vertex, p.evidence) for p in self.e_safe
                    }
                    if m == "no_evidence":
                        filtered = {}
                    self.x_hat = self._ask(
                        "refine", filtered, tuple(v for v in t.vertices if v in a)
                    )
                    if valid_vertex(t, self.x_hat):
                        y = (
                            self.x_hat
                            if m == "no_projection"
                            else t.project(self.x_hat, a)
                        )
                    else:
                        self.errors += 1
                        y = x
        self.x_prime = y
        if m in ("majority", "mad", "sac", "krum", "tm"):
            self.decision = y
            self.decided = True
        else:
            self._enter_phase2(y)

    def _enter_phase2(self, y):
        self.history = [y]
        super()._enter_phase2(y)

    def _try_progress_phase2(self):
        super()._try_progress_phase2()
        while len(self.history) <= self.rounds_completed:
            self.history.append(
                self.tree.shallow_center(self.round_safe_areas[len(self.history)])
            )
