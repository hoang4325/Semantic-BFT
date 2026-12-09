"""Real dataset loaders and observation builders for DBpedia 3-level and RCAEval RE2."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import threading
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from .tree_ops import RootedTree, depth, is_strict_tree, lca

if TYPE_CHECKING:
    from .llm_client import LLMClient

_STOPWORDS = frozenset(
    {
        "The",
        "A",
        "An",
        "In",
        "On",
        "At",
        "By",
        "For",
        "Of",
        "To",
        "From",
        "With",
        "As",
        "It",
        "He",
        "She",
        "They",
        "This",
        "That",
        "These",
        "Those",
        "His",
        "Her",
        "Their",
        "Its",
        "And",
        "But",
        "Or",
        "During",
        "After",
        "Before",
        "Since",
        "While",
        "When",
        "Where",
        "Born",
        "Located",
        "Founded",
        "Established",
        "Built",
        "Written",
        "Directed",
        "Released",
        "Published",
        "Known",
        "Also",
        "First",
        "Second",
        "New",
        "United",
        "States",
        "National",
        "International",
        "World",
        "University",
        "City",
        "County",
        "State",
        "Province",
        "District",
        "Region",
        "River",
        "Lake",
        "Mount",
        "Dam",
        "Church",
        "School",
        "College",
        "Company",
        "Corporation",
        "Group",
        "Band",
        "Club",
        "Team",
        "League",
        "Race",
        "Festival",
        "Award",
        "Film",
        "Album",
        "Song",
        "Book",
        "Novel",
        "Series",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    }
)

_HEX_UUID_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bSt)(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bJr)(?<!\bSr)(?<!\bNo)(?<!\bvs)"
    r"(?<!\bMrs)(?<!\bRev)(?<!\bGen)(?<!\bCol)(?<!\bProf)(?<!\betc)(?<!\b[A-Z])"
    r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\"'])"
)
_CLAUSE_SPLIT_RE = re.compile(r"(?:;\s+|,\s+(?:and|but|which|while|where|who)\s+|\s+[—–-]\s+)")
_OPENING_ENTITY_RE = re.compile(
    r"^\s*(?:The\s+)?([A-Z0-9][^\(\n]{1,90}?)"
    r"(?=\s*\(|\s+(?:is|was|are|were|has\s+been|had\s+been|refers\s+to|consists\s+of|stands\s+for)\b|,)"
)
_REPEATED_PROPER_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9'\-]{1,}(?:\s+[A-Z][a-zA-Z0-9'\-]{1,}){1,3})\b"
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ERROR_LOG_RE = re.compile(r"(error|err|fail|exception|timeout|refused|reset|warn|panic|fatal)", re.I)


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    """Single real benchmark instance paired with its semantic RootedTree."""

    sample_id: str
    dataset: str
    schema_name: str
    tree: RootedTree
    tree_schema_text: str
    ground_truth: str
    full_observation: str
    metadata: dict[str, Any]


def load_excluded_sample_ids(paths: Iterable[str | Path]) -> set[str]:
    """Extract unique ``sample_id`` strings from Pilot/previous JSONL files or directories.

    Guarantees 100% holdout separation between Pilot prompt/hyperparameter tuning samples
    and the official Full Benchmark evaluation corpus.
    """
    excluded: set[str] = set()
    candidate_files = (
        "pilot_summary.jsonl",
        "pilot_init_cache.jsonl",
        "full_summary.jsonl",
        "init_cache.jsonl",
    )
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(
                f"Specified --exclude-ids-from path does not exist: '{p.resolve()}'."
            )
        files: list[Path] = []
        if p.is_file():
            files.append(p)
        else:
            for fname in candidate_files:
                f_cand = p / fname
                if f_cand.is_file():
                    files.append(f_cand)
        for fp in files:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    sid = rec.get("sample_id")
                    if sid is not None and str(sid).strip():
                        excluded.add(str(sid).strip())
    return excluded


def check_external_label_tree(
    edges: Iterable[tuple[Any, Any]],
    root: Any | None = None,
) -> bool:
    """Validate an external hierarchical label graph as a strict rooted tree via ``is_strict_tree``."""
    edge_list = list(edges)
    if not edge_list:
        return False

    vertices_set: set[Any] = set()
    in_degree: dict[Any, int] = {}
    for u, v in edge_list:
        vertices_set.add(u)
        vertices_set.add(v)
        in_degree.setdefault(u, 0)
        in_degree[v] = in_degree.get(v, 0) + 1

    if root is None:
        roots = [v for v in vertices_set if in_degree.get(v, 0) == 0]
        if len(roots) != 1:
            return False
        root = roots[0]

    return is_strict_tree(sorted(vertices_set, key=str), edge_list, root=root)


def format_tree_schema(tree: RootedTree) -> str:
    """Format a RootedTree into a compact grouped schema (~900 tokens for DBpedia)."""
    leaves = [
        v for v in tree.vertices if v != tree.root and not tree.children[v]
    ]
    l1_ancestors = sorted((str(v) for v in tree.children[tree.root]), key=str)

    by_parent: dict[str, list[str]] = {}
    for leaf in sorted(leaves, key=str):
        parent = str(tree.parent[leaf])
        leaf_str = str(leaf)
        short_leaf = leaf_str.rsplit("/", 1)[-1] if "/" in leaf_str else leaf_str
        by_parent.setdefault(parent, []).append(short_leaf)

    lines = [
        f"Root: {tree.root} | Vertices: {tree.num_vertices} | Height: {tree.height}",
        "vertex_id format: 'ParentPath/leaf' (or ancestor path 'l1' / 'ParentPath', or 'ROOT' if uncertain).",
        "Level-1: " + ", ".join(l1_ancestors),
        "Leaves by ParentPath:",
    ]
    for parent in sorted(by_parent.keys()):
        children_str = ", ".join(by_parent[parent])
        lines.append(f"{parent}: {children_str}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# DBpedia 3-level dataset
# ---------------------------------------------------------------------------


def _expand_class_label_phrases(class_labels: Sequence[str]) -> list[str]:
    """Convert camelCase class labels (l2, l3) into lowercase phrases with simple s/es plurals."""
    phrases: set[str] = set()
    for raw_lbl in class_labels:
        lbl = str(raw_lbl).strip()
        if not lbl:
            continue
        spaced = _CAMEL_BOUNDARY_RE.sub(" ", lbl)
        spaced = re.sub(r"[_\-/]+", " ", spaced)
        spaced = re.sub(r"\s+", " ", spaced).strip().lower()
        if not spaced:
            continue
        phrases.add(spaced)
        compact = lbl.lower()
        if compact != spaced and len(compact) >= 4:
            phrases.add(compact)
        if spaced.endswith(("s", "x", "z", "ch", "sh")):
            phrases.add(spaced + "es")
        elif len(spaced) >= 3 and spaced.endswith("y") and spaced[-2] not in "aeiou ":
            phrases.add(spaced[:-1] + "ies")
            phrases.add(spaced + "s")
        else:
            phrases.add(spaced + "s")
            phrases.add(spaced + "es")
    return sorted(phrases, key=len, reverse=True)


def mask_dbpedia_entities(
    text: str,
    class_labels: Sequence[str] | None = None,
    drop_opening_sentence: bool = True,
) -> tuple[str, list[str]]:
    """Mask subject entities with ``[ENTITY]``, class labels with ``[CLASS_MASK]``, and drop opening sentence.

    - Entity candidates are extracted from the full text (including sentence 0) BEFORE dropping
      sentence 0 so subject surnames/names in later sentences are still masked.
    - Sentence 0 (definitional lead sentence) is dropped when ``drop_opening_sentence=True`` and
      at least 4 sentences remain after removal (i.e. >= 5 sentences total).
    - Optional ``class_labels`` (typically ``l2`` and ``l3``) are camelCase-split and masked
      case-insensitively (including simple ``s``/``es`` plurals) with ``[CLASS_MASK]``.
    """
    raw = str(text).strip()
    if not raw:
        return raw, []

    candidates: set[str] = set()
    m = _OPENING_ENTITY_RE.match(raw)
    if m:
        phrase = m.group(1).strip(" \"'.,;:")
        if phrase and phrase not in _STOPWORDS:
            candidates.add(phrase)
            # Strip trailing parenthetical or commas and add non-stopword capitalized parts.
            for tok in re.split(r"[\s\-]+", phrase):
                clean_tok = tok.strip("\"'.,;:()")
                if (
                    len(clean_tok) >= 3
                    and clean_tok[0].isupper()
                    and clean_tok not in _STOPWORDS
                ):
                    candidates.add(clean_tok)

    phrase_counts = Counter(_REPEATED_PROPER_PHRASE_RE.findall(raw))
    for phrase, cnt in phrase_counts.items():
        if cnt >= 2 and phrase not in _STOPWORDS:
            candidates.add(phrase)

    working = raw
    if drop_opening_sentence:
        units = split_into_units(raw)
        if len(units) >= 5:
            working = " ".join(units[1:])

    sorted_cands = sorted(candidates, key=len, reverse=True)
    masked = working
    if sorted_cands:
        pattern = re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + "|".join(re.escape(c) for c in sorted_cands)
            + r")(?![A-Za-z0-9_])"
        )
        masked = pattern.sub("[ENTITY]", masked)
        masked = re.sub(r"(?:\[ENTITY\]\s*){2,}", "[ENTITY] ", masked)

    if class_labels:
        cls_phrases = _expand_class_label_phrases(class_labels)
        if cls_phrases:
            cls_pattern = re.compile(
                r"(?<![A-Za-z0-9_])(?:"
                + "|".join(re.escape(p) for p in cls_phrases)
                + r")(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
            masked = cls_pattern.sub("[CLASS_MASK]", masked)
            masked = re.sub(r"(?:\[CLASS_MASK\]\s*){2,}", "[CLASS_MASK] ", masked)

    masked = re.sub(r"\s{2,}", " ", masked).strip()
    return masked, sorted_cands


def split_into_units(text: str) -> list[str]:
    """Split text into sentence (or clause fallback) semantic units."""
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return []

    units = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    if len(units) < 3:
        refined: list[str] = []
        for s in units:
            parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(s) if p.strip()]
            refined.extend(parts if len(parts) > 1 else [s])
        units = refined

    if len(units) == 1:
        words = units[0].split()
        if len(words) >= 6:
            mid = len(words) // 2
            units = [" ".join(words[:mid]), " ".join(words[mid:])]

    return units


def build_partial_observations(
    masked_text: str,
    honest_ids: Sequence[int],
    seed: int,
    min_frac: float = 0.25,
    max_frac: float = 0.35,
) -> dict[int, str]:
    """Distribute masked text units into low-overlap shards (~25-35% each, 100% union coverage).

    Assigns remaining sentences across honest nodes via a disjoint round-robin partition first,
    then supplements overlap ONLY for nodes that fall below ``min_frac`` (preferring the
    least-used sentences first to minimize overlap).
    """
    if not honest_ids:
        raise ValueError("honest_ids must not be empty.")
    units = split_into_units(masked_text)
    if not units:
        return {nid: masked_text for nid in honest_ids}

    m = len(units)
    k_nodes = len(honest_ids)
    rng = random.Random(seed)

    # Step 1: Disjoint round-robin partition across honest nodes (100% union coverage, zero overlap).
    assigned: dict[int, set[int]] = {nid: set() for nid in honest_ids}
    usage_count: Counter[int] = Counter()
    shuffled_units = list(range(m))
    rng.shuffle(shuffled_units)
    for idx, u_idx in enumerate(shuffled_units):
        nid = honest_ids[idx % k_nodes]
        assigned[nid].add(u_idx)
        usage_count[u_idx] += 1

    # Step 2: Only supplement overlapping sentences when a node is short (< low_cnt).
    low_cnt = max(1, math.ceil(min_frac * m))
    high_cnt = max(low_cnt, math.floor(max_frac * m))
    if m >= 2:
        low_cnt = min(low_cnt, m - 1)
        high_cnt = min(high_cnt, m - 1)
    target_floor = min(low_cnt, high_cnt)

    for nid in honest_ids:
        cur = assigned[nid]
        if len(cur) < target_floor:
            needed = target_floor - len(cur)
            remaining = [u for u in range(m) if u not in cur]
            rng.shuffle(remaining)
            remaining.sort(key=lambda u: usage_count[u])
            for u_idx in remaining[:needed]:
                cur.add(u_idx)
                usage_count[u_idx] += 1

    return {
        nid: " ".join(units[u_idx] for u_idx in sorted(assigned[nid]))
        for nid in honest_ids
    }


def load_dbpedia_samples(
    csv_path: str | Path = "data/dbpedia/DBPEDIA_test.csv",
    limit: int = 50,
    seed: int = 42,
    exclude_sample_ids: Iterable[str] | None = None,
) -> tuple[RootedTree, list[BenchmarkSample]]:
    """Load real DBpedia 3-level samples and build the strict hierarchy tree.

    Any ``dbpedia_<row_idx>`` present in ``exclude_sample_ids`` is strictly skipped
    during stratified selection so Pilot holdout samples never leak into evaluation.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Real DBpedia dataset file not found at '{path.resolve()}'. "
            "Synthetic/mock datasets are forbidden; ensure data/dbpedia/DBPEDIA_test.csv exists."
        )

    df = pd.read_csv(path)
    required_cols = {"text", "l1", "l2", "l3"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"DBpedia CSV '{path.resolve()}' missing required columns {sorted(required_cols)}; "
            f"found {list(df.columns)}."
        )

    df = df.dropna(subset=["text", "l1", "l2", "l3"])
    if df.empty:
        raise ValueError(f"DBpedia CSV '{path.resolve()}' contains 0 valid rows.")

    # Build strict 3-level RootedTree from the unique triples only (fast).
    vertices_set: set[str] = {"ROOT"}
    edges_set: set[tuple[str, str]] = set()
    for l1_raw, l2_raw, l3_raw in df[["l1", "l2", "l3"]].drop_duplicates().itertuples(index=False):
        n1 = str(l1_raw).strip()
        l2_s = str(l2_raw).strip()
        l3_s = str(l3_raw).strip()
        n2 = f"{n1}/{l2_s}"
        n3 = f"{n1}/{l2_s}/{l3_s}"
        vertices_set.update((n1, n2, n3))
        edges_set.add(("ROOT", n1))
        edges_set.add((n1, n2))
        edges_set.add((n2, n3))

    vertices_sorted = ["ROOT"] + sorted(v for v in vertices_set if v != "ROOT")
    edges_sorted = sorted(edges_set)
    if not is_strict_tree(vertices_sorted, edges_sorted, root="ROOT"):
        raise ValueError(f"Constructed DBpedia hierarchy from '{path}' is not a strict tree.")
    tree = RootedTree(vertices_sorted, edges_sorted, root="ROOT")
    schema_text = format_tree_schema(tree)

    if limit <= 0:
        return tree, []

    # Lazy, prefix-preserving stratified sampling:
    # - Group row positions by (l1, l3) in C via pandas groupby.indices.
    # - Evaluate split_into_units() lazily ONLY on candidate rows visited until `limit` is met.
    # - Independent per-branch RNG + limit-independent branch cycle ensures
    #   samples(limit=5, seed=S) is always the exact prefix of samples(limit=50, seed=S).
    grp_indices = df.groupby(["l1", "l3"], sort=True).indices
    present_l1 = sorted({str(k[0]) for k in grp_indices})
    priority_l1 = [x for x in ("Agent", "Place", "Work") if x in present_l1]
    other_l1 = [x for x in present_l1 if x not in priority_l1]
    all_branches = priority_l1 + other_l1

    def _make_branch_generator(l1_name: str, b_idx: int) -> Iterator[int]:
        b_rng = random.Random(seed * 1009 + b_idx)
        leaf_keys = sorted(k for k in grp_indices if str(k[0]) == l1_name)
        b_rng.shuffle(leaf_keys)
        shuffled_arrays: dict[tuple[Any, Any], list[int]] = {}
        active = list(leaf_keys)
        pos = 0
        while active:
            next_active: list[tuple[Any, Any]] = []
            for lk in active:
                arr = shuffled_arrays.get(lk)
                if arr is None:
                    arr = grp_indices[lk].tolist()
                    b_rng.shuffle(arr)
                    shuffled_arrays[lk] = arr
                if pos < len(arr):
                    yield int(arr[pos])
                    if pos + 1 < len(arr):
                        next_active.append(lk)
            active = next_active
            pos += 1

    branch_gens: dict[str, Iterator[int]] = {
        b: _make_branch_generator(b, b_idx) for b_idx, b in enumerate(all_branches)
    }
    exhausted: set[str] = set()
    short_fallback: dict[str, deque[int]] = {b: deque() for b in all_branches}

    def _branch_cycle() -> Iterator[str]:
        idx = 0
        while True:
            if priority_l1 and other_l1:
                for p in priority_l1:
                    yield p
                yield other_l1[idx % len(other_l1)]
                idx += 1
            elif priority_l1:
                for p in priority_l1:
                    yield p
            else:
                for o in other_l1:
                    yield o

    exclude_set = set(exclude_sample_ids) if exclude_sample_ids else set()
    target_limit = min(limit, max(0, len(df) - len(exclude_set)))
    selected_positions: list[int] = []
    text_col = df["text"]
    l1_col = df["l1"]
    l2_col = df["l2"]
    l3_col = df["l3"]
    cycle_iter = _branch_cycle()

    # Pass 1: lazily find multi-sentence (>= 5 units so >= 4 remain after dropping sentence 0)
    # samples following the stratified cycle while skipping excluded Pilot IDs.
    while len(selected_positions) < target_limit and len(exhausted) < len(all_branches):
        branch = next(cycle_iter)
        if branch in exhausted:
            continue
        gen = branch_gens[branch]
        found = False
        for iloc_pos in gen:
            if f"dbpedia_{int(df.index[iloc_pos])}" in exclude_set:
                continue
            raw_text = str(text_col.iat[iloc_pos]).strip()
            if not raw_text:
                continue
            if len(split_into_units(raw_text)) >= 5:
                selected_positions.append(iloc_pos)
                found = True
                break
            short_fallback[branch].append(iloc_pos)
        if not found:
            exhausted.add(branch)

    # Pass 2: if multi-unit texts ran out on small subsets, top up from short_fallback cleanly.
    if len(selected_positions) < target_limit:
        empty_fb: set[str] = set()
        while len(selected_positions) < target_limit and len(empty_fb) < len(all_branches):
            branch = next(cycle_iter)
            fb = short_fallback[branch]
            if fb:
                selected_positions.append(fb.popleft())
            else:
                empty_fb.add(branch)

    samples: list[BenchmarkSample] = []
    for iloc_pos in selected_positions:
        ridx = int(df.index[iloc_pos])
        raw_text = str(text_col.iat[iloc_pos]).strip()
        l1_s = str(l1_col.iat[iloc_pos]).strip()
        l2_s = str(l2_col.iat[iloc_pos]).strip()
        l3_s = str(l3_col.iat[iloc_pos]).strip()
        raw_units = split_into_units(raw_text)
        masked_text, masked_terms = mask_dbpedia_entities(
            raw_text,
            class_labels=(l2_s, l3_s),
            drop_opening_sentence=True,
        )
        gt = f"{l1_s}/{l2_s}/{l3_s}"
        samples.append(
            BenchmarkSample(
                sample_id=f"dbpedia_{ridx}",
                dataset="dbpedia",
                schema_name="dbpedia_3level",
                tree=tree,
                tree_schema_text=schema_text,
                ground_truth=gt,
                full_observation=raw_text,
                metadata={
                    "row_idx": ridx,
                    "l1": l1_s,
                    "l2": l2_s,
                    "l3": l3_s,
                    "masked_text": masked_text,
                    "masked_entities": masked_terms,
                    "opening_sentence_dropped": len(raw_units) >= 5,
                    "raw_unit_count": len(raw_units),
                    "unit_count": len(split_into_units(masked_text)),
                },
            )
        )

    return tree, samples


def run_dbpedia_masking_check(
    samples: Sequence[BenchmarkSample],
    llm_client: LLMClient,
    num_samples: int = 10,
    seed: int = 42,
    concurrency: int = 1,
) -> dict[str, Any]:
    """Compare single-agent LLM_Init accuracy on full text vs 1 masked 35-50% fragment."""
    subset = list(samples[:num_samples])
    if not subset:
        raise ValueError("No DBpedia samples provided for masking sanity check.")

    n = len(subset)
    print_lock = threading.Lock()

    def _eval_one(idx_sample: tuple[int, BenchmarkSample]) -> dict[str, Any]:
        idx, sample = idx_sample
        tree = sample.tree
        gt = sample.ground_truth
        gt_depth = max(1, depth(tree, gt))

        res_full = llm_client.llm_init(
            local_obs=sample.full_observation,
            tree_schema=sample.tree_schema_text,
            tree=tree,
            log_context={
                "sample_id": sample.sample_id,
                "dataset": "dbpedia",
                "schema_name": sample.schema_name,
                "config_id": "sanity_check",
                "attack": "none",
                "variant": "single_full",
                "seed": seed,
                "node_id": 0,
            },
        )
        masked_text = str(sample.metadata["masked_text"])
        parts = build_partial_observations(masked_text, [0, 1, 2, 3], seed=seed + idx)
        res_part = llm_client.llm_init(
            local_obs=parts[0],
            tree_schema=sample.tree_schema_text,
            tree=tree,
            log_context={
                "sample_id": sample.sample_id,
                "dataset": "dbpedia",
                "schema_name": sample.schema_name,
                "config_id": "sanity_check",
                "attack": "none",
                "variant": "single_masked_partial",
                "seed": seed,
                "node_id": 0,
            },
        )
        with print_lock:
            print(
                f"  [sanity {idx + 1}/{n}] {sample.sample_id} | full={res_full.vertex_id} | "
                f"partial_masked={res_part.vertex_id} | gt={gt}",
                flush=True,
            )
        return {
            "full_leaf": int(res_full.vertex_id == gt),
            "part_leaf": int(res_part.vertex_id == gt),
            "full_l1": int(res_full.vertex_id.split("/")[0] == gt.split("/")[0]),
            "part_l1": int(res_part.vertex_id.split("/")[0] == gt.split("/")[0]),
            "full_cpd": depth(tree, lca(tree, res_full.vertex_id, gt)) / gt_depth,
            "part_cpd": depth(tree, lca(tree, res_part.vertex_id, gt)) / gt_depth,
            "full_err": int(res_full.parse_error),
            "part_err": int(res_part.parse_error),
        }

    indexed = list(enumerate(subset))
    if concurrency > 1 and n > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, n)) as pool:
            rows = list(pool.map(_eval_one, indexed))
    else:
        rows = [_eval_one(item) for item in indexed]

    return {
        "n_samples": n,
        "full_leaf_acc": round(sum(r["full_leaf"] for r in rows) / n, 4),
        "partial_masked_leaf_acc": round(sum(r["part_leaf"] for r in rows) / n, 4),
        "full_l1_acc": round(sum(r["full_l1"] for r in rows) / n, 4),
        "partial_masked_l1_acc": round(sum(r["part_l1"] for r in rows) / n, 4),
        "full_cpd": round(sum(r["full_cpd"] for r in rows) / n, 4),
        "partial_masked_cpd": round(sum(r["part_cpd"] for r in rows) / n, 4),
        "full_parse_errors": sum(r["full_err"] for r in rows),
        "partial_masked_parse_errors": sum(r["part_err"] for r in rows),
    }


# ---------------------------------------------------------------------------
# RCAEval RE2 dataset
# ---------------------------------------------------------------------------


def discover_rcaeval_cases(root_dir: str | Path = "data/rcaeval_re2") -> list[dict[str, Any]]:
    """Discover real multi-source RCAEval RE2 failure case directories under ``root_dir``."""
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Real RCAEval RE2 directory not found at '{root.resolve()}'. "
            "Synthetic/mock datasets are forbidden; ensure data/rcaeval_re2/ contains RE2-OB or RE2-TT."
        )

    cases: list[dict[str, Any]] = []
    for inject_file in sorted(root.rglob("inject_time.txt")):
        case_dir = inject_file.parent
        metrics_file = case_dir / "metrics.csv"
        if not metrics_file.is_file():
            metrics_file = case_dir / "simple_metrics.csv"
        logs_file = case_dir / "logs.csv"
        traces_file = case_dir / "traces.csv"
        if not (metrics_file.is_file() and logs_file.is_file() and traces_file.is_file()):
            continue

        run_id = case_dir.name
        sf_name = case_dir.parent.name
        if "_" not in sf_name:
            continue
        service, fault_type = sf_name.rsplit("_", 1)
        suite = case_dir.parent.parent.name
        cases.append(
            {
                "case_id": f"{suite}_{sf_name}_{run_id}",
                "suite": suite,
                "service": service,
                "fault_type": fault_type,
                "run_id": run_id,
                "case_dir": case_dir,
                "metrics_file": metrics_file,
                "logs_file": logs_file,
                "traces_file": traces_file,
                "inject_file": inject_file,
            }
        )

    if not cases:
        raise FileNotFoundError(
            f"No valid RCAEval RE2 failure cases found under '{root.resolve()}' "
            "(expected <service>_<fault>/<run_id> with metrics/simple_metrics, logs, traces, inject_time.txt)."
        )
    return cases


def build_rcaeval_trees(
    services: Iterable[str],
    fault_types: Iterable[str],
) -> dict[str, RootedTree]:
    """Build parallel normalized RCAEval label trees T_A (Fault->Service) and T_B (Service->Fault)."""
    svcs = sorted(set(services))
    faults = sorted(set(fault_types))
    if not svcs or not faults:
        raise ValueError("Both services and fault_types must be non-empty.")

    # T_A: ROOT -> Fault_Type -> Fault_Type/Service
    v_a = ["ROOT"] + faults + [f"{ft}/{svc}" for ft in faults for svc in svcs]
    e_a = [("ROOT", ft) for ft in faults] + [(ft, f"{ft}/{svc}") for ft in faults for svc in svcs]
    if not is_strict_tree(v_a, e_a, root="ROOT"):
        raise ValueError("RCAEval T_A graph failed is_strict_tree validation.")
    tree_a = RootedTree(v_a, e_a, root="ROOT")

    # T_B: ROOT -> Service -> Service/Fault_Type
    v_b = ["ROOT"] + svcs + [f"{svc}/{ft}" for svc in svcs for ft in faults]
    e_b = [("ROOT", svc) for svc in svcs] + [(svc, f"{svc}/{ft}") for svc in svcs for ft in faults]
    if not is_strict_tree(v_b, e_b, root="ROOT"):
        raise ValueError("RCAEval T_B graph failed is_strict_tree validation.")
    tree_b = RootedTree(v_b, e_b, root="ROOT")

    return {"T_A": tree_a, "T_B": tree_b}


def _classify_metric_group(col: str) -> str | None:
    low = col.lower()
    if "cpu" in low:
        return "cpu"
    if "mem" in low:
        return "mem"
    if "disk" in low:
        return "diskio"
    if "socket" in low:
        return "socket"
    if "latency" in low:
        return "latency"
    if "error" in low:
        return "error"
    return None


def _summarize_metrics_source(metrics_file: Path, inject_time: float) -> str:
    df = pd.read_csv(metrics_file)
    if "time" not in df.columns:
        raise ValueError(f"Metrics file '{metrics_file}' missing 'time' column.")

    t_vals = pd.to_numeric(df["time"], errors="coerce")
    if t_vals.max() > 1e11:
        t_vals = t_vals / 1000.0
    pre_mask = t_vals < inject_time
    post_mask = t_vals >= inject_time
    if not pre_mask.any() or not post_mask.any():
        mid = len(df) // 2
        pre_mask = pd.Series([True] * mid + [False] * (len(df) - mid), index=df.index)
        post_mask = ~pre_mask

    group_order = ("cpu", "mem", "diskio", "socket", "latency", "error")
    group_caps = {"cpu": 3, "mem": 3, "diskio": 2, "socket": 2, "latency": 3, "error": 2}
    grouped: dict[str, list[tuple[float, str, float, float, float]]] = {g: [] for g in group_order}
    all_ranked: list[tuple[float, str, float, float, float]] = []

    for col in df.columns:
        if col == "time":
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        pre = series[pre_mask].dropna()
        post = series[post_mask].dropna()
        if pre.empty or post.empty:
            continue
        pre_mean = float(pre.mean())
        pre_std = float(pre.std(ddof=0))
        post_mean = float(post.mean())
        post_max = float(post.max())
        denom = max(pre_std, 0.05 * abs(pre_mean), 1e-3)
        z = (post_mean - pre_mean) / denom
        spike_z = (post_max - pre_mean) / denom
        score = max(abs(z), 0.5 * abs(spike_z))
        entry = (score, col, pre_mean, post_mean, post_max)
        all_ranked.append(entry)
        grp = _classify_metric_group(col)
        if grp is not None and score >= 1.5:
            grouped[grp].append(entry)

    lines = ["Source: METRICS ONLY (pre-vs-post injection anomalies by resource group):"]
    any_emitted = False
    for grp in group_order:
        items = grouped[grp]
        if not items:
            continue
        items.sort(key=lambda x: x[0], reverse=True)
        lines.append(f"[{grp.upper()}]")
        for score, col, pre_m, post_m, post_mx in items[: group_caps[grp]]:
            lines.append(
                f"- {col}: z={score:.2f}, {pre_m:.4g} -> {post_m:.4g} (max={post_mx:.4g})"
            )
            any_emitted = True

    if not any_emitted:
        all_ranked.sort(key=lambda x: x[0], reverse=True)
        for score, col, pre_m, post_m, post_mx in all_ranked[:5]:
            lines.append(
                f"- {col}: z={score:.2f}, {pre_m:.4g} -> {post_m:.4g} (max={post_mx:.4g})"
            )
    if len(lines) == 1:
        lines.append("- No anomalous numeric metrics detected.")
    return "\n".join(lines)


def _template_log_message(msg: str) -> str:
    s = _HEX_UUID_RE.sub("<ID>", str(msg))
    s = _NUM_RE.sub("<NUM>", s)
    return re.sub(r"\s+", " ", s).strip()[:140]


def _summarize_logs_source(logs_file: Path, inject_time: float) -> str:
    df = pd.read_csv(logs_file, usecols=lambda c: c in {"timestamp", "time", "container_name", "message"})
    ts_col = "timestamp" if "timestamp" in df.columns else "time"
    if ts_col not in df.columns or "container_name" not in df.columns or "message" not in df.columns:
        raise ValueError(f"Logs file '{logs_file}' missing required columns; got {list(df.columns)}.")

    t_vals = pd.to_numeric(df[ts_col], errors="coerce")
    if t_vals.max() > 1e11:
        t_vals = t_vals / 1000.0
    df = df.assign(_t=t_vals, _is_post=t_vals >= inject_time)
    df["_tmpl"] = df["message"].astype(str).map(_template_log_message)
    df["_is_err"] = df["message"].astype(str).map(lambda m: bool(_ERROR_LOG_RE.search(m)))

    grouped = (
        df.groupby(["container_name", "_tmpl", "_is_err", "_is_post"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    pre_col = grouped[False] if False in grouped.columns else pd.Series(0, index=grouped.index)
    post_col = grouped[True] if True in grouped.columns else pd.Series(0, index=grouped.index)

    ranked: list[tuple[float, str, str, int, int, bool]] = []
    for idx_key in grouped.index:
        svc, tmpl, is_err = idx_key
        pre_c = int(pre_col.loc[idx_key])
        post_c = int(post_col.loc[idx_key])
        delta = post_c - pre_c
        ratio = (post_c + 1.0) / (pre_c + 1.0)
        err_boost = 3.0 if is_err else 1.0
        score = err_boost * max(delta, 0) * math.log1p(ratio) + (50.0 if (is_err and post_c > 0) else 0.0)
        ranked.append((score, str(svc), str(tmpl), pre_c, post_c, bool(is_err)))

    ranked.sort(key=lambda x: x[0], reverse=True)
    lines = ["Source: LOGS ONLY (container log surges & error templates post-vs-pre injection):"]
    for score, svc, tmpl, pre_c, post_c, is_err in ranked[:10]:
        tag = "ERR" if is_err else "INFO"
        lines.append(f"- [{tag}] {svc}: pre={pre_c}, post={post_c}, delta={post_c - pre_c:+d} | \"{tmpl}\"")
    if len(lines) == 1:
        lines.append("- No anomalous log spikes detected.")
    return "\n".join(lines)


def _summarize_traces_source(traces_file: Path, inject_time: float) -> str:
    cols = ["serviceName", "operationName", "startTimeMillis", "duration", "statusCode"]
    df = pd.read_csv(traces_file, usecols=lambda c: c in set(cols))
    if not {"serviceName", "operationName", "startTimeMillis", "duration"}.issubset(df.columns):
        raise ValueError(f"Traces file '{traces_file}' missing required span columns.")

    t_sec = pd.to_numeric(df["startTimeMillis"], errors="coerce") / 1000.0
    dur = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0)
    if "statusCode" in df.columns:
        sc = pd.to_numeric(df["statusCode"], errors="coerce")
        is_err = sc.notna() & (sc != 0)
    else:
        is_err = pd.Series(False, index=df.index)

    work = pd.DataFrame(
        {
            "svc": df["serviceName"].astype(str),
            "op": df["operationName"].astype(str),
            "post": t_sec >= inject_time,
            "dur": dur,
            "err": is_err.astype(np.float64),
        }
    )

    ranked: list[tuple[float, str, str, float, float, float, float, int, int]] = []
    for (svc, op), grp in work.groupby(["svc", "op"], sort=False):
        pre_g = grp[~grp["post"]]
        post_g = grp[grp["post"]]
        if post_g.empty:
            continue
        pre_n = len(pre_g)
        post_n = len(post_g)
        pre_p95 = float(np.percentile(pre_g["dur"].to_numpy(), 95)) if pre_n > 0 else 0.0
        post_p95 = float(np.percentile(post_g["dur"].to_numpy(), 95))
        pre_err = float(pre_g["err"].mean()) if pre_n > 0 else 0.0
        post_err = float(post_g["err"].mean())
        lat_ratio = (post_p95 + 1.0) / (pre_p95 + 1.0)
        err_jump = max(0.0, post_err - pre_err)
        drop_ratio = (pre_n + 1.0) / (post_n + 1.0) if pre_n > post_n * 1.5 else 1.0
        score = math.log1p(lat_ratio) + 25.0 * err_jump + 0.5 * math.log1p(drop_ratio)
        ranked.append((score, str(svc), str(op), pre_p95, post_p95, pre_err, post_err, pre_n, post_n))

    ranked.sort(key=lambda x: x[0], reverse=True)
    lines = ["Source: TRACES ONLY (span latency p95 & error-rate surges post-vs-pre injection):"]
    for _sc, svc, op, pre_p95, post_p95, pre_err, post_err, pre_n, post_n in ranked[:10]:
        lines.append(
            f"- {svc} :: {op} | pre_n={pre_n}, post_n={post_n}, "
            f"p95_us={pre_p95:.0f}->{post_p95:.0f} ({(post_p95+1)/(pre_p95+1):.2f}x), "
            f"err={pre_err:.3f}->{post_err:.3f}"
        )
    if len(lines) == 1:
        lines.append("- No anomalous trace spans detected.")
    return "\n".join(lines)


def extract_rcaeval_source_observations(
    case_info: Mapping[str, Any],
    obs_cache: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """Extract isolated per-source (metrics, logs, traces) anomaly summaries for a failure case."""
    case_id = str(case_info["case_id"])
    if obs_cache is not None and case_id in obs_cache:
        cached = obs_cache[case_id]
        if {"metrics", "logs", "traces"}.issubset(cached.keys()):
            return dict(cached)

    inject_raw = Path(case_info["inject_file"]).read_text(encoding="utf-8").strip()
    inject_time = float(inject_raw)
    if inject_time > 1e11:
        inject_time /= 1000.0

    obs = {
        "metrics": _summarize_metrics_source(Path(case_info["metrics_file"]), inject_time),
        "logs": _summarize_logs_source(Path(case_info["logs_file"]), inject_time),
        "traces": _summarize_traces_source(Path(case_info["traces_file"]), inject_time),
    }
    if obs_cache is not None:
        obs_cache[case_id] = dict(obs)
    return obs


def assign_rcaeval_agent_observations(
    source_obs: Mapping[str, str],
    honest_ids: Sequence[int],
) -> dict[int, tuple[str, str]]:
    """Assign each honest agent exclusively to one telemetry modality (``metrics``, ``logs``, ``traces``).

    Deterministic cyclic round-robin rule ``sources[idx % 3]`` over ``("metrics", "logs", "traces")``:
    - ``|H| = 4`` (e.g., ``5:1``): counts = ``(metrics: 2, logs: 1, traces: 1)`` — 1/4 (25.0%) exact
      duplicate shard (``metrics`` duplicated once).
    - ``|H| = 6`` (e.g., ``7:1``, ``8:2``): counts = ``(metrics: 2, logs: 2, traces: 2)`` — balanced
      1/3 per modality, 3/6 (50.0%) exact duplicate shards (2 replicas per modality).
    - ``|H| = 8`` (e.g., ``10:2``): counts = ``(metrics: 3, logs: 3, traces: 2)`` — 5/8 (62.5%)
      duplicate shards across the 3 natural telemetry sources.
    """
    sources = ("metrics", "logs", "traces")
    assigned: dict[int, tuple[str, str]] = {}
    for idx, nid in enumerate(honest_ids):
        src = sources[idx % len(sources)]
        assigned[nid] = (src, source_obs[src])
    return assigned


def select_rcaeval_cases_stratified(
    all_cases: Sequence[dict[str, Any]],
    limit: int = 25,
    seed: int = 42,
    exclude_sample_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Select up to ``limit`` RCAEval cases via deterministic stratified ``(service, fault_type)`` round-robin."""
    exclude_set = set(exclude_sample_ids) if exclude_sample_ids else set()
    eligible_cases = [c for c in all_cases if str(c["case_id"]) not in exclude_set]
    if not eligible_cases:
        raise ValueError(
            f"0 eligible RCAEval cases remain after excluding {len(exclude_set)} sample_id(s)."
        )

    rng = random.Random(seed)
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in eligible_cases:
        by_pair.setdefault((c["service"], c["fault_type"]), []).append(c)
    for arr in by_pair.values():
        arr.sort(key=lambda x: str(x["run_id"]))
        rng.shuffle(arr)

    pair_keys = sorted(by_pair.keys())
    rng.shuffle(pair_keys)
    chosen_cases: list[dict[str, Any]] = []
    round_idx = 0
    cap = min(limit, len(eligible_cases))
    while len(chosen_cases) < cap and pair_keys:
        next_keys: list[tuple[str, str]] = []
        for pk in pair_keys:
            if len(chosen_cases) >= limit:
                break
            arr = by_pair[pk]
            if round_idx < len(arr):
                chosen_cases.append(arr[round_idx])
                if round_idx + 1 < len(arr):
                    next_keys.append(pk)
        pair_keys = next_keys
        round_idx += 1
    return chosen_cases


def load_rcaeval_samples(
    root_dir: str | Path = "data/rcaeval_re2",
    limit: int = 25,
    seed: int = 42,
    schemas: Sequence[str] = ("T_A", "T_B"),
    obs_cache_path: str | Path | None = None,
    exclude_sample_ids: Iterable[str] | None = None,
) -> dict[str, tuple[RootedTree, list[BenchmarkSample]]]:
    """Load real RCAEval RE2 samples stratified by ``(service, fault_type)`` across RE2-OB / RE2-TT.

    Sampling protocol:
    1. Discovers all complete multi-source cases (``metrics`` + ``logs`` + ``traces`` + ``inject_time``)
       under ``root_dir`` (~90 cases in RE2-OB; ~270 total when RE2-OB and RE2-TT are both extracted)
       and constructs the full normalized label trees ``T_A`` and ``T_B``.
    2. Filters out any ``case_id`` in ``exclude_sample_ids`` so Pilot holdout incidents never leak.
    3. Groups eligible incidents into ``(service, fault_type)`` strata, shuffles run order within
       each stratum and stratum order using ``seed``, and draws round-robin (1 case per stratum in
       pass 0, 2nd case per stratum in pass 1, ...) up to ``limit``.
    """
    all_cases = discover_rcaeval_cases(root_dir)
    services = sorted({c["service"] for c in all_cases})
    faults = sorted({c["fault_type"] for c in all_cases})
    trees = build_rcaeval_trees(services, faults)
    for sc in schemas:
        if sc not in trees:
            raise ValueError(f"Unknown RCAEval schema {sc!r}; expected one of {list(trees.keys())}.")

    chosen_cases = select_rcaeval_cases_stratified(
        all_cases=all_cases,
        limit=limit,
        seed=seed,
        exclude_sample_ids=exclude_sample_ids,
    )

    obs_cache: dict[str, dict[str, str]] = {}
    cache_file = Path(obs_cache_path) if obs_cache_path is not None else None
    if cache_file is not None and cache_file.is_file():
        obs_cache = json.loads(cache_file.read_text(encoding="utf-8"))

    # Extract per-source telemetry summaries once per chosen case.
    extracted: list[tuple[dict[str, Any], dict[str, str]]] = []
    for c in chosen_cases:
        src_obs = extract_rcaeval_source_observations(c, obs_cache=obs_cache)
        extracted.append((c, src_obs))

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(obs_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    schema_texts = {sc: format_tree_schema(trees[sc]) for sc in schemas}
    result: dict[str, tuple[RootedTree, list[BenchmarkSample]]] = {}

    for sc in schemas:
        tree = trees[sc]
        sc_text = schema_texts[sc]
        samples: list[BenchmarkSample] = []
        for c, src_obs in extracted:
            gt = f"{c['fault_type']}/{c['service']}" if sc == "T_A" else f"{c['service']}/{c['fault_type']}"
            full_obs = "\n\n".join(src_obs[s] for s in ("metrics", "logs", "traces"))
            samples.append(
                BenchmarkSample(
                    sample_id=str(c["case_id"]),
                    dataset="rcaeval",
                    schema_name=sc,
                    tree=tree,
                    tree_schema_text=sc_text,
                    ground_truth=gt,
                    full_observation=full_obs,
                    metadata={
                        "suite": c["suite"],
                        "service": c["service"],
                        "fault_type": c["fault_type"],
                        "run_id": c["run_id"],
                        "source_obs": src_obs,
                    },
                )
            )
        result[sc] = (tree, samples)

    return result
