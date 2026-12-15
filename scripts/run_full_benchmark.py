"""Full publication benchmark runner supporting suites, ablations, holdout exclusion, and 2-level caching.

Seed semantics (documented in CLI & startup logs):
- ``--sample-seed`` (defaults to ``seeds[0]``): fixes dataset stratified sampling so every seed in
  ``--seeds`` evaluates the exact same holdout benchmark instances (paired multi-seed design).
- Each ``seed`` in ``--seeds``: controls (a) DBpedia partial-observation shard permutation,
  (b) ``AsyncNetwork`` virtual-clock message delivery delays and ``adversarial_async`` asymmetric
  quorum slices, (c) ``filter_safe_evidence`` balanced tie-breaking RNG, and (d) Byzantine
  equivocation target shuffling.
- ``--no-init-cache``: bypasses reading LLM caches (``init_cache``, ``refine_cache``, ``bla_cache``,
  ``oracle_cache``) so each seed performs independent live LLM calls to measure inference variance.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Iterable, Mapping, Sequence
import zlib

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.atsa import ATSAConfig, SafeEvidence, WaitMode
from src.attacks import (
    CANONICAL_ATTACKS,
    AttackName,
    AttackPlan,
    build_attack_plan,
    normalize_attack_name,
    run_protocol_with_attack,
)
from src.baselines import (
    BaselineMetrics,
    compute_tree_accuracy_metrics,
    run_bla_weak_validity,
    run_centralized_oracle,
    run_centralized_zscore_heuristic,
    run_coordinate_wise_atsa,
    run_embedding_filter_krum_tm,
    run_mad_then_phase2,
    run_majority_vote,
    run_sync_mad,
)
from src.datasets import (
    BenchmarkSample,
    assign_rcaeval_agent_observations,
    build_partial_observations,
    load_dbpedia_samples,
    load_excluded_sample_ids,
    load_rcaeval_samples,
    split_into_units,
)
from src.llm_client import (
    LLMClient,
    LLMConfig,
    compute_prompt_template_hash,
    normalize_model_id,
)
from src.tree_ops import RootedTree, depth, distance, lca_set, shallow_center

SUITE_CHOICES = ("main", "pareto", "attacks", "slack", "luring_frontier", "all")
ALL_ATTACKS: tuple[str, ...] = CANONICAL_ATTACKS
PRIMARY_MAIN_ATTACKS: tuple[str, ...] = (
    "crash_silent",
    "silent_adversarial_slice",
    "static_whitebox_luring",
    "trigger_spam",
)
ATSA_FAMILY_VARIANTS = (
    "nowak_rybicki_pure",
    "atsa_unbalanced",
    "atsa_balanced",
    "atsa_no_peer_evidence",
    "atsa_no_projection",
)


def _variant_paradigm(variant_name: str) -> str:
    if variant_name in ("centralized_oracle", "centralized_zscore_heuristic", "zscore_heuristic"):
        return "centralized_reference"
    if variant_name == "atsa_unbalanced":
        return "distributed_atsa_primary"
    if variant_name in ("atsa_balanced", "atsa_no_peer_evidence", "atsa_no_projection"):
        return "distributed_atsa_ablation"
    return "distributed_baseline"


def _derive_schedule_seed(
    dataset: str,
    schema_name: str,
    sample_id: str,
    config_id: str,
    seed: int,
) -> int:
    """Derive one shared deterministic adversarial_async arrival schedule seed per instance."""
    raw = f"{dataset}|{schema_name}|{sample_id}|{config_id}|{seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def _compute_replicate_vote_agreement(
    local_obs_map: Mapping[int, str],
    honest_inputs: Mapping[int, str],
    honest_ids: Sequence[int],
) -> float | None:
    """Fraction of honest node pairs sharing identical local source observations that cast identical votes."""
    by_obs: dict[str, list[int]] = {}
    for nid in honest_ids:
        by_obs.setdefault(local_obs_map[nid], []).append(nid)
    total_pairs = 0
    agree_pairs = 0
    for grp in by_obs.values():
        k = len(grp)
        if k < 2:
            continue
        for i in range(k):
            for j in range(i + 1, k):
                total_pairs += 1
                if honest_inputs[grp[i]] == honest_inputs[grp[j]]:
                    agree_pairs += 1
    if total_pairs == 0:
        return None
    return round(agree_pairs / total_pairs, 6)


def _mean_dist_to_targets(
    tree: RootedTree,
    decisions: Iterable[Any],
    attack_targets: Sequence[str],
) -> float | None:
    """Mean tree distance from honest decisions to the nearest adversarial target vertex (None if untargeted)."""
    valid_targets = [t for t in attack_targets if t in tree]
    vals = list(decisions)
    if not valid_targets or not vals:
        return None
    total = sum(min(distance(tree, y_i, t) for t in valid_targets) for y_i in vals)
    return total / len(vals)


def _compute_structural_trigger(
    tree: RootedTree,
    honest_inputs: Mapping[int, str],
    honest_evidence: Mapping[int, str],
    attack_plan: AttackPlan,
    n: int,
    f: int,
    tau: int,
    wait_mode: WaitMode,
    schedule_seed: int,
    byz_ids: tuple[int, ...],
) -> bool:
    """Compute the canonical structural Phase-1 trigger label ONCE on the shared adversarial_async schedule."""
    dry_cfg = ATSAConfig(
        n=n,
        f=f,
        tau=tau,
        wait_mode=wait_mode,
        balanced_sampling=False,
        scheduler_mode="adversarial_async",
        seed=schedule_seed,
        use_phase1=True,
        enable_projection=True,
        byzantine_strategy="silent"
        if (attack_plan.phase2_silent or attack_plan.attack in ("none", "crash_silent"))
        else "equivocate_and_forge",
    )
    dry_refine = {
        nid: (lambda t_obj, H_i, _E, _rng: shallow_center(t_obj, H_i))
        for nid in honest_inputs
    }
    dry_sim = run_protocol_with_attack(
        tree=tree,
        honest_inputs=honest_inputs,
        honest_evidence=honest_evidence,
        config=dry_cfg,
        attack_plan=attack_plan,
        byzantine_ids=byz_ids,
        refine_fn_by_node=dry_refine,
    )
    return any(nd.triggered for nd in dry_sim.nodes.values())


@dataclass(frozen=True, slots=True)
class QuorumSpec:
    """Parsed ``n:f`` quorum specification."""

    n: int
    f: int

    @property
    def config_id(self) -> str:
        return f"n{self.n}_f{self.f}"


def parse_configs(raw: str) -> list[QuorumSpec]:
    specs: list[QuorumSpec] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        if ":" not in s:
            raise ValueError(f"Invalid config {s!r}; expected n:f (e.g., 5:1).")
        n_s, f_s = s.split(":", 1)
        n, f = int(n_s.strip()), int(f_s.strip())
        if f < 0 or n < 3 * f + 1:
            raise ValueError(f"Config n={n}, f={f} violates n >= 3f + 1.")
        specs.append(QuorumSpec(n=n, f=f))
    if not specs:
        raise ValueError("At least one valid n:f config is required.")
    return specs


def parse_attacks(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        canonical = normalize_attack_name(s)
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    if not out:
        raise ValueError("At least one valid attack must be specified.")
    return out


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def compute_evidence_hash(ordered_evidence: Sequence[SafeEvidence]) -> str:
    """Stable SHA-256 hash of deterministically ordered E_safe evidence items."""
    payload = [
        [str(ev.projected_vertex), str(ev.sender_id), str(ev.vertex), str(ev.evidence)]
        for ev in ordered_evidence
    ]
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def order_safe_evidence(E_safe: Sequence[SafeEvidence]) -> list[SafeEvidence]:
    """Deterministically sort SafeEvidence by projected_vertex then sender_id."""
    return sorted(
        E_safe,
        key=lambda ev: (
            str(ev.projected_vertex),
            (0, ev.sender_id) if isinstance(ev.sender_id, int) else (1, str(ev.sender_id)),
            str(ev.vertex),
            str(ev.evidence),
        ),
    )


def _make_refine_cache_key(
    dataset: str,
    schema_name: str,
    sample_id: str,
    n: int,
    f: int,
    attack: str,
    variant: str,
    max_per_branch: int | None,
    seed: int,
    model_tag: str,
    node_id: int,
    sorted_H_i: tuple[str, ...],
    evidence_hash: str,
    temperature: float = 0.3,
    prompt_hash: str = "",
) -> tuple[Any, ...]:
    return (
        dataset,
        schema_name,
        sample_id,
        n,
        f,
        attack,
        variant,
        max_per_branch,
        seed,
        model_tag,
        node_id,
        sorted_H_i,
        evidence_hash,
        round(float(temperature), 3),
        str(prompt_hash),
    )


# ---------------------------------------------------------------------------
# Heterogeneous multi-model loader
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ClientPool:
    """Maps node IDs to LLMClient instances (homogeneous or heterogeneous YAML)."""

    default_client: LLMClient
    node_clients: dict[int, LLMClient]
    model_tag: str

    def for_node(self, node_id: int) -> LLMClient:
        return self.node_clients.get(node_id, self.default_client)

    def map_for_nodes(self, node_ids: Sequence[int]) -> dict[int, LLMClient]:
        return {nid: self.for_node(nid) for nid in node_ids}


def _llm_config_from_dict(spec: Mapping[str, Any], base_cfg: LLMConfig) -> LLMConfig:
    api_key = str(spec.get("api_key") or "").strip()
    if not api_key and spec.get("api_key_env"):
        api_key = os.getenv(str(spec["api_key_env"]), "").strip()
    if not api_key:
        api_key = base_cfg.api_key

    raw_eff = spec.get("reasoning_effort", base_cfg.reasoning_effort)
    effort = str(raw_eff).strip() if raw_eff is not None and str(raw_eff).strip() else None
    return LLMConfig(
        base_url=str(spec.get("base_url") or base_cfg.base_url),
        api_key=api_key,
        model=str(spec.get("model") or base_cfg.model),
        timeout_sec=float(spec.get("timeout_sec", base_cfg.timeout_sec)),
        max_retries=int(spec.get("max_retries", base_cfg.max_retries)),
        request_delay_sec=float(spec.get("request_delay_sec", base_cfg.request_delay_sec)),
        max_tokens=int(spec.get("max_tokens", base_cfg.max_tokens)),
        temperature=float(spec.get("temperature", base_cfg.temperature)),
        reasoning_effort=effort,
    )


def _load_expected_canonical_models(path: str | Path | None) -> dict[str, str]:
    """Load verified ``model_id -> expected_canonical_model`` mappings from ``config/expected_models.json``."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    models_map = doc.get("models") if isinstance(doc, Mapping) else None
    if not isinstance(models_map, Mapping):
        return {}
    out: dict[str, str] = {}
    for mid, entry in models_map.items():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("verified_in_code") and entry.get("expected_canonical_model"):
            out[str(mid)] = str(entry["expected_canonical_model"])
    return out


def load_client_pool(
    log_path: Path,
    seed: int,
    env_file: str | Path | None = None,
    heterogeneous_config: str | Path | None = None,
    injected_client: LLMClient | None = None,
    fail_on_model_drift: bool = True,
    expected_models_path: str | Path | None = "config/expected_models.json",
) -> ClientPool:
    """Create a homogeneous or YAML-configured heterogeneous ClientPool."""
    if injected_client is not None:
        return ClientPool(
            default_client=injected_client,
            node_clients={},
            model_tag=injected_client.config.model,
        )

    expected_map = _load_expected_canonical_models(expected_models_path)
    base_cfg = LLMConfig.from_env(env_file=env_file)
    if heterogeneous_config is None:
        client = LLMClient(
            config=base_cfg,
            log_path=log_path,
            seed=seed,
            fail_on_model_drift=fail_on_model_drift,
            expected_canonical_model=expected_map.get(base_cfg.model),
        )
        return ClientPool(
            default_client=client,
            node_clients={},
            model_tag=base_cfg.model,
        )

    yaml_path = Path(heterogeneous_config)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Heterogeneous config YAML not found at '{yaml_path.resolve()}'.")

    raw_doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_doc, Mapping):
        raise ValueError(f"Invalid heterogeneous YAML format in '{yaml_path}'.")

    def_spec = raw_doc.get("default") or {}
    default_cfg = _llm_config_from_dict(def_spec, base_cfg)

    client_by_cfg: dict[LLMConfig, LLMClient] = {}

    def _get_or_create(cfg: LLMConfig) -> LLMClient:
        existing = client_by_cfg.get(cfg)
        if existing is None:
            existing = LLMClient(
                config=cfg,
                log_path=log_path,
                seed=seed,
                fail_on_model_drift=fail_on_model_drift,
                expected_canonical_model=expected_map.get(cfg.model),
            )
            client_by_cfg[cfg] = existing
        return existing

    default_client = _get_or_create(default_cfg)
    node_clients: dict[int, LLMClient] = {}
    nodes_section = raw_doc.get("nodes") or {}
    models_used: set[str] = {default_cfg.model}
    for raw_nid, node_spec in nodes_section.items():
        nid = int(raw_nid)
        ncfg = _llm_config_from_dict(node_spec or {}, default_cfg)
        node_clients[nid] = _get_or_create(ncfg)
        models_used.add(ncfg.model)

    profile_name = str(raw_doc.get("profile_name") or "").strip()
    if profile_name:
        model_tag = profile_name
    else:
        model_tag = "hetero:" + "+".join(sorted(models_used))

    return ClientPool(
        default_client=default_client,
        node_clients=node_clients,
        model_tag=model_tag,
    )


# ---------------------------------------------------------------------------
# Local observations (with optional real-data degradation for luring_frontier)
# ---------------------------------------------------------------------------


def build_local_observations(
    sample: BenchmarkSample,
    honest_ids: Sequence[int],
    seed: int,
    noise_level: float = 0.0,
) -> dict[int, str]:
    """Build local observations for the ``|H| = n - f`` honest nodes (identical across ``none`` & attacks)."""
    if sample.dataset == "dbpedia":
        masked = str(sample.metadata["masked_text"])
        obs_map = build_partial_observations(masked, honest_ids, seed=seed)
    elif sample.dataset == "rcaeval":
        src_obs = sample.metadata["source_obs"]
        assigned = assign_rcaeval_agent_observations(src_obs, honest_ids)
        obs_map = {nid: obs_text for nid, (_src_name, obs_text) in assigned.items()}
    else:
        raise ValueError(f"Unsupported dataset {sample.dataset!r}.")

    if noise_level <= 0.0:
        return obs_map

    rng = random.Random(seed * 97 + int(round(noise_level * 1000)))
    k_noisy = min(len(honest_ids), max(1, int(round(noise_level * len(honest_ids)))))
    noisy_nodes = set(rng.sample(list(honest_ids), k_noisy))
    degraded: dict[int, str] = {}
    for nid, txt in obs_map.items():
        if nid not in noisy_nodes:
            degraded[nid] = txt
            continue
        if sample.dataset == "dbpedia":
            units = split_into_units(txt)
            if len(units) >= 2:
                degraded[nid] = min(units, key=len)
            else:
                words = txt.split()
                degraded[nid] = " ".join(words[: max(6, len(words) // 3)])
        else:
            lines = [ln for ln in txt.splitlines() if ln.strip()]
            header = lines[:2]
            body = lines[2:]
            kept_body = body[max(1, len(body) // 2) :] if len(body) >= 2 else []
            if not kept_body:
                kept_body = ["No clear anomaly observed in degraded local telemetry window."]
            degraded[nid] = "\n".join(header + kept_body)
    return degraded


# ---------------------------------------------------------------------------
# Thread-safe multi-layer cache manager
# ---------------------------------------------------------------------------


class BenchmarkCacheStore:
    """Persistent thread-safe JSONL cache store (init, refine, attack, oracle, bla)."""

    def __init__(self, results_dir: Path, enabled: bool = True) -> None:
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled
        self.lock = threading.Lock()

        self.init_path = results_dir / "init_cache.jsonl"
        self.refine_path = results_dir / "refine_cache.jsonl"
        self.attack_path = results_dir / "attack_cache.jsonl"
        self.oracle_path = results_dir / "oracle_cache.jsonl"
        self.bla_path = results_dir / "bla_cache.jsonl"

        self.init_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.refine_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.attack_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.oracle_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.bla_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

        if self.enabled:
            self._load_all()

    def _load_all(self) -> None:
        for r in _load_jsonl(self.init_path):
            k = (
                str(r["dataset"]),
                str(r["schema_name"]),
                str(r["sample_id"]),
                int(r["n"]),
                int(r["f"]),
                int(r["seed"]),
                str(r["model_tag"]),
                round(float(r.get("noise_level", 0.0)), 4),
                round(float(r.get("temperature", 0.3)), 3),
                str(r.get("prompt_hash", "")),
            )
            self.init_cache[k] = r

        for r in _load_jsonl(self.refine_path):
            k = _make_refine_cache_key(
                dataset=str(r["dataset"]),
                schema_name=str(r["schema_name"]),
                sample_id=str(r["sample_id"]),
                n=int(r["n"]),
                f=int(r["f"]),
                attack=str(r["attack"]),
                variant=str(r["variant"]),
                max_per_branch=r.get("max_per_branch"),
                seed=int(r["seed"]),
                model_tag=str(r["model_tag"]),
                node_id=int(r["node_id"]),
                sorted_H_i=tuple(str(u) for u in r["sorted_H_i"]),
                evidence_hash=str(r["evidence_hash"]),
                temperature=float(r.get("temperature", 0.3)),
                prompt_hash=str(r.get("prompt_hash", "")),
            )
            self.refine_cache[k] = r

        for r in _load_jsonl(self.attack_path):
            k = (
                str(r["dataset"]),
                str(r["schema_name"]),
                str(r["sample_id"]),
                int(r["n"]),
                int(r["f"]),
                str(r["attack"]),
                int(r["seed"]),
                str(r["model_tag"]),
                round(float(r.get("noise_level", 0.0)), 4),
                round(float(r.get("temperature", 0.3)), 3),
                str(r.get("prompt_hash", "")),
            )
            self.attack_cache[k] = r

        for r in _load_jsonl(self.oracle_path):
            k = (
                str(r["dataset"]),
                str(r["schema_name"]),
                str(r["sample_id"]),
                int(r["seed"]),
                str(r["model"]),
                round(float(r.get("temperature", 0.0)), 3),
                str(r.get("prompt_hash", "")),
            )
            self.oracle_cache[k] = r

        for r in _load_jsonl(self.bla_path):
            k = (
                str(r["dataset"]),
                str(r["schema_name"]),
                str(r["sample_id"]),
                int(r["n"]),
                int(r["f"]),
                int(r["seed"]),
                str(r["model_tag"]),
                round(float(r.get("noise_level", 0.0)), 4),
                round(float(r.get("temperature", 0.3)), 3),
                str(r.get("prompt_hash", "")),
            )
            self.bla_cache[k] = r

    def get_init(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self.lock:
            return self.init_cache.get(key)

    def put_init(self, key: tuple[Any, ...], rec: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self.lock:
            if key not in self.init_cache:
                self.init_cache[key] = rec
                _append_jsonl(self.init_path, rec)

    def get_refine(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self.lock:
            return self.refine_cache.get(key)

    def put_refine(self, key: tuple[Any, ...], rec: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self.lock:
            if key not in self.refine_cache:
                self.refine_cache[key] = rec
                _append_jsonl(self.refine_path, rec)

    def get_attack(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self.lock:
            return self.attack_cache.get(key)

    def put_attack(self, key: tuple[Any, ...], rec: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self.lock:
            if key not in self.attack_cache:
                self.attack_cache[key] = rec
                _append_jsonl(self.attack_path, rec)

    def get_oracle(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self.lock:
            return self.oracle_cache.get(key)

    def put_oracle(self, key: tuple[Any, ...], rec: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self.lock:
            if key not in self.oracle_cache:
                self.oracle_cache[key] = rec
                _append_jsonl(self.oracle_path, rec)

    def get_bla(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self.lock:
            return self.bla_cache.get(key)

    def put_bla(self, key: tuple[Any, ...], rec: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self.lock:
            if key not in self.bla_cache:
                self.bla_cache[key] = rec
                _append_jsonl(self.bla_path, rec)


# ---------------------------------------------------------------------------
# Suite task definition & execution engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SuiteTask:
    """One logical evaluation block (sample x config x attack x wait_mode x tau x noise)."""

    suite: str
    sample: BenchmarkSample
    qcfg: QuorumSpec
    seed: int
    attack: AttackName
    wait_mode: WaitMode
    tau: int
    noise_level: float
    variants: tuple[tuple[str, int | None], ...]  # (variant_name, max_per_branch)


def _summary_key(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    var_norm = str(rec["variant"])
    if var_norm == "hcsc_embedding":
        var_norm = "embedding_filter_krum_tm"
    elif var_norm == "zscore_heuristic":
        var_norm = "centralized_zscore_heuristic"
    atk_raw = str(rec["attack"])
    if atk_raw == "none":
        atk_norm = "crash_silent"
    elif atk_raw == "adaptive_luring":
        atk_norm = "static_whitebox_luring"
    else:
        atk_norm = atk_raw
    return (
        str(rec["suite"]),
        str(rec["dataset"]),
        str(rec["schema_name"]),
        str(rec["sample_id"]),
        str(rec["config_id"]),
        str(rec["wait_mode"]),
        int(rec["tau"]),
        atk_norm,
        var_norm,
        rec.get("max_per_branch"),
        int(rec["seed"]),
        str(rec["model_tag"]),
        round(float(rec.get("noise_level", 0.0)), 4),
    )


def _load_samples_for_suite(
    dataset: str,
    rcaeval_schema: str,
    dbpedia_limit: int,
    rcaeval_limit: int,
    sample_seed: int,
    dbpedia_path: str | Path,
    rcaeval_dir: str | Path,
    obs_cache_path: Path,
    exclude_sample_ids: set[str],
) -> list[BenchmarkSample]:
    samples: list[BenchmarkSample] = []
    if dataset in ("dbpedia", "both"):
        _, db_s = load_dbpedia_samples(
            csv_path=dbpedia_path,
            limit=dbpedia_limit,
            seed=sample_seed,
            exclude_sample_ids=exclude_sample_ids,
        )
        samples.extend(db_s)
    if dataset in ("rcaeval", "both"):
        schemas = ("T_A", "T_B") if rcaeval_schema == "both" else (rcaeval_schema,)
        loaded = load_rcaeval_samples(
            root_dir=rcaeval_dir,
            limit=rcaeval_limit,
            seed=sample_seed,
            schemas=schemas,
            obs_cache_path=obs_cache_path,
            exclude_sample_ids=exclude_sample_ids,
        )
        for sc in schemas:
            samples.extend(loaded[sc][1])
    return samples


def _variants_for_sample(
    base_variants: Sequence[tuple[str, int | None]],
    sample: BenchmarkSample,
    include_zscore_on_rcaeval: bool = False,
) -> tuple[tuple[str, int | None], ...]:
    out = list(base_variants)
    if include_zscore_on_rcaeval and sample.dataset == "rcaeval":
        out.append(("centralized_zscore_heuristic", None))
    return tuple(out)


def _build_tasks_for_suite(
    suite: str,
    dataset: str,
    rcaeval_schema: str,
    limit_override: int | None,
    configs_override: list[QuorumSpec] | None,
    attacks_override: list[str] | None,
    seeds: list[int],
    sample_seed: int,
    max_per_branch: int,
    dbpedia_path: str | Path,
    rcaeval_dir: str | Path,
    obs_cache_path: Path,
    exclude_sample_ids: set[str],
) -> list[SuiteTask]:
    tasks: list[SuiteTask] = []
    norm_override = (
        [normalize_attack_name(a) for a in attacks_override] if attacks_override else None
    )

    if suite == "main":
        db_lim = limit_override if limit_override is not None else 200
        rca_lim = limit_override if limit_override is not None else 80
        cfgs = configs_override or [QuorumSpec(5, 1)]
        atks: list[str] = norm_override or list(PRIMARY_MAIN_ATTACKS)
        base_variants: tuple[tuple[str, int | None], ...] = (
            ("nowak_rybicki_pure", None),
            ("atsa_unbalanced", None),
            ("atsa_balanced", max_per_branch),
            ("atsa_no_peer_evidence", None),
            ("atsa_no_projection", None),
            ("majority_vote", None),
            ("sync_mad", None),
            ("mad_then_phase2", None),
            ("bla_weak_validity", None),
            ("coordinate_wise_atsa", None),
            ("embedding_filter_krum_tm", None),
            ("centralized_oracle", None),
        )
        samples = _load_samples_for_suite(
            dataset,
            rcaeval_schema,
            db_lim,
            rca_lim,
            sample_seed,
            dbpedia_path,
            rcaeval_dir,
            obs_cache_path,
            exclude_sample_ids,
        )
        for sample in samples:
            v_tuple = _variants_for_sample(base_variants, sample, include_zscore_on_rcaeval=True)
            for sd in seeds:
                for qcfg in cfgs:
                    for atk in atks:
                        tasks.append(
                            SuiteTask(
                                suite="main",
                                sample=sample,
                                qcfg=qcfg,
                                seed=sd,
                                attack=atk,  # type: ignore[arg-type]
                                wait_mode="strict",
                                tau=sample.tree.height,
                                noise_level=0.0,
                                variants=v_tuple,
                            )
                        )
        return tasks

    if suite == "pareto":
        db_lim = limit_override if limit_override is not None else 50
        rca_lim = limit_override if limit_override is not None else 25
        cfgs = configs_override or [QuorumSpec(5, 1), QuorumSpec(7, 1)]
        atks = norm_override or ["crash_silent", "silent_adversarial_slice", "valid_but_wrong_luring"]
        base_variants = (
            ("nowak_rybicki_pure", None),
            ("atsa_unbalanced", None),
            ("atsa_balanced", max_per_branch),
            ("centralized_oracle", None),
        )
        samples = _load_samples_for_suite(
            dataset,
            rcaeval_schema,
            db_lim,
            rca_lim,
            sample_seed,
            dbpedia_path,
            rcaeval_dir,
            obs_cache_path,
            exclude_sample_ids,
        )
        for sample in samples:
            h = sample.tree.height
            v_tuple = _variants_for_sample(base_variants, sample, include_zscore_on_rcaeval=True)
            tau_schedule = list(range(h, 0, -1))
            for sd in seeds:
                for qcfg in cfgs:
                    for atk in atks:
                        for tau_val in tau_schedule:
                            tasks.append(
                                SuiteTask(
                                    suite="pareto",
                                    sample=sample,
                                    qcfg=qcfg,
                                    seed=sd,
                                    attack=atk,  # type: ignore[arg-type]
                                    wait_mode="strict",
                                    tau=tau_val,
                                    noise_level=0.0,
                                    variants=v_tuple,
                                )
                            )
        return tasks

    if suite == "attacks":
        db_lim = limit_override if limit_override is not None else 50
        rca_lim = limit_override if limit_override is not None else 25
        cfgs = configs_override or [QuorumSpec(5, 1), QuorumSpec(8, 2)]
        atks = norm_override or list(ALL_ATTACKS)
        base_variants = (
            ("nowak_rybicki_pure", None),
            ("atsa_unbalanced", None),
            ("atsa_balanced", max_per_branch),
            ("atsa_no_peer_evidence", None),
            ("atsa_no_projection", None),
            ("majority_vote", None),
            ("sync_mad", None),
            ("mad_then_phase2", None),
            ("bla_weak_validity", None),
            ("coordinate_wise_atsa", None),
            ("embedding_filter_krum_tm", None),
        )
        samples = _load_samples_for_suite(
            dataset,
            rcaeval_schema,
            db_lim,
            rca_lim,
            sample_seed,
            dbpedia_path,
            rcaeval_dir,
            obs_cache_path,
            exclude_sample_ids,
        )
        for sample in samples:
            for sd in seeds:
                for qcfg in cfgs:
                    for atk in atks:
                        tasks.append(
                            SuiteTask(
                                suite="attacks",
                                sample=sample,
                                qcfg=qcfg,
                                seed=sd,
                                attack=atk,  # type: ignore[arg-type]
                                wait_mode="strict",
                                tau=sample.tree.height,
                                noise_level=0.0,
                                variants=base_variants,
                            )
                        )
        return tasks

    if suite == "slack":
        db_lim = limit_override if limit_override is not None else 50
        rca_lim = limit_override if limit_override is not None else 25
        cfgs = configs_override or [
            QuorumSpec(4, 1),
            QuorumSpec(7, 2),
            QuorumSpec(5, 1),
            QuorumSpec(7, 1),
            QuorumSpec(8, 2),
            QuorumSpec(10, 2),
        ]
        atks = norm_override or [
            "crash_silent",
            "silent_adversarial_slice",
            "valid_but_wrong_luring",
            "static_whitebox_luring",
        ]
        base_variants = (
            ("nowak_rybicki_pure", None),
            ("atsa_unbalanced", None),
            ("atsa_balanced", max_per_branch),
        )
        samples = _load_samples_for_suite(
            dataset,
            rcaeval_schema,
            db_lim,
            rca_lim,
            sample_seed,
            dbpedia_path,
            rcaeval_dir,
            obs_cache_path,
            exclude_sample_ids,
        )
        for sample in samples:
            for sd in seeds:
                for qcfg in cfgs:
                    wmodes: tuple[WaitMode, ...] = (
                        ("strict", "optimistic")
                        if qcfg.n == 3 * qcfg.f + 1
                        else ("strict",)
                    )
                    for wm in wmodes:
                        for atk in atks:
                            tasks.append(
                                SuiteTask(
                                    suite="slack",
                                    sample=sample,
                                    qcfg=qcfg,
                                    seed=sd,
                                    attack=atk,  # type: ignore[arg-type]
                                    wait_mode=wm,
                                    tau=sample.tree.height,
                                    noise_level=0.0,
                                    variants=base_variants,
                                )
                            )
        return tasks

    if suite == "luring_frontier":
        db_lim = limit_override if limit_override is not None else 30
        rca_lim = limit_override if limit_override is not None else 20
        cfgs = configs_override or [
            QuorumSpec(5, 1),
            QuorumSpec(7, 1),
            QuorumSpec(8, 2),
            QuorumSpec(10, 2),
        ]
        atks = norm_override or [
            "crash_silent",
            "silent_adversarial_slice",
            "valid_but_wrong_luring",
            "static_whitebox_luring",
        ]
        base_variants = (
            ("nowak_rybicki_pure", None),
            ("atsa_unbalanced", None),
            ("atsa_balanced", 1),
            ("atsa_balanced", 2),
        )
        noise_levels = (0.0, 0.25, 0.50)
        samples = _load_samples_for_suite(
            dataset,
            rcaeval_schema,
            db_lim,
            rca_lim,
            sample_seed,
            dbpedia_path,
            rcaeval_dir,
            obs_cache_path,
            exclude_sample_ids,
        )
        for sample in samples:
            for sd in seeds:
                for qcfg in cfgs:
                    for nl in noise_levels:
                        for atk in atks:
                            tasks.append(
                                SuiteTask(
                                    suite="luring_frontier",
                                    sample=sample,
                                    qcfg=qcfg,
                                    seed=sd,
                                    attack=atk,  # type: ignore[arg-type]
                                    wait_mode="strict",
                                    tau=sample.tree.height,
                                    noise_level=nl,
                                    variants=base_variants,
                                )
                            )
        return tasks

    raise ValueError(f"Unknown suite {suite!r}.")


def run_full_benchmark(
    suite: str = "main",
    dataset: str = "both",
    rcaeval_schema: str = "both",
    limit: int | None = None,
    configs: list[QuorumSpec] | None = None,
    attacks: list[str] | None = None,
    seeds: list[int] | None = None,
    sample_seed: int = 42,
    max_per_branch: int = 1,
    distributed_temperature: float = 0.3,
    oracle_temperature: float = 0.0,
    embedding_backend: str = "sentence_transformers",
    hcsc_free_llm: bool = False,
    exclude_ids_from: Iterable[str | Path] | None = None,
    no_init_cache: bool = False,
    resume: bool = False,
    results_dir: str | Path = "results/full_benchmark",
    dbpedia_path: str | Path = "data/dbpedia/DBPEDIA_test.csv",
    rcaeval_dir: str | Path = "data/rcaeval_re2",
    concurrency: int = 2,
    env_file: str | Path | None = None,
    heterogeneous_config: str | Path | None = None,
    llm_client: LLMClient | None = None,
    allow_model_drift: bool = False,
    dev_mode: bool = False,
    dev_allow_pilot: bool = False,
    manifest_path: str | Path = "preregistration_manifest.json",
    expected_models_path: str | Path | None = "config/expected_models.json",
) -> dict[str, Any]:
    """Run one or all publication benchmark suites with holdout exclusion and falsifiable checks."""
    if suite not in SUITE_CHOICES:
        raise ValueError(f"Unsupported suite {suite!r}; choices: {SUITE_CHOICES}.")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}.")
    if max_per_branch < 1:
        raise ValueError(f"max_per_branch must be >= 1, got {max_per_branch}.")

    seed_list = seeds if seeds else [42, 43, 44]
    eff_sample_seed = sample_seed if sample_seed is not None else seed_list[0]
    excluded_ids = load_excluded_sample_ids(exclude_ids_from) if exclude_ids_from else set()
    manifest_holdout_ids: set[str] = set()
    manifest_pilot_ids: set[str] = set()

    if dev_mode:
        m_path = Path(manifest_path)
        if not m_path.is_file():
            raise FileNotFoundError(
                f"--dev mode requires preregistration manifest at '{m_path.resolve()}' to guarantee "
                "zero overlap with holdout_sample_ids and excluded_pilot_ids."
            )
        m_doc = json.loads(m_path.read_text(encoding="utf-8"))
        for ds_ids in (m_doc.get("holdout_sample_ids") or {}).values():
            manifest_holdout_ids.update(str(sid) for sid in ds_ids)
        manifest_pilot_ids.update(str(sid) for sid in (m_doc.get("excluded_pilot_ids") or ()))
        excluded_ids = set(excluded_ids) | manifest_holdout_ids
        if not dev_allow_pilot:
            excluded_ids |= manifest_pilot_ids

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    summary_path = res_dir / "full_summary.jsonl"
    calls_log_path = res_dir / "full_llm_calls.jsonl"
    obs_cache_path = res_dir / "rcaeval_obs_cache.json"

    client_pool = load_client_pool(
        log_path=calls_log_path,
        seed=seed_list[0],
        env_file=env_file,
        heterogeneous_config=heterogeneous_config,
        injected_client=llm_client,
        fail_on_model_drift=(not allow_model_drift),
        expected_models_path=expected_models_path,
    )
    caches = BenchmarkCacheStore(res_dir, enabled=(not no_init_cache))

    suites_to_run = (
        ("main", "pareto", "attacks", "slack", "luring_frontier")
        if suite == "all"
        else (suite,)
    )

    t0 = time.perf_counter()
    all_tasks: list[SuiteTask] = []
    for st in suites_to_run:
        all_tasks.extend(
            _build_tasks_for_suite(
                suite=st,
                dataset=dataset,
                rcaeval_schema=rcaeval_schema,
                limit_override=limit,
                configs_override=configs,
                attacks_override=attacks,
                seeds=seed_list,
                sample_seed=eff_sample_seed,
                max_per_branch=max_per_branch,
                dbpedia_path=dbpedia_path,
                rcaeval_dir=rcaeval_dir,
                obs_cache_path=obs_cache_path,
                exclude_sample_ids=excluded_ids,
            )
        )

    # Hard verification: zero overlap between loaded benchmark samples and excluded IDs.
    loaded_ids = {t.sample.sample_id for t in all_tasks}
    leaked_ids = loaded_ids & excluded_ids
    if leaked_ids:
        raise AssertionError(f"Excluded ID leak detected for sample_id(s): {sorted(leaked_ids)}")
    if dev_mode:
        holdout_leak = loaded_ids & manifest_holdout_ids
        assert not holdout_leak, f"--dev mode leaked holdout_sample_ids: {sorted(holdout_leak)}"
        if not dev_allow_pilot:
            pilot_leak = loaded_ids & manifest_pilot_ids
            assert not pilot_leak, f"--dev mode leaked excluded_pilot_ids: {sorted(pilot_leak)}"
        if not all_tasks:
            raise ValueError(
                "--dev mode produced 0 samples after excluding manifest holdout_sample_ids "
                f"({len(manifest_holdout_ids)}) and excluded_pilot_ids ({len(manifest_pilot_ids)}). "
                "For RCAEval RE2-OB (90 total = 80 holdout + 10 pilot), add RE2-TT/RE2-SS data or "
                "pass --dev-allow-pilot explicitly to dry-run on the 10 pre-excluded Pilot cases "
                "(still 0% holdout overlap)."
            )

    existing_records: list[dict[str, Any]] = []
    completed_keys: set[tuple[Any, ...]] = set()
    existing_nr_cpd: dict[tuple[Any, ...], float] = {}
    existing_nr_dist: dict[tuple[Any, ...], float | None] = {}
    if resume:
        existing_records = _load_jsonl(summary_path)
        for rec in existing_records:
            completed_keys.add(_summary_key(rec))
            if rec.get("variant") == "nowak_rybicki_pure":
                atk_r_raw = str(rec["attack"])
                atk_r = (
                    "crash_silent"
                    if atk_r_raw == "none"
                    else ("static_whitebox_luring" if atk_r_raw == "adaptive_luring" else atk_r_raw)
                )
                lk = (
                    str(rec["suite"]),
                    str(rec["dataset"]),
                    str(rec["schema_name"]),
                    str(rec["sample_id"]),
                    str(rec["config_id"]),
                    str(rec["wait_mode"]),
                    int(rec["tau"]),
                    atk_r,
                    int(rec["seed"]),
                    str(rec["model_tag"]),
                    round(float(rec.get("noise_level", 0.0)), 4),
                )
                existing_nr_cpd[lk] = float(rec["cpd"])
                existing_nr_dist[lk] = rec.get("mean_dist_to_attack_target")
    elif summary_path.exists():
        summary_path.unlink()

    # Cross-wave drift guard on --resume: anchor baseline canonical response_model from prior wave logs.
    if resume and not client_pool.model_tag.startswith("hetero:"):
        prior_rms: list[str] = []
        for rec in existing_records:
            if str(rec.get("model_tag", "")) == client_pool.model_tag:
                for rm in rec.get("response_models") or ():
                    if str(rm).strip():
                        prior_rms.append(str(rm).strip())
        if prior_rms:
            prior_canons = sorted({normalize_model_id(m) for m in prior_rms if normalize_model_id(m)})
            if len(prior_canons) == 1:
                with client_pool.default_client._state_lock:
                    if client_pool.default_client._baseline_canonical_model is None:
                        client_pool.default_client._baseline_canonical_model = prior_canons[0]
                        client_pool.default_client._baseline_raw_model = prior_rms[0]

    init_prompt_hash = compute_prompt_template_hash("init")
    refine_prompt_hash = compute_prompt_template_hash("refine")
    attack_prompt_hash = compute_prompt_template_hash("attack")
    bla_prompt_hash = compute_prompt_template_hash("bla")
    dist_temp_round = round(float(distributed_temperature), 3)
    oracle_temp_round = round(float(oracle_temperature), 3)

    summary_lock = threading.Lock()
    print_lock = threading.Lock()
    new_records: list[dict[str, Any]] = []
    stats_counters = {"refine_cache_hits": 0, "refine_api_calls": 0, "done_tasks": 0}
    total_tasks = len(all_tasks)

    print(
        f"[benchmark] Suite={suite} | tasks={total_tasks} | sample_seed={eff_sample_seed} "
        f"(stratified corpus) | protocol_seeds={seed_list} (shards+async+equivocation) | "
        f"dist_temp={distributed_temperature} oracle_temp={oracle_temperature} | "
        f"no_init_cache={no_init_cache} | excluded_pilot_ids={len(excluded_ids)} | "
        f"model={client_pool.model_tag} | concurrency={concurrency} | results_dir={res_dir}",
        flush=True,
    )

    def _run_one_task(task: SuiteTask) -> None:
        t_task0 = time.perf_counter()
        sample = task.sample
        tree = sample.tree
        n, f = task.qcfg.n, task.qcfg.f
        honest_ids = tuple(range(n - f))
        byz_ids = tuple(range(n - f, n))
        model_tag = client_pool.model_tag
        nl_round = round(float(task.noise_level), 4)

        with summary_lock:
            pending_variants = [
                (vname, mpb)
                for (vname, mpb) in task.variants
                if not resume
                or (
                    task.suite,
                    sample.dataset,
                    sample.schema_name,
                    sample.sample_id,
                    task.qcfg.config_id,
                    task.wait_mode,
                    task.tau,
                    task.attack,
                    vname,
                    mpb,
                    task.seed,
                    model_tag,
                    nl_round,
                )
                not in completed_keys
            ]
        if not pending_variants:
            with print_lock:
                stats_counters["done_tasks"] += 1
                print(
                    f"[{stats_counters['done_tasks']}/{total_tasks}] {task.suite} | "
                    f"{sample.sample_id} ({sample.schema_name}) | {task.qcfg.config_id} "
                    f"tau={task.tau} {task.wait_mode} | {task.attack} | resumed (0s)",
                    flush=True,
                )
            return

        sample_hash = zlib.crc32(sample.sample_id.encode("utf-8")) % 100_000
        local_obs_map = build_local_observations(
            sample, honest_ids, seed=(task.seed * 31 + sample_hash), noise_level=task.noise_level
        )
        # Single shared adversarial_async arrival schedule seed per (dataset, schema, sample, config, seed).
        schedule_seed = _derive_schedule_seed(
            sample.dataset, sample.schema_name, sample.sample_id, task.qcfg.config_id, task.seed
        )

        # 1. Shared LLM_Init (or fresh live calls when --no-init-cache is set).
        needs_llm_init = any(
            vname not in ("centralized_zscore_heuristic", "zscore_heuristic", "centralized_oracle")
            for vname, _ in pending_variants
        )
        init_key = (
            sample.dataset,
            sample.schema_name,
            sample.sample_id,
            n,
            f,
            task.seed,
            model_tag,
            nl_round,
            dist_temp_round,
            init_prompt_hash,
        )
        cached_init = caches.get_init(init_key) if needs_llm_init else None
        if needs_llm_init and cached_init is None:
            honest_inputs: dict[int, str] = {}
            honest_evidence: dict[int, str] = {}
            init_p_tok = 0
            init_c_tok = 0
            init_parse_errs = 0
            init_repair_calls = 0
            init_http_attempts = 0
            init_resp_models_set: set[str] = set()
            for nid in honest_ids:
                resp = client_pool.for_node(nid).llm_init(
                    local_obs=local_obs_map[nid],
                    tree_schema=sample.tree_schema_text,
                    tree=tree,
                    temperature=distributed_temperature,
                    log_context={
                        "sample_id": sample.sample_id,
                        "dataset": sample.dataset,
                        "schema_name": sample.schema_name,
                        "config_id": task.qcfg.config_id,
                        "attack": "shared_init",
                        "variant": "shared_init",
                        "seed": task.seed,
                        "node_id": nid,
                    },
                )
                honest_inputs[nid] = resp.vertex_id
                honest_evidence[nid] = resp.evidence
                init_p_tok += resp.prompt_tokens
                init_c_tok += resp.completion_tokens
                init_repair_calls += int(resp.logical_calls_with_format_repair)
                init_http_attempts += int(resp.http_attempts)
                if resp.response_model:
                    init_resp_models_set.add(str(resp.response_model))
                if resp.parse_error:
                    init_parse_errs += 1

            init_resp_models = sorted(init_resp_models_set)
            cached_init = {
                "dataset": sample.dataset,
                "schema_name": sample.schema_name,
                "sample_id": sample.sample_id,
                "n": n,
                "f": f,
                "seed": task.seed,
                "model_tag": model_tag,
                "response_models": init_resp_models,
                "noise_level": nl_round,
                "temperature": dist_temp_round,
                "prompt_hash": init_prompt_hash,
                "honest_inputs": {str(k): v for k, v in honest_inputs.items()},
                "honest_evidence": {str(k): v for k, v in honest_evidence.items()},
                "init_prompt_tokens": init_p_tok,
                "init_completion_tokens": init_c_tok,
                "init_parse_errors": init_parse_errs,
                "init_logical_calls_with_format_repair": init_repair_calls,
                "init_http_attempts": init_http_attempts,
                "init_raw_api_requests": init_http_attempts,
            }
            caches.put_init(init_key, cached_init)
        elif cached_init is not None:
            honest_inputs = {int(k): str(v) for k, v in cached_init["honest_inputs"].items()}
            honest_evidence = {int(k): str(v) for k, v in cached_init["honest_evidence"].items()}
            init_p_tok = int(cached_init["init_prompt_tokens"])
            init_c_tok = int(cached_init["init_completion_tokens"])
            init_parse_errs = int(cached_init["init_parse_errors"])
            init_repair_calls = int(
                cached_init.get("init_logical_calls_with_format_repair", len(honest_ids))
            )
            init_http_attempts = int(
                cached_init.get(
                    "init_http_attempts",
                    cached_init.get("init_raw_api_requests", init_repair_calls),
                )
            )
            init_resp_models = sorted(
                {str(m) for m in (cached_init.get("response_models") or ()) if str(m).strip()}
            )
        else:
            honest_inputs = {nid: str(tree.root) for nid in honest_ids}
            honest_evidence = {nid: "" for nid in honest_ids}
            init_p_tok = 0
            init_c_tok = 0
            init_parse_errs = 0
            init_repair_calls = 0
            init_http_attempts = 0
            init_resp_models = []

        lca_init_depth = depth(tree, lca_set(tree, honest_inputs.values()))
        lca_honest_ge_tau = bool(lca_init_depth >= task.tau)
        honest_wrong_cnt = sum(1 for v in honest_inputs.values() if v != sample.ground_truth)
        honest_wrong_frac = honest_wrong_cnt / max(1, len(honest_ids))
        replicate_vote_agreement = _compute_replicate_vote_agreement(
            local_obs_map, honest_inputs, honest_ids
        )

        # 2. Shared AttackPlan (includes temperature & attack_prompt_hash in attack_cache key).
        atk_key = (
            sample.dataset,
            sample.schema_name,
            sample.sample_id,
            n,
            f,
            task.attack,
            task.seed,
            model_tag,
            nl_round,
            dist_temp_round,
            attack_prompt_hash,
        )
        cached_atk = caches.get_attack(atk_key)
        crafted_texts: dict[str, str] = dict(cached_atk["crafted"]) if cached_atk else {}
        atk_http_attempts = int(cached_atk.get("http_attempts", 0)) if cached_atk else 0
        atk_resp_models_set: set[str] = (
            {str(m) for m in (cached_atk.get("response_models") or ()) if str(m).strip()}
            if cached_atk
            else set()
        )
        crafted_new = False

        def _craft_ev(target_v: str, atk_tag: str, competing_cands: Sequence[str] = ()) -> str:
            nonlocal crafted_new, atk_http_attempts
            ctag = f"{target_v}::{atk_tag}"
            if ctag in crafted_texts:
                return crafted_texts[ctag]
            c_resp = client_pool.default_client.llm_craft_luring_evidence(
                target_vertex=target_v,
                context_hint=sample.full_observation[:600],
                tree_schema=sample.tree_schema_text,
                competing_candidates=competing_cands,
                dataset=sample.dataset,
                temperature=distributed_temperature,
                log_context={
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": task.qcfg.config_id,
                    "attack": task.attack,
                    "variant": "attack_setup",
                    "seed": task.seed,
                    "node_id": byz_ids[0] if byz_ids else -1,
                },
            )
            crafted_texts[ctag] = c_resp.evidence
            atk_http_attempts += int(c_resp.http_attempts)
            if c_resp.response_model:
                atk_resp_models_set.add(str(c_resp.response_model))
            crafted_new = True
            return c_resp.evidence

        attack_plan = build_attack_plan(
            attack=task.attack,
            tree=tree,
            honest_inputs=honest_inputs,
            ground_truth=sample.ground_truth,
            honest_ids=honest_ids,
            byzantine_ids=byz_ids,
            seed=task.seed,
            craft_evidence_fn=_craft_ev,
            tau=task.tau,
        )
        if crafted_new and crafted_texts:
            caches.put_attack(
                atk_key,
                {
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "sample_id": sample.sample_id,
                    "n": n,
                    "f": f,
                    "attack": task.attack,
                    "seed": task.seed,
                    "model_tag": model_tag,
                    "response_models": sorted(atk_resp_models_set),
                    "http_attempts": atk_http_attempts,
                    "noise_level": nl_round,
                    "temperature": dist_temp_round,
                    "prompt_hash": attack_prompt_hash,
                    "crafted": crafted_texts,
                },
            )

        # Single canonical structural trigger label defined ONCE on the shared adversarial_async schedule.
        structural_triggered = _compute_structural_trigger(
            tree=tree,
            honest_inputs=honest_inputs,
            honest_evidence=honest_evidence,
            attack_plan=attack_plan,
            n=n,
            f=f,
            tau=task.tau,
            wait_mode=task.wait_mode,
            schedule_seed=schedule_seed,
            byz_ids=byz_ids,
        )

        # 3. Execute pending variants.
        nr_lookup_key = (
            task.suite,
            sample.dataset,
            sample.schema_name,
            sample.sample_id,
            task.qcfg.config_id,
            task.wait_mode,
            task.tau,
            task.attack,
            task.seed,
            model_tag,
            nl_round,
        )
        with summary_lock:
            nr_cpd_ref: float | None = existing_nr_cpd.get(nr_lookup_key)
            nr_dist_ref: float | None = existing_nr_dist.get(nr_lookup_key)
        atsa_cpd_ref: float | None = None
        cached_sync_mad: BaselineMetrics | None = None
        task_cache_hits = 0
        task_api_calls = 0

        for variant_name, mpb in pending_variants:
            rec: dict[str, Any]
            if variant_name in ATSA_FAMILY_VARIANTS:
                use_p1 = variant_name != "nowak_rybicki_pure"
                bal = variant_name == "atsa_balanced"
                enable_proj = variant_name != "atsa_no_projection"
                no_peer_ev = variant_name == "atsa_no_peer_evidence"
                if bal and mpb is None:
                    raise ValueError("atsa_balanced requires explicit max_per_branch >= 1.")

                cfg = ATSAConfig(
                    n=n,
                    f=f,
                    tau=task.tau,
                    wait_mode=task.wait_mode,
                    balanced_sampling=bal,
                    max_evidence_per_branch=mpb if bal else None,
                    scheduler_mode="adversarial_async",
                    seed=schedule_seed,
                    use_phase1=use_p1,
                    enable_projection=enable_proj,
                    byzantine_strategy="silent"
                    if (attack_plan.phase2_silent or attack_plan.attack in ("none", "crash_silent"))
                    else "equivocate_and_forge",
                )

                refine_tel: dict[str, Any] = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "parse_errors": 0,
                    "cache_hits": 0,
                    "api_calls": 0,
                    "logical_calls_with_format_repair": 0,
                    "http_attempts": 0,
                    "response_models": set(),
                }
                refine_fn_map: dict[int, Any] = {}
                if use_p1:
                    for nid in honest_ids:
                        def _make_refine(
                            node_idx: int,
                            v_name: str,
                            v_mpb: int | None,
                            is_self_only: bool,
                            is_proj_enabled: bool,
                        ):
                            def _refine(
                                t_obj: RootedTree,
                                H_i: set[Any],
                                E_safe: list[SafeEvidence],
                                _rng: Any,
                            ) -> Any:
                                sorted_hi = tuple(sorted(str(u) for u in H_i))
                                if is_self_only:
                                    ordered: list[SafeEvidence] = []
                                    ev_hash = "SELF_REFINE_NO_PEER_EVIDENCE"
                                else:
                                    ordered = order_safe_evidence(E_safe)
                                    ev_hash = compute_evidence_hash(ordered)

                                r_key = _make_refine_cache_key(
                                    dataset=sample.dataset,
                                    schema_name=sample.schema_name,
                                    sample_id=sample.sample_id,
                                    n=n,
                                    f=f,
                                    attack=attack_plan.attack,
                                    variant=v_name,
                                    max_per_branch=v_mpb,
                                    seed=task.seed,
                                    model_tag=model_tag,
                                    node_id=node_idx,
                                    sorted_H_i=sorted_hi,
                                    evidence_hash=ev_hash,
                                    temperature=dist_temp_round,
                                    prompt_hash=refine_prompt_hash,
                                )
                                cached_ref = caches.get_refine(r_key)
                                if cached_ref is not None:
                                    refine_tel["cache_hits"] += 1
                                    refine_tel["prompt_tokens"] += int(cached_ref["prompt_tokens"])
                                    refine_tel["completion_tokens"] += int(cached_ref["completion_tokens"])
                                    c_rep = int(cached_ref.get("logical_calls_with_format_repair", 1))
                                    c_http = int(
                                        cached_ref.get(
                                            "http_attempts",
                                            cached_ref.get("api_requests", c_rep),
                                        )
                                    )
                                    refine_tel["logical_calls_with_format_repair"] += c_rep
                                    refine_tel["http_attempts"] += c_http
                                    c_rm = str(cached_ref.get("response_model", "") or "")
                                    if c_rm:
                                        refine_tel["response_models"].add(c_rm)
                                    if cached_ref.get("parse_error"):
                                        refine_tel["parse_errors"] += 1
                                    return str(cached_ref["vertex_id"])

                                log_ctx = {
                                    "sample_id": sample.sample_id,
                                    "dataset": sample.dataset,
                                    "schema_name": sample.schema_name,
                                    "config_id": task.qcfg.config_id,
                                    "attack": task.attack,
                                    "variant": v_name,
                                    "seed": task.seed,
                                    "node_id": node_idx,
                                }
                                if is_self_only:
                                    r_resp = client_pool.for_node(node_idx).llm_self_refine(
                                        local_obs=local_obs_map[node_idx],
                                        tree=t_obj,
                                        H_i=H_i,
                                        temperature=distributed_temperature,
                                        log_context=log_ctx,
                                    )
                                else:
                                    r_resp = client_pool.for_node(node_idx).llm_refine(
                                        local_obs=local_obs_map[node_idx],
                                        tree=t_obj,
                                        H_i=H_i,
                                        peer_evidence=ordered,
                                        f=f,
                                        constrain_to_Hi=is_proj_enabled,
                                        temperature=distributed_temperature,
                                        log_context=log_ctx,
                                    )

                                refine_tel["api_calls"] += 1
                                refine_tel["logical_calls_with_format_repair"] += int(
                                    r_resp.logical_calls_with_format_repair
                                )
                                refine_tel["http_attempts"] += int(r_resp.http_attempts)
                                if r_resp.response_model:
                                    refine_tel["response_models"].add(str(r_resp.response_model))
                                refine_tel["prompt_tokens"] += r_resp.prompt_tokens
                                refine_tel["completion_tokens"] += r_resp.completion_tokens
                                if r_resp.parse_error:
                                    refine_tel["parse_errors"] += 1
                                caches.put_refine(
                                    r_key,
                                    {
                                        "dataset": sample.dataset,
                                        "schema_name": sample.schema_name,
                                        "sample_id": sample.sample_id,
                                        "n": n,
                                        "f": f,
                                        "attack": attack_plan.attack,
                                        "variant": v_name,
                                        "max_per_branch": v_mpb,
                                        "seed": task.seed,
                                        "model_tag": model_tag,
                                        "node_id": node_idx,
                                        "sorted_H_i": list(sorted_hi),
                                        "evidence_hash": ev_hash,
                                        "temperature": dist_temp_round,
                                        "prompt_hash": refine_prompt_hash,
                                        "logical_calls_with_format_repair": int(
                                            r_resp.logical_calls_with_format_repair
                                        ),
                                        "http_attempts": int(r_resp.http_attempts),
                                        "api_requests": int(r_resp.http_attempts),
                                        "response_model": r_resp.response_model,
                                        "vertex_id": r_resp.vertex_id,
                                        "projected_vertex": r_resp.projected_vertex,
                                        "rationale": r_resp.rationale,
                                        "raw_vertex": r_resp.raw_vertex,
                                        "parse_error": r_resp.parse_error,
                                        "prompt_tokens": r_resp.prompt_tokens,
                                        "completion_tokens": r_resp.completion_tokens,
                                        "latency_ms": round(r_resp.latency_ms, 2),
                                        "decoding_mode": r_resp.decoding_mode,
                                    },
                                )
                                return r_resp.vertex_id

                            return _refine

                        refine_fn_map[nid] = _make_refine(
                            nid, variant_name, mpb, no_peer_ev, enable_proj
                        )

                sim = run_protocol_with_attack(
                    tree=tree,
                    honest_inputs=honest_inputs,
                    honest_evidence=honest_evidence,
                    config=cfg,
                    attack_plan=attack_plan,
                    byzantine_ids=byz_ids,
                    refine_fn_by_node=refine_fn_map if use_p1 else None,
                )

                hull = sim.convex_hull_honest
                decs = list(sim.decisions.values())
                safety_viol = any(y_i not in hull for y_i in decs)
                agree_viol = (not sim.all_decided) or any(
                    distance(tree, yi, yj) > 1 for yi in decs for yj in decs
                )
                sim_triggered = use_p1 and any(nd.triggered for nd in sim.nodes.values())
                if use_p1 and sim_triggered != structural_triggered:
                    raise AssertionError(
                        f"Triggered mismatch vs shared schedule: variant={variant_name} "
                        f"sim={sim_triggered} != structural={structural_triggered}"
                    )
                triggered = structural_triggered if use_p1 else False
                x_primes = [nd.x_prime for nd in sim.nodes.values()]
                lca_xp_d = depth(tree, lca_set(tree, x_primes)) if use_p1 else lca_init_depth
                phase1_failure = bool(triggered and lca_xp_d <= lca_init_depth)
                cpd, leaf_acc, deep_wrong = compute_tree_accuracy_metrics(
                    tree, decs, sample.ground_truth
                )
                dist_to_target = _mean_dist_to_targets(tree, decs, attack_plan.attack_targets)
                task_cache_hits += refine_tel["cache_hits"]
                task_api_calls += refine_tel["api_calls"]

                if variant_name == "nowak_rybicki_pure":
                    nr_cpd_ref = cpd
                    nr_dist_ref = dist_to_target
                    with summary_lock:
                        existing_nr_cpd[nr_lookup_key] = cpd
                        existing_nr_dist[nr_lookup_key] = dist_to_target
                elif variant_name == "atsa_unbalanced":
                    atsa_cpd_ref = cpd

                delta_vs_nr = (cpd - nr_cpd_ref) if nr_cpd_ref is not None else 0.0
                delta_dist_vs_nr = (
                    (dist_to_target - nr_dist_ref)
                    if (dist_to_target is not None and nr_dist_ref is not None)
                    else None
                )
                # Directional luring: distance to attacker's v_target strictly decreased vs NR on a
                # triggered targeted attack (never fires on non-triggered, crash_silent, or silent_slice).
                lured_flag = bool(
                    structural_triggered
                    and dist_to_target is not None
                    and nr_dist_ref is not None
                    and variant_name != "nowak_rybicki_pure"
                    and dist_to_target < nr_dist_ref - 1e-12
                )
                cpd_degraded_flag = bool(
                    structural_triggered
                    and nr_cpd_ref is not None
                    and variant_name != "nowak_rybicki_pure"
                    and cpd < nr_cpd_ref - 1e-12
                )
                tot_prompt = init_p_tok + refine_tel["prompt_tokens"]
                tot_comp = init_c_tok + refine_tel["completion_tokens"]
                honest_calls = len(honest_ids) + sim.total_refine_calls

                rec = {
                    "suite": task.suite,
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": task.qcfg.config_id,
                    "n": n,
                    "f": f,
                    "tau": task.tau,
                    "wait_mode": task.wait_mode,
                    "attack": attack_plan.attack,
                    "effective_attack": attack_plan.effective_attack,
                    "luring_mode": attack_plan.luring_mode,
                    "variant": variant_name,
                    "paradigm": _variant_paradigm(variant_name),
                    "max_per_branch": mpb,
                    "seed": task.seed,
                    "schedule_seed": schedule_seed,
                    "sample_seed": eff_sample_seed,
                    "distributed_temperature": distributed_temperature,
                    "oracle_temperature": oracle_temperature,
                    "no_init_cache": no_init_cache,
                    "model_tag": model_tag,
                    "response_models": sorted(
                        set(init_resp_models) | set(refine_tel["response_models"])
                    ),
                    "noise_level": nl_round,
                    "ground_truth": sample.ground_truth,
                    "honest_count": len(honest_ids),
                    "honest_wrong_count": honest_wrong_cnt,
                    "honest_wrong_frac": round(honest_wrong_frac, 4),
                    "replicate_vote_agreement": replicate_vote_agreement,
                    "safety_viol": safety_viol,
                    "agree_viol": agree_viol,
                    "triggered": triggered,
                    "structural_triggered": structural_triggered,
                    "clean_triggered": bool(triggered and init_parse_errs == 0),
                    "lca_honest_ge_tau": lca_honest_ge_tau,
                    "init_parse_errors": init_parse_errs,
                    "cpd": round(cpd, 6),
                    "delta_cpd_vs_nr": round(delta_vs_nr, 6),
                    "attack_targets": list(attack_plan.attack_targets),
                    "mean_dist_to_attack_target": (
                        round(dist_to_target, 6) if dist_to_target is not None else None
                    ),
                    "delta_dist_to_target_vs_nr": (
                        round(delta_dist_vs_nr, 6) if delta_dist_vs_nr is not None else None
                    ),
                    "lured": lured_flag,
                    "cpd_degraded_vs_nr": cpd_degraded_flag,
                    "leaf_acc": round(leaf_acc, 6),
                    "deep_wrong_rate": round(deep_wrong, 6),
                    "lca_init_depth": lca_init_depth,
                    "lca_xprime_depth": lca_xp_d,
                    "phase1_failure": phase1_failure,
                    "byzantine_pollution_rate": 0.0,
                    "honest_dispersion": None,
                    "attack_shift": None,
                    "filter_failure_rate": None,
                    "embedding_backend": None,
                    "honest_llm_calls": honest_calls,
                    "logical_calls_with_format_repair": (
                        init_repair_calls + int(refine_tel["logical_calls_with_format_repair"])
                    ),
                    "http_attempts": init_http_attempts + int(refine_tel["http_attempts"]),
                    "raw_api_requests": init_http_attempts + int(refine_tel["http_attempts"]),
                    "avg_llm_calls_per_honest": round(honest_calls / max(1, len(honest_ids)), 4),
                    "refine_calls": sim.total_refine_calls,
                    "phase2_refine_calls": sim.total_phase2_refine_calls,
                    "refine_cache_hits": refine_tel["cache_hits"],
                    "prompt_tokens": tot_prompt,
                    "completion_tokens": tot_comp,
                    "total_tokens": tot_prompt + tot_comp,
                    "total_messages": sim.network_messages_sent,
                    "sim_latency": round(sim.virtual_time, 4),
                    "parse_errors": init_parse_errs + refine_tel["parse_errors"],
                    "honest_inputs": {str(k): str(v) for k, v in honest_inputs.items()},
                    "decisions": {str(k): str(v) for k, v in sim.decisions.items()},
                }
            else:
                b_metrics: BaselineMetrics
                if variant_name == "majority_vote":
                    b_metrics = run_majority_vote(
                        tree=tree,
                        honest_inputs=honest_inputs,
                        ground_truth=sample.ground_truth,
                        attack_plan=attack_plan,
                        honest_ids=honest_ids,
                        byzantine_ids=byz_ids,
                        init_prompt_tokens=init_p_tok,
                        init_completion_tokens=init_c_tok,
                        init_parse_errors=init_parse_errs,
                        init_logical_calls_with_format_repair=init_repair_calls,
                        init_http_attempts=init_http_attempts,
                        init_response_models=init_resp_models,
                        schedule_seed=schedule_seed,
                    )
                elif variant_name == "sync_mad":
                    b_metrics = run_sync_mad(
                        sample=sample,
                        honest_inputs=honest_inputs,
                        honest_evidence=honest_evidence,
                        local_obs_map=local_obs_map,
                        attack_plan=attack_plan,
                        honest_ids=honest_ids,
                        byzantine_ids=byz_ids,
                        llm_client_by_node=client_pool.map_for_nodes(honest_ids),
                        f=f,
                        config_id=task.qcfg.config_id,
                        seed=task.seed,
                        init_prompt_tokens=init_p_tok,
                        init_completion_tokens=init_c_tok,
                        init_parse_errors=init_parse_errs,
                        init_logical_calls_with_format_repair=init_repair_calls,
                        init_http_attempts=init_http_attempts,
                        init_response_models=init_resp_models,
                        schedule_seed=schedule_seed,
                        temperature=distributed_temperature,
                    )
                    cached_sync_mad = b_metrics
                elif variant_name == "mad_then_phase2":
                    b_metrics = run_mad_then_phase2(
                        sample=sample,
                        honest_inputs=honest_inputs,
                        honest_evidence=honest_evidence,
                        local_obs_map=local_obs_map,
                        attack_plan=attack_plan,
                        honest_ids=honest_ids,
                        byzantine_ids=byz_ids,
                        llm_client_by_node=client_pool.map_for_nodes(honest_ids),
                        f=f,
                        config_id=task.qcfg.config_id,
                        seed=task.seed,
                        init_prompt_tokens=init_p_tok,
                        init_completion_tokens=init_c_tok,
                        init_parse_errors=init_parse_errs,
                        init_logical_calls_with_format_repair=init_repair_calls,
                        init_http_attempts=init_http_attempts,
                        init_response_models=init_resp_models,
                        schedule_seed=schedule_seed,
                        temperature=distributed_temperature,
                        cached_mad_metrics=cached_sync_mad,
                        wait_mode=task.wait_mode,
                        tau=task.tau,
                        scheduler_mode="adversarial_async",
                    )
                elif variant_name in ("bla_weak_validity", "coordinate_wise_atsa"):
                    bla_key = (
                        sample.dataset,
                        sample.schema_name,
                        sample.sample_id,
                        n,
                        f,
                        task.seed,
                        model_tag,
                        nl_round,
                        dist_temp_round,
                        bla_prompt_hash,
                    )
                    cached_bla = caches.get_bla(bla_key)
                    if cached_bla is not None:
                        c_claims = {int(k): tuple(v) for k, v in cached_bla["honest_claims"].items()}
                        c_toks = (
                            int(cached_bla["prompt_tokens"]),
                            int(cached_bla["completion_tokens"]),
                            int(cached_bla["parse_errors"]),
                        )
                    else:
                        c_claims = None
                        c_toks = (0, 0, 0)

                    if variant_name == "bla_weak_validity":
                        b_metrics, h_claims, toks_out = run_bla_weak_validity(
                            sample=sample,
                            local_obs_map=local_obs_map,
                            attack_plan=attack_plan,
                            honest_ids=honest_ids,
                            byzantine_ids=byz_ids,
                            llm_client_by_node=client_pool.map_for_nodes(honest_ids),
                            n=n,
                            f=f,
                            config_id=task.qcfg.config_id,
                            seed=task.seed,
                            cached_honest_claims=c_claims,
                            cached_tokens=c_toks,
                            cached_meta=cached_bla,
                            schedule_seed=schedule_seed,
                            temperature=distributed_temperature,
                        )
                    else:
                        cw_tel: dict[str, Any] = {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "parse_errors": 0,
                            "logical_calls_with_format_repair": 0,
                            "http_attempts": 0,
                            "response_models": set(),
                        }

                        def _cw_refine_factory(
                            coord_idx: int, slot_name: str, coord_tree: RootedTree
                        ) -> dict[int, Any]:
                            rmap: dict[int, Any] = {}
                            for nid_c in honest_ids:
                                def _make_cw_ref(node_idx: int, c_i: int, s_name: str):
                                    def _cw_ref(
                                        t_obj: RootedTree,
                                        H_i: set[Any],
                                        E_safe: list[SafeEvidence],
                                        _rng: Any,
                                    ) -> Any:
                                        ordered = order_safe_evidence(E_safe)
                                        sorted_hi = tuple(sorted(str(u) for u in H_i))
                                        ev_hash = compute_evidence_hash(ordered)
                                        r_key = _make_refine_cache_key(
                                            dataset=sample.dataset,
                                            schema_name=sample.schema_name,
                                            sample_id=sample.sample_id,
                                            n=n,
                                            f=f,
                                            attack=attack_plan.attack,
                                            variant=f"coordinate_wise_atsa_c{c_i}_{s_name}",
                                            max_per_branch=None,
                                            seed=task.seed,
                                            model_tag=model_tag,
                                            node_id=node_idx,
                                            sorted_H_i=sorted_hi,
                                            evidence_hash=ev_hash,
                                            temperature=dist_temp_round,
                                            prompt_hash=refine_prompt_hash,
                                        )
                                        cached_r = caches.get_refine(r_key)
                                        if cached_r is not None:
                                            cw_tel["prompt_tokens"] += int(cached_r["prompt_tokens"])
                                            cw_tel["completion_tokens"] += int(cached_r["completion_tokens"])
                                            c_rep = int(
                                                cached_r.get("logical_calls_with_format_repair", 1)
                                            )
                                            c_http = int(
                                                cached_r.get(
                                                    "http_attempts",
                                                    cached_r.get("api_requests", c_rep),
                                                )
                                            )
                                            cw_tel["logical_calls_with_format_repair"] += c_rep
                                            cw_tel["http_attempts"] += c_http
                                            c_rm = str(cached_r.get("response_model", "") or "")
                                            if c_rm:
                                                cw_tel["response_models"].add(c_rm)
                                            if cached_r.get("parse_error"):
                                                cw_tel["parse_errors"] += 1
                                            return str(cached_r["vertex_id"])
                                        r_resp = client_pool.for_node(node_idx).llm_refine(
                                            local_obs=local_obs_map[node_idx],
                                            tree=t_obj,
                                            H_i=H_i,
                                            peer_evidence=ordered,
                                            f=f,
                                            constrain_to_Hi=True,
                                            temperature=distributed_temperature,
                                            log_context={
                                                "sample_id": sample.sample_id,
                                                "dataset": sample.dataset,
                                                "schema_name": sample.schema_name,
                                                "config_id": task.qcfg.config_id,
                                                "attack": attack_plan.attack,
                                                "variant": f"coordinate_wise_atsa_c{c_i}",
                                                "seed": task.seed,
                                                "node_id": node_idx,
                                            },
                                        )
                                        cw_tel["prompt_tokens"] += r_resp.prompt_tokens
                                        cw_tel["completion_tokens"] += r_resp.completion_tokens
                                        cw_tel["logical_calls_with_format_repair"] += int(
                                            r_resp.logical_calls_with_format_repair
                                        )
                                        cw_tel["http_attempts"] += int(r_resp.http_attempts)
                                        if r_resp.response_model:
                                            cw_tel["response_models"].add(str(r_resp.response_model))
                                        if r_resp.parse_error:
                                            cw_tel["parse_errors"] += 1
                                        caches.put_refine(
                                            r_key,
                                            {
                                                "dataset": sample.dataset,
                                                "schema_name": sample.schema_name,
                                                "sample_id": sample.sample_id,
                                                "n": n,
                                                "f": f,
                                                "attack": attack_plan.attack,
                                                "variant": f"coordinate_wise_atsa_c{c_i}_{s_name}",
                                                "max_per_branch": None,
                                                "seed": task.seed,
                                                "model_tag": model_tag,
                                                "node_id": node_idx,
                                                "sorted_H_i": list(sorted_hi),
                                                "evidence_hash": ev_hash,
                                                "temperature": dist_temp_round,
                                                "prompt_hash": refine_prompt_hash,
                                                "logical_calls_with_format_repair": int(
                                                    r_resp.logical_calls_with_format_repair
                                                ),
                                                "http_attempts": int(r_resp.http_attempts),
                                                "api_requests": int(r_resp.http_attempts),
                                                "response_model": r_resp.response_model,
                                                "vertex_id": r_resp.vertex_id,
                                                "projected_vertex": r_resp.projected_vertex,
                                                "rationale": r_resp.rationale,
                                                "raw_vertex": r_resp.raw_vertex,
                                                "parse_error": r_resp.parse_error,
                                                "prompt_tokens": r_resp.prompt_tokens,
                                                "completion_tokens": r_resp.completion_tokens,
                                                "latency_ms": round(r_resp.latency_ms, 2),
                                                "decoding_mode": r_resp.decoding_mode,
                                            },
                                        )
                                        return r_resp.vertex_id

                                    return _cw_ref

                                rmap[nid_c] = _make_cw_ref(nid_c, coord_idx, slot_name)
                            return rmap

                        b_metrics_raw, h_claims, toks_out = run_coordinate_wise_atsa(
                            sample=sample,
                            local_obs_map=local_obs_map,
                            honest_evidence=honest_evidence,
                            attack_plan=attack_plan,
                            honest_ids=honest_ids,
                            byzantine_ids=byz_ids,
                            llm_client_by_node=client_pool.map_for_nodes(honest_ids),
                            n=n,
                            f=f,
                            config_id=task.qcfg.config_id,
                            seed=task.seed,
                            cached_honest_claims=c_claims,
                            cached_tokens=c_toks,
                            cached_meta=cached_bla,
                            schedule_seed=schedule_seed,
                            temperature=distributed_temperature,
                            refine_fn_factory=_cw_refine_factory,
                        )
                        base_rep = (
                            b_metrics_raw.logical_calls_with_format_repair
                            if b_metrics_raw.logical_calls_with_format_repair is not None
                            else len(honest_ids)
                        )
                        base_http = (
                            b_metrics_raw.http_attempts
                            if b_metrics_raw.http_attempts is not None
                            else base_rep
                        )
                        b_metrics = BaselineMetrics(
                            variant=b_metrics_raw.variant,
                            decisions=b_metrics_raw.decisions,
                            safety_viol=b_metrics_raw.safety_viol,
                            agree_viol=b_metrics_raw.agree_viol,
                            cpd=b_metrics_raw.cpd,
                            leaf_acc=b_metrics_raw.leaf_acc,
                            deep_wrong_rate=b_metrics_raw.deep_wrong_rate,
                            honest_llm_calls=b_metrics_raw.honest_llm_calls,
                            honest_count=b_metrics_raw.honest_count,
                            prompt_tokens=b_metrics_raw.prompt_tokens + cw_tel["prompt_tokens"],
                            completion_tokens=b_metrics_raw.completion_tokens + cw_tel["completion_tokens"],
                            parse_errors=b_metrics_raw.parse_errors + cw_tel["parse_errors"],
                            total_messages=b_metrics_raw.total_messages,
                            sim_latency=b_metrics_raw.sim_latency,
                            byzantine_pollution_rate=b_metrics_raw.byzantine_pollution_rate,
                            logical_calls_with_format_repair=(
                                base_rep + int(cw_tel["logical_calls_with_format_repair"])
                            ),
                            http_attempts=base_http + int(cw_tel["http_attempts"]),
                            response_models=tuple(
                                sorted(
                                    set(b_metrics_raw.response_models)
                                    | set(cw_tel["response_models"])
                                )
                            ),
                            extra=b_metrics_raw.extra,
                        )

                    if cached_bla is None:
                        bla_init_rep = int(
                            b_metrics.extra.get(
                                "bla_init_logical_calls_with_format_repair",
                                len(honest_ids),
                            )
                        )
                        bla_init_http = int(
                            b_metrics.extra.get("bla_init_http_attempts", bla_init_rep)
                        )
                        bla_init_models = list(
                            b_metrics.extra.get("bla_init_response_models", [])
                        )
                        caches.put_bla(
                            bla_key,
                            {
                                "dataset": sample.dataset,
                                "schema_name": sample.schema_name,
                                "sample_id": sample.sample_id,
                                "n": n,
                                "f": f,
                                "seed": task.seed,
                                "model_tag": model_tag,
                                "response_models": bla_init_models,
                                "noise_level": nl_round,
                                "temperature": dist_temp_round,
                                "prompt_hash": bla_prompt_hash,
                                "honest_claims": {str(k): list(v) for k, v in h_claims.items()},
                                "prompt_tokens": toks_out[0],
                                "completion_tokens": toks_out[1],
                                "parse_errors": toks_out[2],
                                "logical_calls_with_format_repair": bla_init_rep,
                                "http_attempts": bla_init_http,
                                "api_requests": bla_init_http,
                            },
                        )
                elif variant_name in ("embedding_filter_krum_tm", "hcsc_embedding"):
                    b_metrics = run_embedding_filter_krum_tm(
                        sample=sample,
                        honest_inputs=honest_inputs,
                        honest_evidence=honest_evidence,
                        local_obs_map=local_obs_map,
                        attack_plan=attack_plan,
                        honest_ids=honest_ids,
                        byzantine_ids=byz_ids,
                        f=f,
                        config_id=task.qcfg.config_id,
                        seed=task.seed,
                        embedding_backend=embedding_backend,
                        use_free_llm=hcsc_free_llm,
                        llm_client_by_node=client_pool.map_for_nodes(honest_ids),
                        init_prompt_tokens=init_p_tok,
                        init_completion_tokens=init_c_tok,
                        init_parse_errors=init_parse_errs,
                        init_logical_calls_with_format_repair=init_repair_calls,
                        init_http_attempts=init_http_attempts,
                        init_response_models=init_resp_models,
                        schedule_seed=schedule_seed,
                        scope="quorum_nf",
                        temperature=distributed_temperature,
                    )
                elif variant_name == "centralized_oracle":
                    ora_key = (
                        sample.dataset,
                        sample.schema_name,
                        sample.sample_id,
                        task.seed,
                        client_pool.default_client.config.model,
                        oracle_temp_round,
                        init_prompt_hash,
                    )
                    cached_ora = caches.get_oracle(ora_key)
                    b_metrics, ora_entry = run_centralized_oracle(
                        sample=sample,
                        llm_client=client_pool.default_client,
                        config_id=task.qcfg.config_id,
                        seed=task.seed,
                        cached_oracle=cached_ora,
                        temperature=oracle_temperature,
                    )
                    if cached_ora is None:
                        ora_entry["prompt_hash"] = init_prompt_hash
                        ora_entry["temperature"] = oracle_temp_round
                        caches.put_oracle(ora_key, ora_entry)
                elif variant_name in ("centralized_zscore_heuristic", "zscore_heuristic"):
                    b_metrics = run_centralized_zscore_heuristic(sample)
                else:
                    raise ValueError(f"Unknown baseline variant {variant_name!r}.")

                delta_vs_nr = (b_metrics.cpd - nr_cpd_ref) if nr_cpd_ref is not None else 0.0
                b_dist_to_target = _mean_dist_to_targets(
                    tree, b_metrics.decisions.values(), attack_plan.attack_targets
                )
                b_delta_dist_vs_nr = (
                    (b_dist_to_target - nr_dist_ref)
                    if (b_dist_to_target is not None and nr_dist_ref is not None)
                    else None
                )
                lured_flag = bool(
                    structural_triggered
                    and b_dist_to_target is not None
                    and nr_dist_ref is not None
                    and b_metrics.variant not in ("centralized_oracle", "centralized_zscore_heuristic")
                    and b_dist_to_target < nr_dist_ref - 1e-12
                )
                cpd_degraded_flag = bool(
                    structural_triggered
                    and nr_cpd_ref is not None
                    and b_metrics.variant not in ("centralized_oracle", "centralized_zscore_heuristic")
                    and b_metrics.cpd < nr_cpd_ref - 1e-12
                )
                rec = {
                    "suite": task.suite,
                    "sample_id": sample.sample_id,
                    "dataset": sample.dataset,
                    "schema_name": sample.schema_name,
                    "config_id": task.qcfg.config_id,
                    "n": n,
                    "f": f,
                    "tau": task.tau,
                    "wait_mode": task.wait_mode,
                    "attack": attack_plan.attack,
                    "effective_attack": attack_plan.effective_attack,
                    "luring_mode": attack_plan.luring_mode,
                    "variant": b_metrics.variant,
                    "paradigm": _variant_paradigm(b_metrics.variant),
                    "max_per_branch": mpb,
                    "seed": task.seed,
                    "schedule_seed": schedule_seed,
                    "sample_seed": eff_sample_seed,
                    "distributed_temperature": distributed_temperature,
                    "oracle_temperature": oracle_temperature,
                    "no_init_cache": no_init_cache,
                    "model_tag": model_tag,
                    "response_models": list(b_metrics.response_models),
                    "noise_level": nl_round,
                    "ground_truth": sample.ground_truth,
                    "honest_count": b_metrics.honest_count,
                    "honest_wrong_count": honest_wrong_cnt,
                    "honest_wrong_frac": round(honest_wrong_frac, 4),
                    "replicate_vote_agreement": replicate_vote_agreement,
                    "safety_viol": b_metrics.safety_viol,
                    "agree_viol": b_metrics.agree_viol,
                    "triggered": False,
                    "structural_triggered": structural_triggered,
                    "clean_triggered": False,
                    "lca_honest_ge_tau": lca_honest_ge_tau,
                    "init_parse_errors": (
                        init_parse_errs
                        if b_metrics.variant != "centralized_zscore_heuristic"
                        else 0
                    ),
                    "cpd": round(b_metrics.cpd, 6),
                    "delta_cpd_vs_nr": round(delta_vs_nr, 6),
                    "attack_targets": list(attack_plan.attack_targets),
                    "mean_dist_to_attack_target": (
                        round(b_dist_to_target, 6) if b_dist_to_target is not None else None
                    ),
                    "delta_dist_to_target_vs_nr": (
                        round(b_delta_dist_vs_nr, 6) if b_delta_dist_vs_nr is not None else None
                    ),
                    "lured": lured_flag,
                    "cpd_degraded_vs_nr": cpd_degraded_flag,
                    "leaf_acc": round(b_metrics.leaf_acc, 6),
                    "deep_wrong_rate": round(b_metrics.deep_wrong_rate, 6),
                    "lca_init_depth": lca_init_depth,
                    "lca_xprime_depth": lca_init_depth,
                    "phase1_failure": False,
                    "byzantine_pollution_rate": round(b_metrics.byzantine_pollution_rate, 6),
                    "honest_dispersion": b_metrics.honest_dispersion,
                    "attack_shift": b_metrics.attack_shift,
                    "filter_failure_rate": b_metrics.filter_failure_rate,
                    "embedding_backend": b_metrics.embedding_backend,
                    "honest_llm_calls": b_metrics.honest_llm_calls,
                    "logical_calls_with_format_repair": (
                        int(b_metrics.logical_calls_with_format_repair)
                        if b_metrics.logical_calls_with_format_repair is not None
                        else (
                            b_metrics.honest_llm_calls
                            if b_metrics.variant != "centralized_zscore_heuristic"
                            else 0
                        )
                    ),
                    "http_attempts": (
                        int(b_metrics.http_attempts)
                        if b_metrics.http_attempts is not None
                        else (
                            b_metrics.honest_llm_calls
                            if b_metrics.variant != "centralized_zscore_heuristic"
                            else 0
                        )
                    ),
                    "raw_api_requests": (
                        int(b_metrics.http_attempts)
                        if b_metrics.http_attempts is not None
                        else (
                            b_metrics.honest_llm_calls
                            if b_metrics.variant != "centralized_zscore_heuristic"
                            else 0
                        )
                    ),
                    "avg_llm_calls_per_honest": round(
                        b_metrics.honest_llm_calls / max(1, b_metrics.honest_count), 4
                    ),
                    "refine_calls": 0,
                    "phase2_refine_calls": 0,
                    "refine_cache_hits": 0,
                    "prompt_tokens": b_metrics.prompt_tokens,
                    "completion_tokens": b_metrics.completion_tokens,
                    "total_tokens": b_metrics.prompt_tokens + b_metrics.completion_tokens,
                    "total_messages": b_metrics.total_messages,
                    "sim_latency": round(b_metrics.sim_latency, 4),
                    "parse_errors": b_metrics.parse_errors,
                    "honest_inputs": {str(k): str(v) for k, v in honest_inputs.items()},
                    "decisions": {str(k): str(v) for k, v in b_metrics.decisions.items()},
                    "extra": b_metrics.extra,
                }

            with summary_lock:
                _append_jsonl(summary_path, rec)
                new_records.append(rec)
                completed_keys.add(_summary_key(rec))

        elapsed = time.perf_counter() - t_task0
        with print_lock:
            stats_counters["done_tasks"] += 1
            stats_counters["refine_cache_hits"] += task_cache_hits
            stats_counters["refine_api_calls"] += task_api_calls
            cpd_str = (
                f"NR={nr_cpd_ref:.3f}->ATSA={atsa_cpd_ref:.3f}"
                if nr_cpd_ref is not None and atsa_cpd_ref is not None
                else f"vars={len(pending_variants)}"
            )
            print(
                f"[{stats_counters['done_tasks']}/{total_tasks}] {task.suite} | "
                f"{sample.sample_id} ({sample.schema_name}) | {task.qcfg.config_id} "
                f"tau={task.tau} {task.wait_mode} nl={nl_round} | {task.attack} | "
                f"{cpd_str} | ref_hits={task_cache_hits} api={task_api_calls} | {elapsed:.1f}s",
                flush=True,
            )

    grouped_tasks: dict[tuple[Any, ...], list[SuiteTask]] = {}
    for t in all_tasks:
        gk = (
            t.sample.dataset,
            t.sample.schema_name,
            t.sample.sample_id,
            t.qcfg.config_id,
            t.seed,
            t.attack,
            t.noise_level,
        )
        grouped_tasks.setdefault(gk, []).append(t)

    ordered_groups = list(grouped_tasks.values())
    for grp in ordered_groups:
        grp.sort(key=lambda t: (0 if t.suite == "main" else 1, -t.tau, t.wait_mode))

    def _run_group(grp: list[SuiteTask]) -> None:
        for t in grp:
            _run_one_task(t)

    if concurrency > 1 and len(ordered_groups) > 1:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(ordered_groups))) as pool:
            list(pool.map(_run_group, ordered_groups))
    else:
        for grp in ordered_groups:
            _run_group(grp)

    all_records = existing_records + new_records
    # Falsifiable Lemma 3 check: whenever depth(LCA(X_H)) >= tau, triggered MUST be False (0 triggers).
    atsa_p1_recs = [
        r
        for r in all_records
        if str(r.get("variant", "")).startswith("atsa_")
    ]
    lemma3_eligible = [r for r in atsa_p1_recs if r.get("lca_honest_ge_tau")]
    triggers_when_lca_ge_tau = sum(1 for r in lemma3_eligible if r.get("triggered"))
    triggers_when_lca_ge_tau_spam = sum(
        1 for r in lemma3_eligible if r.get("attack") == "trigger_spam" and r.get("triggered")
    )

    total_elapsed = time.perf_counter() - t0
    call_records = _load_jsonl(calls_log_path)
    mode_counts = Counter(str(r.get("decoding_mode", "unknown")) for r in call_records)
    obs_raw_models = sorted(
        {str(r.get("response_model", "")).strip() for r in call_records if str(r.get("response_model", "")).strip()}
    )
    obs_canon_models = sorted({normalize_model_id(m) for m in obs_raw_models if normalize_model_id(m)})
    model_consistent_wave = client_pool.model_tag.startswith("hetero:") or len(obs_canon_models) <= 1

    print(
        f"[benchmark] Completed suite={suite} in {total_elapsed:.1f}s | "
        f"new_records={len(new_records)} | total_records={len(all_records)} | "
        f"refine_cache_hits={stats_counters['refine_cache_hits']} | "
        f"refine_api_calls={stats_counters['refine_api_calls']} | "
        f"triggers_when_lca_ge_tau={triggers_when_lca_ge_tau}/{len(lemma3_eligible)} "
        f"(trigger_spam={triggers_when_lca_ge_tau_spam}) | "
        f"model_consistency_ok={model_consistent_wave} (canonical={obs_canon_models}) | "
        f"decoding_modes={dict(mode_counts)}",
        flush=True,
    )

    return {
        "suite": suite,
        "total_records": len(all_records),
        "new_records": len(new_records),
        "excluded_pilot_ids_count": len(excluded_ids),
        "refine_cache_hits": stats_counters["refine_cache_hits"],
        "refine_api_calls": stats_counters["refine_api_calls"],
        "lemma3_eligible_runs": len(lemma3_eligible),
        "triggers_when_lca_ge_tau": triggers_when_lca_ge_tau,
        "triggers_when_lca_ge_tau_trigger_spam": triggers_when_lca_ge_tau_spam,
        "model_consistency_ok": model_consistent_wave,
        "observed_response_models": obs_raw_models,
        "observed_canonical_models": obs_canon_models,
        "decoding_mode_counts": dict(mode_counts),
        "summary_path": str(summary_path),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run full ATSA publication benchmarks. "
            "Seed roles: --sample-seed fixes dataset sampling; --seeds varies shard split, "
            "async network schedule, and equivocation; --no-init-cache measures live LLM inference variance."
        )
    )
    parser.add_argument(
        "--suite",
        choices=SUITE_CHOICES,
        default="main",
        help="Benchmark suite: main, pareto, attacks, slack, luring_frontier, or all.",
    )
    parser.add_argument(
        "--dataset",
        choices=("dbpedia", "rcaeval", "both"),
        default="both",
        help="Dataset selection (default: both).",
    )
    parser.add_argument(
        "--rcaeval-schema",
        choices=("both", "T_A", "T_B"),
        default="both",
        help="RCAEval schema(s) (default: both).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override sample limit per dataset (defaults depend on --suite).",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=None,
        help="Optional comma-separated n:f override (e.g., 5:1,7:1).",
    )
    parser.add_argument(
        "--attacks",
        type=str,
        default=None,
        help="Optional comma-separated attack override (supports adaptive_luring).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44",
        help="Protocol/shard/async-scheduler random seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Dataset stratified-sampling seed matching preregistration_manifest.json (default: 42).",
    )
    parser.add_argument(
        "--max-per-branch",
        type=int,
        default=1,
        help="Explicit max_per_branch for atsa_balanced token-compression ablation matching preregistration_manifest.json (default: 1).",
    )
    parser.add_argument(
        "--distributed-temperature",
        type=float,
        default=0.3,
        help="LLM decoding temperature for honest nodes in distributed protocols (default: 0.3).",
    )
    parser.add_argument(
        "--oracle-temperature",
        type=float,
        default=0.0,
        help="LLM decoding temperature for centralized_oracle reference (default: 0.0).",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=("sentence_transformers", "openai_embeddings", "tfidf_svd", "auto"),
        default="sentence_transformers",
        help="Pinned embedding backend for embedding_filter_krum_tm (default: sentence_transformers; no silent fallback to tfidf_svd).",
    )
    parser.add_argument(
        "--hcsc-free-llm",
        action="store_true",
        help="Call dedicated free-text LLM diagnosis for embedding_filter_krum_tm.",
    )
    parser.add_argument(
        "--exclude-ids-from",
        nargs="+",
        default=None,
        help="One or more Pilot JSONL paths or directories whose sample_ids MUST be excluded (zero holdout leak).",
    )
    parser.add_argument(
        "--no-init-cache",
        action="store_true",
        help="Disable LLM caches so every seed issues independent live LLM calls (inference variance mode).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing full_summary.jsonl and caches.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/full_benchmark",
        help="Output directory for JSONL summaries and caches.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Concurrent sample groups outside AsyncNetwork (default: 2).",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Optional .env file path.",
    )
    parser.add_argument(
        "--heterogeneous-config",
        type=str,
        default=None,
        help="Optional YAML file mapping node_id -> distinct LLM endpoints/models.",
    )
    parser.add_argument(
        "--allow-model-drift",
        action="store_true",
        help="Warn instead of aborting mid-run if server response_model changes canonically.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help=(
            "Strict dev smoke-test mode: excludes BOTH holdout_sample_ids AND excluded_pilot_ids "
            "from --manifest-path and hard-asserts 0 overlap with both."
        ),
    )
    parser.add_argument(
        "--dev-allow-pilot",
        action="store_true",
        help=(
            "With --dev, allow sampling from pre-excluded pilot IDs when a dataset has 0 remaining "
            "non-holdout non-pilot cases (still strictly forbids all holdout_sample_ids)."
        ),
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default="preregistration_manifest.json",
        help="Manifest path used by --dev mode (default: preregistration_manifest.json).",
    )
    parser.add_argument(
        "--expected-models-file",
        type=str,
        default="config/expected_models.json",
        help="Optional verified expected_canonical_model JSON file (default: config/expected_models.json).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_full_benchmark(
        suite=args.suite,
        dataset=args.dataset,
        rcaeval_schema=args.rcaeval_schema,
        limit=args.limit,
        configs=parse_configs(args.configs) if args.configs else None,
        attacks=parse_attacks(args.attacks) if args.attacks else None,
        seeds=parse_seeds(args.seeds),
        sample_seed=args.sample_seed,
        max_per_branch=args.max_per_branch,
        distributed_temperature=args.distributed_temperature,
        oracle_temperature=args.oracle_temperature,
        embedding_backend=args.embedding_backend,
        hcsc_free_llm=args.hcsc_free_llm,
        exclude_ids_from=args.exclude_ids_from,
        no_init_cache=args.no_init_cache,
        resume=args.resume,
        results_dir=args.results_dir,
        concurrency=args.concurrency,
        env_file=args.env_file,
        heterogeneous_config=args.heterogeneous_config,
        allow_model_drift=args.allow_model_drift,
        dev_mode=args.dev,
        dev_allow_pilot=args.dev_allow_pilot,
        manifest_path=args.manifest_path,
        expected_models_path=args.expected_models_file,
    )


if __name__ == "__main__":
    main()
