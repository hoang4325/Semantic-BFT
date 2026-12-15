"""Verify live LLM endpoints through real ClientPool using non-holdout dev prompts.

Writes observed canonical model IDs, 429 rates, throughput (req/s), and ``verified_in_code`` flags
to ``config/expected_models.json`` without touching any Holdout or Pilot dataset samples.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_full_benchmark import load_client_pool
from src.llm_client import LLMClient, normalize_model_id
from src.tree_ops import RootedTree

_DEV_SYNTHETIC_TREE = RootedTree(
    vertices={"ROOT", "Alpha", "Beta"},
    edges=[("ROOT", "Alpha"), ("ROOT", "Beta")],
    root="ROOT",
)
_DEV_SCHEMA_TEXT = "ROOT -> Alpha, Beta\nLeaves: Alpha, Beta"
_DEV_PROMPTS: tuple[str, ...] = (
    "Synthetic endpoint probe 1 (non-holdout): local telemetry reports signal Alpha.",
    "Synthetic endpoint probe 2 (non-holdout): local telemetry reports signal Beta.",
    "Synthetic endpoint probe 3 (non-holdout): local telemetry reports signal Alpha.",
)


def _discover_models_from_manifest(manifest_path: Path) -> list[str]:
    if not manifest_path.is_file():
        return []
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    models: list[str] = []
    primary = str(doc.get("model_id", "")).strip()
    if primary and primary != "unset":
        models.append(primary)
    for item in doc.get("co_primary_open_models") or ():
        mid = str(item.get("model_id", "") if isinstance(item, Mapping) else item).strip()
        if mid and mid not in models:
            models.append(mid)
    return models


def verify_endpoints(
    models: Sequence[str] | None = None,
    *,
    num_requests: int = 3,
    env_file: str | Path | None = ".env",
    model_env_map: Mapping[str, str | Path] | None = None,
    manifest_path: str | Path = "preregistration_manifest.json",
    output_path: str | Path = "config/expected_models.json",
    injected_clients: Mapping[str, LLMClient] | None = None,
) -> dict[str, Any]:
    """Probe each model through real ClientPool on synthetic non-holdout dev prompts."""
    if num_requests < 1:
        raise ValueError(f"num_requests must be >= 1, got {num_requests}.")

    target_models = list(models) if models else _discover_models_from_manifest(Path(manifest_path))
    if not target_models:
        raise ValueError("No models specified and none found in manifest.")

    results_by_model: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="atsa_verify_") as tmp_dir:
        for mid in target_models:
            log_p = Path(tmp_dir) / f"verify_{abs(hash(mid))}.jsonl"
            env_for_model = (model_env_map or {}).get(mid, env_file)
            prev_env_model = os.environ.get("LLM_MODEL")
            injected = (injected_clients or {}).get(mid)

            t0 = time.perf_counter()
            observed_raw: list[str] = []
            latencies_s: list[float] = []
            http_attempts_total = 0
            succeeded = 0
            rate_429 = 0
            error_msg: str | None = None

            try:
                if injected is None:
                    # Override LLM_MODEL only when calling through env_file so ClientPool targets `mid`
                    # without mutating the user's .env file on disk.
                    env_p = Path(env_for_model) if env_for_model is not None else None
                    if env_p is not None and not env_p.is_file():
                        raise FileNotFoundError(f"Env file not found: '{env_p}'.")
                    # Load ClientPool with fail_on_model_drift=True and NO pre-existing expected_models_path.
                    pool = load_client_pool(
                        log_path=log_p,
                        seed=42,
                        env_file=env_p,
                        fail_on_model_drift=True,
                        expected_models_path=None,
                    )
                    # If the env file specifies a different model than `mid`, create a client targeting `mid`
                    # on the same endpoint config so all models are tested faithfully.
                    if pool.default_client.config.model != mid:
                        cfg_dict = {
                            "base_url": pool.default_client.config.base_url,
                            "api_key": pool.default_client.config.api_key,
                            "model": mid,
                            "timeout_sec": pool.default_client.config.timeout_sec,
                            "max_retries": min(2, pool.default_client.config.max_retries),
                            "request_delay_sec": pool.default_client.config.request_delay_sec,
                            "max_tokens": min(256, pool.default_client.config.max_tokens),
                            "temperature": 0.0,
                            "reasoning_effort": pool.default_client.config.reasoning_effort,
                        }
                        from src.llm_client import LLMConfig

                        pool = load_client_pool(
                            log_path=log_p,
                            seed=42,
                            injected_client=LLMClient(
                                config=LLMConfig(**cfg_dict),
                                log_path=log_p,
                                seed=42,
                                fail_on_model_drift=True,
                            ),
                        )
                else:
                    pool = load_client_pool(
                        log_path=log_p,
                        seed=42,
                        injected_client=injected,
                        fail_on_model_drift=True,
                        expected_models_path=None,
                    )

                client = pool.default_client
                for req_idx in range(num_requests):
                    obs = _DEV_PROMPTS[req_idx % len(_DEV_PROMPTS)]
                    rt0 = time.perf_counter()
                    resp = client.llm_init(
                        local_obs=obs,
                        tree_schema=_DEV_SCHEMA_TEXT,
                        tree=_DEV_SYNTHETIC_TREE,
                        temperature=0.0,
                        log_context={
                            "sample_id": f"dev_probe_{req_idx}",
                            "dataset": "dev_probe",
                            "schema_name": "synthetic_2leaf",
                            "config_id": "probe",
                            "attack": "none",
                            "variant": "verify_endpoints",
                            "seed": 42,
                            "node_id": 0,
                        },
                    )
                    latencies_s.append(time.perf_counter() - rt0)
                    http_attempts_total += int(resp.http_attempts)
                    if resp.response_model:
                        observed_raw.append(str(resp.response_model))
                    succeeded += 1

                rate_429 = int(getattr(client, "_rate_limit_429_count", 0))
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {str(exc)[:240]}"
                if injected is not None:
                    rate_429 = int(getattr(injected, "_rate_limit_429_count", 0))
            finally:
                if prev_env_model is None:
                    os.environ.pop("LLM_MODEL", None)
                else:
                    os.environ["LLM_MODEL"] = prev_env_model

            elapsed = max(1e-6, time.perf_counter() - t0)
            canon_set = sorted({normalize_model_id(m) for m in observed_raw if normalize_model_id(m)})
            verified = bool(succeeded == num_requests and len(canon_set) == 1 and error_msg is None)
            expected_canon = canon_set[0] if len(canon_set) == 1 else None
            denom_http = max(1, http_attempts_total + rate_429) if http_attempts_total == 0 else http_attempts_total
            rate_429_frac = (rate_429 / float(denom_http)) if denom_http > 0 else 0.0

            results_by_model[mid] = {
                "model_id": mid,
                "verified_in_code": verified,
                "expected_canonical_model": expected_canon,
                "observed_response_models": sorted(set(observed_raw)),
                "observed_canonical_models": canon_set,
                "requests_attempted": num_requests,
                "requests_succeeded": succeeded,
                "http_attempts_total": http_attempts_total,
                "rate_limit_429_count": rate_429,
                "rate_limit_429_rate": round(rate_429_frac, 4),
                "throughput_req_per_sec": round(succeeded / elapsed, 4),
                "mean_latency_sec": round(sum(latencies_s) / len(latencies_s), 4) if latencies_s else None,
                "error": error_msg,
            }
            print(
                f"[verify_endpoints] {mid} | verified={verified} | canonical={expected_canon} | "
                f"ok={succeeded}/{num_requests} | 429_rate={rate_429_frac:.2%} | "
                f"req/s={results_by_model[mid]['throughput_req_per_sec']:.2f}"
                + (f" | err={error_msg}" if error_msg else ""),
                flush=True,
            )

    out_p = Path(output_path)
    existing_encoder: dict[str, Any] | None = None
    if out_p.is_file():
        try:
            prev_payload = json.loads(out_p.read_text(encoding="utf-8"))
            if isinstance(prev_payload.get("embedding_encoder"), dict):
                existing_encoder = prev_payload["embedding_encoder"]
        except (OSError, json.JSONDecodeError):
            existing_encoder = None

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "probe_type": "synthetic_non_holdout_dev_prompt_via_ClientPool",
        "num_requests_per_model": int(num_requests),
        "models": results_by_model,
    }
    if existing_encoder is not None:
        payload["embedding_encoder"] = existing_encoder
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify live LLM endpoints via real ClientPool and write config/expected_models.json."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model IDs to verify (defaults to model_id + co_primary_open_models from manifest).",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=3,
        help="Number of non-holdout dev probe requests per model (default: 3).",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Default .env file with LLM_BASE_URL / LLM_API_KEY (default: .env).",
    )
    parser.add_argument(
        "--model-env-map",
        type=str,
        default=None,
        help="Optional JSON file mapping model_id -> env_file path for multi-provider probing.",
    )
    parser.add_argument(
        "--manifest-path",
        type=str,
        default="preregistration_manifest.json",
        help="Manifest path used when --models is omitted.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="config/expected_models.json",
        help="Output JSON path (default: config/expected_models.json).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    m_env_map = None
    if args.model_env_map:
        m_env_map = json.loads(Path(args.model_env_map).read_text(encoding="utf-8"))
    verify_endpoints(
        models=args.models,
        num_requests=args.num_requests,
        env_file=args.env_file,
        model_env_map=m_env_map,
        manifest_path=args.manifest_path,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
