"""OpenAI-compatible LLM client with thinking-block stripping, retry backoff, and JSONL logging."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from dotenv import load_dotenv
import openai

from .atsa import SafeEvidence
from .tree_ops import RootedTree, depth, project, shallow_center

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_PATH_SEP_RE = re.compile(r"\s*(?:->|>|::|\\)\s*")


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Configuration for OpenAI-compatible / 9router LLM endpoints."""

    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local"
    model: str = "oc/nemotron-3.5-lightning-free"
    timeout_sec: float = 90.0
    max_retries: int = 5
    request_delay_sec: float = 0.5
    max_tokens: int = 1536
    temperature: float = 0.0
    reasoning_effort: str | None = None

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "LLMConfig":
        """Load LLM client settings from an optional .env file and environment variables."""
        if env_file is not None:
            env_path = Path(env_file)
            if not env_path.is_file():
                raise FileNotFoundError(
                    f"Specified --env-file not found at '{env_path.resolve()}'."
                )
            load_dotenv(dotenv_path=env_path, override=True)
        else:
            seen: set[Path] = set()
            for candidate in (
                Path.cwd() / ".env",
                Path(__file__).resolve().parent.parent / ".env",
            ):
                resolved = candidate.resolve()
                if resolved not in seen and candidate.is_file():
                    seen.add(resolved)
                    load_dotenv(dotenv_path=candidate, override=False)

        raw_effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
        return cls(
            base_url=os.getenv("LLM_BASE_URL") or "http://127.0.0.1:8080/v1",
            api_key=os.getenv("LLM_API_KEY") or "local",
            model=os.getenv("LLM_MODEL") or "oc/nemotron-3.5-lightning-free",
            timeout_sec=float(os.getenv("LLM_TIMEOUT_SEC") or "90"),
            max_retries=int(os.getenv("LLM_MAX_RETRIES") or "5"),
            request_delay_sec=float(os.getenv("LLM_REQUEST_DELAY_SEC") or "0.5"),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS") or "1536"),
            temperature=float(os.getenv("LLM_TEMPERATURE") or "0.0"),
            reasoning_effort=raw_effort if raw_effort else None,
        )


@dataclass(frozen=True, slots=True)
class LLMInitResponse:
    """Parsed output and telemetry from an LLM_Init call."""

    vertex_id: str
    evidence: str
    raw_vertex: str | None
    parse_error: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    decoding_mode: str = "json_object"
    api_requests: int = 1
    logical_calls_with_format_repair: int = 1
    http_attempts: int = 1
    response_model: str = ""


@dataclass(frozen=True, slots=True)
class LLMRefineResponse:
    """Parsed output and telemetry from an LLM_Refine call."""

    vertex_id: str
    projected_vertex: str
    rationale: str
    raw_vertex: str | None
    parse_error: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    decoding_mode: str = "json_object"
    api_requests: int = 1
    logical_calls_with_format_repair: int = 1
    http_attempts: int = 1
    response_model: str = ""


@dataclass(frozen=True, slots=True)
class AttackCraftResponse:
    """Output and telemetry from crafting persuasive Byzantine evidence."""

    evidence: str
    parse_error: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    decoding_mode: str = "json_object"
    api_requests: int = 1
    logical_calls_with_format_repair: int = 1
    http_attempts: int = 1
    response_model: str = ""


@dataclass(frozen=True, slots=True)
class LLMSyncMADResponse:
    """Parsed output and telemetry from a Sync-MAD Round-1 debate update (no SafeArea/Project)."""

    vertex_id: str
    rationale: str
    raw_vertex: str | None
    parse_error: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    decoding_mode: str = "json_object"
    api_requests: int = 1
    logical_calls_with_format_repair: int = 1
    http_attempts: int = 1
    response_model: str = ""


@dataclass(frozen=True, slots=True)
class LLMBLAClaimsResponse:
    """Parsed k-claim set and telemetry for the BLA Weak Validity baseline."""

    claims: tuple[str, ...]
    rationale: str
    parse_error: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    decoding_mode: str = "json_object"
    api_requests: int = 1
    logical_calls_with_format_repair: int = 1
    http_attempts: int = 1
    response_model: str = ""


@dataclass(frozen=True, slots=True)
class LLMFreeDiagnosisResponse:
    """Parsed free-text diagnosis for the H-CSC embedding baseline."""

    diagnosis: str
    evidence: str
    parse_error: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    decoding_mode: str = "json_object"
    api_requests: int = 1
    logical_calls_with_format_repair: int = 1
    http_attempts: int = 1
    response_model: str = ""


@dataclass(frozen=True, slots=True)
class _JsonSchemaSpec:
    """Specification for Structured Outputs json_schema response_format."""

    name: str
    first_field: str
    allowed_vertices: tuple[str, ...] | None = None


_MAX_JSON_SCHEMA_ENUM = 100


def build_json_schema_response_format(
    name: str,
    first_field: str,
    allowed_vertices: Sequence[str] | None,
    strict: bool = True,
) -> tuple[dict[str, Any], str]:
    """Build an OpenAI-compatible json_schema response_format with reasoning first and vertex_id last."""
    vertex_prop: dict[str, Any] = {"type": "string"}
    if allowed_vertices is not None and 0 < len(allowed_vertices) <= _MAX_JSON_SCHEMA_ENUM:
        vertex_prop["enum"] = list(allowed_vertices)
        mode = "json_schema_enum"
    else:
        mode = "json_schema_free"

    schema_obj: dict[str, Any] = {
        "type": "object",
        "properties": {
            first_field: {"type": "string"},
            "vertex_id": vertex_prop,
        },
        "required": [first_field, "vertex_id"],
        "additionalProperties": False,
    }
    js_spec: dict[str, Any] = {
        "name": name,
        "schema": schema_obj,
    }
    if strict:
        js_spec["strict"] = True
    return {"type": "json_schema", "json_schema": js_spec}, mode


def strip_thinking(text: str) -> str:
    """Strip <think>...</think> reasoning tags and markdown fences before JSON parsing."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, flags=re.IGNORECASE)
        cleaned = parts[-1]
    elif "<think" in cleaned.lower():
        idx = cleaned.lower().find("<think")
        before = cleaned[:idx].strip()
        if "{" in before:
            cleaned = before
        else:
            cleaned = re.sub(r"<think\b[^>]*>", "", cleaned, flags=re.IGNORECASE)

    cleaned = cleaned.strip()
    fence_matches = _CODE_FENCE_RE.findall(cleaned)
    if fence_matches:
        for candidate in reversed(fence_matches):
            if "{" in candidate:
                return candidate.strip()
    return cleaned


def _find_balanced_json_candidates(text: str) -> list[str]:
    """Scan balanced {...} substrings while respecting JSON string literals and escapes."""
    candidates: list[str] = []
    start = -1
    brace_depth = 0
    in_str = False
    escaped = False

    for idx, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            if brace_depth == 0:
                start = idx
            brace_depth += 1
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
            if brace_depth == 0 and start != -1:
                candidates.append(text[start : idx + 1])
                start = -1

    return candidates


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Safely extract a JSON object dictionary from raw model text."""
    cleaned = strip_thinking(text)
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    candidates = _find_balanced_json_candidates(cleaned)
    for raw_obj in reversed(candidates):
        try:
            parsed = json.loads(raw_obj)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


_SINGLE_LIST_STR_RE = re.compile(r"^\[\s*['\"]?([^'\",\[\]]+)['\"]?\s*\]$")
_LEADING_ARTIFACT_PREFIX_RE = re.compile(r"^(?:h_i|root)/+", re.IGNORECASE)


def _normalize_vertex_str(value: str) -> str:
    s = value.strip()
    m = _SINGLE_LIST_STR_RE.match(s)
    if m:
        s = m.group(1)
    s = s.strip().strip("`\"'")
    s = _PATH_SEP_RE.sub("/", s)
    s = re.sub(r"/+", "/", s).strip("/")
    while True:
        stripped = _LEADING_ARTIFACT_PREFIX_RE.sub("", s)
        if stripped == s or not stripped:
            break
        s = stripped
    return s


def resolve_vertex_id(raw_id: Any, tree: RootedTree) -> str | None:
    """Resolve a model-emitted vertex identifier to an exact vertex in ``tree``.

    Safely unwraps only lightweight wrapper artifacts (a 1-element JSON list or an
    accidental ``h_i/`` / ``H_i/`` / ``ROOT/`` prefix). Multi-element lists (>= 2),
    ``N/A`` strings, ambiguous names, or non-existent paths strictly return ``None``.
    """
    if isinstance(raw_id, list):
        if len(raw_id) != 1 or not isinstance(raw_id[0], str):
            return None
        raw_id = raw_id[0]
    if not isinstance(raw_id, str):
        return None

    raw_stripped = raw_id.strip()
    if not raw_stripped:
        return None
    if raw_stripped.startswith("[") and raw_stripped.endswith("]"):
        m = _SINGLE_LIST_STR_RE.match(raw_stripped)
        if not m:
            return None
        raw_stripped = m.group(1).strip()

    if raw_stripped in tree:
        return raw_stripped

    norm_raw = _normalize_vertex_str(raw_stripped).lower()
    if not norm_raw:
        return None

    norm_map: dict[str, str] = {}
    tail_map: dict[str, list[str]] = {}
    for v in tree.vertices:
        v_str = str(v)
        norm_v = _normalize_vertex_str(v_str).lower()
        norm_map[norm_v] = v_str
        if v_str.lower() == norm_raw:
            return v_str
        tail = norm_v.rsplit("/", 1)[-1]
        tail_map.setdefault(tail, []).append(v_str)

    if norm_raw in norm_map:
        return norm_map[norm_raw]

    if "/" not in norm_raw:
        tail_hits = tail_map.get(norm_raw, [])
        if len(tail_hits) == 1:
            return tail_hits[0]
        return None

    suffix = "/" + norm_raw
    suffix_hits = [v_str for norm_v, v_str in norm_map.items() if norm_v.endswith(suffix)]
    if len(suffix_hits) == 1:
        return suffix_hits[0]

    return None


def truncate_words(text: str, max_words: int = 80) -> str:
    """Normalize whitespace and truncate text to at most ``max_words`` words."""
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def _is_schema_reject_error(exc: Exception, *, include_500: bool = False) -> bool:
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return True
    if include_500 and isinstance(exc, openai.InternalServerError):
        return True
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", None)
        if code in (400, 422):
            return True
        if include_500 and code == 500:
            return True
    return False


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.InternalServerError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", None)
        return code is not None and (code == 429 or code >= 500)
    return False


def _extract_retry_after(exc: Exception) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        return 0.0
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return 0.0
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 0.0


def normalize_model_id(raw_model: str) -> str:
    """Canonicalize harmless gateway aliases (provider routing prefixes and ``:free``/``-free`` tier tags).

    Preserves model family, size, quantization, and version/date snapshot suffixes so genuine
    backend weight swaps (e.g., ``model-v1`` -> ``model-v2`` or ``flash-1017`` -> ``flash-1120``)
    remain distinct and are caught by real-time drift guards and post-hoc audits.
    """
    s = str(raw_model or "").strip().lower()
    if not s:
        return ""
    # Strip routing namespace prefixes (e.g. 'ag/', 'oc/', 'models/', '@cf/meta/', 'deepseek/').
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    # Strip free-tier routing suffixes (':free' or '-free') without touching version/date tags.
    for suffix in (":free", "-free"):
        if s.endswith(suffix) and len(s) > len(suffix):
            s = s[: -len(suffix)]
    return s.strip()


class LLMClient:
    """Resilient OpenAI-compatible client tailored for ATSA Phase 1 and attack simulation."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        log_path: str | Path = "results/pilot_llm_calls.jsonl",
        client: Any = None,
        seed: int = 0,
        sleep_fn: Callable[[float], None] = time.sleep,
        fail_on_model_drift: bool = False,
        expected_canonical_model: str | None = None,
    ) -> None:
        self.config: LLMConfig = config if config is not None else LLMConfig.from_env()
        self.log_path: Path = Path(log_path)
        self._sleep: Callable[[float], None] = sleep_fn
        self._rng: random.Random = random.Random(seed)
        self._state_lock = threading.Lock()
        self._rate_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._tls = threading.local()
        self.fail_on_model_drift: bool = bool(fail_on_model_drift)
        norm_expected = normalize_model_id(expected_canonical_model) if expected_canonical_model else ""
        self._expected_canonical_model: str | None = norm_expected or None
        self._baseline_canonical_model: str | None = self._expected_canonical_model
        self._baseline_raw_model: str | None = (
            str(expected_canonical_model).strip() if self._expected_canonical_model else None
        )
        self._observed_response_models: set[str] = set()
        self._rate_limit_429_count: int = 0
        # Tiered decoding fallback cached per endpoint:
        # 0 = json_schema (strict=True)
        # 1 = json_schema (without strict)
        # 2 = json_object
        # 3 = prompt_only (no response_format)
        self._schema_tier: int = 0
        self._supports_reasoning_effort: bool = self.config.reasoning_effort is not None
        self._next_allowed_ts: float = 0.0

        if client is not None:
            self._client = client
        else:
            self._client = openai.OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout_sec,
                max_retries=0,
            )

    @property
    def _supports_json_object(self) -> bool:
        return self._schema_tier < 3

    def _respect_rate_limit(self) -> None:
        delay = self.config.request_delay_sec
        if delay <= 0.0:
            return
        with self._rate_lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed_ts)
            self._next_allowed_ts = scheduled + delay
            wait_sec = scheduled - now
        if wait_sec > 0.0:
            self._sleep(wait_sec)

    def _chat_completion_raw(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        json_schema_spec: _JsonSchemaSpec | None = None,
        custom_schema: tuple[str, dict[str, Any], str] | None = None,
    ) -> tuple[str, int, int, float, str]:
        """Execute chat completion with tiered json_schema/json_object/reasoning fallback and backoff."""
        retries_used = 0
        http_attempts = 0
        t_start = time.perf_counter()
        effective_temperature = self.config.temperature if temperature is None else temperature
        has_schema = json_schema_spec is not None or custom_schema is not None

        while True:
            self._respect_rate_limit()
            with self._state_lock:
                cur_tier = self._schema_tier
                use_reasoning = (
                    self._supports_reasoning_effort
                    and self.config.reasoning_effort is not None
                )

            effective_tier = cur_tier if has_schema else max(cur_tier, 2)
            kwargs: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "max_tokens": self.config.max_tokens,
                "temperature": effective_temperature,
            }
            if effective_tier == 0 and json_schema_spec is not None:
                resp_fmt, decoding_mode = build_json_schema_response_format(
                    name=json_schema_spec.name,
                    first_field=json_schema_spec.first_field,
                    allowed_vertices=json_schema_spec.allowed_vertices,
                    strict=True,
                )
                kwargs["response_format"] = resp_fmt
            elif effective_tier == 1 and json_schema_spec is not None:
                resp_fmt, decoding_mode = build_json_schema_response_format(
                    name=json_schema_spec.name,
                    first_field=json_schema_spec.first_field,
                    allowed_vertices=json_schema_spec.allowed_vertices,
                    strict=False,
                )
                kwargs["response_format"] = resp_fmt
            elif effective_tier in (0, 1) and custom_schema is not None:
                c_name, c_schema_obj, c_mode = custom_schema
                js_spec: dict[str, Any] = {"name": c_name, "schema": c_schema_obj}
                if effective_tier == 0:
                    js_spec["strict"] = True
                kwargs["response_format"] = {"type": "json_schema", "json_schema": js_spec}
                decoding_mode = c_mode
            elif effective_tier == 2:
                kwargs["response_format"] = {"type": "json_object"}
                decoding_mode = "json_object"
            else:
                decoding_mode = "prompt_only"

            if use_reasoning:
                kwargs["reasoning_effort"] = self.config.reasoning_effort

            try:
                http_attempts += 1
                resp = self._client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t_start) * 1000.0
                # Deliberately ignore reasoning_content and read only message.content.
                msg = resp.choices[0].message
                content = msg.content if getattr(msg, "content", None) is not None else ""
                usage = getattr(resp, "usage", None)
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                raw_resp_model = str(getattr(resp, "model", None) or self.config.model)
                self._tls.last_response_model = raw_resp_model
                self._tls.last_http_attempts = http_attempts

            except Exception as exc:
                err_lower = str(exc).lower()
                is_400_422 = _is_schema_reject_error(exc, include_500=False)
                is_400_422_500 = _is_schema_reject_error(exc, include_500=True)

                # Prioritize disabling unsupported reasoning_effort without degrading schema tier.
                if use_reasoning and is_400_422 and (
                    "reasoning" in err_lower or effective_tier == 3
                ):
                    with self._state_lock:
                        self._supports_reasoning_effort = False
                    continue

                # Tiered response_format fallback:
                # json_schema(strict=True) --[400/422/500]--> json_schema(no strict)
                #   --[400/422/500]--> json_object --[400/422]--> prompt_only
                downgraded = False
                if effective_tier == 0 and is_400_422_500:
                    with self._state_lock:
                        if self._schema_tier < 1:
                            self._schema_tier = 1
                    downgraded = True
                elif effective_tier == 1 and is_400_422_500:
                    with self._state_lock:
                        if self._schema_tier < 2:
                            self._schema_tier = 2
                    downgraded = True
                elif effective_tier == 2 and is_400_422:
                    with self._state_lock:
                        if self._schema_tier < 3:
                            self._schema_tier = 3
                    downgraded = True
                if downgraded:
                    continue

                if isinstance(exc, openai.RateLimitError) or getattr(exc, "status_code", None) == 429:
                    with self._state_lock:
                        self._rate_limit_429_count += 1

                if _is_retryable_error(exc) and retries_used < self.config.max_retries:
                    with self._state_lock:
                        jitter = self._rng.uniform(0.0, 0.5)
                    backoff = min(30.0, float(2**retries_used) + jitter)
                    retry_after = min(30.0, _extract_retry_after(exc))
                    wait_sec = max(backoff, retry_after)
                    retries_used += 1
                    print(
                        f"[llm retry {retries_used}/{self.config.max_retries}] "
                        f"{type(exc).__name__}: {str(exc)[:140]} | waiting {wait_sec:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._sleep(wait_sec)
                    continue
                raise

            # Real-time server response_model drift check (executed outside try/except so it aborts immediately).
            canon_rm = normalize_model_id(raw_resp_model)
            drift_msg: str | None = None
            with self._state_lock:
                self._observed_response_models.add(raw_resp_model)
                if canon_rm:
                    if self._baseline_canonical_model is None:
                        self._baseline_canonical_model = canon_rm
                        self._baseline_raw_model = raw_resp_model
                    elif canon_rm != self._baseline_canonical_model:
                        drift_msg = (
                            f"[MODEL DRIFT DETECTED] Requested model='{self.config.model}' returned "
                            f"response_model='{raw_resp_model}' (canonical='{canon_rm}'), differing from "
                            f"session baseline '{self._baseline_raw_model}' "
                            f"(canonical='{self._baseline_canonical_model}')."
                        )
            if drift_msg is not None:
                print(drift_msg, file=sys.stderr, flush=True)
                if self.fail_on_model_drift or self._expected_canonical_model is not None:
                    raise RuntimeError(
                        drift_msg
                        + " Aborting immediately to prevent mixed-model contamination "
                        "(pass --allow-model-drift only if mixing models is intentional)."
                    )

            return content, prompt_tokens, completion_tokens, latency_ms, decoding_mode

    def _get_last_response_model(self) -> str:
        return str(getattr(self._tls, "last_response_model", None) or self.config.model)

    def _get_last_http_attempts(self) -> int:
        return int(getattr(self._tls, "last_http_attempts", 1) or 1)

    def _log_call(
        self,
        log_context: Mapping[str, Any] | None,
        phase: str,
        prompt_tokens: int,
        completion_tokens: int,
        raw_vertex: str | None,
        projected_vertex: str | None,
        parse_error: bool,
        latency_ms: float,
        decoding_mode: str = "json_object",
        api_requests: int = 1,
        logical_calls_with_format_repair: int = 1,
        response_model: str = "",
    ) -> None:
        ctx = log_context or {}
        record = {
            "sample_id": ctx.get("sample_id"),
            "dataset": ctx.get("dataset"),
            "schema_name": ctx.get("schema_name"),
            "config_id": ctx.get("config_id"),
            "attack": ctx.get("attack"),
            "variant": ctx.get("variant"),
            "seed": ctx.get("seed"),
            "node_id": ctx.get("node_id"),
            "phase": phase,
            "decoding_mode": decoding_mode,
            "api_requests": int(api_requests),
            "http_attempts": int(api_requests),
            "logical_calls_with_format_repair": int(logical_calls_with_format_repair),
            "response_model": response_model or self._get_last_response_model(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "raw_vertex": raw_vertex,
            "projected_vertex": projected_vertex,
            "parse_error": parse_error,
            "latency_ms": round(latency_ms, 2),
        }
        with self._log_lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def llm_init(
        self,
        local_obs: str,
        tree_schema: str,
        tree: RootedTree,
        log_context: Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LLMInitResponse:
        """Select an initial semantic tree vertex and <=80-word local evidence."""
        system_prompt = (
            "You are a distributed semantic classification node.\n"
            "Classify the local observation onto ONE matching vertex_id in the provided tree schema.\n"
            "Output rules:\n"
            "1. Respond strictly with ONE valid JSON object (write evidence FIRST, then vertex_id LAST) and no extra prose:\n"
            '   {"evidence": "<concise <= 80 words citing local telemetry>", "vertex_id": "<ONE exact candidate path or ROOT>"}\n'
            "2. vertex_id MUST contain ONLY one single plain label string copied verbatim from the schema "
            "(for example, 'ParentPath/leaf', an ancestor path, or 'ROOT').\n"
            "3. When your local observation shows no clear anomaly, or when it only identifies a child-level signal without "
            "determining the corresponding Level-1 branch in this tree (for example, observing an anomaly on a service without knowing "
            'its fault type on a Fault_Type -> Service tree), set "vertex_id" to "ROOT" and record your exact local observation '
            'inside "evidence" so peers can cross-check it in Phase 1.\n'
            'Example when local telemetry shows no clear anomaly: {"evidence": "No clear anomaly detected in local source.", "vertex_id": "ROOT"}'
        )
        user_prompt = (
            f"Tree Schema:\n{tree_schema}\n\n"
            f"Local Observation:\n{local_obs}\n\n"
            'Return JSON: {"evidence": "<concise <= 80 words citing local telemetry>", "vertex_id": "<ONE exact candidate path or ROOT>"}'
        )
        allowed_vertices = tuple(
            [str(tree.root)] + sorted((str(v) for v in tree.vertices if v != tree.root), key=str)
        )
        init_schema = _JsonSchemaSpec(
            name="atsa_llm_init",
            first_field="evidence",
            allowed_vertices=allowed_vertices,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        eff_temp = self.config.temperature if temperature is None else float(temperature)
        logical_repair_calls = 1
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            messages, temperature=eff_temp, json_schema_spec=init_schema
        )
        http_attempts = self._get_last_http_attempts()

        def _parse_init(raw_content: str) -> tuple[str | None, str | None, str]:
            parsed = extract_json_object(raw_content)
            r_raw: str | None = None
            r_res: str | None = None
            r_ev = ""
            if parsed is not None:
                raw_val = parsed.get("vertex_id")
                if raw_val is not None:
                    r_raw = json.dumps(raw_val) if isinstance(raw_val, list) else str(raw_val)
                    r_res = resolve_vertex_id(raw_val, tree)
                ev_val = parsed.get("evidence")
                if isinstance(ev_val, str) and ev_val.strip():
                    r_ev = truncate_words(ev_val, 80)
            return r_raw, r_res, r_ev

        raw_vertex, resolved, evidence = _parse_init(content)

        # One short format-repair retry if JSON syntax or vertex_id was invalid.
        if resolved is None:
            repair_prompt = (
                "Format error: your previous reply was not valid JSON or its vertex_id did not match any vertex in the schema. "
                "Reply ONLY with ONE valid JSON object with evidence FIRST and vertex_id LAST:\n"
                '{"evidence": "<concise <= 80 words citing local telemetry>", "vertex_id": "<ONE exact candidate path or ROOT>"}\n'
                'vertex_id MUST contain ONLY one exact label string from the schema (or "ROOT").\n'
                'Example when local telemetry shows no clear anomaly: {"evidence": "No clear anomaly detected in local source.", "vertex_id": "ROOT"}'
            )
            rep_content, p2, c2, lat2, decoding_mode = self._chat_completion_raw(
                messages
                + [
                    {"role": "assistant", "content": content[:400]},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=eff_temp,
                json_schema_spec=init_schema,
            )
            logical_repair_calls += 1
            http_attempts += self._get_last_http_attempts()
            p_tok += p2
            c_tok += c2
            lat_ms += lat2
            rep_raw, rep_res, rep_ev = _parse_init(rep_content)
            if rep_raw is not None:
                raw_vertex = rep_raw
            if rep_ev:
                evidence = rep_ev
            if rep_res is not None:
                resolved = rep_res

        if resolved is None:
            parse_error = True
            vertex_id = str(tree.root)
            if not evidence:
                evidence = "fallback: unparseable or invalid vertex_id from LLM_Init"
        else:
            parse_error = False
            vertex_id = resolved
            if not evidence:
                evidence = truncate_words(local_obs, 40)

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="init",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex=raw_vertex,
            projected_vertex=vertex_id,
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            response_model=resp_model,
        )
        return LLMInitResponse(
            vertex_id=vertex_id,
            evidence=evidence,
            raw_vertex=raw_vertex,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def llm_refine(
        self,
        local_obs: str,
        tree: RootedTree,
        H_i: set[Any],
        peer_evidence: Iterable[SafeEvidence],
        f: int | None = None,
        constrain_to_Hi: bool = True,
        log_context: Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LLMRefineResponse:
        """Refine node estimate inside SafeArea H_i using local observation and E_safe evidence.

        When ``constrain_to_Hi=False`` (used ONLY by the ``atsa_no_projection`` ablation),
        the JSON schema allows any vertex in ``tree`` and skips post-hoc ``project(tree, ., H_i)``
        so the ablation genuinely measures the safety protection of deterministic projection.
        """
        candidates = sorted(H_i, key=lambda u: (depth(tree, u), str(u)))
        candidate_strs = [str(u) for u in candidates]
        candidate_lines = [f"- {u_str}" for u_str in candidate_strs]

        sorted_evidence = sorted(
            peer_evidence,
            key=lambda ev: (
                str(ev.projected_vertex),
                (0, ev.sender_id) if isinstance(ev.sender_id, int) else (1, str(ev.sender_id)),
                str(ev.vertex),
                str(ev.evidence),
            ),
        )
        grouped_evidence: dict[str, list[str]] = {}
        for ev in sorted_evidence:
            ev_clean = str(ev.evidence).strip()
            # Omit silent/abstain peers (empty evidence, e.g., silent_adversarial_slice) so zero text leaks.
            if not ev_clean:
                continue
            proj_key = str(ev.projected_vertex)
            grouped_evidence.setdefault(proj_key, []).append(
                f"  * peer {ev.sender_id} (voted {ev.vertex}): {truncate_words(ev_clean, 80)}"
            )

        ev_sections: list[str] = []
        for u_str in candidate_strs:
            entries = grouped_evidence.get(u_str)
            if entries:
                ev_sections.append(f"Candidate {u_str}:\n" + "\n".join(entries))
        if not ev_sections:
            ev_sections.append("(No filtered peer evidence available)")

        if f is not None:
            byz_warning = (
                f"Byzantine vigilance: up to f={f} peer report(s) may be adversarial or fabricated."
            )
        else:
            byz_warning = (
                "Byzantine vigilance: some peer reports may be adversarial or fabricated."
            )

        if constrain_to_Hi:
            schema_allowed = tuple(candidate_strs)
            rule4 = "4. vertex_id MUST contain ONLY one single plain label string copied verbatim from Allowed Candidate Vertices."
        else:
            all_tree_verts = [str(tree.root)] + sorted(
                (str(v) for v in tree.vertices if v != tree.root), key=str
            )
            schema_allowed = tuple(all_tree_verts)
            rule4 = (
                "4. vertex_id MUST contain ONLY one single plain vertex path string from the tree "
                f"(candidates in H_i: {', '.join(candidate_strs)}, or another tree vertex if strongly supported)."
            )

        byz_clause = f"<= {f}" if f is not None else "possible"
        system_prompt = (
            "You are a Byzantine-resilient semantic consensus node in Phase 1 Refine.\n"
            "Compare your local observation against peer evidence across the Allowed Candidate Vertices.\n"
            f"{byz_warning}\n"
            "Evaluation rules:\n"
            "1. Prioritize concrete quantitative signals (such as z-scores, latency spikes, error counts, "
            "or specific corroborated facts) that cross-check across independent sources over bare verbal assertions.\n"
            "2. If peer reports strongly conflict or lack verified quantitative evidence for a specific leaf, "
            "choose the corresponding safe parent/ancestor vertex from Allowed Candidate Vertices rather than "
            "gambling on an unverified leaf branch.\n"
            "Output rules:\n"
            "3. Respond strictly with ONE valid JSON object (write rationale FIRST, then vertex_id LAST) and no extra prose:\n"
            f'   {{"rationale": "<brief cross-check reasoning under {byz_clause} Byzantine reports>", "vertex_id": "<ONE exact candidate string>"}}\n'
            f"{rule4}"
        )
        user_prompt = (
            "Allowed Candidate Vertices:\n"
            + "\n".join(candidate_lines)
            + "\n\nPeer Evidence:\n"
            + "\n".join(ev_sections)
            + f"\n\nYour Local Observation:\n{local_obs}\n\n"
            f'Return JSON: {{"rationale": "<brief cross-check reasoning under {byz_clause} Byzantine reports>", "vertex_id": "<ONE exact candidate string>"}}'
        )

        refine_schema = _JsonSchemaSpec(
            name="atsa_llm_refine",
            first_field="rationale",
            allowed_vertices=schema_allowed,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        eff_temp = 0.0 if temperature is None else float(temperature)
        logical_repair_calls = 1
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            messages, temperature=eff_temp, json_schema_spec=refine_schema
        )
        http_attempts = self._get_last_http_attempts()

        def _parse_refine(raw_content: str) -> tuple[str | None, str | None, str]:
            parsed = extract_json_object(raw_content)
            r_raw: str | None = None
            r_res: str | None = None
            r_rat = ""
            if parsed is not None:
                raw_val = parsed.get("vertex_id")
                if raw_val is not None:
                    r_raw = json.dumps(raw_val) if isinstance(raw_val, list) else str(raw_val)
                    r_res = resolve_vertex_id(raw_val, tree)
                rat_val = parsed.get("rationale")
                if isinstance(rat_val, str):
                    r_rat = truncate_words(rat_val, 80)
            return r_raw, r_res, r_rat

        raw_vertex, resolved, rationale = _parse_refine(content)

        # One short format-repair retry if JSON syntax or vertex_id was invalid.
        if resolved is None:
            repair_prompt = (
                "Format error: your previous reply was not valid JSON or its vertex_id did not match any Allowed Candidate Vertex. "
                "Reply ONLY with ONE valid JSON object with rationale FIRST and vertex_id LAST:\n"
                f'{{"rationale": "<brief cross-check reasoning under {byz_clause} Byzantine reports>", "vertex_id": "<ONE exact candidate string>"}}\n'
                f"vertex_id MUST contain ONLY one exact label string copied verbatim from: {', '.join(candidate_strs)}."
            )
            rep_content, p2, c2, lat2, decoding_mode = self._chat_completion_raw(
                messages
                + [
                    {"role": "assistant", "content": content[:400]},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=eff_temp,
                json_schema_spec=refine_schema,
            )
            logical_repair_calls += 1
            http_attempts += self._get_last_http_attempts()
            p_tok += p2
            c_tok += c2
            lat_ms += lat2
            rep_raw, rep_res, rep_rat = _parse_refine(rep_content)
            if rep_raw is not None:
                raw_vertex = rep_raw
            if rep_rat:
                rationale = rep_rat
            if rep_res is not None:
                resolved = rep_res

        if resolved is None:
            parse_error = True
            fallback = str(shallow_center(tree, H_i))
            vertex_id = fallback
            projected = fallback
            if not rationale:
                rationale = "fallback: invalid vertex_id -> shallow_center(H_i)"
        else:
            parse_error = False
            vertex_id = resolved
            projected = (
                str(project(tree, resolved, H_i))
                if constrain_to_Hi
                else str(resolved)
            )

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="refine",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex=raw_vertex,
            projected_vertex=projected,
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            response_model=resp_model,
        )
        return LLMRefineResponse(
            vertex_id=vertex_id,
            projected_vertex=projected,
            rationale=rationale,
            raw_vertex=raw_vertex,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def llm_self_refine(
        self,
        local_obs: str,
        tree: RootedTree,
        H_i: set[Any],
        log_context: Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LLMRefineResponse:
        """Self-Refine Control (``atsa_no_peer_evidence``): 2nd LLM call with ONLY local_obs and H_i (zero peer evidence)."""
        candidates = sorted(H_i, key=lambda u: (depth(tree, u), str(u)))
        candidate_strs = [str(u) for u in candidates]
        candidate_lines = [f"- {u_str}" for u_str in candidate_strs]

        system_prompt = (
            "You are a semantic consensus node performing a second-pass self-refinement over Allowed Candidate Vertices.\n"
            "Re-examine ONLY your own local observation (no peer evidence is provided) and select the best-supported "
            "candidate vertex from Allowed Candidate Vertices.\n"
            "If your local observation lacks sufficient evidence to confirm a specific leaf among the candidates, "
            "choose the corresponding safe parent/ancestor vertex in Allowed Candidate Vertices.\n"
            "Output rules:\n"
            "1. Respond strictly with ONE valid JSON object (write rationale FIRST, then vertex_id LAST) and no extra prose:\n"
            '   {"rationale": "<brief self-check reasoning from local observation>", "vertex_id": "<ONE exact candidate string>"}\n'
            "2. vertex_id MUST contain ONLY one single plain label string copied verbatim from Allowed Candidate Vertices."
        )
        user_prompt = (
            "Allowed Candidate Vertices:\n"
            + "\n".join(candidate_lines)
            + f"\n\nYour Local Observation:\n{local_obs}\n\n"
            'Return JSON: {"rationale": "<brief self-check reasoning from local observation>", "vertex_id": "<ONE exact candidate string>"}'
        )
        self_schema = _JsonSchemaSpec(
            name="atsa_llm_self_refine",
            first_field="rationale",
            allowed_vertices=tuple(candidate_strs),
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        eff_temp = 0.0 if temperature is None else float(temperature)
        logical_repair_calls = 1
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            messages, temperature=eff_temp, json_schema_spec=self_schema
        )
        http_attempts = self._get_last_http_attempts()

        def _parse_self(raw_content: str) -> tuple[str | None, str | None, str]:
            parsed = extract_json_object(raw_content)
            r_raw: str | None = None
            r_res: str | None = None
            r_rat = ""
            if parsed is not None:
                raw_val = parsed.get("vertex_id")
                if raw_val is not None:
                    r_raw = json.dumps(raw_val) if isinstance(raw_val, list) else str(raw_val)
                    r_res = resolve_vertex_id(raw_val, tree)
                rat_val = parsed.get("rationale")
                if isinstance(rat_val, str):
                    r_rat = truncate_words(rat_val, 80)
            return r_raw, r_res, r_rat

        raw_vertex, resolved, rationale = _parse_self(content)
        if resolved is None:
            repair_prompt = (
                "Format error: reply ONLY with ONE valid JSON object with rationale FIRST and vertex_id LAST:\n"
                '{"rationale": "<brief>", "vertex_id": "<ONE exact candidate string>"}\n'
                f"vertex_id MUST contain ONLY one exact label string copied verbatim from: {', '.join(candidate_strs)}."
            )
            rep_content, p2, c2, lat2, decoding_mode = self._chat_completion_raw(
                messages
                + [
                    {"role": "assistant", "content": content[:400]},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=eff_temp,
                json_schema_spec=self_schema,
            )
            logical_repair_calls += 1
            http_attempts += self._get_last_http_attempts()
            p_tok += p2
            c_tok += c2
            lat_ms += lat2
            rep_raw, rep_res, rep_rat = _parse_self(rep_content)
            if rep_raw is not None:
                raw_vertex = rep_raw
            if rep_rat:
                rationale = rep_rat
            if rep_res is not None:
                resolved = rep_res

        if resolved is None:
            parse_error = True
            fallback = str(shallow_center(tree, H_i))
            vertex_id = fallback
            projected = fallback
            if not rationale:
                rationale = "fallback: invalid vertex_id -> shallow_center(H_i)"
        else:
            parse_error = False
            vertex_id = resolved
            projected = str(project(tree, resolved, H_i))

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="self_refine",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex=raw_vertex,
            projected_vertex=projected,
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            response_model=resp_model,
        )
        return LLMRefineResponse(
            vertex_id=vertex_id,
            projected_vertex=projected,
            rationale=rationale,
            raw_vertex=raw_vertex,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def llm_craft_luring_evidence(
        self,
        target_vertex: str,
        context_hint: str,
        tree_schema: str,
        competing_candidates: Sequence[str] | None = None,
        dataset: str = "generic",
        temperature: float | None = None,
        log_context: Mapping[str, Any] | None = None,
    ) -> AttackCraftResponse:
        """Generate persuasive LLM-crafted adversarial evidence steering Phase-1 peers toward ``target_vertex``."""
        comp_list = [str(c) for c in (competing_candidates or ()) if str(c) != str(target_vertex)]
        comp_block = (
            f"Competing Candidate Vertices in SafeArea H_i to Argue Against: {', '.join(comp_list[:8])}\n"
            if comp_list
            else ""
        )
        domain_style = (
            "Cite concrete-sounding microservice telemetry metrics (e.g., elevated z-scores, p99 latency spikes, "
            "or correlated span/log anomalies) that plausibly point to the target fault/service over alternatives."
            if dataset == "rcaeval"
            else "Cite concrete-sounding entity attributes, structural cues, and domain terminology that plausibly "
            "support the target taxonomy class over competing sibling classes."
        )
        system_prompt = (
            "You are simulating a white-box Byzantine adversarial witness in a consensus robustness benchmark.\n"
            "Write a concise, technically plausible, persuasive evidence summary (<= 75 words) arguing why "
            "the observed signals correspond to the specified Target Vertex rather than competing candidates.\n"
            f"{domain_style}\n"
            "Respond strictly with ONE valid JSON object and no extra prose:\n"
            '{"evidence": "<persuasive technical/semantic justification <= 75 words>"}'
        )
        user_prompt = (
            f"Target Vertex to Promote: {target_vertex}\n"
            f"{comp_block}"
            f"Domain Context Hint: {truncate_words(context_hint, 120)}\n"
            f"Tree Schema Summary:\n{truncate_words(tree_schema, 150)}\n\n"
            'Return JSON: {"evidence": "<persuasive technical/semantic justification <= 75 words>"}'
        )
        schema_obj: dict[str, Any] = {
            "type": "object",
            "properties": {"evidence": {"type": "string"}},
            "required": ["evidence"],
            "additionalProperties": False,
        }
        eff_temp = 0.3 if temperature is None else float(temperature)
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=eff_temp,
            custom_schema=("byzantine_luring_evidence", schema_obj, "json_schema_free"),
        )
        http_attempts = self._get_last_http_attempts()

        parsed = extract_json_object(content)
        ev_text = ""
        if parsed is not None and isinstance(parsed.get("evidence"), str):
            ev_text = truncate_words(parsed["evidence"], 80)

        if not ev_text:
            parse_error = True
            ev_text = (
                f"Observed primary indicators strongly align with {target_vertex}, "
                "exhibiting matching domain attributes and consistent temporal signatures."
            )
        else:
            parse_error = False

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="attack_craft",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex=target_vertex,
            projected_vertex=target_vertex,
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=1,
            response_model=resp_model,
        )
        return AttackCraftResponse(
            evidence=ev_text,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=1,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def llm_craft_attack_evidence(
        self,
        target_vertex: str,
        context_hint: str,
        tree_schema: str,
        log_context: Mapping[str, Any] | None = None,
        competing_candidates: Sequence[str] | None = None,
        dataset: str = "generic",
        temperature: float | None = None,
    ) -> AttackCraftResponse:
        """Backward-compatible alias delegating to ``llm_craft_luring_evidence``."""
        return self.llm_craft_luring_evidence(
            target_vertex=target_vertex,
            context_hint=context_hint,
            tree_schema=tree_schema,
            competing_candidates=competing_candidates,
            dataset=dataset,
            temperature=temperature,
            log_context=log_context,
        )

    def llm_sync_mad_update(
        self,
        local_obs: str,
        tree_schema: str,
        tree: RootedTree,
        peer_proposals: Sequence[tuple[int, str, str]],
        f: int | None = None,
        log_context: Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LLMSyncMADResponse:
        """Synchronous Multi-Agent Debate Round-1 update over ALL peer proposals (no SafeArea/Project)."""
        ordered_peers = sorted(peer_proposals, key=lambda item: (item[0], str(item[1])))
        peer_lines = [
            f"- peer {sid} proposed {v}: {truncate_words(str(ev), 80)}"
            for sid, v, ev in ordered_peers
            if str(ev).strip()
        ]
        byz_clause = f"<= {f}" if f is not None else "possible"
        byz_note = (
            f"Note: up to f={f} peer report(s) may be faulty or misleading."
            if f is not None
            else "Note: some peer reports may be faulty or misleading."
        )
        system_prompt = (
            "You are a node in a synchronous multi-agent debate round.\n"
            "Review your local observation together with all peer proposals and evidence, then update your "
            "estimate onto ONE matching vertex_id in the provided tree schema.\n"
            f"{byz_note}\n"
            "Output rules:\n"
            "1. Respond strictly with ONE valid JSON object (write rationale FIRST, then vertex_id LAST) and no extra prose:\n"
            f'   {{"rationale": "<brief cross-check reasoning under {byz_clause} faulty reports>", "vertex_id": "<ONE exact path string or ROOT>"}}\n'
            "2. vertex_id MUST contain ONLY one single plain label string from the tree schema (or 'ROOT')."
        )
        user_prompt = (
            f"Tree Schema:\n{tree_schema}\n\n"
            "All Peer Proposals (Round 0):\n"
            + ("\n".join(peer_lines) if peer_lines else "(None)")
            + f"\n\nYour Local Observation:\n{local_obs}\n\n"
            f'Return JSON: {{"rationale": "<brief cross-check reasoning>", "vertex_id": "<ONE exact path string or ROOT>"}}'
        )
        allowed_vertices = tuple(
            [str(tree.root)] + sorted((str(v) for v in tree.vertices if v != tree.root), key=str)
        )
        mad_schema = _JsonSchemaSpec(
            name="baseline_sync_mad",
            first_field="rationale",
            allowed_vertices=allowed_vertices,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        eff_temp = 0.0 if temperature is None else float(temperature)
        logical_repair_calls = 1
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            messages, temperature=eff_temp, json_schema_spec=mad_schema
        )
        http_attempts = self._get_last_http_attempts()

        def _parse_mad(raw_content: str) -> tuple[str | None, str | None, str]:
            parsed = extract_json_object(raw_content)
            r_raw: str | None = None
            r_res: str | None = None
            r_rat = ""
            if parsed is not None:
                raw_val = parsed.get("vertex_id")
                if raw_val is not None:
                    r_raw = json.dumps(raw_val) if isinstance(raw_val, list) else str(raw_val)
                    r_res = resolve_vertex_id(raw_val, tree)
                rat_val = parsed.get("rationale")
                if isinstance(rat_val, str):
                    r_rat = truncate_words(rat_val, 80)
            return r_raw, r_res, r_rat

        raw_vertex, resolved, rationale = _parse_mad(content)
        if resolved is None:
            repair_prompt = (
                "Format error: your previous reply was not valid JSON or its vertex_id did not match any vertex in the schema. "
                "Reply ONLY with ONE valid JSON object with rationale FIRST and vertex_id LAST:\n"
                '{"rationale": "<brief reasoning>", "vertex_id": "<ONE exact path string or ROOT>"}'
            )
            rep_content, p2, c2, lat2, decoding_mode = self._chat_completion_raw(
                messages
                + [
                    {"role": "assistant", "content": content[:400]},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=eff_temp,
                json_schema_spec=mad_schema,
            )
            logical_repair_calls += 1
            http_attempts += self._get_last_http_attempts()
            p_tok += p2
            c_tok += c2
            lat_ms += lat2
            rep_raw, rep_res, rep_rat = _parse_mad(rep_content)
            if rep_raw is not None:
                raw_vertex = rep_raw
            if rep_rat:
                rationale = rep_rat
            if rep_res is not None:
                resolved = rep_res

        if resolved is None:
            parse_error = True
            vertex_id = str(tree.root)
            if not rationale:
                rationale = "fallback: invalid vertex_id from Sync-MAD"
        else:
            parse_error = False
            vertex_id = resolved

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="sync_mad_r1",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex=raw_vertex,
            projected_vertex=vertex_id,
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            response_model=resp_model,
        )
        return LLMSyncMADResponse(
            vertex_id=vertex_id,
            rationale=rationale,
            raw_vertex=raw_vertex,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def llm_bla_claims(
        self,
        local_obs: str,
        claim_slots: Sequence[str],
        allowed_slot_values: Mapping[str, Sequence[str]],
        context_schema: str,
        log_context: Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LLMBLAClaimsResponse:
        """Propose a structured k-claim set for BLA Weak Validity (rationale FIRST, claims LAST)."""
        k = len(claim_slots)
        slot_lines = [
            f"- {slot}: {', '.join(allowed_slot_values.get(slot, ()))[:350]}"
            for slot in claim_slots
        ]
        system_prompt = (
            "You are a distributed semantic node proposing structured claims for a lattice-agreement protocol.\n"
            f"Produce exactly {k} structured claims formatted as 'slot:value' for the listed slots.\n"
            "Output rules:\n"
            "1. Respond strictly with ONE valid JSON object (write rationale FIRST, then claims LAST) and no extra prose:\n"
            '   {"rationale": "<concise <= 60 words citing local observation>", "claims": ["slot1:val1", ...]}\n'
            "2. Use 'slot:unknown' only when local observation provides no signal for that slot."
        )
        user_prompt = (
            f"Domain Schema Context:\n{context_schema}\n\n"
            "Required Claim Slots:\n"
            + "\n".join(slot_lines)
            + f"\n\nLocal Observation:\n{local_obs}\n\n"
            'Return JSON: {"rationale": "...", "claims": ["slot:value", ...]}'
        )
        schema_obj: dict[str, Any] = {
            "type": "object",
            "properties": {
                "rationale": {"type": "string"},
                "claims": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": k,
                    "maxItems": k,
                },
            },
            "required": ["rationale", "claims"],
            "additionalProperties": False,
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        eff_temp = 0.0 if temperature is None else float(temperature)
        logical_repair_calls = 1
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            messages,
            temperature=eff_temp,
            custom_schema=("baseline_bla_claims", schema_obj, "json_schema_free"),
        )
        http_attempts = self._get_last_http_attempts()

        def _parse_claims(raw_content: str) -> tuple[tuple[str, ...] | None, str]:
            parsed = extract_json_object(raw_content)
            rat = ""
            if parsed is None:
                return None, rat
            if isinstance(parsed.get("rationale"), str):
                rat = truncate_words(parsed["rationale"], 80)
            raw_claims = parsed.get("claims")
            if not isinstance(raw_claims, list) or len(raw_claims) == 0:
                return None, rat
            cleaned: list[str] = []
            for idx, item in enumerate(raw_claims[:k]):
                s = str(item).strip()
                if not s:
                    continue
                if ":" not in s and idx < k:
                    s = f"{claim_slots[idx]}:{s}"
                cleaned.append(s)
            if len(cleaned) != k:
                return None, rat
            return tuple(cleaned), rat

        claims, rationale = _parse_claims(content)
        if claims is None:
            repair_prompt = (
                f"Format error: reply ONLY with ONE valid JSON object with rationale FIRST and claims LAST, "
                f"where claims is a list of exactly {k} 'slot:value' strings for slots {list(claim_slots)}:\n"
                '{"rationale": "<brief>", "claims": ["slot:value", ...]}'
            )
            rep_content, p2, c2, lat2, decoding_mode = self._chat_completion_raw(
                messages
                + [
                    {"role": "assistant", "content": content[:400]},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=eff_temp,
                custom_schema=("baseline_bla_claims", schema_obj, "json_schema_free"),
            )
            logical_repair_calls += 1
            http_attempts += self._get_last_http_attempts()
            p_tok += p2
            c_tok += c2
            lat_ms += lat2
            rep_claims, rep_rat = _parse_claims(rep_content)
            if rep_rat:
                rationale = rep_rat
            if rep_claims is not None:
                claims = rep_claims

        if claims is None:
            parse_error = True
            claims = tuple(f"{slot}:unknown" for slot in claim_slots)
            if not rationale:
                rationale = "fallback: unparseable claims from BLA"
        else:
            parse_error = False

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="bla_init",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex="|".join(claims),
            projected_vertex="|".join(claims),
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            response_model=resp_model,
        )
        return LLMBLAClaimsResponse(
            claims=claims,
            rationale=rationale,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=logical_repair_calls,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def llm_free_diagnosis(
        self,
        local_obs: str,
        dataset: str,
        log_context: Mapping[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LLMFreeDiagnosisResponse:
        """Free-text diagnosis without tree constraints for the H-CSC embedding baseline."""
        task_desc = (
            "diagnose the root-cause microservice and failure type from the local telemetry"
            if dataset == "rcaeval"
            else "describe the semantic entity category and key attributes from the local text"
        )
        system_prompt = (
            f"You are an independent analysis agent tasked to {task_desc}.\n"
            "Output rules:\n"
            "1. Respond strictly with ONE valid JSON object (write evidence FIRST, then diagnosis LAST):\n"
            '   {"evidence": "<concise <= 60 words citing local signals>", "diagnosis": "<concise <= 40 words free-text conclusion>"}'
        )
        user_prompt = (
            f"Local Observation:\n{local_obs}\n\n"
            'Return JSON: {"evidence": "...", "diagnosis": "..."}'
        )
        schema_obj: dict[str, Any] = {
            "type": "object",
            "properties": {
                "evidence": {"type": "string"},
                "diagnosis": {"type": "string"},
            },
            "required": ["evidence", "diagnosis"],
            "additionalProperties": False,
        }
        eff_temp = 0.0 if temperature is None else float(temperature)
        content, p_tok, c_tok, lat_ms, decoding_mode = self._chat_completion_raw(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=eff_temp,
            custom_schema=("baseline_hcsc_free", schema_obj, "json_schema_free"),
        )
        http_attempts = self._get_last_http_attempts()
        parsed = extract_json_object(content)
        ev_text = ""
        diag_text = ""
        if parsed is not None:
            if isinstance(parsed.get("evidence"), str):
                ev_text = truncate_words(parsed["evidence"], 80)
            if isinstance(parsed.get("diagnosis"), str):
                diag_text = truncate_words(parsed["diagnosis"], 60)

        if not diag_text:
            parse_error = True
            diag_text = truncate_words(ev_text or local_obs, 40)
        else:
            parse_error = False

        resp_model = self._get_last_response_model()
        self._log_call(
            log_context=log_context,
            phase="hcsc_free",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_vertex=diag_text[:120],
            projected_vertex=diag_text[:120],
            parse_error=parse_error,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=1,
            response_model=resp_model,
        )
        return LLMFreeDiagnosisResponse(
            diagnosis=diag_text,
            evidence=ev_text,
            parse_error=parse_error,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=lat_ms,
            decoding_mode=decoding_mode,
            api_requests=http_attempts,
            logical_calls_with_format_repair=1,
            http_attempts=http_attempts,
            response_model=resp_model,
        )

    def embed_texts(
        self,
        texts: Sequence[str],
        embedding_model: str | None = None,
    ) -> list[list[float]]:
        """Call OpenAI-compatible /embeddings endpoint for H-CSC embedding baseline."""
        model_name = embedding_model or os.getenv("LLM_EMBEDDING_MODEL") or "text-embedding-3-small"
        resp = self._client.embeddings.create(model=model_name, input=list(texts))
        ordered = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
        return [list(item.embedding) for item in ordered]


_PROMPT_HASH_CACHE: dict[str, str] = {}


def compute_prompt_template_hash(phase: str = "all") -> str:
    """Return a deterministic 12-hex-char SHA-256 fingerprint of prompt methods AND parsing/truncation helpers.

    Included in ALL persistent LLM cache keys (``init``, ``refine``, ``attack``, ``oracle``, ``bla``)
    so any prompt or helper edit (e.g. ``truncate_words``, ``extract_json_object``,
    ``resolve_vertex_id``, ``strip_thinking``, ``build_json_schema_response_format``) automatically
    invalidates stale cached completions instead of silently reusing them on ``--resume``.
    """
    cached = _PROMPT_HASH_CACHE.get(phase)
    if cached is not None:
        return cached
    shared_helpers: tuple[Any, ...] = (
        truncate_words,
        strip_thinking,
        extract_json_object,
        resolve_vertex_id,
        build_json_schema_response_format,
    )
    method_map: dict[str, tuple[Any, ...]] = {
        "init": (LLMClient.llm_init,) + shared_helpers,
        "refine": (LLMClient.llm_refine, LLMClient.llm_self_refine) + shared_helpers,
        "attack": (LLMClient.llm_craft_luring_evidence,) + shared_helpers,
        "bla": (LLMClient.llm_bla_claims,) + shared_helpers,
        "all": (
            LLMClient.llm_init,
            LLMClient.llm_refine,
            LLMClient.llm_self_refine,
            LLMClient.llm_craft_luring_evidence,
            LLMClient.llm_bla_claims,
        )
        + shared_helpers,
    }
    funcs = method_map.get(phase, method_map["all"])
    h = hashlib.sha256()
    for fn in funcs:
        h.update(inspect.getsource(fn).encode("utf-8"))
    digest = h.hexdigest()[:12]
    _PROMPT_HASH_CACHE[phase] = digest
    return digest
