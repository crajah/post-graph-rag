"""LLM and Embedding service wrapper for OpenAI-compatible endpoints."""
import asyncio
import collections
import contextvars
import hashlib
import inspect
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple, Type

from openai import AsyncOpenAI
from pydantic import BaseModel

from post_graph_rag.config import RAGConfig, _validate_sync_callback
from post_graph_rag.errors import EmbeddingError, LLMError

logger = logging.getLogger(__name__)

# Callbacks run inline on the event loop; warn if one blocks past 10 ms.
_SLOW_CALLBACK_WARN_SECS: float = 0.010


@dataclass(frozen=True, slots=True)
class RagLlmUsageEvent:
    """Structured token and cost telemetry emitted after an LLM or embedding call."""

    op: str  # "chat" | "structured" | "stream" | "embedding"
    model_requested: str
    model_served: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    provider_cost_usd: Optional[Decimal]
    header_cost_usd: Optional[Decimal]
    attempt: int


RagLlmUsageCallback = Callable[[RagLlmUsageEvent], None]

# Tracks the 1-based attempt number inside _retry_same / _with_failover without
# altering the 1-arg ``attempt(model)`` callable contract.
_ATTEMPT_VAR: contextvars.ContextVar[int] = contextvars.ContextVar("rag_llm_attempt", default=1)

# Conditions worth retrying or failing over to another model, rather than
# aborting: rate limits and transient upstream server errors.
# HTTP 401/402/403 are fatal auth/billing failures and are intentionally excluded.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
FATAL_AUTH_OR_BILLING_STATUS = {401, 402, 403}
PAYMENT_REQUIRED_MARKERS = (
    "run out of credits",
    "insufficient credits",
    "payment required",
    "budget exceeded",
    "exceeded your current quota",
)
RETRYABLE_MARKERS = (
    "rate limit", "overloaded", "timeout", "timed out",
    "temporarily unavailable", "service unavailable", "capacity",
    # Transport-level failures. Concurrent indexing can momentarily exhaust a
    # local router's connection pool, which surfaces as a bare connection error
    # rather than an HTTP status.
    "connection error", "connection reset", "connection aborted",
    "connection refused", "server disconnected", "remote end closed",
    "temporary failure in name resolution", "broken pipe",
)


def _iter_exc_chain(exc: BaseException):
    """Yield *exc* and its ``__cause__`` chain without cycling."""
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = getattr(cur, "__cause__", None)


def _extract_status_code(exc: BaseException) -> Optional[int]:
    """Return the first HTTP status code found on *exc* or its ``__cause__`` chain."""
    for cur in _iter_exc_chain(exc):
        status = getattr(cur, "status_code", None)
        if status is None:
            status = getattr(getattr(cur, "response", None), "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _is_payment_required(exc: BaseException) -> bool:
    """True when *exc* (or its cause) represents HTTP 402 or budget/credit exhaustion."""
    if _extract_status_code(exc) == 402:
        return True
    for cur in _iter_exc_chain(exc):
        text = str(cur).lower()
        if any(marker in text for marker in PAYMENT_REQUIRED_MARKERS):
            return True
    return False


def _is_fatal_auth_or_billing(exc: BaseException) -> bool:
    """True for HTTP 401, 402, 403 or budget/credit exhaustion across the cause chain."""
    status = _extract_status_code(exc)
    if status in FATAL_AUTH_OR_BILLING_STATUS:
        return True
    return _is_payment_required(exc)


def _is_retryable(exc: Exception) -> bool:
    if _is_fatal_auth_or_billing(exc):
        return False
    status = _extract_status_code(exc)
    if status in RETRYABLE_STATUS:
        return True
    text = str(exc).lower()
    return any(marker in text for marker in RETRYABLE_MARKERS)


def _should_fallback_to_plain(exc: BaseException) -> bool:
    """True only when a structured completion failed due to schema/format incompatibility.

    Never returns True for fatal auth/billing errors (401/402/403) or exhausted
    transient/rate-limit/timeout/deadline failures so callers do not suffer
    double retry amplification.
    """
    if _is_fatal_auth_or_billing(exc):
        return False
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, Exception) and _is_retryable(cur):
            return False
        low = str(cur).lower()
        if "retry deadline" in low:
            return False
    status = _extract_status_code(exc)
    if status in (400, 422):
        return True
    for cur in _iter_exc_chain(exc):
        if isinstance(cur, (AttributeError, ValueError)):
            return True
        cls_name = type(cur).__name__.lower()
        if "lengthfinishreason" in cls_name or "validation" in cls_name or "parse" in cls_name:
            return True
        low = str(cur).lower()
        if any(
            tok in low
            for tok in ("response_format", "json_schema", "structured", "parse", "unsupported")
        ):
            return True
    return False


def _is_stream_options_error(exc: Exception) -> bool:
    """True when an endpoint or SDK rejected ``stream_options`` specifically."""
    if isinstance(exc, TypeError) and "stream_options" in str(exc):
        return True
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc).lower()
    if "stream_options" in text or "include_usage" in text:
        return status in (None, 400, 422)
    return False


def _get_header(headers: Any, name: str) -> Optional[str]:
    """Case-insensitive header lookup supporting httpx.Headers and plain dicts."""
    if headers is None:
        return None
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    target = name.lower()
    if isinstance(headers, Mapping):
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == target and v is not None:
                return str(v)
    return None


def _field(obj: Any, key: str) -> Any:
    """Read a field from a mapping, attribute, or Pydantic v2 ``model_extra``."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    val = getattr(obj, key, None)
    if val is not None:
        return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, Mapping):
        return extra.get(key)
    return None


def _as_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _parse_decimal(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return None if (value.is_nan() or value.is_infinite()) else value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        value = str(value)
    elif isinstance(value, int):
        value = str(value)
    elif isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    else:
        return None
    try:
        parsed = Decimal(value)
    except (InvalidOperation, ValueError, TypeError):
        return None
    if parsed.is_nan() or parsed.is_infinite():
        return None
    return parsed


def _build_usage_event(
    op: str,
    model_requested: str,
    *,
    usage: Any,
    response_model: Optional[str],
    headers: Any,
    attempt: int,
) -> RagLlmUsageEvent:
    header_model = (_get_header(headers, "x-litellm-model-name") or "").strip()
    resp_model = (str(response_model).strip() if response_model else "")
    model_served = header_model or resp_model or model_requested

    raw_prompt = _field(usage, "prompt_tokens")
    if raw_prompt is None and op == "embedding":
        raw_prompt = _field(usage, "total_tokens")
    prompt_tokens = _as_int(raw_prompt)

    prompt_details = _field(usage, "prompt_tokens_details")
    cached_tokens = _as_int(_field(prompt_details, "cached_tokens"))

    completion_tokens = _as_int(_field(usage, "completion_tokens"))
    completion_details = _field(usage, "completion_tokens_details")
    reasoning_tokens = _as_int(_field(completion_details, "reasoning_tokens"))

    provider_cost_usd = _parse_decimal(_field(usage, "cost"))
    header_cost_usd = _parse_decimal(_get_header(headers, "x-litellm-response-cost"))

    return RagLlmUsageEvent(
        op=op,
        model_requested=model_requested,
        model_served=model_served,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        provider_cost_usd=provider_cost_usd,
        header_cost_usd=header_cost_usd,
        attempt=max(1, int(attempt)),
    )


class LLMService:
    def __init__(
        self,
        config: RAGConfig,
        *,
        on_usage: Optional[RagLlmUsageCallback] = None,
    ):
        self.config = config
        self.client = AsyncOpenAI(
            base_url=config.api_base,
            api_key=config.api_key
        )
        effective_on_usage = on_usage if on_usage is not None else config.on_usage
        _validate_sync_callback(effective_on_usage, "on_usage")
        self.on_usage: Optional[RagLlmUsageCallback] = effective_on_usage
        # Which model actually served each successful call, not which one was
        # configured. With fallbacks enabled those differ, and silently so: a
        # router cooldown mid-run can leave half a graph extracted by the
        # primary model and half by a fallback, which is indistinguishable
        # afterwards from a graph the primary built alone. Extraction variance
        # is large enough that this changes what a measurement means.
        self.served: collections.Counter = collections.Counter()

    # ------------------------------------------------------------ telemetry

    def _emit_usage(self, event: RagLlmUsageEvent) -> None:
        cb = self.on_usage
        if cb is None:
            return
        start = time.perf_counter()
        try:
            result = cb(event)
        except Exception:
            logger.warning(
                "on_usage callback raised an exception for op=%s model=%s; ignoring.",
                event.op,
                event.model_requested,
                exc_info=True,
            )
            return
        elapsed = time.perf_counter() - start
        cb_name = getattr(cb, "__qualname__", None) or getattr(cb, "__name__", type(cb).__name__)
        if inspect.isawaitable(result):
            if inspect.iscoroutine(result):
                result.close()
            logger.error(
                "on_usage callback %s returned an awaitable (%s) for op=%s; "
                "callbacks must be synchronous and non-blocking — event ignored.",
                cb_name,
                type(result).__name__,
                event.op,
            )
            return
        if elapsed > _SLOW_CALLBACK_WARN_SECS:
            logger.warning(
                "on_usage callback %s blocked the event loop for %.2fms (>%.0fms threshold) "
                "on op=%s; callbacks must be non-blocking (accumulate in-memory or use "
                "queue.put_nowait).",
                cb_name,
                elapsed * 1000.0,
                _SLOW_CALLBACK_WARN_SECS * 1000.0,
                event.op,
            )

    async def _call_raw(self, resource: Any, method_name: str, **kwargs: Any) -> Tuple[Any, Any]:
        """Invoke an OpenAI resource method, capturing HTTP headers when ``on_usage`` is set."""
        if self.on_usage is not None:
            raw_resource = getattr(resource, "with_raw_response", None)
            if raw_resource is not None:
                raw_method = getattr(raw_resource, method_name, None)
                if raw_method is not None:
                    raw_response = await raw_method(**kwargs)
                    headers = getattr(raw_response, "headers", None)
                    parse_fn = getattr(raw_response, "parse", None)
                    if callable(parse_fn):
                        parsed = parse_fn()
                        if inspect.isawaitable(parsed):
                            parsed = await parsed
                    else:
                        parsed = raw_response
                    return parsed, headers
        method = getattr(resource, method_name)
        return await method(**kwargs), None

    # -------------------------------------------------------------- embeddings

    def _encoding_format_kwargs(self) -> Dict[str, Any]:
        """Pin the wire format for embeddings, or defer to the SDK when unset.

        Left alone, the OpenAI SDK negotiates 'base64' by itself. Gateways that
        front non-OpenAI providers reject the parameter outright rather than
        ignoring it — litellm in front of Vertex AI fails every embedding call
        with UnsupportedParamsError — so the portable move is to state 'float'.
        """
        fmt = self.config.embedding_encoding_format
        return {"encoding_format": fmt} if fmt else {}

    async def get_embedding(self, text: str) -> List[float]:
        """Generate an embedding vector for a text.

        Raises on failure unless ``config.allow_embedding_fallback`` is set. A
        fallback vector shares a table with real embeddings but lives in an
        unrelated geometry, so distances between the two are meaningless — silently
        substituting one corrupts the index rather than degrading it.
        """
        async def attempt(_model: str):
            # Embedding models are not interchangeable across vector spaces, so
            # only the configured one is retried — never failed over.
            response, headers = await self._call_raw(
                self.client.embeddings,
                "create",
                input=text,
                model=self.config.embedding_model,
                **self._encoding_format_kwargs(),  # type: ignore[arg-type]
            )
            if self.on_usage is not None:
                self._emit_usage(_build_usage_event(
                    "embedding",
                    self.config.embedding_model,
                    usage=getattr(response, "usage", None),
                    response_model=getattr(response, "model", None),
                    headers=headers,
                    attempt=_ATTEMPT_VAR.get(),
                ))
            return response.data[0].embedding

        try:
            vec = await self._retry_same(attempt, "Embedding")
        except Exception as e:
            if not self.config.allow_embedding_fallback:
                raise EmbeddingError(
                    f"Embedding request to {self.config.api_base} "
                    f"(model={self.config.embedding_model}) failed: {e}. "
                    f"Set RAGConfig.allow_embedding_fallback=True to use local/deterministic "
                    f"vectors instead, but note they are not comparable with API embeddings."
                ) from e
            logger.warning("Embedding API failed (%s); using local fallback vector.", e)
            return self._generate_local_fallback_embedding(text, self.config.embedding_dim)

        if len(vec) != self.config.embedding_dim:
            raise EmbeddingError(
                f"Embedding model '{self.config.embedding_model}' returned {len(vec)} "
                f"dimensions but RAGConfig.embedding_dim is {self.config.embedding_dim}. "
                f"The vector column will reject this write."
            )
        return vec

    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embed several texts, in as few requests as the endpoint allows.

        Indexing a chunk needs one embedding per extracted entity. Issued one at
        a time those round trips dominate indexing latency, and the OpenAI
        embeddings endpoint accepts a batch natively.

        Batched rather than sent whole, because endpoints cap inputs per
        request and exceeding the cap is a 400 -- not retryable, so the request
        simply fails. Unbatched, a densely populated chunk that extracted more
        entities than the cap lost its entire passage on a limit that has
        nothing to do with the passage.
        """
        if not texts:
            return []

        size = max(1, self.config.embedding_batch_size)
        if len(texts) <= size:
            return await self._embed_batch(texts)

        out: List[List[float]] = []
        for start in range(0, len(texts), size):
            out.extend(await self._embed_batch(texts[start:start + size]))
        if len(out) != len(texts):
            raise EmbeddingError(
                f"Batched embedding returned {len(out)} vectors for {len(texts)} inputs."
            )
        return out

    async def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """One embedding request, within the endpoint's input limit."""

        async def attempt(_model: str):
            response, headers = await self._call_raw(
                self.client.embeddings,
                "create",
                input=texts,
                model=self.config.embedding_model,
                **self._encoding_format_kwargs(),  # type: ignore[arg-type]
            )
            if self.on_usage is not None:
                self._emit_usage(_build_usage_event(
                    "embedding",
                    self.config.embedding_model,
                    usage=getattr(response, "usage", None),
                    response_model=getattr(response, "model", None),
                    headers=headers,
                    attempt=_ATTEMPT_VAR.get(),
                ))
            # The API may return results out of order; index is authoritative.
            ordered = sorted(response.data, key=lambda d: d.index)
            return [d.embedding for d in ordered]

        try:
            vecs = await self._retry_same(attempt, "Batch embedding")
        except Exception as e:
            if not self.config.allow_embedding_fallback:
                raise EmbeddingError(
                    f"Batch embedding request to {self.config.api_base} "
                    f"(model={self.config.embedding_model}, n={len(texts)}) failed: {e}"
                ) from e
            logger.warning("Batch embedding failed (%s); using local fallback vectors.", e)
            return [self._generate_local_fallback_embedding(t, self.config.embedding_dim) for t in texts]

        if len(vecs) != len(texts):
            raise EmbeddingError(
                f"Embedding model returned {len(vecs)} vectors for {len(texts)} inputs."
            )
        for vec in vecs:
            if len(vec) != self.config.embedding_dim:
                raise EmbeddingError(
                    f"Embedding model '{self.config.embedding_model}' returned {len(vec)} "
                    f"dimensions but RAGConfig.embedding_dim is {self.config.embedding_dim}."
                )
        return vecs

    def _generate_local_fallback_embedding(self, text: str, dim: int) -> List[float]:
        """Produce a fallback vector when the embedding API is unavailable.

        Tries local transformer models first, then falls back to a deterministic
        term-hash unit vector. Determinism is load-bearing: vectors written at
        index time must still match at query time in a later process.
        """
        for loader in (self._try_fastembed, self._try_sentence_transformers):
            vec = loader(text)
            if vec is None:
                continue
            if len(vec) == dim:
                return vec
            logger.warning(
                "Local embedding model returned %d dims, but embedding_dim is %d; skipping.",
                len(vec), dim
            )

        return self._term_hash_embedding(text, dim)

    @staticmethod
    def _try_fastembed(text: str) -> Optional[List[float]]:
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
            model = TextEmbedding()
            return [float(x) for x in next(model.embed([text]))]
        except Exception:
            return None

    @staticmethod
    def _try_sentence_transformers(text: str) -> Optional[List[float]]:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            model = SentenceTransformer("all-MiniLM-L6-v2")
            return [float(x) for x in model.encode(text).tolist()]
        except Exception:
            return None

    @staticmethod
    def _term_hash_embedding(text: str, dim: int) -> List[float]:
        """Deterministic term-frequency hash vector.

        Uses SHA-256 for the bucket index as well as the magnitude. Python's
        builtin ``hash()`` is salted per process (PYTHONHASHSEED), so using it
        here produced a different vector on every run — meaning nothing indexed
        could ever be retrieved after a restart.
        """
        words = [w.strip() for w in text.lower().split() if w.strip()]
        vec = [0.0] * dim
        if not words or dim <= 0:
            return vec

        for word in words:
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            bucket_seed = int.from_bytes(digest[:8], "big")
            for idx, byte in enumerate(digest):
                dim_idx = (bucket_seed + idx) % dim
                vec[dim_idx] += (byte - 128) / 128.0

        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    # ------------------------------------------------------------- completions

    def _deadline(self) -> float:
        """Monotonic instant after which a call stops retrying."""
        return time.monotonic() + max(0.0, self.config.retry_deadline_secs)

    async def _retry_same(self, attempt, what: str) -> Any:
        """Retry a single target with backoff, without switching models."""
        last: Optional[Exception] = None
        deadline = self._deadline()
        for tries in range(1, max(1, self.config.max_retries) + 1):
            token = _ATTEMPT_VAR.set(tries)
            try:
                return await attempt(self.config.embedding_model)
            except Exception as e:
                last = e
                if not _is_retryable(e):
                    raise
                logger.warning(
                    "%s attempt %d/%d failed (%s)", what, tries, self.config.max_retries, str(e)[:160]
                )
                if time.monotonic() >= deadline:
                    logger.warning("%s: retry deadline reached; giving up.", what)
                    break
                if tries < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_backoff_secs * tries)
            finally:
                _ATTEMPT_VAR.reset(token)
        raise last if last else RuntimeError(f"{what} failed")

    def _model_candidates(self, role: Optional[str] = None) -> List[str]:
        """The role's model first, then declared fallbacks, preserving order.

        Fallbacks are shared across roles deliberately. They exist for provider
        outages and exhausted credits, which are properties of the endpoint
        rather than of the job -- a role-specific fallback list would have to be
        maintained five times to say the same thing.
        """
        seen, models = set(), []
        for name in [self.config.model_for(role), *self.config.fallback_models]:
            if name and name not in seen:
                seen.add(name)
                models.append(name)
        return models

    async def _with_failover(self, attempt, what: str, role: Optional[str] = None) -> Any:
        """Run ``attempt(model)`` across candidate models with backoff.

        Retries the same model for transient failures, then moves to the next
        candidate. Non-retryable errors abort immediately so genuine mistakes
        (bad request, unknown model) are not masked by a long retry loop.
        """
        last: Optional[Exception] = None
        deadline = self._deadline()
        candidates = self._model_candidates(role)
        attempt_num = 0
        for model in candidates:
            for tries in range(1, max(1, self.config.max_retries) + 1):
                attempt_num += 1
                token = _ATTEMPT_VAR.set(attempt_num)
                try:
                    result = await attempt(model)
                    self.served[model] += 1
                    return result
                except Exception as e:
                    last = e
                    if _is_payment_required(e):
                        if self.config.failover_on_payment_required:
                            logger.warning(
                                "%s: model '%s' payment/budget exhausted (%s); failing over to next candidate.",
                                what, model, str(e)[:160],
                            )
                            break
                        raise LLMError(f"{what} failed for model '{model}': {e}") from e
                    if not _is_retryable(e):
                        raise LLMError(f"{what} failed for model '{model}': {e}") from e
                    logger.warning(
                        "%s: model '%s' attempt %d/%d failed (%s)",
                        what, model, tries, self.config.max_retries, str(e)[:160],
                    )
                    # A sustained outage should surface fast rather than burning
                    # retries x models x backoff on every single call.
                    if time.monotonic() >= deadline:
                        raise LLMError(
                            f"{what} exceeded the {self.config.retry_deadline_secs}s retry "
                            f"deadline at {self.config.api_base}: {e}"
                        ) from e
                    if tries < self.config.max_retries:
                        await asyncio.sleep(self.config.retry_backoff_secs * tries)
                finally:
                    _ATTEMPT_VAR.reset(token)
            logger.warning("%s: giving up on model '%s'; trying next candidate.", what, model)

        raise LLMError(
            f"{what} failed for all models {candidates} at "
            f"{self.config.api_base}: {last}"
        ) from last

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Type[BaseModel]] = None,
        role: Optional[str] = None
    ) -> Any:
        """Call the LLM completion endpoint, optionally enforcing structured output.

        ``role`` selects the configured model for that job -- see
        :meth:`RAGConfig.model_for`. It is optional and defaults to ``model``,
        so a caller that does not care keeps the single-model behaviour.

        Retries and fails over across ``fallback_models``. Raises
        :class:`LLMError` when every candidate is exhausted. Previously this
        returned ``""`` or a string stitched together from the prompt, which
        reached the caller looking like a real model answer.
        """
        if response_format is not None:
            async def structured(model: str):
                response, headers = await self._call_raw(
                    self.client.beta.chat.completions,
                    "parse",
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    response_format=response_format,
                )
                if self.on_usage is not None:
                    self._emit_usage(_build_usage_event(
                        "structured",
                        model,
                        usage=getattr(response, "usage", None),
                        response_model=getattr(response, "model", None),
                        headers=headers,
                        attempt=_ATTEMPT_VAR.get(),
                    ))
                return response.choices[0].message.parsed

            try:
                parsed = await self._with_failover(structured, "Structured completion", role)
                if parsed is not None:
                    return parsed
                logger.warning("Structured output returned no parsed value; retrying unstructured.")
            except Exception as e:
                if not _should_fallback_to_plain(e):
                    raise
                logger.warning(
                    "Structured output unsupported or unparseable (%s); retrying unstructured.",
                    str(e)[:160],
                )

        async def plain(model: str):
            response, headers = await self._call_raw(
                self.client.chat.completions,
                "create",
                model=model,
                messages=messages,  # type: ignore[arg-type]
            )
            if self.on_usage is not None:
                self._emit_usage(_build_usage_event(
                    "chat",
                    model,
                    usage=getattr(response, "usage", None),
                    response_model=getattr(response, "model", None),
                    headers=headers,
                    attempt=_ATTEMPT_VAR.get(),
                ))
            return response.choices[0].message.content or ""

        return await self._with_failover(plain, "Chat completion", role)

    async def chat_completion_stream(
        self,
        messages: List[Dict[str, str]],
        role: Optional[str] = None
    ) -> AsyncIterator[str]:
        """Stream completion content chunks.

        Referenced by the engine's ``QueryParam(stream=True)`` path, which
        previously raised AttributeError because this method did not exist.
        """
        async def open_stream(model: str):
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,  # type: ignore[arg-type]
                "stream": True,
            }
            if self.on_usage is not None:
                kwargs["stream_options"] = {"include_usage": True}
            try:
                stream_obj, headers = await self._call_raw(
                    self.client.chat.completions, "create", **kwargs
                )
            except Exception as exc:
                if "stream_options" in kwargs and _is_stream_options_error(exc):
                    logger.debug(
                        "Streaming provider rejected stream_options for model '%s' (%s); "
                        "retrying without stream_options.",
                        model,
                        str(exc)[:160],
                    )
                    kwargs.pop("stream_options", None)
                    stream_obj, headers = await self._call_raw(
                        self.client.chat.completions, "create", **kwargs
                    )
                else:
                    raise
            return stream_obj, headers, model, _ATTEMPT_VAR.get()

        # Failover applies to opening the stream. Once tokens have been yielded a
        # retry would duplicate output, so mid-stream failures propagate.
        stream, headers, model_requested, stream_attempt = await self._with_failover(
            open_stream, "Streaming chat completion", role
        )

        final_usage: Any = None
        stream_model: Optional[str] = None
        try:
            async for chunk in stream:
                chunk_model = getattr(chunk, "model", None)
                if chunk_model:
                    stream_model = chunk_model
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    final_usage = chunk_usage
                if not chunk.choices:
                    continue
                content = getattr(chunk.choices[0].delta, "content", None)
                if content:
                    yield content
        except Exception as e:
            raise LLMError(
                f"Streaming chat completion failed mid-stream at {self.config.api_base}: {e}"
            ) from e
        else:
            if self.on_usage is not None:
                self._emit_usage(_build_usage_event(
                    "stream",
                    model_requested,
                    usage=final_usage,
                    response_model=stream_model,
                    headers=headers,
                    attempt=stream_attempt,
                ))
