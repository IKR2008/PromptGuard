"""Hardened FastAPI LLM Guardrail Gateway for PromptGuard.

Run locally:
    uvicorn api_proxy:app --host 0.0.0.0 --port 8000

Security features:
    - Optional API key auth via X-API-Key / Authorization header (PROMPTGUARD_API_KEY)
    - Sliding-window per-client rate limiting (RATE_LIMIT_PER_MIN, default 60/min)
    - Strict request-size enforcement (MAX_PROMPT_CHARS, default 12,000)
    - Multi-turn conversation scanning on /v1/chat/completions
    - Configurable risk threshold via X-Risk-Threshold header or DEFAULT_RISK_THRESHOLD
    - Safe upstream error handling + optional SSE streaming pass-through
    - Privacy-preserving structured security logs (no raw prompt text stored)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict, conint, confloat

from detector import DEFAULT_BLOCK_THRESHOLD, MAX_INPUT_CHARS, PromptGuard

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("promptguard.gateway")

app = FastAPI(
    title="PromptGuard Security Gateway",
    version="3.0.0",
    description="Hardened real-time hybrid ML + rule-based LLM firewall proxy.",
)

guard = PromptGuard()

UPSTREAM_LLM_URL = os.getenv("UPSTREAM_LLM_URL", "").strip()
UPSTREAM_API_KEY = os.getenv("UPSTREAM_API_KEY", "").strip()
PROXY_API_KEY = os.getenv("PROMPTGUARD_API_KEY", "").strip()
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
DEFAULT_THRESHOLD = max(10, min(95, int(os.getenv("DEFAULT_RISK_THRESHOLD", str(DEFAULT_BLOCK_THRESHOLD)))))
ALLOW_CLIENT_THRESHOLD_OVERRIDE = os.getenv("ALLOW_CLIENT_THRESHOLD_OVERRIDE", "false").lower() in {"1", "true", "yes"}
MAX_MESSAGES = int(os.getenv("MAX_MESSAGES", "40"))

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def _client_fingerprint(request: Request) -> str:
    ip = request.client.host if request.client else "unknown"
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:12]


def _check_auth(x_api_key: str | None, authorization: str | None) -> None:
    expected = os.getenv("PROMPTGUARD_API_KEY", PROXY_API_KEY).strip()
    if not expected:
        # Local demo mode only. Set PROMPTGUARD_API_KEY before exposing this service.
        return
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip()
    if x_api_key != expected and bearer != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _check_rate_limit(request: Request) -> None:
    limit = int(os.getenv("RATE_LIMIT_PER_MIN", str(RATE_LIMIT_PER_MIN)))
    if limit <= 0:
        return
    now = time.monotonic()
    key = _client_fingerprint(request)
    bucket = _rate_buckets[key]
    while bucket and (now - bucket[0]) > 60.0:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
    bucket.append(now)
    # Prevent the in-memory limiter map from growing forever on high-cardinality clients.
    if len(_rate_buckets) > 10_000:
        stale = [k for k, v in _rate_buckets.items() if not v or now - v[-1] > 120]
        for stale_key in stale[:5_000]:
            _rate_buckets.pop(stale_key, None)


def _parse_threshold(header_val: str | None) -> int:
    if not header_val or not ALLOW_CLIENT_THRESHOLD_OVERRIDE:
        return DEFAULT_THRESHOLD
    try:
        return max(10, min(95, int(header_val)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="X-Risk-Threshold must be an integer.") from exc


def _log_security_event(
    request_id: str,
    client_hash: str,
    endpoint: str,
    verdict: dict[str, Any],
) -> None:
    """Emit privacy-preserving structured JSON log (never logs raw prompt text)."""
    event = {
        "event": "promptguard_inspection",
        "request_id": request_id,
        "client_hash": client_hash,
        "endpoint": endpoint,
        "decision": verdict["decision"],
        "category": verdict["category"],
        "risk_score": verdict["risk_score"],
        "threshold": verdict["threshold"],
        "latency_ms": verdict.get("latency_ms"),
        "multi_turn_triggered": verdict.get("multi_turn_triggered", False),
    }
    logger.info(json.dumps(event))


class ScanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS, description="Untrusted prompt text to inspect.")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(..., pattern=r"^(system|developer|user|assistant|tool)$")
    content: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(default="gpt-4o-mini", min_length=1, max_length=128)
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=MAX_MESSAGES)
    temperature: confloat(ge=0, le=2) | None = 0.7
    max_tokens: conint(gt=0, le=32768) | None = None
    stream: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine_mode": guard.engine_mode,
        "auth_enabled": bool(os.getenv("PROMPTGUARD_API_KEY", PROXY_API_KEY).strip()),
        "rate_limit_per_min": RATE_LIMIT_PER_MIN,
        "max_prompt_chars": MAX_INPUT_CHARS,
        "default_threshold": DEFAULT_THRESHOLD,
        "upstream_configured": bool(UPSTREAM_LLM_URL),
        "client_threshold_override": ALLOW_CLIENT_THRESHOLD_OVERRIDE,
        "security_mode": "authenticated" if bool(os.getenv("PROMPTGUARD_API_KEY", PROXY_API_KEY).strip()) else "local_demo_no_auth",
    }


@app.post("/v1/guard/scan")
def scan_prompt(
    payload: ScanRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
    x_risk_threshold: str | None = Header(default=None),
) -> dict[str, Any]:
    _check_auth(x_api_key, authorization)
    _check_rate_limit(request)
    threshold = _parse_threshold(x_risk_threshold)
    request_id = f"pg-{uuid.uuid4().hex[:10]}"
    start = time.perf_counter()
    verdict = guard.scan(payload.prompt, threshold=threshold)
    verdict["request_id"] = request_id
    verdict["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    _log_security_event(request_id, _client_fingerprint(request), "/v1/guard/scan", verdict)
    return verdict


@app.post("/v1/chat/completions")
async def protected_chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
    x_risk_threshold: str | None = Header(default=None),
) -> Any:
    """Inspect single-turn and multi-turn messages before forwarding to an upstream LLM."""
    _check_auth(x_api_key, authorization)
    _check_rate_limit(request)

    total_chars = sum(len(m.content) for m in payload.messages)
    if total_chars > MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Combined messages exceed maximum length of {MAX_INPUT_CHARS} characters.",
        )

    user_messages = [m.model_dump() for m in payload.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message provided.")
    if any(m.role in {"system", "developer"} for m in payload.messages):
        # System/developer messages are trusted application instructions, not user input.
        # They are not scanned as user turns; they are still forwarded unchanged.
        pass

    threshold = _parse_threshold(x_risk_threshold)
    request_id = f"pg-{uuid.uuid4().hex[:10]}"
    start = time.perf_counter()
    verdict = guard.scan_conversation(user_messages, threshold=threshold)
    verdict["request_id"] = request_id
    verdict["latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
    _log_security_event(
        request_id, _client_fingerprint(request), "/v1/chat/completions", verdict
    )

    if verdict["decision"] == "BLOCKED":
        return JSONResponse(
            status_code=403,
            content={
                "error": {
                    "type": "prompt_blocked_by_firewall",
                    "request_id": request_id,
                    "message": (
                        f"Request intercepted by PromptGuard: {verdict['category']} "
                        f"({verdict['risk_score']}% risk >= {threshold}% threshold)."
                    ),
                    "verdict": verdict,
                }
            },
        )

    if not UPSTREAM_LLM_URL:
        return {
            "id": request_id,
            "object": "chat.completion",
            "firewall": verdict,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "Prompt passed PromptGuard inspection. Configure UPSTREAM_LLM_URL "
                            "and UPSTREAM_API_KEY to forward safe traffic to a live LLM."
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
        }

    headers = {"Content-Type": "application/json"}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"

    try:
        if payload.stream:
            # Open upstream before returning so its real status code is preserved.
            stream_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0))
            upstream_request = stream_client.build_request(
                "POST", UPSTREAM_LLM_URL,
                json=payload.model_dump(exclude_none=True), headers=headers,
            )
            stream_resp = await stream_client.send(upstream_request, stream=True)
            if stream_resp.status_code >= 400:
                error_bytes = await stream_resp.aread()
                await stream_resp.aclose()
                await stream_client.aclose()
                try:
                    error_body = json.loads(error_bytes.decode("utf-8"))
                except Exception:
                    error_body = {"error": "Upstream LLM returned an error."}
                return JSONResponse(status_code=stream_resp.status_code, content=error_body)

            async def stream_generator():
                try:
                    async for chunk in stream_resp.aiter_bytes():
                        yield chunk
                finally:
                    await stream_resp.aclose()
                    await stream_client.aclose()

            return StreamingResponse(
                stream_generator(),
                media_type=stream_resp.headers.get("content-type", "text/event-stream"),
                status_code=stream_resp.status_code,
            )

        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0)) as client:
            upstream_resp = await client.post(
                UPSTREAM_LLM_URL,
                json=payload.model_dump(exclude_none=True),
                headers=headers,
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Upstream LLM request timed out.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Could not connect to upstream LLM.") from exc

    try:
        body = upstream_resp.json()
    except ValueError:
        body = {"raw_response": upstream_resp.text}
    return JSONResponse(status_code=upstream_resp.status_code, content=body)
