"""Minimal W3C Trace Context propagation and bounded in-process span storage."""
import json
import os
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
ZERO_TRACE = "0" * 32
ZERO_SPAN = "0" * 16


@dataclass(frozen=True)
class TraceContext:
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    flags: str = "01"

    def to_traceparent(self) -> str:
        return f"00-{self.trace_id}-{self.span_id}-{self.flags}"

    def child(self) -> "TraceContext":
        return TraceContext(
            trace_id=self.trace_id,
            span_id=secrets.token_hex(8),
            parent_span_id=self.span_id,
            flags=self.flags,
        )


def parse_traceparent(header: str | None) -> TraceContext | None:
    if not header:
        return None
    match = TRACEPARENT_RE.match(header.strip().lower())
    if not match:
        return None
    trace_id, span_id, flags = match.groups()
    if trace_id == ZERO_TRACE or span_id == ZERO_SPAN:
        return None
    return TraceContext(trace_id=trace_id, span_id=span_id, flags=flags)


def start_context(incoming_header: str | None) -> TraceContext:
    """Create a span context linked to a valid incoming W3C traceparent, or start a new trace."""
    parent = parse_traceparent(incoming_header)
    if parent is not None:
        return parent.child()
    return TraceContext(trace_id=secrets.token_hex(16), span_id=secrets.token_hex(8))


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    service: str
    start_time_ns: int = field(default_factory=time.time_ns)
    _start_perf_ns: int = field(default_factory=time.perf_counter_ns, repr=False)
    end_time_ns: int | None = None
    duration_ms: float | None = None
    status: str = "ok"
    attributes: dict = field(default_factory=dict)

    def finish(self, status: str = "ok", attributes: dict | None = None):
        if self.end_time_ns is not None:
            return
        self.end_time_ns = time.time_ns()
        self.duration_ms = round((time.perf_counter_ns() - self._start_perf_ns) / 1e6, 3)
        self.status = status
        if attributes:
            self.attributes.update(attributes)

    def as_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "service": self.service,
            "start_time_ns": self.start_time_ns,
            "end_time_ns": self.end_time_ns,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": dict(self.attributes),
        }


class SpanBuffer:
    """Thread-safe bounded ring buffer with optional JSONL export (no prompts or PII)."""

    def __init__(self, max_spans: int | None = None, jsonl_path: str | None = None):
        limit = max_spans if max_spans is not None else int(os.getenv("TRACE_MAX_SPANS", "512"))
        if limit < 1:
            raise ValueError("TRACE_MAX_SPANS must be positive")
        self._spans: deque[Span] = deque(maxlen=limit)
        self._lock = threading.Lock()
        path = jsonl_path if jsonl_path is not None else os.getenv("TRACE_JSONL_PATH")
        self._path = Path(path) if path else None

    def new_span(self, ctx: TraceContext, name: str, service: str, attributes: dict | None = None) -> Span:
        return Span(
            trace_id=ctx.trace_id,
            span_id=ctx.span_id,
            parent_span_id=ctx.parent_span_id,
            name=name,
            service=service,
            attributes=dict(attributes) if attributes else {},
        )

    def record(self, span: Span):
        data = span.as_dict()
        with self._lock:
            self._spans.append(span)
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a") as stream:
                    stream.write(json.dumps(data, separators=(",", ":")) + "\n")

    def recent(self, trace_id: str | None = None, limit: int = 100) -> list[dict]:
        bounded = max(1, min(limit, self._spans.maxlen or 100))
        with self._lock:
            items = list(self._spans)
        if trace_id:
            items = [s for s in items if s.trace_id == trace_id]
        return [s.as_dict() for s in items[-bounded:]]
