from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily


class Metrics:
    """One registry per scheduler lifetime, with no request-specific labels."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.registry = CollectorRegistry()
        self.registry.register(self)
        self.tokens = Counter("llm_generated_tokens", "Tokens queued for streaming",
                              registry=self.registry)
        self.outcomes = Counter("llm_requests", "Terminal scheduler outcomes", ["outcome"],
                                registry=self.registry)
        for outcome in ("length", "eos", "cancelled", "error", "rejected"):
            self.outcomes.labels(outcome)
        self.wait = Histogram("llm_queue_seconds", "Admission to first batch",
                              registry=self.registry)
        self.first = Histogram("llm_first_token_seconds", "Admission to first queued token",
                               registry=self.registry)
        self.duration = Histogram("llm_completion_seconds", "Admission to successful completion",
                                  registry=self.registry)

    def collect(self):
        scheduler = self.scheduler
        cache = scheduler.prefixes
        yield GaugeMetricFamily("llm_waiting", "Requests waiting for admission to a batch",
                                value=len(scheduler.waiting))
        yield GaugeMetricFamily("llm_active", "Rows in the current model step", value=scheduler.active)
        yield GaugeMetricFamily("llm_prefix_bytes", "KV tensor bytes retained", value=cache.bytes)
        yield GaugeMetricFamily("llm_prefix_budget_bytes", "KV retention limit", value=cache.budget)
        yield CounterMetricFamily("llm_prefix_requests", "Prompt rows examined", value=cache.requests)
        yield CounterMetricFamily("llm_prefix_hits", "Rows skipping prefill work", value=cache.hits)
        yield CounterMetricFamily("llm_prefix_reused_tokens", "Prompt tokens skipped",
                                  value=cache.reused)
        yield CounterMetricFamily("llm_prefix_evictions", "Snapshots evicted", value=cache.evictions)
