"""Prometheus metrics for the inference server."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter("llm_requests_total", "Requests received")
REQUESTS_FINISHED = Counter("llm_requests_finished_total", "Requests finished", ["reason"])
TOKENS_GENERATED = Counter("llm_tokens_generated_total", "Output tokens generated")

TTFT = Histogram(
    "llm_time_to_first_token_seconds", "Time from arrival to first token",
    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10),
)
ITL = Histogram(
    "llm_inter_token_latency_seconds", "Latency between consecutive tokens",
    buckets=(.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1),
)
E2E = Histogram(
    "llm_request_duration_seconds", "Arrival to completion",
    buckets=(.05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60),
)

RUNNING = Gauge("llm_sequences_running", "Sequences in the running batch")
WAITING = Gauge("llm_sequences_waiting", "Sequences queued")
FREE_BLOCKS = Gauge("llm_kv_blocks_free", "Free KV cache blocks")
PREEMPTIONS = Gauge("llm_preemptions_total", "Total scheduler preemptions")
