"""Latency under Poisson load: p50/p99 time-to-first-token and inter-token
latency at a given request rate.

Requests arrive with exponential inter-arrival times (Poisson process) —
the standard open-loop model of production traffic; closed-loop (fixed
concurrency) benchmarks hide queueing delay, which is exactly what p99 TTFT
is supposed to expose.

Runs the engine directly (no HTTP) so numbers isolate engine performance;
point --url at a running server to include the network/serialization path.

    python -m inference.benchmarks.bench_latency --model 125m --rate 4 --n-requests 200
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from inference.benchmarks.common import add_common_args, build_engine, build_model, percentiles, synth_prompts
from inference.engine.sampler import SamplingParams


def run_poisson(args) -> None:
    model = build_model(args)
    engine = build_engine(args, model)
    rng = np.random.default_rng(args.seed)
    prompts = synth_prompts(args.n_requests, model.cfg.vocab_size, args.prompt_len, args.seed)
    arrivals = np.cumsum(rng.exponential(1.0 / args.rate, size=args.n_requests))
    params = SamplingParams(max_tokens=args.gen_len, temperature=1.0, top_k=50)

    ttft: dict[int, float] = {}
    itl: list[float] = []
    last_tok: dict[int, float] = {}
    submitted = 0
    done = 0
    arrival_time: dict[int, float] = {}

    t0 = time.perf_counter()
    while done < args.n_requests:
        now = time.perf_counter() - t0
        while submitted < args.n_requests and arrivals[submitted] <= now:
            sid = engine.add_request(prompts[submitted], params)
            arrival_time[sid] = t0 + arrivals[submitted]
            submitted += 1
        if not engine.has_work():
            # idle until the next arrival
            if submitted < args.n_requests:
                time.sleep(max(arrivals[submitted] - (time.perf_counter() - t0), 0))
            continue
        for out in engine.step():
            now_abs = time.perf_counter()
            if out.seq_id not in ttft:
                ttft[out.seq_id] = now_abs - arrival_time[out.seq_id]
            else:
                itl.append(now_abs - last_tok[out.seq_id])
            last_tok[out.seq_id] = now_abs
            if out.finished:
                done += 1

    wall = time.perf_counter() - t0
    total_out = sum(len(s.output_ids) for s in engine.seqs.values())
    print(f"\n{args.n_requests} requests @ {args.rate}/s Poisson | wall {wall:.1f}s "
          f"| {total_out / wall:.1f} out tok/s | preemptions {engine.scheduler.n_preemptions}")
    t = percentiles(list(ttft.values()))
    print(f"TTFT  p50 {t['p50'] * 1e3:8.1f} ms | p90 {t['p90'] * 1e3:8.1f} ms | "
          f"p99 {t['p99'] * 1e3:8.1f} ms")
    i = percentiles(itl)
    print(f"ITL   p50 {i['p50'] * 1e3:8.1f} ms | p90 {i['p90'] * 1e3:8.1f} ms | "
          f"p99 {i['p99'] * 1e3:8.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--rate", type=float, default=4.0, help="mean requests/sec")
    ap.add_argument("--n-requests", type=int, default=200)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    args = ap.parse_args()
    run_poisson(args)


if __name__ == "__main__":
    main()
