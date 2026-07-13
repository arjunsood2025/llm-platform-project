"""FastAPI serving layer: streaming SSE token output, request queuing via the
engine's continuous-batching scheduler, Prometheus metrics.

The engine is synchronous and single-threaded by design (one CUDA stream);
the async server drives it from one background task and fans results out to
per-request asyncio queues — requests never block each other beyond GPU time.

    python -m inference.server.api --checkpoint checkpoints/125m_dpo/dpo_final.pt \
        --tokenizer tokenizer/tok32k.json --model 125m --port 8000

    curl -N localhost:8000/generate -d '{"prompt": "Once upon a time", "max_tokens": 64}'
"""
from __future__ import annotations

import argparse
import asyncio
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from inference.engine import EngineConfig, LLMEngine, SamplingParams
from inference.server import metrics as M


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)
    stream: bool = True


class ServerState:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.queues: dict[int, asyncio.Queue] = {}
        self.last_token_at: dict[int, float] = {}

    async def engine_loop(self) -> None:
        """Single driver of engine.step(); fans tokens out to request queues."""
        while True:
            if not self.engine.has_work():
                await asyncio.sleep(0.002)
                continue
            outputs = await asyncio.to_thread(self.engine.step)
            now = time.perf_counter()
            for out in outputs:
                seq = self.engine.seqs[out.seq_id]
                if out.seq_id in self.last_token_at:
                    M.ITL.observe(now - self.last_token_at[out.seq_id])
                else:
                    M.TTFT.observe(now - seq.arrival_time)
                self.last_token_at[out.seq_id] = now
                M.TOKENS_GENERATED.inc()
                q = self.queues.get(out.seq_id)
                if q is not None:
                    q.put_nowait(out)
                if out.finished:
                    M.REQUESTS_FINISHED.labels(reason=out.finish_reason or "unknown").inc()
                    M.E2E.observe(now - seq.arrival_time)
                    self.last_token_at.pop(out.seq_id, None)
            stats = self.engine.stats()
            M.RUNNING.set(stats["running"])
            M.WAITING.set(stats["waiting"])
            M.FREE_BLOCKS.set(stats["free_blocks"])
            M.PREEMPTIONS.set(stats["preemptions"])


def build_app(engine: LLMEngine) -> FastAPI:
    state = ServerState(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(state.engine_loop())
        yield
        task.cancel()

    app = FastAPI(title="llm-platform inference server", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, **engine.stats()}

    @app.get("/metrics")
    async def prometheus_metrics():
        from prometheus_client import generate_latest

        return PlainTextResponse(generate_latest(), media_type="text/plain; version=0.0.4")

    @app.post("/generate")
    async def generate(req: GenerateRequest, raw: Request):
        M.REQUESTS_TOTAL.inc()
        tok = engine.tokenizer
        params = SamplingParams(
            max_tokens=req.max_tokens, temperature=req.temperature, top_k=req.top_k,
            top_p=req.top_p, repetition_penalty=req.repetition_penalty,
        )
        prompt_ids = tok.encode(req.prompt)
        seq_id = engine.add_request(prompt_ids, params)
        q: asyncio.Queue = asyncio.Queue()
        state.queues[seq_id] = q

        async def token_stream():
            emitted: list[int] = []
            prev_text = ""
            try:
                while True:
                    out = await q.get()
                    stop = out.finished and out.finish_reason == "stop"
                    if not stop:
                        emitted.append(out.token_id)
                    # incremental detok: only emit the stable new suffix
                    text = tok.decode(emitted)
                    delta = text[len(prev_text):]
                    if delta and not delta.endswith("�"):  # hold partial utf-8
                        prev_text = text
                        yield "data: " + delta.replace("\n", "\\n") + "\n\n"
                    if out.finished:
                        yield f"event: done\ndata: {out.finish_reason}\n\n"
                        break
            finally:
                state.queues.pop(seq_id, None)

        if req.stream:
            return StreamingResponse(token_stream(), media_type="text/event-stream")

        # non-streaming: drain the queue, return the full completion
        ids: list[int] = []
        reason = None
        while True:
            out = await q.get()
            if not (out.finished and out.finish_reason == "stop"):
                ids.append(out.token_id)
            if out.finished:
                reason = out.finish_reason
                break
        state.queues.pop(seq_id, None)
        return JSONResponse({"text": tok.decode(ids), "finish_reason": reason,
                             "n_tokens": len(ids)})

    return app


def main() -> None:
    import uvicorn

    from model.config import PRESETS
    from model.transformer import Transformer
    from tokenizer.bpe import BPETokenizer
    from training.checkpoint import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model", default="125m")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--num-blocks", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--int8", action="store_true", help="int8 weight-only quantization")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = BPETokenizer.load(args.tokenizer)
    model = Transformer(PRESETS[args.model]).to(device=device, dtype=dtype).eval()
    load_checkpoint(args.checkpoint, model, restore_rng=False, map_location=device)
    if args.int8:
        from inference.engine.quantize import quantize_model

        quantize_model(model)
    engine = LLMEngine(model, EngineConfig(num_blocks=args.num_blocks,
                                           block_size=args.block_size,
                                           max_seqs=args.max_seqs, dtype=dtype),
                       tokenizer=tok)
    uvicorn.run(build_app(engine), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
