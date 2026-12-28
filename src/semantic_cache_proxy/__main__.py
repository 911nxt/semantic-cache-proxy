"""Command-line entry point for semantic-cache-proxy."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import uvicorn

from semantic_cache_proxy.config import Settings
from semantic_cache_proxy.embedder import SemanticFeatureEmbedder
from semantic_cache_proxy.models import ChatCompletionRequest, ChatMessage
from semantic_cache_proxy.proxy import SemanticCacheProxy
from semantic_cache_proxy.store import SemanticCacheStore
from semantic_cache_proxy.upstream import SimulatedLLMUpstream


def _default_workload_path() -> Path:
    candidates = [
        Path.cwd() / "data" / "traffic_workload.json",
        Path(__file__).resolve().parents[2] / "data" / "traffic_workload.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


async def _run_cli_benchmark(workload_path: Path, latency_ms: float, threshold: float) -> None:
    if not workload_path.exists():
        print(f"Workload file not found: {workload_path}", file=sys.stderr)
        raise SystemExit(1)

    workload = json.loads(workload_path.read_text(encoding="utf-8"))
    results: list[dict[str, float | int | str]] = []

    for mode, headers in (
        ("No Cache", {"Cache-Control": "no-cache"}),
        ("Exact-Only Cache", {"X-Cache-Threshold": "1.0001"}),
        ("Semantic Cache", {}),
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Settings(
                SIMILARITY_THRESHOLD=threshold,
                DB_PATH=str(Path(tmpdir) / "bench.db"),
                SIMULATED_LATENCY_MS=latency_ms,
            )
            store = SemanticCacheStore(
                db_path=cfg.DB_PATH,
                embedding_dim=cfg.EMBEDDING_DIM,
                ttl_seconds=cfg.CACHE_TTL_SECONDS,
                max_entries=cfg.MAX_CACHE_ENTRIES,
            )
            proxy = SemanticCacheProxy(
                settings=cfg,
                store=store,
                embedder=SemanticFeatureEmbedder(dim=cfg.EMBEDDING_DIM),
                upstream=SimulatedLLMUpstream(latency_ms=latency_ms),
            )
            latencies: list[float] = []
            try:
                t0 = time.perf_counter()
                for item in workload:
                    req = ChatCompletionRequest(
                        model=item["model"],
                        messages=[ChatMessage(role="user", content=item["prompt"])],
                        temperature=0.0,
                    )
                    res = await proxy.handle_chat_completion(req, headers=headers)
                    latencies.append(res.latency_ms)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                m = proxy.get_metrics()
                avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
                results.append(
                    {
                        "mode": mode,
                        "hit_rate": m.hit_rate_pct,
                        "exact": m.exact_hits,
                        "semantic": m.semantic_hits,
                        "misses": m.misses,
                        "cost_reduction": m.cost_reduction_pct,
                        "usd_saved": m.usd_saved,
                        "avg_ms": round(avg_lat, 2),
                        "elapsed_ms": round(elapsed_ms, 1),
                    }
                )
            finally:
                store.close()

    print(
        f"\nsemantic-cache-proxy benchmark ({len(workload)} requests, "
        f"{latency_ms:.0f}ms simulated upstream, threshold={threshold:.2f})\n"
    )
    print(
        "| Mode | Hit Rate | Exact / Semantic / Miss | Cost Reduction | USD Saved | Avg Latency |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| **{r['mode']}** | {r['hit_rate']:.1f}% | "
            f"{r['exact']} / {r['semantic']} / {r['misses']} | "
            f"{r['cost_reduction']:.1f}% | ${r['usd_saved']:.6f} | {r['avg_ms']:.2f} ms |"
        )
    print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="semantic-cache-proxy",
        description="OpenAI-compatible semantic caching proxy & observability dashboard.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_cmd = sub.add_parser("serve", help="Start the FastAPI proxy server and dashboard.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port number.")
    serve_cmd.add_argument("--reload", action="store_true", help="Enable auto-reload.")

    bench_cmd = sub.add_parser("benchmark", help="Replay the traffic workload benchmark.")
    bench_cmd.add_argument(
        "--workload",
        type=Path,
        default=_default_workload_path(),
        help="Path to JSON traffic workload file.",
    )
    bench_cmd.add_argument(
        "--latency-ms",
        type=float,
        default=120.0,
        help="Simulated upstream LLM latency in ms.",
    )
    bench_cmd.add_argument(
        "--threshold",
        type=float,
        default=0.86,
        help="Semantic similarity threshold.",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        uvicorn.run(
            "semantic_cache_proxy.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
    elif args.command == "benchmark":
        asyncio.run(_run_cli_benchmark(args.workload, args.latency_ms, args.threshold))


if __name__ == "__main__":
    main()
