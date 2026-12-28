"""Benchmark runner comparing No Cache vs Exact-Only Cache vs Semantic Cache."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from semantic_cache_proxy.config import Settings  # noqa: E402
from semantic_cache_proxy.embedder import SemanticFeatureEmbedder  # noqa: E402
from semantic_cache_proxy.models import BenchmarkResult, ChatCompletionRequest, ChatMessage  # noqa: E402
from semantic_cache_proxy.proxy import SemanticCacheProxy  # noqa: E402
from semantic_cache_proxy.store import SemanticCacheStore  # noqa: E402
from semantic_cache_proxy.upstream import SimulatedLLMUpstream  # noqa: E402


def load_workload(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def run_mode(
    mode_name: str,
    workload: list[dict],
    *,
    latency_ms: float,
    threshold: float,
    exact_only: bool,
    disable_cache: bool,
    verbose: bool = False,
) -> BenchmarkResult:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / f"{mode_name.lower().replace(' ', '_')}.db"
        settings = Settings(
            SIMILARITY_THRESHOLD=threshold,
            DB_PATH=str(db_path),
            SIMULATED_LATENCY_MS=latency_ms,
        )
        embedder = SemanticFeatureEmbedder(dim=settings.EMBEDDING_DIM)
        store = SemanticCacheStore(
            db_path=db_path,
            embedding_dim=settings.EMBEDDING_DIM,
            ttl_seconds=settings.CACHE_TTL_SECONDS,
            max_entries=settings.MAX_CACHE_ENTRIES,
        )
        upstream = SimulatedLLMUpstream(latency_ms=latency_ms)
        proxy = SemanticCacheProxy(
            settings=settings,
            store=store,
            embedder=embedder,
            upstream=upstream,
        )

        latencies: list[float] = []
        exact_hits = 0
        semantic_hits = 0
        misses = 0
        false_hits = 0
        total_miss_expected = 0
        seen_groups: dict[str, str] = {}
        entry_id_to_group: dict[str, str] = {}

        try:
            for item in workload:
                req = ChatCompletionRequest(
                    model=item["model"],
                    messages=[ChatMessage(role="user", content=item["prompt"])],
                    temperature=0.0,
                )
                headers: dict[str, str] = {}
                if disable_cache:
                    headers["Cache-Control"] = "no-cache"
                elif exact_only:
                    headers["X-Cache-Threshold"] = "1.0001"

                result = await proxy.handle_chat_completion(req, headers=headers)
                latencies.append(result.latency_ms)

                group_id = item["group_id"]
                is_expected_miss = item["expected"] == "miss"
                if is_expected_miss:
                    total_miss_expected += 1

                if result.cache_status == "EXACT_HIT":
                    exact_hits += 1
                    matched_group = entry_id_to_group.get(result.entry_id or "", "")
                    if matched_group and matched_group != group_id:
                        false_hits += 1
                        if verbose:
                            print(
                                f"  [FALSE EXACT] #{item['id']} ({group_id}) -> {matched_group}"
                            )
                elif result.cache_status == "SEMANTIC_HIT":
                    semantic_hits += 1
                    matched_group = entry_id_to_group.get(result.entry_id or "", "")
                    if matched_group and matched_group != group_id:
                        false_hits += 1
                        if verbose:
                            print(
                                f"  [FALSE SEMANTIC] #{item['id']} ({group_id}) -> {matched_group}"
                                f" (sim={result.similarity:.4f}): {item['prompt']}"
                            )
                else:
                    misses += 1
                    if result.entry_id:
                        entry_id_to_group[result.entry_id] = group_id
                    if (
                        verbose
                        and item["expected"] == "semantic_hit"
                        and not disable_cache
                        and not exact_only
                    ):
                        print(
                            f"  [MISSED PARAPHRASE] #{item['id']} ({group_id}): {item['prompt']}"
                        )

                seen_groups.setdefault(group_id, item["prompt"])

            metrics = proxy.get_metrics()
            avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
            p95_lat = _percentile(latencies, 95.0)
            total_reqs = len(workload)
            hit_rate_pct = (
                ((exact_hits + semantic_hits) / total_reqs * 100.0) if total_reqs else 0.0
            )
            false_hit_rate_pct = (
                (false_hits / total_miss_expected * 100.0) if total_miss_expected else 0.0
            )
            cost_without = metrics.estimated_total_usd_without_cache
            total_cost = max(0.0, cost_without - metrics.usd_saved)
            cost_reduction_pct = metrics.cost_reduction_pct

            return BenchmarkResult(
                mode=mode_name,
                total_requests=total_reqs,
                exact_hits=exact_hits,
                semantic_hits=semantic_hits,
                misses=misses,
                hit_rate_pct=round(hit_rate_pct, 1),
                false_hits=false_hits,
                false_hit_rate_pct=round(false_hit_rate_pct, 2),
                total_cost_usd=round(total_cost, 6),
                usd_saved=round(metrics.usd_saved, 6),
                cost_reduction_pct=round(cost_reduction_pct, 1),
                avg_latency_ms=round(avg_lat, 2),
                p95_latency_ms=round(p95_lat, 2),
                avg_speedup_x=1.0,
                p95_speedup_x=1.0,
            )
        finally:
            store.close()


def format_markdown_table(results: list[BenchmarkResult]) -> str:
    lines = [
        (
            "| Mode | Hit Rate | Exact / Semantic / Miss | False-Hit Rate | "
            "Cost Reduction | USD Saved | Avg Latency (Speedup) | p95 Latency (Speedup) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| **{r.mode}** | {r.hit_rate_pct:.1f}% | "
            f"{r.exact_hits} / {r.semantic_hits} / {r.misses} | "
            f"{r.false_hit_rate_pct:.2f}% ({r.false_hits}) | "
            f"{r.cost_reduction_pct:.1f}% | "
            f"${r.usd_saved:.6f} | "
            f"{r.avg_latency_ms:.2f} ms ({r.avg_speedup_x:.2f}x) | "
            f"{r.p95_latency_ms:.2f} ms ({r.p95_speedup_x:.2f}x) |"
        )
    return "\n".join(lines)


async def run_benchmark(
    workload_path: Path,
    latency_ms: float = 120.0,
    threshold: float = 0.86,
    verbose: bool = False,
) -> list[BenchmarkResult]:
    workload = load_workload(workload_path)
    no_cache = await run_mode(
        "No Cache",
        workload,
        latency_ms=latency_ms,
        threshold=threshold,
        exact_only=False,
        disable_cache=True,
        verbose=verbose,
    )
    exact_only = await run_mode(
        "Exact-Only Cache",
        workload,
        latency_ms=latency_ms,
        threshold=threshold,
        exact_only=True,
        disable_cache=False,
        verbose=verbose,
    )
    semantic = await run_mode(
        "Semantic Cache",
        workload,
        latency_ms=latency_ms,
        threshold=threshold,
        exact_only=False,
        disable_cache=False,
        verbose=verbose,
    )

    base_avg = no_cache.avg_latency_ms or 1.0
    base_p95 = no_cache.p95_latency_ms or 1.0
    results = [no_cache, exact_only, semantic]
    for r in results:
        r.avg_speedup_x = round(base_avg / r.avg_latency_ms, 2) if r.avg_latency_ms > 0 else 0.0
        r.p95_speedup_x = round(base_p95 / r.p95_latency_ms, 2) if r.p95_latency_ms > 0 else 0.0
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run semantic-cache-proxy workload benchmark.")
    parser.add_argument(
        "--workload",
        type=Path,
        default=PROJECT_ROOT / "data" / "traffic_workload.json",
        help="Path to JSON traffic workload file.",
    )
    parser.add_argument(
        "--latency-ms",
        type=float,
        default=120.0,
        help="Simulated upstream LLM latency in milliseconds.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.86,
        help="Semantic cosine similarity threshold.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print missed paraphrases and false collisions.",
    )
    args = parser.parse_args()

    results = asyncio.run(
        run_benchmark(
            workload_path=args.workload,
            latency_ms=args.latency_ms,
            threshold=args.threshold,
            verbose=args.verbose,
        )
    )
    print(f"\nBenchmark: {args.workload.name} ({len(load_workload(args.workload))} requests, "
          f"{args.latency_ms:.0f}ms simulated upstream latency, threshold={args.threshold:.2f})\n")
    print(format_markdown_table(results))
    print()


if __name__ == "__main__":
    main()
