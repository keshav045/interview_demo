"""Run leakage-safe six-dimension evaluation on a bounded GT V2 split."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps/api"))

from app.config import Settings  # noqa: E402
from app.llm.base import LLMQuotaError  # noqa: E402
from app.llm.router import build_llm_router  # noqa: E402
from app.services.online_judge import evaluate_online  # noqa: E402

DIMS = ("correctness", "depth", "relevance", "concept_coverage", "practical_understanding", "clarity")


def load_rows(path: Path, split: str, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in rows if row.get("split") == split and row.get("answer")]
    return selected[:limit]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "groundtruth/gt_data_v2.jsonl")
    parser.add_argument("--split", choices=("anchor", "dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "evals/online_eval/latest.jsonl")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    settings = Settings()
    settings.validate_online_llm()
    provider = build_llm_router(settings, role="judge")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = [
        json.loads(line)
        for line in args.output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if args.output.exists() else []
    completed_ids = {record["id"] for record in records}
    if any(record.get("split") != args.split or record.get("prompt_version") != "judge-v4.1" for record in records):
        parser.error("Checkpoint uses another split or prompt version; choose a new --output path")
    paused = False
    errors: list[float] = []
    within_one = 0
    comparisons = 0
    for row in load_rows(args.dataset, args.split, args.limit):
        if row["id"] in completed_ids:
            continue
        started = time.perf_counter()
        expected_topics = [
            *row.get("expected_topics", {}).get("required", []),
            *row.get("expected_topics", {}).get("optional", []),
        ]
        # Only candidate-visible inputs are dispatched. Labels, reference answers,
        # rationales, tags and quality tiers remain local.
        try:
            result = evaluate_online(
                row["question"], row["answer"], expected_topics, provider, settings
            )
        except LLMQuotaError as exc:
            paused = True
            print(json.dumps({"status": "paused", "reason": str(exc), "completed": len(records)}))
            break
        predicted = {dimension: getattr(result, dimension) for dimension in DIMS}
        expected = row["expected_scores"]
        record = {
            "id": row["id"], "family_id": row["family_id"], "split": args.split,
            "predicted_scores": predicted, "expected_scores": expected,
            "flags": result.flags, "model": result.judge_model,
            "prompt_version": result.prompt_version,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        records.append(record)
        with args.output.open("a", encoding="utf-8") as checkpoint:
            checkpoint.write(json.dumps(record) + "\n")

    errors = []
    within_one = 0
    comparisons = 0
    expected_count = 0
    for record in records:
        for dimension in DIMS:
            expected_value = record["expected_scores"].get(dimension)
            predicted_value = record["predicted_scores"].get(dimension)
            expected_count += int(expected_value is not None)
            if expected_value is None or predicted_value is None:
                continue
            error = abs(float(expected_value) - float(predicted_value))
            errors.append(error)
            within_one += int(error <= 1)
            comparisons += 1
    summary = {
        "rows": len(records), "split": args.split,
        "paused": paused,
        "mae": round(statistics.mean(errors), 4) if errors else None,
        "within_one": round(within_one / comparisons, 4) if comparisons else None,
        "comparisons": comparisons,
        "score_coverage": round(comparisons / expected_count, 4) if expected_count else None,
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
