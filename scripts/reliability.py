from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Any


def unbiased_pass_at_k(n: int, c: int, k: int) -> float | None:
    """Estimate at-least-one-success probability from n samples."""
    if n < k or c > n:
        return None
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def summarize_repeated_tasks(
    results: list[dict[str, Any]],
    repeat_k: int,
    model_key: str = "model_label",
    task_key: str = "question_id",
    pass_key: str = "end_to_end_pass",
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[(str(row[model_key]), str(row[task_key]))].append(row)

    task_rows = []
    for (model, task_id), rows in sorted(grouped.items()):
        if len(rows) != repeat_k:
            raise ValueError(
                f"{model}/{task_id} has {len(rows)} attempts; expected {repeat_k}"
            )
        successes = sum(1 for row in rows if row[pass_key])
        task_rows.append({
            "model": model,
            "task_id": task_id,
            "attempts": len(rows),
            "successes": successes,
            "pass_at_k": successes > 0,
            "pass_pow_k": successes == repeat_k,
        })

    model_metrics = {}
    for model in sorted({row["model"] for row in task_rows}):
        model_rows = [row for row in task_rows if row["model"] == model]
        pass_at_k_count = sum(1 for row in model_rows if row["pass_at_k"])
        pass_pow_k_count = sum(1 for row in model_rows if row["pass_pow_k"])
        total_successes = sum(row["successes"] for row in model_rows)
        total_attempts = sum(row["attempts"] for row in model_rows)
        model_metrics[model] = {
            "repeat_k": repeat_k,
            "task_count": len(model_rows),
            "attempt_success_rate": total_successes / total_attempts,
            "pass_at_k_tasks": pass_at_k_count,
            "pass_pow_k_tasks": pass_pow_k_count,
            "pass_at_k_rate": pass_at_k_count / len(model_rows),
            "pass_pow_k_rate": pass_pow_k_count / len(model_rows),
            "intermittent_failure_tasks": (
                pass_at_k_count - pass_pow_k_count
            ),
            "average_successes_per_task": (
                total_successes / len(model_rows)
            ),
        }

    return model_metrics, task_rows
