from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Coroutine

from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rag_benchmark import CORPUS_PATH, load_env, load_jsonl, mean


HARD_QUESTIONS_PATH = ROOT / "datasets" / "questions_hard.jsonl"
METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="reports/hybrid-v2",
        help="Hybrid report directory or JSON file",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output-dir", default="reports/ragas-v3")
    parser.add_argument("--judge-model", default="glm-5.4")
    parser.add_argument("--embedding-model", default="embedding-3")
    return parser.parse_args()


def find_hybrid_input(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    files = sorted(
        path.glob("hybrid-results-*.json"),
        key=lambda item: item.stat().st_mtime,
    )
    if not files:
        raise FileNotFoundError(f"No hybrid results found in {path}")
    return files[-1]


async def score_with_retry(
    factory: Callable[[], Coroutine[Any, Any, Any]],
    retries: int = 4,
) -> Any:
    for attempt in range(retries):
        try:
            return await factory()
        except Exception:
            if attempt == retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def metric_value(result: Any) -> float:
    return float(result.value)


async def evaluate_row(
    row: dict[str, Any],
    metrics: dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    question = row["question"]
    answer = row["response"]["answer"]
    reference = row["reference"]
    contexts = row["contexts"]

    async with semaphore:
        started = time.perf_counter()
        metric_calls = {
            "faithfulness": lambda: metrics["faithfulness"].ascore(
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    ),
            "answer_relevancy": lambda: metrics["answer_relevancy"].ascore(
                        user_input=question,
                        response=answer,
                    ),
            "context_precision": lambda: metrics["context_precision"].ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    ),
            "context_recall": lambda: metrics["context_recall"].ascore(
                        user_input=question,
                        retrieved_contexts=contexts,
                        reference=reference,
                    ),
            "answer_correctness": lambda: metrics["answer_correctness"].ascore(
                        user_input=question,
                        response=answer,
                        reference=reference,
                    ),
        }

        async def safe_metric(name: str, factory: Callable[[], Any]) -> tuple[Any, ...]:
            try:
                result = await score_with_retry(factory)
                return name, metric_value(result), getattr(result, "reason", None), None
            except Exception as exception:
                return (
                    name,
                    None,
                    None,
                    f"{type(exception).__name__}: {exception}",
                )

        outcomes = await asyncio.gather(*[
            safe_metric(name, factory)
            for name, factory in metric_calls.items()
        ])
        scores = {
            name: value for name, value, _, _ in outcomes
        }
        reasons = {
            name: reason for name, _, reason, _ in outcomes
        }
        metric_errors = {
            name: error for name, _, _, error in outcomes if error
        }
        if metric_errors:
            error = "; ".join(
                f"{name}: {message}"
                for name, message in metric_errors.items()
            )
        else:
            error = None

    return {
        "model_label": row["model_label"],
        "question_id": row["question_id"],
        "category": row.get("category"),
        "question": question,
        "answer": answer,
        "reference": reference,
        "contexts": contexts,
        "scores": scores,
        "reasons": reasons,
        "metric_errors": metric_errors,
        "error": error,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = {}
    for model in sorted({row["model_label"] for row in results}):
        rows = [row for row in results if row["model_label"] == model]
        summary = {
            "evaluations": len(rows),
            "errors": sum(1 for row in rows if row["error"]),
        }
        for metric in METRIC_NAMES:
            summary[metric] = mean([
                row["scores"][metric]
                for row in rows
                if row["scores"][metric] is not None
            ])
        summaries[model] = summary
    return summaries


def write_report(
    summaries: dict[str, Any],
    results: list[dict[str, Any]],
    output_dir: Path,
    judge_model: str,
    embedding_model: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RAGAS Semantic Evaluation v3",
        "",
        f"- Judge LLM: GLM `{judge_model}`",
        f"- Embedding: GLM `{embedding_model}`",
        "- Input: existing Hybrid v2 answers and retrieved contexts",
        "- Metrics: Faithfulness, Answer Relevancy, Context Precision, Context Recall, Answer Correctness",
        "",
        "| Model | N | Errors | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, summary in summaries.items():
        lines.append(
            f"| {model} | {summary['evaluations']} | {summary['errors']} | "
            f"{summary['faithfulness']:.3f} | "
            f"{summary['answer_relevancy']:.3f} | "
            f"{summary['context_precision']:.3f} | "
            f"{summary['context_recall']:.3f} | "
            f"{summary['answer_correctness']:.3f} |"
        )

    failures = [row for row in results if row["error"]]
    lines.extend([
        "",
        "## Errors",
        "",
        f"Total errors: {len(failures)}",
        "",
        "## Limitations",
        "",
        "- GLM-5.4 is both the RAGAS Judge and one of the generated-answer models; same-family bias is possible.",
        "- RAGAS semantic scores depend on the selected Judge, prompt and embedding model.",
        "- Deterministic retrieval, citation and refusal metrics remain authoritative.",
        "- The current synthetic dataset is small and not a production benchmark.",
        "",
    ])
    (output_dir / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def main_async(args: argparse.Namespace) -> None:
    load_env(".env")
    api_key = os.environ.get("GLM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GLM_API_KEY")

    input_path = find_hybrid_input(args.input)
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    questions = {
        question["id"]: question
        for question in load_jsonl(HARD_QUESTIONS_PATH)
    }
    documents = {
        document["id"]: document
        for document in load_jsonl(CORPUS_PATH)
    }

    candidate_rows = []
    for row in raw["generation_results"]:
        question = questions[row["question_id"]]
        if not question["answerable"] or not question.get("reference"):
            continue
        contexts = [
            f"{documents[doc_id]['title']}\n{documents[doc_id]['text']}"
            for doc_id in row["retrieved_doc_ids"]
        ]
        candidate_rows.append({
            **row,
            "question": question["question"],
            "reference": question["reference"],
            "contexts": contexts,
        })

    candidate_rows.sort(
        key=lambda row: (row["question_id"], row["model_label"])
    )
    if args.limit:
        candidate_rows = candidate_rows[:args.limit]

    base_url = os.environ.get(
        "GLM_BASE_URL",
        "https://open.bigmodel.cn/api/paas/v4",
    )
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    llm = llm_factory(
        args.judge_model,
        provider="openai",
        client=client,
        max_tokens=4096,
    )
    embeddings = embedding_factory(
        "openai",
        model=args.embedding_model,
        client=client,
    )
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
        ),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(
            llm=llm,
            embeddings=embeddings,
        ),
    }

    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    results = await asyncio.gather(*[
        evaluate_row(row, metrics, semaphore)
        for row in candidate_rows
    ])
    summaries = summarize(results)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (output_dir / f"ragas-results-{timestamp}.json").write_text(
        json.dumps({
            "input": str(input_path),
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "summaries": summaries,
            "results": results,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        summaries,
        results,
        output_dir,
        args.judge_model,
        args.embedding_model,
    )

    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"Report: {(output_dir / 'summary.md').resolve()}")


def main() -> None:
    asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    main()
