from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2 import sql

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rag_benchmark import (
    BM25Index,
    CORPUS_PATH,
    MODELS,
    call_model,
    load_env,
    load_jsonl,
    mean,
    retrieval_metrics,
    score_result,
    summarize,
)
from scripts.reliability import summarize_repeated_tasks


HARD_QUESTIONS_PATH = ROOT / "datasets" / "questions_hard.jsonl"
EMBEDDING_MODEL = "embedding-3"
EMBEDDING_DIMENSIONS = 1024
EMBEDDING_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", action="append", default=[])
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeat-k", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output-dir", default="reports/hybrid-v2")
    return parser.parse_args()


def embed_texts(texts: list[str]) -> tuple[list[list[float]], dict[str, Any]]:
    api_key = os.environ.get("GLM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GLM_API_KEY for embedding-3")

    body = {
        "model": EMBEDDING_MODEL,
        "input": texts,
        "dimensions": EMBEDDING_DIMENSIONS,
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                EMBEDDING_URL,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            ordered = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in ordered]
            if len(vectors) != len(texts):
                raise ValueError("Embedding count mismatch")
            return vectors, payload.get("usage", {})
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Embedding API failed: {last_error}")


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"


def prepare_pgvector(
    documents: list[dict[str, Any]],
    document_vectors: list[list[float]],
) -> tuple[Any, str]:
    dsn = os.environ.get("PGVECTOR_DATABASE_URL")
    schema_name = os.environ.get("PGVECTOR_SCHEMA", "rag_benchmark")
    if not dsn:
        raise RuntimeError("Missing PGVECTOR_DATABASE_URL")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema_name):
        raise RuntimeError("Invalid PGVECTOR_SCHEMA")

    connection = psycopg2.connect(dsn)
    connection.autocommit = True
    schema = sql.Identifier(schema_name)

    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(schema)
        )
        cursor.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {}.documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
                    embedding vector({}) NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            ).format(schema, sql.Literal(EMBEDDING_DIMENSIONS))
        )
        for document, vector in zip(
            documents,
            document_vectors,
            strict=True,
        ):
            cursor.execute(
                sql.SQL(
                    """
                    INSERT INTO {}.documents
                        (id, title, text, tags, embedding, updated_at)
                    VALUES (%s, %s, %s, %s::jsonb, %s::vector, now())
                    ON CONFLICT (id) DO UPDATE SET
                        title = EXCLUDED.title,
                        text = EXCLUDED.text,
                        tags = EXCLUDED.tags,
                        embedding = EXCLUDED.embedding,
                        updated_at = now()
                    """
                ).format(schema),
                (
                    document["id"],
                    document["title"],
                    document["text"],
                    json.dumps(document.get("tags", []), ensure_ascii=False),
                    vector_literal(vector),
                ),
            )
    return connection, schema_name


def vector_search(
    connection: Any,
    schema_name: str,
    query_vector: list[float],
    limit: int,
) -> list[dict[str, Any]]:
    schema = sql.Identifier(schema_name)
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                """
                SELECT id, distance
                FROM (
                    SELECT id, embedding <=> %s::vector AS distance
                    FROM {}.documents
                ) ranked
                ORDER BY distance
                LIMIT %s
                """
            ).format(schema),
            (vector_literal(query_vector), limit),
        )
        rows = cursor.fetchall()
    return [
        {"id": row[0], "distance": float(row[1])}
        for row in rows
    ]


def rrf_fuse(
    rankings: list[list[str]],
    rrf_k: int,
    top_k: int,
) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = (
                scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            )
    return [
        doc_id
        for doc_id, _ in sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]
    ]


def retrieval_summary(
    mode_results: list[dict[str, Any]],
    answerable_ids: set[str],
) -> dict[str, Any]:
    rows = [
        row["metrics"] for row in mode_results
        if row["question_id"] in answerable_ids
    ]
    return {
        "questions": len(rows),
        "hit": mean([row["hit"] for row in rows]) or 0.0,
        "recall": mean([row["recall"] for row in rows]) or 0.0,
        "mrr": mean([row["reciprocal_rank"] for row in rows]) or 0.0,
        "ndcg": mean([row["ndcg"] for row in rows]) or 0.0,
    }


def write_report(
    retrieval_modes: dict[str, dict[str, Any]],
    generation_summaries: dict[str, dict[str, Any]],
    repeat_task_rows: list[dict[str, Any]],
    output_dir: Path,
    top_k: int,
    candidate_k: int,
    repeat_k: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    def rate(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.1%}"

    title = (
        "RAG Stability Benchmark v4"
        if repeat_k > 1
        else "RAG Hybrid Benchmark v2"
    )
    lines = [
        f"# {title}",
        "",
        f"- Retrieval candidates: Top {candidate_k}",
        f"- Final generation context: Top {top_k}",
        f"- Generation repeats per question: K={repeat_k}",
        "- Fusion: Reciprocal Rank Fusion (k=60)",
        f"- Embedding: GLM {EMBEDDING_MODEL} ({EMBEDDING_DIMENSIONS} dimensions)",
        "- Vector store: PostgreSQL + pgvector",
        "- Test set: paraphrased, multi-document and unanswerable questions",
        "",
        "## Retrieval Comparison",
        "",
        "| Mode | Questions | Hit@K | Recall@K | MRR | nDCG@K |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, metrics in retrieval_modes.items():
        lines.append(
            f"| {mode} | {metrics['questions']} | "
            f"{metrics['hit']:.1%} | {metrics['recall']:.1%} | "
            f"{metrics['mrr']:.3f} | {metrics['ndcg']:.3f} |"
        )

    lines.extend([
        "",
        "## Hybrid Generation",
        "",
        "| Model | Attempt Pass | Pass@K | Pass^K | Intermittent | Answerable | Unanswerable | Fact | Citation P | Citation R | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for model, summary in generation_summaries.items():
        p95 = summary["p95_latency_ms"]
        lines.append(
            f"| {model} | {rate(summary['end_to_end_pass_rate'])} | "
            f"{rate(summary['pass_at_k_rate'])} | "
            f"{rate(summary['pass_pow_k_rate'])} | "
            f"{summary['intermittent_failure_tasks']} | "
            f"{rate(summary['answer_pass_rate'])} | "
            f"{rate(summary['unanswerable_pass_rate'])} | "
            f"{rate(summary['average_fact_score'])} | "
            f"{rate(summary['citation_precision'])} | "
            f"{rate(summary['citation_recall'])} | "
            f"{'N/A' if p95 is None else f'{p95:.0f} ms'} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- BM25 remains strong for exact identifiers and shared vocabulary.",
        "- Vector retrieval helps with paraphrased questions.",
        "- Hybrid uses RRF to combine lexical and semantic candidates.",
        "- The test set is synthetic and still small; results are a pipeline baseline.",
        "",
    ])
    if repeat_k > 1:
        lines.extend([
            "## Stability Metrics",
            "",
            f"- Pass@{repeat_k}: at least one success in {repeat_k} attempts.",
            f"- Pass^{repeat_k}: all {repeat_k} attempts succeeded.",
            "- Intermittent: passed at least once but did not pass every attempt.",
            "",
        ])
    (output_dir / "summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps({
            "retrieval": retrieval_modes,
            "generation": generation_summaries,
            "repeat_tasks": repeat_task_rows,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if repeat_task_rows:
        with (output_dir / "repeat-tasks.csv").open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(repeat_task_rows[0]),
            )
            writer.writeheader()
            writer.writerows(repeat_task_rows)


def main() -> None:
    args = parse_args()
    env_files = args.env_file or [".env", ".env.pg"]
    for env_file in env_files:
        load_env(env_file)

    documents = load_jsonl(CORPUS_PATH)
    questions = load_jsonl(HARD_QUESTIONS_PATH)
    if args.limit:
        questions = questions[:args.limit]

    document_texts = [
        f"{document['title']}\n{document['text']}"
        for document in documents
    ]
    question_texts = [question["question"] for question in questions]
    vectors, embedding_usage = embed_texts(document_texts + question_texts)
    document_vectors = vectors[:len(document_texts)]
    question_vectors = vectors[len(document_texts):]

    connection, schema_name = prepare_pgvector(
        documents,
        document_vectors,
    )
    documents_by_id = {document["id"]: document for document in documents}
    bm25 = BM25Index(documents)

    retrieval_modes: dict[str, list[dict[str, Any]]] = {
        "BM25": [],
        "Vector": [],
        "Hybrid": [],
    }
    hybrid_retrieved: dict[str, list[dict[str, Any]]] = {}

    for question, query_vector in zip(
        questions,
        question_vectors,
        strict=True,
    ):
        bm25_ids = [
            document["id"]
            for document in bm25.search(
                question["question"],
                args.candidate_k,
            )
        ]
        vector_ids = [
            document["id"]
            for document in vector_search(
                connection,
                schema_name,
                query_vector,
                args.candidate_k,
            )
        ]
        hybrid_ids = rrf_fuse(
            [bm25_ids, vector_ids],
            args.rrf_k,
            args.top_k,
        )
        hybrid_retrieved[question["id"]] = [
            documents_by_id[doc_id] for doc_id in hybrid_ids
        ]

        for mode, ids in (
            ("BM25", bm25_ids[:args.top_k]),
            ("Vector", vector_ids[:args.top_k]),
            ("Hybrid", hybrid_ids),
        ):
            retrieval_modes[mode].append({
                "question_id": question["id"],
                "doc_ids": ids,
                "metrics": retrieval_metrics(
                    ids,
                    question["relevant_doc_ids"],
                ),
            })

    connection.close()
    answerable_ids = {
        question["id"] for question in questions if question["answerable"]
    }
    retrieval_results = {
        mode: retrieval_summary(rows, answerable_ids)
        for mode, rows in retrieval_modes.items()
    }

    generation_results = []
    repeat_task_rows = []
    generation_summaries = {}
    for model in MODELS:
        if not os.environ.get(model["key_env"]):
            continue

        generation_tasks = [
            {
                "question": question,
                "repeat_index": repeat_index,
            }
            for repeat_index in range(max(1, args.repeat_k))
            for question in questions
        ]

        def run_question(task: dict[str, Any]) -> dict[str, Any]:
            question = task["question"]
            repeat_index = task["repeat_index"]
            if model["request_delay_ms"] > 0:
                time.sleep(model["request_delay_ms"] / 1000)
            retrieved = hybrid_retrieved[question["id"]]
            response = call_model(model, question["question"], retrieved)
            score = score_result(question, retrieved, response)
            return {
                "model_label": model["label"],
                "model": model["model"],
                "question_id": question["id"],
                "question": question["question"],
                "repeat_index": repeat_index,
                "answerable": question["answerable"],
                "retrieved_doc_ids": [
                    document["id"] for document in retrieved
                ],
                "response": response,
                **score,
            }

        with ThreadPoolExecutor(
            max_workers=max(
                1,
                min(args.concurrency, model["max_concurrency"]),
            )
        ) as executor:
            model_results = list(executor.map(run_question, generation_tasks))
        generation_results.extend(model_results)
        answerable_attempts = len(answerable_ids) * max(1, args.repeat_k)
        unanswerable_attempts = (
            len(questions) - len(answerable_ids)
        ) * max(1, args.repeat_k)
        summary = summarize(
            model_results,
            answerable_attempts,
            unanswerable_attempts,
        )
        reliability_metrics, task_rows = summarize_repeated_tasks(
            model_results,
            max(1, args.repeat_k),
        )
        summary.update(reliability_metrics[model["label"]])
        generation_summaries[model["label"]] = summary
        repeat_task_rows.extend(task_rows)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (output_dir / f"hybrid-results-{timestamp}.json").write_text(
        json.dumps({
            "embedding": {
                "model": EMBEDDING_MODEL,
                "dimensions": EMBEDDING_DIMENSIONS,
                "usage": embedding_usage,
            },
            "retrieval_modes": retrieval_modes,
            "retrieval_summary": retrieval_results,
            "generation_results": generation_results,
            "generation_summary": generation_summaries,
            "repeat_tasks": repeat_task_rows,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(
        retrieval_results,
        generation_summaries,
        repeat_task_rows,
        output_dir,
        args.top_k,
        args.candidate_k,
        max(1, args.repeat_k),
    )
    print(json.dumps({
        "retrieval": retrieval_results,
        "generation": generation_summaries,
    }, ensure_ascii=False, indent=2))
    print(f"Report: {(output_dir / 'summary.md').resolve()}")


if __name__ == "__main__":
    main()
