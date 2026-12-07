from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "corpus" / "docs.jsonl"
QUESTIONS_PATH = ROOT / "datasets" / "questions.jsonl"
MODELS = (
    {
        "label": "GLM-5.4",
        "provider": "glm",
        "model": "glm-5.4",
        "model_env": "GLM_MODEL",
        "key_env": "GLM_API_KEY",
        "base_url_env": "GLM_BASE_URL",
        "default_base_url": "https://open.bigmodel.cn/api/paas/v4",
        "max_tokens": 1000,
        "max_concurrency": 2,
        "request_delay_ms": 0,
    },
    {
        "label": "MiniMax-M4",
        "provider": "minimax",
        "model": "MiniMax-M4",
        "model_env": "MINIMAX_MODEL",
        "key_env": "MINIMAX_API_KEY",
        "base_url_env": "MINIMAX_BASE_URL",
        "default_base_url": "https://api.minimax.cn/v1",
        "max_tokens": 1200,
        "max_concurrency": 1,
        "request_delay_ms": 6500,
    },
    {
        "label": "DeepSeek Flash",
        "provider": "deepseek",
        "model": "deepseek-flash",
        "key_env": "DEEPSEEK_API_KEY_A",
        "default_base_url": "https://api.deepseek.com/v1",
        "max_tokens": 500,
        "max_concurrency": 2,
        "request_delay_ms": 0,
    },
    {
        "label": "DeepSeek V4 Pro",
        "provider": "deepseek",
        "model": "deepseek-v4-pro",
        "key_env": "DEEPSEEK_API_KEY_B",
        "default_base_url": "https://api.deepseek.com/v1",
        "max_tokens": 500,
        "max_concurrency": 2,
        "request_delay_ms": 0,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output-dir", default="reports")
    return parser.parse_args()


def load_env(path: str) -> None:
    env_path = Path(path).resolve()
    if not env_path.exists():
        raise FileNotFoundError(f"Environment file not found: {env_path}")

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        value = value.strip().strip("\"'")
        if value and not os.environ.get(name):
            os.environ[name] = value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).lower()


def tokenize(text: str) -> list[str]:
    normalized = normalize(text)
    latin_words = re.findall(r"[a-z0-9_.:%-]+", normalized)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
    chinese_bigrams = [
        chinese_chars[index] + chinese_chars[index + 1]
        for index in range(len(chinese_chars) - 1)
    ]
    return latin_words + chinese_chars + chinese_bigrams


def normalize_for_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized)


class BM25Index:
    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self.documents = documents
        self.tokenized: dict[str, list[str]] = {}
        self.term_frequencies: dict[str, Counter[str]] = {}
        self.document_frequency: Counter[str] = Counter()

        for document in documents:
            searchable = " ".join([
                document["title"],
                document["title"],
                document["text"],
                " ".join(document.get("tags", [])),
            ])
            tokens = tokenize(searchable)
            self.tokenized[document["id"]] = tokens
            frequencies = Counter(tokens)
            self.term_frequencies[document["id"]] = frequencies
            self.document_frequency.update(frequencies.keys())

        self.total_documents = len(documents)
        self.average_length = statistics.mean(
            len(tokens) for tokens in self.tokenized.values()
        )

    def search(
        self,
        question: str,
        top_k: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[dict[str, Any]]:
        query_terms = tokenize(question)
        scored = []

        for document in self.documents:
            doc_id = document["id"]
            frequencies = self.term_frequencies[doc_id]
            document_length = len(self.tokenized[doc_id])
            score = 0.0

            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue
                document_frequency = self.document_frequency[term]
                inverse_document_frequency = math.log(
                    1
                    + (
                        self.total_documents - document_frequency + 0.5
                    ) / (document_frequency + 0.5),
                )
                denominator = term_frequency + k1 * (
                    1 - b + b * document_length / self.average_length
                )
                score += (
                    inverse_document_frequency
                    * term_frequency
                    * (k1 + 1)
                    / denominator
                )

            scored.append({
                **document,
                "score": score,
            })

        return sorted(
            scored,
            key=lambda item: (-item["score"], item["id"]),
        )[:top_k]


def percentile(values: list[float], ratio: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> dict[str, float]:
    relevant = set(relevant_ids)
    if not relevant:
        return {}

    retrieved = set(retrieved_ids)
    hit = float(bool(retrieved & relevant))
    recall = len(retrieved & relevant) / len(relevant)

    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1 / rank
            break

    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            dcg += 1 / math.log2(rank + 1)
    ideal_count = min(len(relevant), len(retrieved_ids))
    ideal_dcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "hit": hit,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "ndcg": ndcg,
    }


def fact_score(answer: str, required_fact_groups: list[list[str]]) -> tuple[float, list[str]]:
    normalized_answer = normalize_for_match(answer)
    missing = []
    for group in required_fact_groups:
        if not any(
            normalize_for_match(candidate) in normalized_answer
            for candidate in group
        ):
            missing.append(" / ".join(group))
    if not required_fact_groups:
        return 1.0, missing
    return (
        (len(required_fact_groups) - len(missing))
        / len(required_fact_groups),
        missing,
    )


def citation_scores(
    citations: list[str],
    relevant_doc_ids: list[str],
) -> tuple[float, float]:
    relevant = set(relevant_doc_ids)
    cited = set(citations)
    precision = (
        len(cited & relevant) / len(cited)
        if cited else 0.0
    )
    recall = (
        len(cited & relevant) / len(relevant)
        if relevant else 0.0
    )
    return precision, recall


def build_messages(
    question: str,
    retrieved: list[dict[str, Any]],
) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{document['id']}] {document['title']}\n{document['text']}"
        for document in retrieved
    )
    return [
        {
            "role": "system",
            "content": (
                "你是 RAG 问答系统。只能依据给定资料回答；"
                "资料不足时必须明确表示无法从资料确认。"
                "不得使用资料之外的知识编造答案。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"资料：\n{context}\n\n"
                f"问题：{question}\n\n"
                "只输出 JSON，字段为："
                '{"answer":"回答文本","citations":["doc-id"],'
                '"insufficient":false}'
            ),
        },
    ]


def extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("Model did not return JSON")
    return json.loads(match.group(0))


def call_model(
    model: dict[str, str],
    question: str,
    retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    api_key = os.environ.get(model["key_env"])
    if not api_key:
        raise RuntimeError(f"Missing {model['key_env']}")

    model_name = (
        os.environ.get(model["model_env"])
        if model.get("model_env")
        else model["model"]
    )
    base_url = os.environ.get(
        model.get("base_url_env", ""),
        model["default_base_url"],
    ).rstrip("/")
    body: dict[str, Any] = {
        "model": model_name,
        "temperature": 0,
        "max_tokens": model["max_tokens"],
        "messages": build_messages(question, retrieved),
    }
    if model["provider"] == "deepseek":
        body["response_format"] = {"type": "json_object"}
        body["thinking"] = {"type": "disabled"}
    else:
        body["reasoning_effort"] = "low"

    last_error: Exception | None = None
    for attempt in range(3):
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            parsed = extract_json(content)
            return {
                "answer": str(parsed.get("answer", "")),
                "citations": [
                    str(doc_id) for doc_id in parsed.get("citations", [])
                ],
                "insufficient": bool(parsed.get("insufficient", False)),
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "usage": payload.get("usage", {}),
                "error": None,
            }
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** attempt)

    return {
        "answer": "",
        "citations": [],
        "insufficient": False,
        "latency_ms": None,
        "usage": {},
        "error": f"{type(last_error).__name__}: {last_error}",
    }


def score_result(
    question: dict[str, Any],
    retrieved: list[dict[str, Any]],
    response: dict[str, Any],
) -> dict[str, Any]:
    retrieved_ids = [document["id"] for document in retrieved]
    retrieval = retrieval_metrics(
        retrieved_ids,
        question["relevant_doc_ids"],
    )
    facts, missing = fact_score(
        response["answer"],
        question["required_facts"],
    )
    precision, recall = citation_scores(
        response["citations"],
        question["relevant_doc_ids"],
    )

    if response["error"]:
        answer_pass = False
        unanswerable_pass = False
    elif question["answerable"]:
        answer_pass = facts == 1.0 and recall > 0
        unanswerable_pass = None
    else:
        answer_pass = None
        unanswerable_pass = response["insufficient"] is True

    retrieval_hit = retrieval.get("hit", 1.0)
    if question["answerable"]:
        end_to_end_pass = bool(retrieval_hit and answer_pass)
    else:
        end_to_end_pass = bool(unanswerable_pass)

    failure_reasons = []
    if question["answerable"] and not retrieval_hit:
        failure_reasons.append("retrieval_miss")
    if missing:
        failure_reasons.append("missing_facts")
    if question["answerable"] and recall == 0:
        failure_reasons.append("citation_miss")
    if not question["answerable"] and not unanswerable_pass:
        failure_reasons.append("not_insufficient")
    if response["error"]:
        failure_reasons.append("api_error")

    return {
        "retrieval": retrieval,
        "fact_score": facts,
        "missing_facts": missing,
        "citation_precision": precision,
        "citation_recall": recall,
        "answer_pass": answer_pass,
        "unanswerable_pass": unanswerable_pass,
        "end_to_end_pass": end_to_end_pass,
        "failure_reasons": failure_reasons,
    }


def summarize(
    results: list[dict[str, Any]],
    answerable_total: int,
    unanswerable_total: int,
) -> dict[str, Any]:
    retrieval_rows = [
        row["retrieval"] for row in results
        if row["retrieval"]
    ]
    answerable = [
        row for row in results if row["answerable"]
    ]
    unanswerable = [
        row for row in results if not row["answerable"]
    ]
    latencies = [
        row["response"]["latency_ms"]
        for row in results
        if row["response"]["latency_ms"] is not None
    ]
    tokens = [
        row["response"]["usage"].get("total_tokens", 0)
        for row in results
    ]

    return {
        "questions": len(results),
        "errors": sum(1 for row in results if row["response"]["error"]),
        "hit_at_k": mean([row["hit"] for row in retrieval_rows]),
        "recall_at_k": mean([row["recall"] for row in retrieval_rows]),
        "mrr": mean([
            row["reciprocal_rank"] for row in retrieval_rows
        ]),
        "ndcg_at_k": mean([row["ndcg"] for row in retrieval_rows]),
        "answer_pass_rate": (
            sum(1 for row in answerable if row["answer_pass"])
            / answerable_total
            if answerable_total else None
        ),
        "unanswerable_pass_rate": (
            sum(1 for row in unanswerable if row["unanswerable_pass"])
            / unanswerable_total
            if unanswerable_total else None
        ),
        "end_to_end_pass_rate": (
            sum(1 for row in results if row["end_to_end_pass"])
            / len(results) if results else None
        ),
        "average_fact_score": mean([
            row["fact_score"] for row in answerable
        ]),
        "citation_precision": mean([
            row["citation_precision"] for row in answerable
        ]),
        "citation_recall": mean([
            row["citation_recall"] for row in answerable
        ]),
        "average_latency_ms": mean(latencies),
        "p95_latency_ms": percentile(latencies, 0.95),
        "total_tokens": sum(tokens),
    }


def write_outputs(
    results: list[dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    output_dir: Path,
    top_k: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    raw_path = output_dir / f"rag-results-{timestamp}.json"
    raw_path.write_text(
        json.dumps({
            "top_k": top_k,
            "summaries": summaries,
            "results": results,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_rows = []
    for label, summary in summaries.items():
        summary_rows.append({
            "model": label,
            **summary,
        })

    with (output_dir / "summary.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    def rate(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.1%}"

    lines = [
        "# Local RAG Benchmark v1",
        "",
        f"- Top-K: {top_k}",
        "- Retrieval: local BM25",
        "- Generation: GLM-5.4 and MiniMax-M4",
        "- This synthetic smoke set is intentionally easy; perfect scores validate the pipeline, not production RAG quality.",
        "",
        "| Model | End-to-end | Answerable | Unanswerable | Hit@K | Recall@K | MRR | nDCG@K | Citation P | Citation R | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, summary in summaries.items():
        lines.append(
            f"| {label} | {rate(summary['end_to_end_pass_rate'])} | "
            f"{rate(summary['answer_pass_rate'])} | "
            f"{rate(summary['unanswerable_pass_rate'])} | "
            f"{rate(summary['hit_at_k'])} | "
            f"{rate(summary['recall_at_k'])} | "
            f"{summary['mrr']:.2f} | "
            f"{summary['ndcg_at_k']:.2f} | "
            f"{rate(summary['citation_precision'])} | "
            f"{rate(summary['citation_recall'])} | "
            f"{(summary['p95_latency_ms'] or 0):.0f} ms |"
        )

    failures = [
        row for row in results if not row["end_to_end_pass"]
    ]
    lines.extend([
        "",
        f"## Failures ({len(failures)})",
        "",
        "| Model | Question | Reasons | Retrieved | Citations |",
        "|---|---|---|---|---|",
    ])
    for row in failures:
        lines.append(
            f"| {row['model_label']} | {row['question_id']} | "
            f"{', '.join(row['failure_reasons']) or 'unknown'} | "
            f"{', '.join(row['retrieved_doc_ids'])} | "
            f"{', '.join(row['response']['citations']) or '-'} |"
        )

    (output_dir / "summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    load_env(args.env_file)
    documents = load_jsonl(CORPUS_PATH)
    questions = load_jsonl(QUESTIONS_PATH)
    if args.limit:
        questions = questions[:args.limit]

    index = BM25Index(documents)
    retrieved_by_question = {
        question["id"]: index.search(question["question"], args.top_k)
        for question in questions
    }

    all_results = []
    summaries = {}

    for model in MODELS:
        if not os.environ.get(model["key_env"]):
            continue

        def run_question(question: dict[str, Any]) -> dict[str, Any]:
            if model["request_delay_ms"] > 0:
                time.sleep(model["request_delay_ms"] / 1000)
            retrieved = retrieved_by_question[question["id"]]
            response = call_model(
                model,
                question["question"],
                retrieved,
            )
            score = score_result(question, retrieved, response)
            return {
                "model_label": model["label"],
                "model": model["model"],
                "question_id": question["id"],
                "question": question["question"],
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
            ),
        ) as executor:
            model_results = list(executor.map(run_question, questions))

        all_results.extend(model_results)
        answerable_total = sum(
            1 for question in questions if question["answerable"]
        )
        unanswerable_total = len(questions) - answerable_total
        summaries[model["label"]] = summarize(
            model_results,
            answerable_total,
            unanswerable_total,
        )

    if not summaries:
        raise RuntimeError("No model credentials configured")

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    write_outputs(all_results, summaries, output_dir, args.top_k)

    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"Report: {(output_dir / 'summary.md').resolve()}")


if __name__ == "__main__":
    main()
