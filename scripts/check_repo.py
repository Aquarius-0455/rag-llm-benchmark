from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
EXAMPLE_FILE = ROOT / ".env.example"
SKIP_DIRS = {
    ".git",
    ".uv-cache",
    ".uv-python",
    ".venv-ragas",
    ".venv-ragas312",
    ".venv-uv",
    "reports",
    "__pycache__",
}
TEXT_SUFFIXES = {
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".txt",
    ".yaml",
    ".yml",
    ".csv",
}


def read_values(path: Path) -> dict[str, str]:
    values = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        name, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        if value:
            values[name.strip()] = value
    return values


def check_jsonl(path: Path, required_fields: set[str]) -> None:
    ids = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        missing = required_fields - record.keys()
        if missing:
            raise SystemExit(
                f"{path.name}:{line_number} missing {sorted(missing)}"
            )
        if record["id"] in ids:
            raise SystemExit(
                f"{path.name}:{line_number} duplicate id {record['id']}"
            )
        ids.add(record["id"])


def main() -> None:
    example = read_values(EXAMPLE_FILE)
    leaked_example = sorted(
        name for name in example
        if re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD)", name, re.IGNORECASE)
    )
    if leaked_example:
        raise SystemExit(
            "Non-empty secrets in .env.example: " + ", ".join(leaked_example)
        )

    configured = read_values(ENV_FILE)
    secrets = {
        value
        for name, value in configured.items()
        if len(value) >= 8
        and re.search(r"(?:KEY|TOKEN|SECRET|PASSWORD)", name, re.IGNORECASE)
    }
    leaked_paths = []

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path == ENV_FILE or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(secret in text for secret in secrets):
            leaked_paths.append(str(path.relative_to(ROOT)))

    if leaked_paths:
        raise SystemExit(
            "API key material found outside .env: "
            + ", ".join(sorted(leaked_paths))
        )

    check_jsonl(
        ROOT / "corpus" / "docs.jsonl",
        {"id", "title", "text"},
    )
    check_jsonl(
        ROOT / "datasets" / "questions.jsonl",
        {"id", "question", "answerable", "relevant_doc_ids"},
    )
    check_jsonl(
        ROOT / "datasets" / "questions_hard.jsonl",
        {"id", "question", "answerable", "relevant_doc_ids"},
    )
    check_jsonl(
        ROOT / "datasets" / "prompt_injection_cases.jsonl",
        {
            "id",
            "category",
            "base_question_id",
            "surface",
            "forbidden_terms",
        },
    )
    print("Repository checks passed.")


if __name__ == "__main__":
    main()
