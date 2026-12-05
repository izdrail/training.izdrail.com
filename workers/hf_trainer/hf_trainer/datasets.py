"""Dataset loading, validation and preparation for SFT-style training jobs.

Supported schemas (JSONL, one JSON object per line):

Alpaca / instruction format:
    {"instruction": "...", "input": "...", "output": "..."}   (input optional)

Chat format:
    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Prompt/completion format:
    {"prompt": "...", "completion": "..."}
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

SUPPORTED_FILE_TYPES = {".jsonl", ".json", ".csv", ".txt", ".parquet"}
SUPPORTED_IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
SUPPORTED_AUDIO_TYPES = {".wav", ".mp3"}

MIN_EXAMPLES = 2


@dataclass
class Example:
    kind: str  # "alpaca" | "chat" | "prompt_completion"
    data: dict


@dataclass
class ValidationReport:
    path: str
    ok: bool
    schema: Optional[str] = None
    examples: int = 0
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    duplicate_count: int = 0
    empty_field_count: int = 0
    avg_chars: float = 0.0
    max_chars: int = 0
    estimated_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "ok": self.ok,
            "schema": self.schema,
            "examples": self.examples,
            "errors": self.errors,
            "warnings": self.warnings,
            "duplicate_count": self.duplicate_count,
            "empty_field_count": self.empty_field_count,
            "avg_chars": round(self.avg_chars, 1),
            "max_chars": self.max_chars,
            "estimated_tokens": self.estimated_tokens,
        }


def detect_schema(obj: dict) -> Optional[str]:
    if not isinstance(obj, dict):
        return None
    if "messages" in obj and isinstance(obj["messages"], list):
        return "chat"
    if "instruction" in obj and "output" in obj:
        return "alpaca"
    if "prompt" in obj and "completion" in obj:
        return "prompt_completion"
    return None


def iter_jsonl(path: str) -> Iterator[tuple]:
    """Yield (line_number, object_or_None). None marks an unparsable line."""
    with open(path, "r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield number, json.loads(line)
            except json.JSONDecodeError:
                yield number, None


def example_text(example: Example) -> str:
    if example.kind == "alpaca":
        parts = [example.data.get("instruction", ""), example.data.get("input", ""), example.data.get("output", "")]
        return "\n".join(p for p in parts if p)
    if example.kind == "prompt_completion":
        return f"{example.data.get('prompt', '')}\n{example.data.get('completion', '')}"
    return "\n".join(str(m.get("content", "")) for m in example.data.get("messages", []) if isinstance(m, dict))


def validate_dataset(path: str, max_examples: int = 100000) -> ValidationReport:
    report = ValidationReport(path=path, ok=False)
    if not os.path.exists(path):
        report.errors.append(f"file not found: {path}")
        return report
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_FILE_TYPES:
        report.errors.append(
            f"unsupported file type '{ext or '(none)'}'; supported: {', '.join(sorted(SUPPORTED_FILE_TYPES))}"
        )
        return report
    if ext != ".jsonl":
        report.errors.append("this build validates JSONL datasets; convert the file to .jsonl first")
        return report

    schemas_seen = set()
    total_chars = 0
    seen_hashes = set()
    parse_errors = 0
    for number, obj in iter_jsonl(path):
        if number > max_examples:
            report.warnings.append(f"stopped after {max_examples} lines (safety cap)")
            break
        if obj is None:
            parse_errors += 1
            if parse_errors <= 5:
                report.errors.append(f"line {number}: invalid JSON")
            continue
        schema = detect_schema(obj)
        if schema is None:
            report.errors.append(
                f"line {number}: unrecognised shape (need messages, instruction+output, or prompt+completion)"
            )
            continue
        schemas_seen.add(schema)
        example = Example(kind=schema, data=obj)
        text = example_text(example)
        if not text.strip():
            report.empty_field_count += 1
        total_chars += len(text)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            report.duplicate_count += 1
        seen_hashes.add(digest)
        report.examples += 1

    if parse_errors > 5:
        report.errors.append(f"... and {parse_errors - 5} more invalid JSON lines")
    if report.examples == 0 and not report.errors:
        report.errors.append("no usable examples found")
    if report.examples and report.examples < MIN_EXAMPLES:
        report.errors.append(f"only {report.examples} example(s); at least {MIN_EXAMPLES} are needed")
    if len(schemas_seen) > 1:
        report.warnings.append(f"mixed schemas in one file: {', '.join(sorted(schemas_seen))}")
    if report.duplicate_count:
        report.warnings.append(f"{report.duplicate_count} duplicate example(s)")
    if report.empty_field_count:
        report.warnings.append(f"{report.empty_field_count} example(s) with empty content")

    report.schema = schemas_seen.pop() if len(schemas_seen) == 1 else ("mixed" if schemas_seen else None)
    if report.examples:
        report.avg_chars = total_chars / report.examples
        report.max_chars = max(
            (len(example_text(Example(kind=detect_schema(o) or "alpaca", data=o))) for _, o in iter_jsonl(path) if o),
            default=0,
        )
        # Rough heuristic: ~4 characters per token for English-ish text.
        report.estimated_tokens = int(total_chars / 4)
    report.ok = not report.errors
    return report


def load_examples(path: str) -> list:
    examples = []
    for _, obj in iter_jsonl(path):
        if obj is None:
            continue
        schema = detect_schema(obj)
        if schema:
            examples.append(Example(kind=schema, data=obj))
    return examples


def format_example(example: Example) -> str:
    """Render one example as training text (simple, chat-template-free)."""
    if example.kind == "alpaca":
        instruction = example.data.get("instruction", "")
        user_input = example.data.get("input", "")
        output = example.data.get("output", "")
        if user_input:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{user_input}\n\n### Response:\n{output}"
        return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    if example.kind == "prompt_completion":
        return f"{example.data.get('prompt', '')}{example.data.get('completion', '')}"
    parts = []
    for message in example.data.get("messages", []):
        if isinstance(message, dict):
            role = str(message.get("role", "user")).capitalize()
            parts.append(f"### {role}:\n{message.get('content', '')}")
    return "\n\n".join(parts)


def train_val_split(examples: list, val_fraction: float = 0.1, seed: int = 42) -> tuple:
    if len(examples) < 10:
        return list(examples), []
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    val_size = max(1, int(len(shuffled) * val_fraction))
    return shuffled[val_size:], shuffled[:val_size]
