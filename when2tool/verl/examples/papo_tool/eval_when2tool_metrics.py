#!/usr/bin/env python3
"""Evaluate When2Tool generations with behavior-facing metrics."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _extract_last_boxed(text: str) -> str:
    marker = r"\boxed{"
    start = str(text or "").rfind(marker)
    if start < 0:
        return ""
    index = start + len(marker)
    depth = 1
    value = []
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
            value.append(char)
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(value).strip()
            value.append(char)
        else:
            value.append(char)
        index += 1
    return ""


def _normalize_structured(value: Any) -> Any:
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [_normalize_structured(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_structured(item) for key, item in value.items()}
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"[-+]?\d+", stripped):
            return int(stripped)
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)", stripped):
            return float(stripped)
        return stripped
    return value


def _parse_structured(text: str) -> Any | None:
    try:
        import ast

        return _normalize_structured(ast.literal_eval(str(text).strip()))
    except (SyntaxError, ValueError):
        return None


def _normalize_scalar(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text or "").strip())
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    value = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", value)
    value = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", value)
    value = value.replace("{", "").replace("}", "").replace("\\", "")
    return re.sub(r"\s+", " ", value).strip().lower()


def _answers_match(prediction: str, ground_truth: str) -> bool:
    prediction_structured = _parse_structured(prediction)
    ground_truth_structured = _parse_structured(ground_truth)
    if prediction_structured is not None and ground_truth_structured is not None:
        return prediction_structured == ground_truth_structured
    normalized_ground_truth = _normalize_scalar(ground_truth)
    return bool(normalized_ground_truth) and _normalize_scalar(prediction) == normalized_ground_truth


def _as_float(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _tool_call_count(row: dict[str, Any]) -> float:
    count = _as_float(row, "tool_call_count")
    if count is not None:
        return max(0.0, count)
    return float(str(row.get("output", "")).count("<tool_call>"))


def _tool_budget(row: dict[str, Any]) -> float:
    budget = _as_float(row, "tool_budget")
    if budget is not None and budget > 0:
        return budget
    return 1.0


def _is_correct(row: dict[str, Any]) -> bool:
    accuracy_reward = _as_float(row, "accuracy_reward")
    if accuracy_reward is not None:
        return accuracy_reward > 0.5
    prediction = _extract_last_boxed(str(row.get("output", "")))
    return bool(prediction) and _answers_match(prediction, str(row.get("gts", "")))


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL line: {exc}") from exc


def _input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(input_path.glob("*.jsonl"))
    raise FileNotFoundError(input_path)


def evaluate(input_path: Path) -> dict[str, float]:
    rows = [row for file_path in _input_files(input_path) for row in _iter_jsonl(file_path)]
    if not rows:
        raise ValueError(f"No JSONL rows found under {input_path}")

    correct = [_is_correct(row) for row in rows]
    tool_calls = [_tool_call_count(row) for row in rows]
    budgets = [_tool_budget(row) for row in rows]
    calls_per_budget = [
        calls / budget if budget > 0 else 0.0
        for calls, budget in zip(tool_calls, budgets, strict=True)
    ]

    return {
        "num_samples": float(len(rows)),
        "accuracy": sum(correct) / len(correct),
        "avg_tool_calls": sum(tool_calls) / len(tool_calls),
        "calls_per_budget": sum(calls_per_budget) / len(calls_per_budget),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate When2Tool JSONL dumps with Accuracy, Avg Tool Calls, and Calls / Budget."
    )
    parser.add_argument("--input", required=True, type=Path, help="JSONL file or directory produced by trainer dumps.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    metrics = evaluate(args.input)
    if args.json:
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return

    print(f"Samples: {int(metrics['num_samples'])}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Avg Tool Calls: {metrics['avg_tool_calls']:.6f}")
    print(f"Calls / Budget: {metrics['calls_per_budget']:.6f}")


if __name__ == "__main__":
    main()
