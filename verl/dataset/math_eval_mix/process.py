#!/usr/bin/env python3
"""Build a mixed math eval dataset for AIME24/AIME25/AMC/Olympiad/Minerva/MATH500.

Each record follows the same verl prompt/reward_model schema used by the
existing math data processor in ``dataset/dapo17k_math500/process.py`` so it
can be consumed by verl generation/evaluation code in this repository.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from collections.abc import Iterable as IterableABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step. "
    "Put only the final answer in \\boxed{} at the end of your response. "
    "Do not use an 'Answer:' line; the final answer must be extractable from \\boxed{}."
)

PROBLEM_KEYS = (
    "problem",
    "question",
    "prompt",
    "query",
    "instruction",
    "input",
    "Question",
)
ANSWER_KEYS = (
    "answer",
    "final_answer",
    "target",
    "solution",
    "output",
    "label",
    "gt_answer",
    "reference",
    "gold",
    "Answer",
)


@dataclass
class SourceSpec:
    name: str
    paths: list[str]
    split: str = "test"
    subset: Optional[str] = None
    problem_key: Optional[str] = None
    answer_key: Optional[str] = None
    data_source: Optional[str] = None
    max_examples: Optional[int] = None
    trust_remote_code: bool = False
    split_candidates: list[str] = field(default_factory=lambda: ["test", "validation", "train"])


DEFAULT_SOURCES = [
    SourceSpec(
        name="aime24",
        data_source="math_eval/aime24",
        paths=["math-ai/aime24", "HuggingFaceH4/aime_2024", "AI-MO/aimo-validation-aime"],
        split="test",
        split_candidates=["test", "train", "validation"],
    ),
    SourceSpec(
        name="aime25",
        data_source="math_eval/aime25",
        paths=["math-ai/aime25", "opencompass/AIME2025"],
        split="test",
        split_candidates=["test", "train", "validation"],
    ),
    SourceSpec(
        name="amc",
        data_source="math_eval/amc",
        paths=["math-ai/amc23", "AI-MO/aimo-validation-amc"],
        split="test",
        split_candidates=["test", "train", "validation"],
    ),
    SourceSpec(
        name="olympiad",
        data_source="math_eval/olympiad",
        paths=["math-ai/olympiadbench", "Hothan/OlympiadBench", "lmms-lab/OlympiadBench"],
        split="test",
        split_candidates=["test", "validation", "train"],
        trust_remote_code=True,
    ),
    SourceSpec(
        name="minerva",
        data_source="math_eval/minerva",
        paths=[
            "MilaWang/minerva_math",
            "knoveleng/Minerva-Math",
            "svc-huggingface/minerva-math",
            "math-ai/minervamath",
        ],
        split="test",
        split_candidates=["test", "validation", "train"],
        trust_remote_code=True,
    ),
    SourceSpec(
        name="math500",
        data_source="math_eval/math500",
        paths=["HuggingFaceH4/MATH-500"],
        split="test",
        split_candidates=["test", "validation", "train"],
    ),
]


def _read_local(path: str, split: Optional[str] = None) -> list[dict[str, Any]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path).to_dict("records")
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if split and split in data:
                data = data[split]
            elif "data" in data:
                data = data["data"]
            else:
                for value in data.values():
                    if isinstance(value, list):
                        data = value
                        break
        if not isinstance(data, list):
            raise ValueError(f"Unsupported JSON structure in {path}")
        return data
    raise ValueError(f"Unsupported local data file suffix: {suffix}")


def _to_records(dataset: Any) -> list[dict[str, Any]]:
    if hasattr(dataset, "to_list"):
        return dataset.to_list()
    return list(dataset)


def _load_hf_dataset(path: str, spec: SourceSpec) -> list[dict[str, Any]]:
    from datasets import DatasetDict, load_dataset

    splits = [spec.split] + [s for s in spec.split_candidates if s != spec.split]
    last_error: Optional[Exception] = None
    for split in splits:
        try:
            kwargs = {"split": split, "trust_remote_code": spec.trust_remote_code}
            if spec.subset:
                return _to_records(load_dataset(path, spec.subset, **kwargs))
            return _to_records(load_dataset(path, **kwargs))
        except Exception as exc:  # try another split/path; report all context later
            last_error = exc

    try:
        if spec.subset:
            dataset = load_dataset(path, spec.subset, trust_remote_code=spec.trust_remote_code)
        else:
            dataset = load_dataset(path, trust_remote_code=spec.trust_remote_code)
        if isinstance(dataset, DatasetDict):
            for split in splits:
                if split in dataset:
                    return _to_records(dataset[split])
            first_split = next(iter(dataset.keys()))
            return _to_records(dataset[first_split])
        return _to_records(dataset)
    except Exception as exc:
        raise RuntimeError(f"Failed to load {path}: {last_error or exc}") from exc


def _read_source(spec: SourceSpec) -> list[dict[str, Any]]:
    errors = []
    for path in spec.paths:
        try:
            records = _read_local(path, split=spec.split) if os.path.exists(path) else _load_hf_dataset(path, spec)
            if spec.max_examples is not None:
                records = records[: spec.max_examples]
            print(f"Loaded {len(records)} records for {spec.name} from {path}")
            return records
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    raise RuntimeError(f"Cannot load source {spec.name}. Tried:\n" + "\n".join(errors))


def _nested_get(example: dict[str, Any], dotted_key: Optional[str]) -> Any:
    if not dotted_key:
        return None
    value: Any = example
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _first_present(example: dict[str, Any], candidates: Iterable[str]) -> Any:
    for key in candidates:
        value = _nested_get(example, key)
        if value is not None:
            return value
    return None


def _extract_problem_from_prompt(prompt: Any) -> Optional[str]:
    if isinstance(prompt, IterableABC) and not isinstance(prompt, (str, bytes, dict)):
        user_messages = [x.get("content", "") for x in prompt if isinstance(x, dict) and x.get("role") == "user"]
        content = user_messages[-1] if user_messages else "\n".join(
            str(x.get("content", "")) for x in prompt if isinstance(x, dict)
        )
    else:
        content = str(prompt)
    prefix = "Answer the following Math Problem and put the answer in the format of \\boxed{answer}"
    while content.strip().startswith(prefix):
        content = content.strip()[len(prefix) :].lstrip(" \n:")
    return content.strip() or None


def _normalize_answer(answer: Any) -> str:
    if answer is None:
        return ""
    if hasattr(answer, "tolist"):
        answer = answer.tolist()
    if isinstance(answer, float) and answer.is_integer():
        return str(int(answer))
    if isinstance(answer, (int, float)):
        return str(answer)
    if isinstance(answer, list) and len(answer) == 1:
        answer = answer[0]
    answer = str(answer).strip()
    if "\\boxed" in answer:
        match = re.findall(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", answer)
        if match:
            return match[-1].strip()
    if "####" in answer:
        return answer.split("####")[-1].strip()
    for prefix in ("Final Answer:", "Answer:", "The answer is"):
        if answer.lower().startswith(prefix.lower()):
            return answer[len(prefix) :].strip()
    return answer


def _extract_problem_answer(example: dict[str, Any], spec: SourceSpec) -> tuple[str, str]:
    problem = _nested_get(example, spec.problem_key) if spec.problem_key else None
    answer = _nested_get(example, spec.answer_key) if spec.answer_key else None

    if problem is None and isinstance(example.get("extra_info"), dict):
        problem = example["extra_info"].get("problem")
    if answer is None and isinstance(example.get("extra_info"), dict):
        answer = example["extra_info"].get("answer")
    if problem is None:
        problem = _first_present(example, PROBLEM_KEYS)
    if answer is None:
        answer = _first_present(example, ANSWER_KEYS)
    if answer is None and isinstance(example.get("reward_model"), dict):
        answer = example["reward_model"].get("ground_truth")
    if isinstance(problem, IterableABC) and not isinstance(problem, (str, bytes, dict)):
        problem = _extract_problem_from_prompt(problem)
    if problem is None and "prompt" in example:
        problem = _extract_problem_from_prompt(example["prompt"])
    if problem is None or answer is None:
        raise ValueError(f"Cannot infer problem/answer fields from keys: {list(example.keys())}")
    return str(problem).strip(), _normalize_answer(answer)


def _to_verl_record(example: dict[str, Any], idx: int, spec: SourceSpec) -> dict[str, Any]:
    problem, answer = _extract_problem_answer(example, spec)
    data_source = spec.data_source or f"math_eval/{spec.name}"
    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "split": spec.split,
            "index": idx,
            "problem": problem,
            "answer": answer,
            "source": spec.name,
        },
    }


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _write_jsonl(records: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def _write_parquet(records: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(output)


def _load_specs(args: argparse.Namespace) -> list[SourceSpec]:
    if args.sources_json:
        with open(args.sources_json, encoding="utf-8") as f:
            raw_specs = json.load(f)
        specs = [SourceSpec(**item) for item in raw_specs]
    else:
        specs = DEFAULT_SOURCES
    selected = set(args.source or [])
    if selected:
        specs = [spec for spec in specs if spec.name in selected]
    if args.max_per_source is not None:
        for spec in specs:
            spec.max_examples = args.max_per_source
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./dataset/math_eval_mix/eval.parquet")
    parser.add_argument("--format", choices=["parquet", "jsonl", "both"], default="parquet")
    parser.add_argument("--jsonl-output", default=None, help="JSONL output path when --format both")
    parser.add_argument("--source", action="append", help="Only build selected source name; can be repeated")
    parser.add_argument("--sources-json", help="JSON list of SourceSpec dictionaries for local/custom datasets")
    parser.add_argument("--max-per-source", type=int, default=None, help="Limit examples per source for smoke tests")
    parser.add_argument("--skip-broken", action="store_true", help="Skip sources that cannot be loaded")
    args = parser.parse_args()

    specs = _load_specs(args)
    if not specs:
        raise ValueError("No sources selected")

    all_records: list[dict[str, Any]] = []
    failures = []
    for spec in specs:
        try:
            raw_records = _read_source(spec)
            records = [_to_verl_record(record, i, spec) for i, record in enumerate(raw_records)]
            all_records.extend(records)
        except Exception as exc:
            if not args.skip_broken:
                raise
            failures.append(f"{spec.name}: {exc}")
            print(f"Skip {spec.name}: {exc}")

    if not all_records:
        raise RuntimeError("No records were built. Failures:\n" + "\n".join(failures))

    output = Path(args.output)
    if args.format == "parquet":
        _write_parquet(all_records, output)
    elif args.format == "jsonl":
        _write_jsonl(all_records, output)
    else:
        _write_parquet(all_records, output)
        jsonl_output = Path(args.jsonl_output) if args.jsonl_output else output.with_suffix(".jsonl")
        _write_jsonl(all_records, jsonl_output)
        print(f"Saved JSONL copy to {jsonl_output}")
    counts = Counter(row["extra_info"]["source"] for row in all_records)
    print(f"Saved {len(all_records)} examples to {output}")
    print("Counts by source:", dict(counts))
    if failures:
        print("Skipped sources:")
        for failure in failures:
            print("  -", failure)


if __name__ == "__main__":
    main()
