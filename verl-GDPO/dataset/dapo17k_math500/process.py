# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Build verl parquet files for DAPO-17K train + MATH500 validation.

The script accepts either local files (json/jsonl/parquet) or HuggingFace dataset
names. Output schema matches the shared RLHFDataset/RewardManager interface used
by the tool-use training scripts.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from collections.abc import Iterable as IterableABC

import pandas as pd


SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step. "
    "Put only the final answer in \\boxed{} at the end of your response. "
    "Do not use an 'Answer:' line; the final answer must be extractable from \\boxed{}.")


def _read_local(path: str, split: Optional[str] = None) -> List[Dict[str, Any]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path).to_dict("records")
    if suffix == ".jsonl":
        with open(path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        with open(path, "r") as f:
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


def _read_dataset(path_or_name: str, split: str, subset: Optional[str]) -> List[Dict[str, Any]]:
    if os.path.exists(path_or_name):
        return _read_local(path_or_name, split=split)

    from datasets import load_dataset

    if subset:
        dataset = load_dataset(path_or_name, subset, split=split)
    else:
        dataset = load_dataset(path_or_name, split=split)
    return list(dataset)


def _first_present(example: Dict[str, Any], candidates: Iterable[str]) -> Any:
    for key in candidates:
        if key in example and example[key] is not None:
            return example[key]
    return None


def _nested_get(example: Dict[str, Any], dotted_key: Optional[str]) -> Any:
    if not dotted_key:
        return None
    value = example
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _extract_problem_from_prompt(prompt: Any) -> Optional[str]:
    """Extract the user math problem from either verl chat prompts or plain text."""
    if isinstance(prompt, IterableABC) and not isinstance(prompt, (str, bytes, dict)):
        user_messages = [x.get("content", "") for x in prompt
                         if isinstance(x, dict) and x.get("role") == "user"]
        content = user_messages[-1] if user_messages else "\n".join(
            str(x.get("content", "")) for x in prompt if isinstance(x, dict))
    else:
        content = str(prompt)

    content = content.strip()
    # ModelScope's DAPO-Math-17k parquet is already in verl format and wraps
    # each problem with answer-format instructions. Strip those wrappers so our
    # own boxed-answer system prompt controls the math task format consistently.
    marker = "where $Answer is the answer to the problem.\n\n"
    if marker in content:
        content = content.split(marker, 1)[1]
    suffix = '\n\nRemember to put your answer on its own line after "Answer:".'
    if suffix in content:
        content = content.split(suffix, 1)[0]
    return content.strip() or None


def _deduplicate_records(records: List[Dict[str, Any]], key: Optional[str]) -> List[Dict[str, Any]]:
    if not key:
        return records
    seen = set()
    deduped = []
    for record in records:
        value = _nested_get(record, key)
        if value is None:
            deduped.append(record)
            continue
        if value in seen:
            continue
        seen.add(value)
        deduped.append(record)
    return deduped


def _normalize_answer(answer: Any) -> str:
    if answer is None:
        return ""
    if isinstance(answer, (int, float)):
        return str(answer)
    answer = str(answer).strip()
    if "\\boxed" in answer:
        # The reward function compares against the content inside \boxed{}.
        try:
            from verl.utils.reward_score.math import last_boxed_only_string, remove_boxed
            boxed = last_boxed_only_string(answer)
            if boxed is not None:
                return remove_boxed(boxed).strip()
        except Exception:
            pass
    if "####" in answer:
        return answer.split("####")[-1].strip()
    return answer


def _extract_problem_answer(example: Dict[str, Any], problem_key: Optional[str], answer_key: Optional[str]):
    problem = _nested_get(example, problem_key) if problem_key else None
    answer = _nested_get(example, answer_key) if answer_key else None

    if problem is None:
        problem = _first_present(example, [
            "problem", "question", "prompt", "query", "instruction", "input"
        ])
    if answer is None:
        answer = _first_present(example, [
            "answer", "final_answer", "target", "solution", "output", "label"
        ])

    if isinstance(problem, IterableABC) and not isinstance(problem, (str, bytes, dict)):
        problem = _extract_problem_from_prompt(problem)
    if answer is None and isinstance(example.get("reward_model"), dict):
        answer = example["reward_model"].get("ground_truth")

    if problem is None and "prompt" in example:
        problem = _extract_problem_from_prompt(example["prompt"])

    if problem is None or answer is None:
        raise ValueError(f"Cannot infer problem/answer fields from keys: {list(example.keys())}")
    return str(problem).strip(), _normalize_answer(answer)


def _to_verl_record(example: Dict[str, Any], idx: int, split: str, source: str,
                    problem_key: Optional[str], answer_key: Optional[str]):
    problem, answer = _extract_problem_answer(example, problem_key=problem_key, answer_key=answer_key)
    return {
        "data_source": source,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": answer,
        },
        "extra_info": {
            "split": split,
            "index": idx,
            "problem": problem,
            "answer": answer,
            "source": source,
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="BytedTsinghua-SIA/DAPO-Math-17k",
                        help="DAPO-17K local path or HF dataset name")
    parser.add_argument("--train-subset", default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test", default="HuggingFaceH4/MATH-500",
                        help="MATH500 local path or HF dataset name")
    parser.add_argument("--test-subset", default=None)
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--local-dir", default="./dataset/dapo17k_math500")
    parser.add_argument("--train-problem-key", default=None)
    parser.add_argument("--train-answer-key", default=None)
    parser.add_argument("--test-problem-key", default=None)
    parser.add_argument("--test-answer-key", default=None)
    parser.add_argument("--train-dedup-key", default="extra_info.index",
                        help="Nested key used to deduplicate train records; empty disables dedup")
    args = parser.parse_args()

    train_raw = _read_dataset(args.train, split=args.train_split, subset=args.train_subset)
    test_raw = _read_dataset(args.test, split=args.test_split, subset=args.test_subset)
    train_raw = _deduplicate_records(train_raw, args.train_dedup_key)

    train_data = [_to_verl_record(x, i, "train", "dapo17k_math", args.train_problem_key, args.train_answer_key)
                  for i, x in enumerate(train_raw)]
    test_data = [_to_verl_record(x, i, "test", "math500", args.test_problem_key, args.test_answer_key)
                 for i, x in enumerate(test_raw)]

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(train_data).to_parquet(local_dir / "train.parquet")
    pd.DataFrame(test_data).to_parquet(local_dir / "test.parquet")

    print(f"Saved {len(train_data)} train examples to {local_dir / 'train.parquet'}")
    print(f"Saved {len(test_data)} test examples to {local_dir / 'test.parquet'}")


if __name__ == "__main__":
    main()
