#!/usr/bin/env python3
"""Fast math eval for parquet/JSONL data, with optional verl Ray/vLLM rollout backend."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from verl.utils.reward_score.math import compute_score as verl_math_score
    from verl.utils.reward_score.math import is_equiv, last_boxed_only_string, remove_boxed
except Exception:  # keep scoring usable even outside the verl environment
    verl_math_score = None
    is_equiv = None
    last_boxed_only_string = None
    remove_boxed = None


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{path} is JSON but not a list")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _read_records(path: str) -> List[Dict[str, Any]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path).to_dict("records")
    if suffix in {".jsonl", ".json"}:
        return _read_json_or_jsonl(path)
    raise ValueError(f"Unsupported input suffix {suffix}; use .parquet/.jsonl/.json")


def _write_jsonl(records: Iterable[Dict[str, Any]], path: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_records(records: List[Dict[str, Any]], path: str) -> None:
    suffix = Path(path).suffix.lower()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".parquet":
        pd.DataFrame(records).to_parquet(output)
    elif suffix in {".jsonl", ".json"}:
        _write_jsonl(records, path)
    else:
        raise ValueError(f"Unsupported output suffix {suffix}; use .parquet/.jsonl/.json")


def _as_chat(prompt: Any) -> List[Dict[str, str]]:
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    if isinstance(prompt, list):
        return [dict(item) for item in prompt]
    return [{"role": "user", "content": str(prompt)}]


def _render_prompt(tokenizer: AutoTokenizer, prompt: Any) -> str:
    chat = _as_chat(prompt)
    try:
        return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    except Exception:
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in chat) + "\nassistant:"


def _extract_boxed(text: str) -> Optional[str]:
    if last_boxed_only_string and remove_boxed:
        try:
            boxed = last_boxed_only_string(text)
            if boxed is not None:
                return remove_boxed(boxed).strip()
        except Exception:
            pass
    matches = re.findall(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if matches:
        return matches[-1].strip()
    return None


def _fallback_normalize(value: Any) -> str:
    text = str(value).strip()
    text = text.replace("\n", "")
    text = text.replace(" ", "")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("$", "")
    return text


def score_response(response: str, ground_truth: Any) -> tuple[float, Optional[str]]:
    gt = str(ground_truth).strip()
    if verl_math_score is not None:
        try:
            return float(verl_math_score(response, gt)), _extract_boxed(response)
        except Exception:
            pass
    pred = _extract_boxed(response)
    if pred is None:
        match = re.search(r"(?:final answer|answer)\s*(?:is|:)?\s*([^\n]+)", response, flags=re.IGNORECASE)
        pred = match.group(1).strip() if match else response.strip().splitlines()[-1].strip()
    if is_equiv is not None:
        try:
            return (1.0 if is_equiv(pred, gt) else 0.0), pred
        except Exception:
            pass
    return (1.0 if _fallback_normalize(pred) == _fallback_normalize(gt) else 0.0), pred


def _load_length_tokenizer(args: argparse.Namespace):
    tokenizer_path = args.length_tokenizer or args.model
    if not tokenizer_path:
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    except Exception as exc:
        print(f"[WARN] Failed to load length tokenizer from {tokenizer_path}: {exc}. "
              "Fallback to whitespace length.")
        return None


def _response_length(response: str, tokenizer: Optional[AutoTokenizer]) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(response, add_special_tokens=False))
    return len(str(response).split())


def _load_hf_model(model_path: str, dtype: str, device_map: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    torch_dtype = getattr(torch, dtype) if dtype != "auto" else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def _generate_hf_batch(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prompts: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    do_sample = temperature > 0
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs.update({"temperature": temperature, "top_p": top_p})
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True)


def generate_with_hf(records: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    if not args.model:
        raise ValueError("--model is required for HF generation")
    tokenizer, model = _load_hf_model(args.model, args.dtype, args.device_map)
    rendered_prompts = [_render_prompt(tokenizer, row["prompt"]) for row in records]
    all_responses: List[List[str]] = [[] for _ in records]
    for sample_idx in range(args.n_samples):
        print(f"[hf] Generating sample {sample_idx + 1}/{args.n_samples}")
        for start in range(0, len(rendered_prompts), args.batch_size):
            batch_outputs = _generate_hf_batch(
                tokenizer,
                model,
                rendered_prompts[start : start + args.batch_size],
                args.max_new_tokens,
                args.temperature,
                args.top_p,
            )
            for offset, output in enumerate(batch_outputs):
                all_responses[start + offset].append(output)
    for row, responses in zip(records, all_responses):
        row["responses"] = responses


def _build_verl_config(args: argparse.Namespace):
    from omegaconf import OmegaConf

    # For validate-like eval we instantiate ActorRolloutRefWorker directly. That
    # worker expects the same actor_rollout_ref-shaped config used by PPO
    # training (it reads config.actor/config.rollout/config.model even when
    # role="rollout"), not the lightweight generation.yaml shape.
    config_path = Path(args.verl_config) if args.verl_config else REPO_ROOT / "verl" / "trainer" / "config" / "ppo_trainer.yaml"
    config = OmegaConf.load(config_path)
    config.trainer.nnodes = args.nnodes
    config.trainer.n_gpus_per_node = args.n_gpus_per_node
    config.data.val_batch_size = args.batch_size
    config.data.max_prompt_length = args.prompt_length
    config.data.max_response_length = args.max_new_tokens

    rollout_config = config.actor_rollout_ref.rollout
    config.actor_rollout_ref.model.path = args.model
    rollout_config.n = args.n_samples
    rollout_config.temperature = args.temperature
    rollout_config.top_k = args.top_k
    rollout_config.top_p = args.top_p
    rollout_config.prompt_length = args.prompt_length
    rollout_config.response_length = args.max_new_tokens
    rollout_config.tensor_model_parallel_size = args.tensor_model_parallel_size
    rollout_config.gpu_memory_utilization = args.gpu_memory_utilization
    rollout_config.dtype = args.verl_dtype
    rollout_config.load_format = args.verl_load_format
    rollout_config.enforce_eager = args.enforce_eager
    rollout_config.free_cache_engine = args.free_cache_engine
    if args.max_num_batched_tokens is not None:
        rollout_config.max_num_batched_tokens = args.max_num_batched_tokens
    if args.max_num_seqs is not None:
        rollout_config.max_num_seqs = args.max_num_seqs
    if args.temperature == 0 and args.n_samples != 1:
        raise ValueError("verl backend follows verl generation.py: temperature=0 时 n_samples 必须为 1")
    OmegaConf.resolve(config)
    return config


def generate_with_verl(records: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    """Use verl's Ray ActorRolloutRefWorker path for faster batched/vLLM eval."""
    if not args.model:
        raise ValueError("--model is required for verl generation")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    import numpy as np
    import ray
    from torch.utils.data import DataLoader
    from verl import DataProto
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
    from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
    from verl.utils import hf_tokenizer
    from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
    from verl.utils.fs import copy_local_path_from_hdfs
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    config = _build_verl_config(args)
    rollout_config = config.actor_rollout_ref.rollout
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)
    tokenizer = hf_tokenizer(local_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not ray.is_initialized():
        ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}})

    # Match PPO validation path: training creates ActorRolloutRefWorker with
    # role="actor_rollout" and then calls generate_sequences() for validation.
    # Using role="rollout" builds the FSDP module with an empty fsdp_config and
    # a different init path, which can make FSDP -> vLLM dtensor weight sync
    # unstable for Qwen2 and show up later as a low-level CUDA illegal memory
    # access inside vLLM sampling.
    ray_cls_with_init = RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker), config=config.actor_rollout_ref, role="actor_rollout")
    # Match ResourcePoolManager.create_resource_pool() in ray_trainer.py.
    resource_pool = RayResourcePool(
        process_on_nodes=[config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        use_gpu=True,
        max_colocate_count=1,
        name_prefix="global_pool",
    )
    wg = RayWorkerGroup(resource_pool=resource_pool, ray_cls_with_init=ray_cls_with_init)
    wg.init_model()

    # Use exactly the same validation data path as RayPPOTrainer._validate():
    # RLHFDataset -> collate_fn -> DataProto.from_single_dict -> pop the three
    # generation tensors. This avoids subtle differences from manually calling
    # tokenizer.apply_chat_template/padding here, and keeps eval generation
    # aligned with the training script validation path.
    val_dataset = RLHFDataset(
        parquet_files=args.data,
        tokenizer=tokenizer,
        prompt_key="prompt",
        max_prompt_length=config.data.max_prompt_length,
        filter_prompts=True,
        return_raw_chat=config.data.get("return_raw_chat", False),
        truncation="left",
    )
    val_batch_size = len(val_dataset) if config.data.val_batch_size <= 0 else config.data.val_batch_size
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )

    output_lst = [[] for _ in range(rollout_config.n)]
    num_batch = len(val_dataloader)

    for batch_idx, test_data in enumerate(val_dataloader):
        batch_size = int(test_data["input_ids"].shape[0])
        print(f"[verl] Batch {batch_idx + 1}/{num_batch}: generate {batch_size} prompts")
        test_batch = DataProto.from_single_dict(test_data)
        test_gen_batch = test_batch.pop(["input_ids", "attention_mask", "position_ids"])
        test_gen_batch.meta_info = {
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "recompute_log_prob": False,
            "do_sample": args.do_sample,
            "validate": True,
        }
        test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, wg.world_size)

        for sample_idx in range(rollout_config.n):
            print(f"[verl] Batch {batch_idx + 1}/{num_batch}: generate sample {sample_idx + 1}/{rollout_config.n}")
            output_padded = wg.generate_sequences(test_gen_batch_padded)
            output = unpad_dataproto(output_padded, pad_size=pad_size)
            output_text = tokenizer.batch_decode(
                output.batch["responses"],
                skip_special_tokens=False,
            )
            pad_token = tokenizer.pad_token or ""
            output_lst[sample_idx].extend([text.replace(pad_token, "") for text in output_text])

    output_by_row = np.transpose(np.array(output_lst, dtype=object), axes=(1, 0)).tolist()
    for row, responses in zip(records, output_by_row):
        row["responses"] = responses


def score_records(records: List[Dict[str, Any]], length_limit: int, length_tokenizer: Optional[AutoTokenizer]) -> List[Dict[str, Any]]:
    scored_rows = []
    for row in records:
        reward_model = row.get("reward_model") or {}
        ground_truth = reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
        if ground_truth is None:
            extra_info = row.get("extra_info") or {}
            ground_truth = extra_info.get("answer") if isinstance(extra_info, dict) else ""
        responses = row.get("responses")
        if not isinstance(responses, list):
            responses = [responses] if responses is not None else []
        scores = []
        predictions = []
        response_lengths = []
        over_length = []
        for response in responses:
            response_str = str(response)
            score, prediction = score_response(response_str, ground_truth)
            resp_len = _response_length(response_str, length_tokenizer)
            scores.append(score)
            predictions.append(prediction)
            response_lengths.append(resp_len)
            over_length.append(resp_len > length_limit)
        source = row.get("extra_info", {}).get("source") if isinstance(row.get("extra_info"), dict) else None
        scored_rows.append(
            {
                **row,
                "responses": responses,
                "scores": scores,
                "predictions": predictions,
                "response_lengths": response_lengths,
                "over_length": over_length,
                "max_response_length": max(response_lengths) if response_lengths else 0,
                "any_over_length": any(over_length),
                "best_score": max(scores) if scores else 0.0,
                "correct": 1.0 if scores and scores[0] == 1.0 else 0.0,
                "pass_at_n": 1.0 if scores and max(scores) == 1.0 else 0.0,
                "source": source or row.get("data_source", "unknown"),
            }
        )
    return scored_rows


def _length_summary(rows: List[Dict[str, Any]], length_limit: int) -> Dict[str, Any]:
    total_examples = len(rows)
    over_examples = sum(1 for row in rows if row.get("any_over_length", False))
    all_lengths = [length for row in rows for length in row.get("response_lengths", [])]
    all_over = [flag for row in rows for flag in row.get("over_length", [])]
    total_responses = len(all_lengths)
    over_responses = sum(1 for flag in all_over if flag)
    return {
        "length_limit": length_limit,
        "over_length_examples": over_examples,
        "over_length_example_ratio": over_examples / total_examples if total_examples else 0.0,
        "over_length_example_percent": 100.0 * over_examples / total_examples if total_examples else 0.0,
        "over_length_responses": over_responses,
        "over_length_response_ratio": over_responses / total_responses if total_responses else 0.0,
        "over_length_response_percent": 100.0 * over_responses / total_responses if total_responses else 0.0,
        "avg_response_length": sum(all_lengths) / total_responses if total_responses else 0.0,
        "max_response_length": max(all_lengths) if all_lengths else 0,
    }


def summarize(scored_rows: List[Dict[str, Any]], length_limit: int) -> Dict[str, Any]:
    total = len(scored_rows)
    accuracy = sum(row["correct"] for row in scored_rows) / total if total else 0.0
    pass_at_n = sum(row["pass_at_n"] for row in scored_rows) / total if total else 0.0
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        grouped[row["source"]].append(row)
    by_source = {}
    for source, rows in grouped.items():
        by_source[source] = {
            "num_examples": len(rows),
            "accuracy": sum(row["correct"] for row in rows) / len(rows),
            "pass_at_n": sum(row["pass_at_n"] for row in rows) / len(rows),
            **_length_summary(rows, length_limit),
        }
    return {
        "num_examples": total,
        "accuracy": accuracy,
        "pass_at_n": pass_at_n,
        **_length_summary(scored_rows, length_limit),
        "by_source": by_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="parquet/JSONL/JSON eval data from dataset/math_eval_mix/process.py")
    parser.add_argument("--model", help="HF/modelscope model path")
    parser.add_argument("--responses-jsonl", help="JSONL/JSON containing responses; skips generation and only scores")
    parser.add_argument("--responses-parquet", help="Parquet containing responses; skips generation and only scores")
    parser.add_argument("--backend", choices=["verl", "hf"], default="verl")
    parser.add_argument("--output", default="./results/math_eval_mix/predictions.parquet")
    parser.add_argument("--summary-output", default="./results/math_eval_mix/summary.json")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=False,
                        help="Whether to sample in verl meta_info; training validation uses --no-do-sample")
    parser.add_argument("--length-limit", type=int, default=2048,
                        help="Response token length threshold used to report over-length percentage")
    parser.add_argument("--length-tokenizer", default=None,
                        help="Tokenizer path for response length statistics; defaults to --model when available")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate first N examples")

    # HF fallback backend options.
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--device-map", default="auto")

    # verl Ray/vLLM backend options. Validate-like eval uses the PPO trainer
    # config because ActorRolloutRefWorker expects actor_rollout_ref nesting.
    parser.add_argument("--verl-config", help="Optional base PPO trainer yaml with actor_rollout_ref config")
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--n-gpus-per-node", type=int, default=8)
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--verl-dtype", default="bfloat16")
    parser.add_argument("--verl-load-format", default="dummy_dtensor",
                        help="vLLM init load format. Use dummy_dtensor for FSDP rollout; auto selects MegatronLoader in this verl fork and fails for Qwen2.")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--free-cache-engine", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.responses_jsonl and args.responses_parquet:
        raise ValueError("Only one of --responses-jsonl and --responses-parquet can be set")
    input_path = args.responses_parquet or args.responses_jsonl or args.data
    records = _read_records(input_path)
    if args.limit is not None:
        records = records[: args.limit]

    if not records:
        raise ValueError("No eval records loaded")
    if "responses" not in records[0]:
        if args.backend == "verl":
            generate_with_verl(records, args)
        else:
            generate_with_hf(records, args)

    length_tokenizer = _load_length_tokenizer(args)
    scored_rows = score_records(records, length_limit=args.length_limit, length_tokenizer=length_tokenizer)
    summary = summarize(scored_rows, length_limit=args.length_limit)
    _write_records(scored_rows, args.output)
    summary_output = Path(args.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_output, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved predictions to {args.output}")
    print(f"Saved summary to {args.summary_output}")


if __name__ == "__main__":
    main()
