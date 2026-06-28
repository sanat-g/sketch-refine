#!/usr/bin/env python3
"""Capture offline Q/K/V attention traces from Qwen2.5-0.5B-Instruct.

This script does not modify generation kernels. It hooks Qwen attention projection
modules, reshapes projected q/k/v tensors, and saves compact per-layer/per-head
traces for offline replay. Qwen uses grouped-query attention, so each query head
is saved with the mapped KV head actually used by that query group.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_PATH = Path("outputs/qwen_traces/qwen2_5_0_5b_attention_traces_long.pt")

SHORT_PROMPTS = [
    "Explain why attention mechanisms use keys, queries, and values.",
    "Write a short Python function that computes a moving average.",
    "Summarize the difference between supervised and unsupervised learning.",
    "Give practical tips for debugging CUDA kernels.",
    "What is quantization and why is it useful for neural networks?",
]

LONG_PROMPT_SEEDS = [
    """Analyze a prototype for fragility-guided adaptive sketch refinement in transformer attention. Discuss the assumptions behind using a base sketch for every row and extra sketch dimensions only for fragile rows. Include details about score margins, probability mass, KL recovery, output error, candidate width scheduling, bucketed kernels, testing strategy, and failure modes. Explain what evidence would be needed before claiming an end-to-end inference improvement.""",
    """Review the following engineering design for an offline attention replay tool. It captures Q, K, and V tensors from selected transformer layers, stores compact traces, and replays candidate refinement policies without modifying generation. Discuss trace shape conventions, grouped-query attention, causal masking, numerical stability, memory limits, reproducibility, benchmark methodology, and how to compare synthetic results against real model traces.""",
    """Write a detailed technical memo about implementing Triton proof-of-concept kernels for adaptive attention-score refinement. Cover dense candidate masks, compacted sparse updates, row-indexed bucketed refinement, candidate-adjusted cost, CUDA event timing, correctness tests against PyTorch, and why synthetic score simulations are not equivalent to production serving benchmarks.""",
    """Summarize a code review for a research repository that studies TurboQuant-style scoring and adaptive sketch refinement. The review should address clarity of tensor shapes, small synthetic tests, avoiding heavy dependencies, safe defaults for laptop GPUs, limitations of benchmark claims, and a roadmap for moving from synthetic traces to captured Qwen attention traces.""",
    """Given a long document about attention routing failures, produce a structured analysis of where compressed scores can change top-1 selection and where they can distort the full attention distribution. Include examples involving small top1/top2 margins, diffuse probability mass, entropy, candidate top-k coverage, residual norm estimates, and bucketed refinement policies.""",
]

FILLER_PARAGRAPH = """
Additional context: the system should be evaluated with careful offline replay before any model-serving integration. The analysis should separate routing accuracy from distributional quality, because a method can recover the winning key while still leaving the softmax tail poorly approximated. The implementation should report shape metadata, layer and head identifiers, sequence length buckets, numerical tolerances, and hardware assumptions. It should also avoid claiming production TurboQuant behavior or latency improvements unless those have been measured in a fused end-to-end setting.
"""


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--max-prompts", type=int, default=20)
    parser.add_argument("--max-seq-len", type=int, default=128, help="Backward-compatible cap; target seq lens control long capture.")
    parser.add_argument("--prompt-mode", choices=["short", "long_synthetic", "mixed"], default="mixed")
    parser.add_argument("--target-seq-lens", type=str, default="128,256,512")
    parser.add_argument("--min-actual-seq-len", type=int, default=128)
    parser.add_argument("--max-traces", type=int, default=300)
    parser.add_argument("--layers", type=str, default="0,8,16")
    parser.add_argument("--heads", type=str, default="0,1,2,3")
    return parser.parse_args()


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prompts_for_mode(mode: str, max_prompts: int) -> list[str]:
    if mode == "short":
        prompts = SHORT_PROMPTS
    elif mode == "long_synthetic":
        prompts = LONG_PROMPT_SEEDS
    else:
        prompts = LONG_PROMPT_SEEDS + SHORT_PROMPTS
    repeated = []
    while len(repeated) < max_prompts:
        repeated.extend(prompts)
    return repeated[:max_prompts]


def ensure_prompt_reaches_target(tokenizer: Any, prompt: str, target_len: int) -> str:
    text = prompt
    # Pad the prompt with fixed technical filler until it reaches the target length.
    while len(tokenizer(text, add_special_tokens=True)["input_ids"]) < target_len:
        text += "\n" + FILLER_PARAGRAPH
    return text


def projection_hook(cache: dict[str, torch.Tensor], name: str):
    def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        cache[name] = output.detach()

    return hook


def reshape_projection(x: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Reshape projection output [B, S, H*D] to [B, H, S, D]."""
    batch, seq_len, _ = x.shape
    return x.reshape(batch, seq_len, n_heads, head_dim).transpose(1, 2).contiguous()


def layer_attention_meta(attn: torch.nn.Module) -> dict[str, int]:
    """Read Qwen attention metadata while tolerating Transformers version changes."""
    head_dim = int(getattr(attn, "head_dim"))
    num_heads = int(getattr(attn, "num_heads", attn.q_proj.out_features // head_dim))
    num_kv_heads = int(getattr(attn, "num_key_value_heads", attn.k_proj.out_features // head_dim))
    return {"num_heads": num_heads, "num_key_value_heads": num_kv_heads, "head_dim": head_dim}


def capture_one(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    target_len: int,
    prompt_idx: int,
    layer_indices: list[int],
    requested_heads: list[int],
    device: torch.device,
) -> tuple[list[dict[str, Any]], int]:
    layers = getattr(model.model, "layers")
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=target_len).to(device)
    seq_len = int(encoded["input_ids"].shape[1])

    caches: dict[int, dict[str, torch.Tensor]] = {idx: {} for idx in layer_indices}
    handles = []
    for layer_idx in layer_indices:
        attn = layers[layer_idx].self_attn
        handles.append(attn.q_proj.register_forward_hook(projection_hook(caches[layer_idx], "q")))
        handles.append(attn.k_proj.register_forward_hook(projection_hook(caches[layer_idx], "k")))
        handles.append(attn.v_proj.register_forward_hook(projection_hook(caches[layer_idx], "v")))

    try:
        _ = model(**encoded, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    traces = []
    for layer_idx in layer_indices:
        attn = layers[layer_idx].self_attn
        meta = layer_attention_meta(attn)
        q = reshape_projection(caches[layer_idx]["q"], meta["num_heads"], meta["head_dim"])
        k = reshape_projection(caches[layer_idx]["k"], meta["num_key_value_heads"], meta["head_dim"])
        v = reshape_projection(caches[layer_idx]["v"], meta["num_key_value_heads"], meta["head_dim"])
        kv_group = max(1, meta["num_heads"] // meta["num_key_value_heads"])
        heads = [h for h in requested_heads if 0 <= h < meta["num_heads"]]
        if not heads:
            heads = list(range(min(4, meta["num_heads"])))

        for head_idx in heads:
            kv_head_idx = min(head_idx // kv_group, meta["num_key_value_heads"] - 1)
            traces.append({
                "prompt_idx": prompt_idx,
                "target_seq_len": target_len,
                "actual_seq_len": seq_len,
                "layer_idx": layer_idx,
                "head_idx": head_idx,
                "kv_head_idx": kv_head_idx,
                "q": q[0, head_idx, :seq_len].detach().cpu().to(torch.float32),
                "k": k[0, kv_head_idx, :seq_len].detach().cpu().to(torch.float32),
                "v": v[0, kv_head_idx, :seq_len].detach().cpu().to(torch.float32),
                "shape_metadata": {
                    "q_shape": tuple(q[0, head_idx, :seq_len].shape),
                    "k_shape": tuple(k[0, kv_head_idx, :seq_len].shape),
                    "v_shape": tuple(v[0, kv_head_idx, :seq_len].shape),
                    "seq_len": seq_len,
                    "target_seq_len": target_len,
                    **meta,
                },
            })
    return traces, seq_len


def main() -> None:
    args = parse_args()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("transformers is required to capture Qwen traces") from exc

    target_seq_lens = parse_int_list(args.target_seq_lens)
    if not target_seq_lens:
        raise ValueError("--target-seq-lens must contain at least one length")

    device = choose_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype, trust_remote_code=True).to(device)
    model.eval()

    layers = getattr(model.model, "layers")
    requested_layers = parse_int_list(args.layers)
    layer_indices = [idx for idx in requested_layers if 0 <= idx < len(layers)]
    if not layer_indices:
        layer_indices = sorted(set([0, len(layers) // 2, len(layers) - 1]))
    requested_heads = parse_int_list(args.heads)

    prompts = prompts_for_mode(args.prompt_mode, args.max_prompts)
    traces: list[dict[str, Any]] = []
    seq_lens: list[int] = []

    with torch.no_grad():
        for prompt_idx, base_prompt in enumerate(prompts):
            for target_len in target_seq_lens:
                if len(traces) >= args.max_traces:
                    break
                prompt = ensure_prompt_reaches_target(tokenizer, base_prompt, target_len)
                captured, seq_len = capture_one(
                    model,
                    tokenizer,
                    prompt,
                    target_len,
                    prompt_idx,
                    layer_indices,
                    requested_heads,
                    device,
                )
                if seq_len < args.min_actual_seq_len:
                    print(f"skipped prompt={prompt_idx} target={target_len} actual_seq_len={seq_len}")
                    continue
                remaining = args.max_traces - len(traces)
                traces.extend(captured[:remaining])
                seq_lens.extend([seq_len] * min(len(captured), remaining))
                print(
                    f"captured prompt={prompt_idx + 1}/{len(prompts)} target={target_len} "
                    f"actual_seq_len={seq_len} traces={len(traces)}/{args.max_traces}"
                )
            if len(traces) >= args.max_traces:
                break

    payload = {
        "model_name": args.model_name,
        "prompts": prompts,
        "prompt_mode": args.prompt_mode,
        "target_seq_lens": target_seq_lens,
        "min_actual_seq_len": args.min_actual_seq_len,
        "layers_captured": layer_indices,
        "heads_requested": requested_heads,
        "trace_format": "per prompt/layer/query-head with mapped kv_head for grouped-query attention",
        "traces": traces,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    file_size = args.output.stat().st_size if args.output.exists() else 0
    if seq_lens:
        mean_seq = sum(seq_lens) / len(seq_lens)
        print(
            f"saved {len(traces)} traces to {args.output}\n"
            f"seq_len min/mean/max = {min(seq_lens)}/{mean_seq:.1f}/{max(seq_lens)}\n"
            f"layers captured = {layer_indices}\n"
            f"heads requested = {requested_heads}\n"
            f"file size = {file_size / (1024 * 1024):.2f} MiB"
        )
    else:
        print(f"saved 0 traces to {args.output}")


if __name__ == "__main__":
    main()
