# Sketch Refine

This repo is a research artifact around one idea: some attention rows are easy, and some are fragile.

If the compressed score for a row has a clear winner, the cheap sketch is typically fine. If the top scores are close, that row is more likely to change under sketch noise, so it can be worth spending extra work on a small set of candidates.

I use this repo to study that tradeoff with:

- simple PyTorch reference code
- some Triton kernel primitives
- synthetic sweeps
- offline replay on captured Qwen2.5-0.5B attention traces
- small benchmarks for different refinement layouts

## Core Idea

The main signal here is the top-1 vs top-2 margin.

When that margin is small, the row is more fragile. In the current bucketed policy, each row gets one prefix width from `{0, 8, 32, 128, 256}`. That keeps the policy regular enough to map onto simple Triton kernels without going all the way to arbitrary sparse masks.

## What’s In The Repo

- `adaptive_sketch/`: reusable reference code, kernels, metrics, and policies
- `scripts/`: experiment, replay, and benchmark entrypoints
- `tests/`: Triton vs PyTorch correctness checks
- `outputs/csvs/`: saved result tables
- `outputs/reports/`: saved reports and figures

## What It Is Not

This is not a production attention kernel.

It is not a FlashAttention replacement, not a full TurboQuant implementation, and not wired into generation-time Qwen inference. The Qwen results here are offline trace replay. Runtime numbers are from local hardware and should not be read as serving numbers.

## Quickstart

```bash
pip install -r requirements.txt
./run_demo.sh
```

This repo expects a CUDA-capable machine with a working PyTorch CUDA install.

The demo runs the tests and a small synthetic bucket-policy smoke check. It does not download models or capture new Qwen traces.

If you already have a trace file and want to run the replay path:

```bash
./run_qwen_replay.sh
```

If you want to capture fresh traces first:

```bash
./run_qwen_replay.sh --capture
```

Fresh trace tensors go to `outputs/qwen_traces/` and are ignored by git. You can also point at your own trace with `TRACE_PATH=/path/to/trace.pt ./run_qwen_replay.sh`.

## A Few Results

Synthetic bucket policy:

| target_dim | top1_gap_rec_% | kl_gap_rec_% | dense_ms | bucket_indexed_ms | speedup_vs_dense |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 100.00 | 32.46 | 0.1812 | 0.0883 | 2.05x |
| 650 | 100.00 | 44.39 | 0.1813 | 0.1201 | 1.51x |
| 700 | 100.00 | 54.18 | 0.1814 | 0.1497 | 1.21x |

Qwen offline replay, 257-512 token bucket:

| target_dim | full_replay_attention_kl | full_replay_output_mse | kernel_only_ms | adaptive_total_ms |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 0.084256 | 0.003479 | 1.1732 | 65.7374 |
| 650 | 0.082176 | 0.003478 | 1.1927 | 68.9463 |
| 700 | 0.081071 | 0.003478 | 1.2191 | 72.1839 |

`kernel_only_ms` is the current Triton refinement/output path by itself. `adaptive_total_ms` includes the surrounding unfused PyTorch work, so it shouldn't be read as an end-to-end speedup claim.

