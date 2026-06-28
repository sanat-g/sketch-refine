# Outputs

- `csvs/`: final benchmark, replay, and synthetic sweep CSV summaries.
- `reports/`: final markdown reports and figures.
- `archive/`: retained intermediate/debug outputs, internal planning docs, and large Qwen trace tensors.

Large trace files under `outputs/qwen_traces/*.pt` are ignored by default. The currently captured traces have been moved to `outputs/archive/qwen_traces/` for release cleanup.
