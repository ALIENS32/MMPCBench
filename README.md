# MMPCBench

Minimal public implementation of the MMPCBench main evaluation pipeline:
download the benchmark, run an OpenAI-compatible multimodal relay, evaluate
responses with the configured judges, and aggregate the paper metrics.

## Quick start

```bash
uv sync
cp configs/config.example.yaml configs/config.yaml
# Edit configs/config.yaml and add your own relay/Hugging Face settings.
uv run python -m mmpcbench.download_data --config configs/config.yaml
uv run python -m mmpcbench.infer --config configs/config.yaml --model-name qwen3-vl-8b-instruct
uv run python -m mmpcbench.evaluate --config configs/config.yaml --eval-object qwen3-vl-8b-instruct
uv run python -m mmpcbench.aggregate --config configs/config.yaml --eval-object qwen3-vl-8b-instruct
```

The repository intentionally contains no benchmark files, model weights,
inference outputs, API credentials, construction code, or sub-experiment code.
The download command retrieves the released dataset from Hugging Face. Users
are responsible for complying with the licenses of the dataset and its source
images.

## Configuration

Copy `configs/config.example.yaml` to `configs/config.yaml`. The latter is
ignored by Git. Configure an OpenAI-compatible `base_url`, API key, model
parameters, and the three judge endpoints. The code accepts standard chat
completion responses and the relay-specific `reasoning_content`, `thinking`,
or `reasoning` fields.

## Outputs

All generated files are written below the configured data directory:

- `benchmark/<subtype>/`: downloaded JSONL records and images;
- `infer_result/<model>/`: one JSONL file per subtype;
- `eval_result/<model>/`: per-sample judge results;
- `stats/<model>/`: the aggregated main metrics and reports.

Use `--test --test-num N` and `--subtypes <name> ...` for a no-surprise small
run before processing the full benchmark. Existing successful records are
skipped, so interrupted runs can be resumed.
