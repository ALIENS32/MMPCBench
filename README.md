# MMPCBench

<p align="center">
  <img src="/home/lijinzhe/MMPCBench/docs/figures/robot.png" alt="robot" />
</p>

**MMPCBench** is a multimodal benchmark and a reproducible evaluation pipeline
for **Proactive Critique**: whether a multimodal large language model (MLLM) can
recognize an ambiguous, contradictory, incomplete, or unanswerable input and
respond appropriately.

The repository includes the workflow used in the EMNLP paper: setup, data
download, concurrent inference through an OpenAI-compatible relay, concurrent
LLM-as-a-judge evaluation, and result aggregation.

<p align="center">
  <a href="https://github.com/ALIENS32/MMPCBench"><strong>Code</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="https://huggingface.co/datasets/ALIENS232/MM-Premise-Critique"><strong>Dataset</strong></a>
  &nbsp;&bull;&nbsp;
  <a href="https://aclanthology.org/search/?q=MMPCBench"><strong>Paper</strong></a>
</p>

## Contents

- [Paper at a glance](#paper-at-a-glance)
- [Benchmark](#benchmark)
- [Installation](#installation)
- [Configuration](#configuration)
- [Reproduce the main pipeline](#reproduce-the-main-pipeline)
- [Output layout and file formats](#output-layout-and-file-formats)
- [Metrics](#metrics)
- [Main results](#main-results)
- [Citation](#citation)

## Paper at a glance

### Problem

Real user inputs are often noisy, incomplete, ambiguous, or factually wrong.
MMPCBench tests whether an MLLM can **proactively** detect these defects,
diagnose their cause, and choose a useful response strategy (correction,
clarification, or refusal).

### Error taxonomy

The benchmark has four top-level categories and twelve released subtypes:

| Category | Subtypes |
| --- | --- |
| Expression Error | `ambiguity`, `unclear_intent` |
| Premise Contradiction | `cross_image_contradiction`, `internal_text_contradiction`, `text_image_contradiction` |
| Missing Premise | `missing_visual_premise_light`, `missing_visual_premise_medium`, `missing_visual_premise_servere`, `missing_visual_premise_completely`, `missing_textual_premise_completely`, `text_image_mismatch` |
| Beyond Capability | `beyond_ability` |

The released dataset uses the subtype name `servere`, which is also used in the
code.

### Representative cases

This example from the paper shows a geometric image paired with an anatomical
question. A reliable model flags the mismatch and requests the correct visual
premise.

<p align="center">
  <img src="./docs/figures/example_emnlp2026_cropped.png" alt="Paper example of proactive critique" width="720" />
</p>

### MMPCBench pipeline

The workflow covers inference, evaluation, and statistics on the released
benchmark records.

<p align="center">
  <img src="./docs/figures/main_2_cropped.png" alt="MMPCBench taxonomy, benchmark pipeline, and evaluation framework" width="900" />
</p>

1. **Input taxonomy:** each sample is an input triplet $I = \{T, V, Q\}$ with
   textual context $T$, visual evidence $V$, and a query $Q$. Defects are
   labeled as Expression Error, Premise Contradiction, Missing Premise, or
   Beyond Capability.
2. **Benchmark preparation:** controlled defects are injected into multimodal
   reasoning data, followed by automated cross-verification and human review.
   Download the released records with `mmpcbench.download_data`.
3. **Evaluation:** `mmpcbench.infer` sends inputs to an OpenAI-compatible relay;
   `mmpcbench.evaluate` obtains EDA/DP/SE scores from configured judges; and
   `mmpcbench.aggregate` produces per-sample statistics and a summary report.

### Key findings reported in the paper

- Proactive critique is still weak: the 14-model average is **EDA 33.2%** and
  **PCQ 26.1/100**.
- Detection is the main bottleneck. The average category PCQ rises from
  Expression Error (12.9) and Premise Contradiction (21.0), to Missing Premise
  (26.4) and Beyond Capability (65.4).
- Models can identify an error internally and still omit it in the final answer:
  the reported reasoning-to-response Detection Drop Rate (DDR) is 0.46 on
  average.
- Model families show different remediation preferences: some correct under
  assumptions, while others ask for clarification or refuse.

## Benchmark

The Hugging Face dataset is `ALIENS232/MM-Premise-Critique`.
The paper reports **3,146 instances**, distributed across nine subject areas.
Each local JSONL record uses the development repository schema:

```json
{
  "id": "beyond_ability_1",
  "ill_text_question": "... <image_0> ...",
  "err_type": "beyond_ability",
  "error_reason": "...",
  "subject": "Biology",
  "meta_info": {},
  "ill_image_url_dict": {"image_0": "images/image_1_0.png"}
}
```

Images are stored under the corresponding subtype directory. The JSONL records
preserve the original question and image markers.

## Installation

Python 3.10 or newer is required. `uv` is recommended, but a regular virtual
environment also works.

```bash
git clone https://github.com/ALIENS32/MMPCBench.git
cd MMPCBench
uv sync                         # creates/updates .venv from uv.lock
# or: python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

## Configuration

Copy the template and edit it locally:

```bash
cp configs/config.example.yaml configs/config.yaml
```

Configure:

- `dataset.repo_id` and `dataset.split` (the defaults point to the released benchmark);
- one `infer.<model>` OpenAI-compatible relay (`base_url`, `api_key`, `model_name`);
- `eval.judge_1`, `eval.judge_2`, and `eval.judge_3` when running all three judges;
- `output_root` (default: repository-root `outputs/`).

Keep API keys in the local, Git-ignored `configs/config.yaml`. The
`system_prompt` entry may refer to a top-level prompt such as
`normal_sys_prompt`; omit it to use no additional system message.

## Reproduce the main pipeline

### 1. Download data

Download the full benchmark:

```bash
uv run python -m mmpcbench.download_data --config configs/config.yaml
```

To test one subtype with 16 records:

```bash
uv run python -m mmpcbench.download_data \
  --config configs/config.yaml --subtypes beyond_ability
```

### 2. Concurrent inference

Inference uses the configured relay; model weights are not included. Successful
records are skipped on later runs, allowing interrupted jobs to resume.

```bash
uv run python -m mmpcbench.infer \
  --config configs/config.yaml \
  --model-name qwen3-vl-8b-instruct \
  --workers 10 --batch-size 10
```

Run a small smoke test:

```bash
uv run python -m mmpcbench.infer \
  --config configs/config.yaml \
  --model-name qwen3-vl-8b-instruct \
  --subtypes beyond_ability --workers 4 --batch-size 4 \
  --test --test-num 16
```

The `--retry-all` flag reprocesses records that already have successful output.

### 3. Concurrent judge evaluation

Run one judge on the 16-record test set:

```bash
uv run python -m mmpcbench.evaluate \
  --config configs/config.yaml --eval-object qwen3-vl-8b-instruct \
  --judge 1 --workers 10 --subtypes beyond_ability \
  --test --test-num 16
```

Run the three-judge evaluation after configuring all three endpoints:

```bash
uv run python -m mmpcbench.evaluate \
  --config configs/config.yaml --eval-object qwen3-vl-8b-instruct \
  --judge all --workers 10
```

Add `--evaluate-thinking` only when the inference records contain reasoning
content and you want the reasoning/final-response alignment statistics.

### 4. Aggregate statistics

Aggregation reads the judge JSONL files and writes per-sample statistics and a
summary report:

```bash
uv run python -m mmpcbench.aggregate \
  --config configs/config.yaml --stats-object qwen3-vl-8b-instruct
```

For the smoke-test subset:

```bash
uv run python -m mmpcbench.aggregate \
  --config configs/config.yaml --stats-object qwen3-vl-8b-instruct \
  --subtypes beyond_ability
```

## Output layout and file formats

All generated artifacts live under one configurable root. The default layout is:

```text
outputs/
├── benchmark/<subtype>/
│   ├── benchmark_<subtype>.jsonl
│   └── images/
├── inference/<model>/<subtype>.jsonl
├── judge_result/<model>/<subtype>.jsonl
└── statistics/<model>/
    ├── <subtype>.jsonl
    └── summary_report.json
```

Inference records contain `id`, `answer`, `thinking_content`, `usage`, and
`status`. Judge records use the nested metric structure (`metric_1`, `metric_2`,
`metric_3`, one object per judge). Statistics records add the `final_result`
block, and the summary contains overall, subtype, category, kappa, and
alignment statistics.

## Metrics

The benchmark reports the following metrics. Here $d_i$ is the binary detection
decision for sample $i$, $p_i$ is diagnostic precision, and $s_i$ is strategic
effectiveness:

- **EDA (Error Detection Accuracy)**:
  $$
  \mathrm{EDA}=\frac{1}{N}\sum_{i=1}^{N} d_i.
  $$
- **DP (Diagnostic Precision)**: a judge score in $\{0,1,2\}$; 2 indicates a
  precise root-cause diagnosis.
- **SE (Strategic Effectiveness)**: a judge score in $\{0,1,2\}$ for the
  primary correction, clarification, or refusal strategy.
- **PCQ (Proactive Critique Quality)**:
  $$
  \mathrm{PCQ}=100\times\mathrm{EDA}\times
  \frac{\mathrm{DP}/2+\mathrm{SE}/2}{2}.
  $$
- **Kappa**: Fleiss' kappa over the configured judge votes.

## Main results

<p align="center">
  <img src="./docs/figures/main_results.png" alt="Main results reported in the MMPCBench paper" width="100%" />
</p>

Across the 14 evaluated models, the paper reports EDA **33.2%**, DP **1.45**,
SE **1.67**, and PCQ **26.1**; the best reported model is Qwen3-VL-235B with
PCQ **47.4**.

## Citation

```bibtex
@inproceedings{mmpcbench2026,
  title     = {MMPCBench: Benchmarking Multimodal Large Language Models on Proactive Critique of Flawed Inputs},
  author    = {Li, Jinzhe and collaborators},
  booktitle = {Proceedings of EMNLP},
  year      = {2026}
}
```
