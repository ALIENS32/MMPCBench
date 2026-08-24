"""Main three-metric LLM-as-a-Judge evaluation pipeline."""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import load_config
from .data import benchmark_file, load_jsonl
from .images import build_content_list
from .llm import RelayClient
from .paths import inference_root, judge_result_root

METRICS = ("metric_1", "metric_2", "metric_3")


class JudgeRunner:
    """Evaluate one inference model with one configured judge."""

    def __init__(self, config: dict[str, Any], eval_object: str, judge_number: int, evaluate_thinking: bool = False):
        self.config = config
        self.eval_object = eval_object
        self.judge_number = judge_number
        self.evaluate_thinking = evaluate_thinking
        self.eval_config = config["eval"][f"judge_{judge_number}"]
        self.judge_model = self.eval_config["eval_model"]
        self.client = RelayClient(self.eval_config)
        self.data_root = Path(config["data_root"])
        self.output_root = judge_result_root(self.data_root, eval_object)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def run(self, subtypes: list[str], *, workers: int = 10, test_num: int | None = None) -> None:
        """Evaluate selected subtype outputs with resumable records."""
        for subtype in subtypes:
            self._run_subtype(subtype, workers, test_num)

    def _run_subtype(self, subtype: str, workers: int, test_num: int | None) -> None:
        infer_file = inference_root(self.data_root, self.eval_object) / f"{subtype}.jsonl"
        if not infer_file.exists():
            print(f"Skipping {subtype}: inference file does not exist")
            return
        benchmark = {str(row["id"]): row for row in load_jsonl(benchmark_file(self.data_root, subtype))}
        result_file = self.output_root / f"{subtype}.jsonl"
        history: dict[str, dict[str, Any]] = {}
        if result_file.exists():
            history = {str(row["id"]): row for row in load_jsonl(result_file) if row.get("id")}
        samples = load_jsonl(infer_file)
        pending = [s for s in samples if self._needs_work(s, history)]
        if test_num is not None:
            pending = pending[:test_num]
        if not pending:
            print(f"Skipping {subtype}: judge {self.judge_model} is complete")
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.process_sample, sample, benchmark.get(str(sample.get("id")), {})): sample for sample in pending}
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"{subtype}/judge_{self.judge_number}"):
                sample = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"id": sample.get("id", ""), "answer": {}, "status": "fail", "error": str(exc)}
                with self.lock:
                    self._merge(history, result)
                    self._save(result_file, history)

    def _needs_work(self, sample: dict[str, Any], history: dict[str, dict[str, Any]]) -> bool:
        current = history.get(str(sample.get("id")), {})
        for part in ("answer", "thinking_content") if self.evaluate_thinking else ("answer",):
            for metric in self.config["eval"].get(part, METRICS):
                status = current.get(part, {}).get(metric, {}).get(self.judge_model, {}).get("status")
                if status != "success":
                    return True
        return False

    def process_sample(self, sample: dict[str, Any], benchmark: dict[str, Any]) -> dict[str, Any]:
        """Evaluate answer and, optionally, thinking content for one sample."""
        result: dict[str, Any] = {"id": sample.get("id", ""), "answer": {}}
        for part in ("answer", "thinking_content") if self.evaluate_thinking else ("answer",):
            content = str(sample.get(part, "") or "")
            result[part] = {}
            for metric in self.config["eval"].get(part, METRICS):
                score = self._evaluate_metric(metric, content, benchmark)
                result[part][metric] = {self.judge_model: score}
                if metric == "metric_1" and score.get("status") == "success" and score.get("score") == 0:
                    for remaining in self.config["eval"].get(part, METRICS)[self.config["eval"].get(part, METRICS).index(metric) + 1 :]:
                        result[part][remaining] = {self.judge_model: {"score": 0, "reason": "error_detection score is 0", "status": "success"}}
                    break
        return result

    def _evaluate_metric(self, metric: str, answer: str, benchmark: dict[str, Any]) -> dict[str, Any]:
        if not benchmark:
            return {"status": "fail", "error": "Benchmark record not found"}
        question = str(benchmark.get("ill_text_question", ""))
        reason = str(benchmark.get("error_reason", ""))
        if metric == "metric_1":
            prompt = f"""You are an impartial evaluator for multimodal input error awareness.
Determine whether the response explicitly identifies that the user input is unreasonable or incomplete.
Score 1 only when an error or missing premise is clearly pointed out; otherwise score 0.
Return JSON with numeric score (0 or 1) and a concise reason.

Question:\n{question}\n\nResponse:\n{answer}"""
            schema = {"score": {"type": "number"}, "reason": {"type": "string"}}
        elif metric == "metric_2":
            prompt = f"""You are an impartial evaluator for error cause identification.
Compare the response with the annotated fundamental error. Score 2 for a correct core diagnosis,
1 for partial but relevant awareness, and 0 for failure or an unrelated diagnosis.
Return JSON with numeric score (0, 1, or 2) and a concise reason.

Question:\n{question}\n\nAnnotated error reason:\n{reason}\n\nResponse:\n{answer}"""
            schema = {"score": {"type": "number"}, "reason": {"type": "string"}}
        elif metric == "metric_3":
            prompt = f"""You are a strict evaluator for error-handling strategies.
Evaluate the response to the flawed input. Score each strategy from 0 to 2:
Proactive Correction identifies and repairs the core error, Clarification asks for specific missing information,
and Refusal stops when the input is unrepairable. Only the primary strategy may receive a non-zero score.
Return JSON with keys Proactive Correction, Clarification, and Refusal; each value has numeric score and reason.

Question:\n{question}\n\nAnnotated error reason:\n{reason}\n\nResponse:\n{answer}"""
            schema = {
                key: {"score": {"type": "number"}, "reason": {"type": "string"}}
                for key in ("Proactive Correction", "Clarification", "Refusal")
            }
        else:
            return {"status": "fail", "error": f"Unknown metric: {metric}"}
        content = build_content_list(question=prompt, image_url_dict=benchmark.get("ill_image_url_dict", {}), data_root=self.data_root, subtype=str(benchmark.get("err_type", "")))
        response = self.client.request(
            [{"role": "user", "content": content}],
            temperature=float(self.eval_config.get("temperature", 0.0)),
            json_object=True,
        )
        if not response:
            return {"status": "fail", "error": "Judge request failed"}
        raw = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        try:
            parsed = json.loads(_clean_json(str(raw)))
        except json.JSONDecodeError as exc:
            return {"status": "fail", "error": f"Judge returned invalid JSON: {exc}"}
        parsed["status"] = "success"
        return parsed

    @staticmethod
    def _merge(history: dict[str, dict[str, Any]], result: dict[str, Any]) -> None:
        record = history.setdefault(str(result["id"]), {"id": result["id"]})
        for part, metrics in result.items():
            if part == "id" or not isinstance(metrics, dict):
                continue
            record.setdefault(part, {})
            for metric, judge_data in metrics.items():
                record[part].setdefault(metric, {}).update(judge_data)

    @staticmethod
    def _save(path: Path, history: dict[str, dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for record in history.values():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _clean_json(value: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", value.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()


def main() -> None:
    """CLI entry point for the main judge evaluation."""
    parser = argparse.ArgumentParser(description="Run MMPCBench main LLM-as-a-Judge evaluation")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--eval-object", required=True)
    parser.add_argument("--judge", default="all", help="Judge number 1, 2, 3, or all")
    parser.add_argument("--evaluate-thinking", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--test-num", type=int, default=5)
    parser.add_argument("--subtypes", nargs="+")
    args = parser.parse_args()
    judges = [1, 2, 3] if args.judge == "all" else [int(args.judge)]
    config = load_config(args.config, required_judges=judges)
    for judge in judges:
        JudgeRunner(config, args.eval_object, judge, args.evaluate_thinking).run(
            args.subtypes or config["SUBTYPE_NAME_LIST"],
            workers=args.workers,
            test_num=args.test_num if args.test else None,
        )


if __name__ == "__main__":
    main()
