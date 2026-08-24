"""Main multimodal inference pipeline."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import get_infer_config, load_config
from .data import benchmark_file, load_jsonl
from .images import build_content_list
from .llm import RelayClient
from .paths import inference_root


class InferenceRunner:
    """Run one configured model over selected benchmark subtypes."""

    def __init__(self, config: dict[str, Any], model_name: str):
        self.config = config
        self.model_name = model_name
        self.settings = get_infer_config(config, model_name)
        self.client = RelayClient(self.settings)
        self.data_root = Path(config["data_root"])
        self.output_root = inference_root(self.data_root, model_name)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def run(
        self,
        subtypes: list[str],
        *,
        workers: int | None = None,
        batch_size: int | None = None,
        test_num: int | None = None,
        retry_all: bool = False,
    ) -> None:
        """Process all selected subtypes with resumable JSONL outputs."""
        workers = workers or int(self.settings.get("workers", 10))
        batch_size = batch_size or int(self.settings.get("batch_size", 50))
        for subtype in subtypes:
            self._run_subtype(subtype, workers, batch_size, test_num, retry_all)

    def _run_subtype(
        self, subtype: str, workers: int, batch_size: int, test_num: int | None, retry_all: bool
    ) -> None:
        source = benchmark_file(self.data_root, subtype)
        if not source.exists():
            print(f"Skipping {subtype}: benchmark file does not exist")
            return
        destination = self.output_root / f"{subtype}.jsonl"
        samples = load_jsonl(source)
        existing: dict[str, dict[str, Any]] = {}
        if destination.exists() and not retry_all:
            for result in load_jsonl(destination):
                if result.get("id"):
                    existing[str(result["id"])] = result
        pending = [
            sample
            for sample in samples
            if retry_all
            or str(sample.get("id")) not in existing
            or existing[str(sample.get("id"))].get("status") != "success"
        ]
        if test_num is not None:
            pending = pending[:test_num]
        if not pending:
            print(f"Skipping {subtype}: all records already succeeded")
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.process_sample, sample, subtype): sample for sample in pending}
            for count, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc=subtype), 1):
                sample = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"id": sample.get("id", ""), "answer": "", "thinking_content": "", "usage": {}, "status": "fail", "error_msg": str(exc)}
                with self.lock:
                    existing[str(result["id"])] = result
                    if count % batch_size == 0:
                        self._save(destination, existing)
        self._save(destination, existing)

    def process_sample(self, sample: dict[str, Any], subtype: str) -> dict[str, Any]:
        """Run inference for one benchmark sample."""
        sample_id = sample.get("id", "")
        try:
            question = sample.get("ill_text_question", "")
            content = build_content_list(
                question,
                sample.get("ill_image_url_dict", {}),
                self.data_root,
                subtype,
            )
            messages: list[dict[str, Any]] = []
            system_prompt = self.config.get(self.settings.get("system_prompt"), None)
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": content})
            response = self.client.request(
                messages,
                temperature=float(self.settings.get("temperature", 0.0)),
                max_tokens=self.settings.get("max_tokens"),
                stream=bool(self.settings.get("stream", False)),
                thinking_enabled=bool(self.settings.get("thinking_enabled", False)),
                presence_penalty=self.settings.get("presence_penalty"),
            )
            if not response:
                return {"id": sample_id, "answer": "", "thinking_content": "", "usage": {}, "status": "fail"}
            message = response.get("choices", [{}])[0].get("message", {})
            answer = str(message.get("content") or "")
            thinking = message.get("reasoning_content") or message.get("thinking") or message.get("reasoning") or ""
            if not thinking and "</think>" in answer:
                before, answer = answer.split("</think>", 1)
                thinking = before.replace("<think>", "").strip()
            return {"id": sample_id, "answer": answer.strip(), "thinking_content": str(thinking).strip(), "usage": response.get("usage", {}), "status": "success"}
        except Exception as exc:
            return {"id": sample_id, "answer": "", "thinking_content": "", "usage": {}, "status": "fail", "error_msg": str(exc)}

    @staticmethod
    def _save(path: Path, records: dict[str, dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for record in records.values():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    """CLI entry point for inference."""
    parser = argparse.ArgumentParser(description="Run MMPCBench multimodal inference")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--subtypes", nargs="+")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--test-num", type=int, default=5)
    parser.add_argument("--retry-all", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, required_judges=[])
    runner = InferenceRunner(config, args.model_name)
    runner.run(
        args.subtypes or config["SUBTYPE_NAME_LIST"],
        workers=args.workers,
        batch_size=args.batch_size,
        test_num=args.test_num if args.test else None,
        retry_all=args.retry_all,
    )


if __name__ == "__main__":
    main()
