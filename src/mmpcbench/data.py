"""Dataset download and local benchmark loading utilities."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .config import DEFAULT_SUBTYPES
from .paths import benchmark_root


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(record)
    return records


def benchmark_file(data_root: str | Path, subtype: str) -> Path:
    """Return the canonical local JSONL path for one subtype."""
    return benchmark_root(data_root) / subtype / f"benchmark_{subtype}.jsonl"


def download_benchmark(config: dict[str, Any], *, overwrite: bool = False) -> None:
    """Download the released benchmark and materialize JSONL plus images."""
    from datasets import load_dataset

    dataset_config = config.get("dataset", {})
    repo_id = dataset_config.get("repo_id", "ALIENS232/MM-Premise-Critique")
    split = dataset_config.get("split", "train")
    data_root = Path(config["data_root"])
    benchmark_dir = benchmark_root(data_root)
    if overwrite and benchmark_dir.exists():
        shutil.rmtree(benchmark_dir)
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    for subtype in config.get("SUBTYPE_NAME_LIST", DEFAULT_SUBTYPES):
        subtype_dir = benchmark_dir / subtype
        image_dir = subtype_dir / "images"
        output_file = benchmark_file(data_root, subtype)
        if output_file.exists() and not overwrite:
            print(f"Skipping {subtype}: {output_file} already exists")
            continue
        subtype_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        dataset = load_dataset(repo_id, name=subtype, split=split)
        records: list[dict[str, Any]] = []
        for index, example in enumerate(dataset):
            record: dict[str, Any] = {
                "id": example.get("id", f"{subtype}_{index + 1}"),
                "ill_text_question": example.get("ill_text_question", ""),
                "err_type": example.get("err_type", subtype),
                "error_reason": example.get("error_reason", ""),
                "subject": example.get("subject", ""),
                "meta_info": _parse_meta_info(example.get("meta_info", {})),
            }
            image_urls: dict[str, str] = {}
            for key, value in example.items():
                if not key.startswith("image_") or value is None:
                    continue
                image_index = key.removeprefix("image_")
                image_path = image_dir / f"image_{index + 1}_{image_index}.png"
                if hasattr(value, "save"):
                    value.save(image_path)
                    image_urls[key] = str(Path("images") / image_path.name)
            record["ill_image_url_dict"] = image_urls
            records.append(record)
        with output_file.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Downloaded {subtype}: {len(records)} records")


def _parse_meta_info(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}
