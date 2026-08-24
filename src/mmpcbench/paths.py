"""Canonical output paths for the public MMPCBench pipeline."""

from __future__ import annotations

from pathlib import Path


def benchmark_root(output_root: str | Path) -> Path:
    return Path(output_root) / "benchmark"


def inference_root(output_root: str | Path, model_name: str) -> Path:
    return Path(output_root) / "inference" / model_name


def judge_result_root(output_root: str | Path, model_name: str) -> Path:
    return Path(output_root) / "judge_result" / model_name


def statistics_root(output_root: str | Path, model_name: str | None = None) -> Path:
    root = Path(output_root) / "statistics"
    return root / model_name if model_name else root
