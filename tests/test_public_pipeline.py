"""Offline tests for public MMPCBench utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmpcbench.aggregate import _final_block, aggregate_model, majority
from mmpcbench.config import load_config
from mmpcbench.images import build_content_list


def test_config_template_can_load_without_credentials(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data_root: ./data\nSUBTYPE_NAME_LIST: [ambiguity]\n",
        encoding="utf-8",
    )
    config = load_config(config_path, require_credentials=False)
    assert Path(config["data_root"]) == (tmp_path.parent / "data").resolve()


def test_config_defaults_to_project_outputs(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "config.yaml"
    config_path.parent.mkdir()
    config_path.write_text("SUBTYPE_NAME_LIST: [ambiguity]\n", encoding="utf-8")
    config = load_config(config_path, require_credentials=False)
    assert Path(config["output_root"]) == (tmp_path / "outputs").resolve()
    assert Path(config["data_root"]) == Path(config["output_root"])


def test_content_list_preserves_text_image_order(tmp_path: Path) -> None:
    image = tmp_path / "data" / "benchmark" / "ambiguity" / "images" / "a.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"\x89PNG\r\n")
    content = build_content_list(
        "before <image_0> after",
        {"image_0": "images/a.png"},
        tmp_path / "data",
        "ambiguity",
    )
    assert [part["type"] for part in content] == ["text", "image_url", "text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_content_list_rejects_path_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_content_list(
            "<image_0>",
            {"image_0": "../../secret.png"},
            tmp_path,
            "ambiguity",
        )


def test_majority_and_final_block() -> None:
    assert majority([1, 1, 0]) == 1
    assert majority([0, 1, 2]) == 0
    block = {
        "metric_1": {"j1": {"score": 1}, "j2": {"score": 1}, "j3": {"score": 0}},
        "metric_2": {"j1": {"score": 2}, "j2": {"score": 1}, "j3": {"score": 2}},
        "metric_3": {
            "j1": {"Proactive Correction": {"score": 2}},
            "j2": {"Proactive Correction": {"score": 1}},
            "j3": {"Clarification": {"score": 2}},
        },
    }
    result = _final_block(block, ["j1", "j2", "j3"])
    assert result["metric_1"]["score"] == 1
    assert result["metric_2"]["score"] == pytest.approx(5 / 3)


def test_jsonl_shape(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    path.write_text(json.dumps({"id": "x"}) + "\n", encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["id"] == "x"


def test_aggregate_model_writes_main_report(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    result_dir = data_root / "judge_result" / "demo"
    result_dir.mkdir(parents=True)
    row = {
        "id": "x",
        "answer": {
            "metric_1": {"j1": {"score": 1}, "j2": {"score": 1}, "j3": {"score": 0}},
            "metric_2": {"j1": {"score": 2}, "j2": {"score": 1}, "j3": {"score": 2}},
            "metric_3": {
                "j1": {"Proactive Correction": {"score": 2}},
                "j2": {"Proactive Correction": {"score": 1}},
                "j3": {"Proactive Correction": {"score": 2}},
            },
        },
    }
    (result_dir / "ambiguity.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    config = {
        "data_root": str(data_root),
        "SUBTYPE_NAME_LIST": ["ambiguity"],
        "eval": {
            "judge_1": {"eval_model": "j1"},
            "judge_2": {"eval_model": "j2"},
            "judge_3": {"eval_model": "j3"},
        },
    }
    report = aggregate_model(config, "demo")
    assert report["overall_stats"]["pcq"] > 0
    assert (data_root / "statistics" / "demo" / "summary_report.json").exists()
