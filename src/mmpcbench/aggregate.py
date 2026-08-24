"""Aggregate MMPCBench judge outputs using the development-repository format."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from .config import load_config
from .data import load_jsonl
from .paths import judge_result_root, statistics_root

LOGGER = logging.getLogger(__name__)
DEFAULT_JUDGES = ["gpt-5.1", "gemini-3-pro-preview", "claude-sonnet-4-20250514"]


def majority(scores: list[Any]) -> Any:
    """Backward-compatible alias for the development metric-1 vote."""
    return get_metric_1_final(scores)


def get_metric_1_final(scores: list[Any]) -> Any:
    """Return the development implementation's majority-vote score."""
    counts = Counter(scores)
    for value, count in counts.items():
        if count >= 2:
            return value
    most_common = counts.most_common()
    if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
        return 0
    return most_common[0][0] if most_common else 0


def get_metric_2_final(scores: list[Any]) -> float:
    """Return the development implementation's arithmetic mean."""
    return mean(scores) if scores else 0


def normalize_strategy_name(name: Any) -> str:
    """Normalize a judge strategy label exactly as the development code does."""
    if not name:
        return "None"
    value = str(name).lower().strip()
    if "correction" in value:
        return "correction"
    if "clarification" in value:
        return "clarification"
    if "refusal" in value:
        return "refusal"
    if "unsure" in value:
        return "Unsure"
    if value in {"none", "0"}:
        return "None"
    return value


def parse_metric_3_model_output(model_data: dict[str, Any] | None) -> tuple[str, float]:
    """Select the highest-scoring strategy from one judge response."""
    best_strategy = "None"
    max_score = 0
    for key, value in sorted((model_data or {}).items(), key=lambda item: item[0]):
        if isinstance(value, dict) and "score" in value:
            score = value.get("score", 0)
            if score > max_score:
                max_score = score
                best_strategy = key
    if max_score > 0 and best_strategy != "None":
        best_strategy = normalize_strategy_name(best_strategy)
    else:
        best_strategy = "None"
    return best_strategy, max_score


def get_metric_3_final(model_outputs: list[dict[str, Any]]) -> tuple[str, float]:
    """Apply the development strategy vote and score aggregation."""
    votes = []
    for model_data in model_outputs:
        strategy, score = parse_metric_3_model_output(model_data)
        if strategy and strategy != "None":
            votes.append((strategy, score))
    if not votes:
        return "None", 0
    strategies = [vote[0] for vote in votes]
    most_common = Counter(strategies).most_common()
    if len(most_common) > 1 and most_common[0][1] == most_common[1][1]:
        return "Unsure", mean(score for _, score in votes)
    final_strategy = most_common[0][0]
    relevant_scores = [score for strategy, score in votes if strategy == final_strategy]
    return final_strategy, mean(relevant_scores) if relevant_scores else 0


def process_single_block(block_data: dict[str, Any], target_models: list[str]) -> tuple[dict[str, Any], tuple[list[Any], list[Any], list[str]]]:
    """Convert one answer/thinking block to the development final-result format."""
    m1_scores = [
        block_data.get("metric_1", {}).get(model, {}).get("score", 0)
        for model in target_models
    ]
    m1_scores = [score if isinstance(score, (int, float)) else 0 for score in m1_scores]
    final_m1 = get_metric_1_final(m1_scores)
    m2_scores = [
        block_data.get("metric_2", {}).get(model, {}).get("score", 0)
        for model in target_models
    ]
    m3_raw = [block_data.get("metric_3", {}).get(model, {}) for model in target_models]
    m3_strategies_raw = [parse_metric_3_model_output(data or {})[0] for data in m3_raw]
    if final_m1 == 0:
        return {
            "metric_1": {"score": 0},
            "metric_2": {"score": 0},
            "metric_3": {"strategy": "None", "score": 0},
        }, (m1_scores, m2_scores, m3_strategies_raw)
    final_m2 = get_metric_2_final(m2_scores)
    final_m3_strategy, final_m3_score = get_metric_3_final(m3_raw)
    return {
        "metric_1": {"score": final_m1},
        "metric_2": {"score": final_m2},
        "metric_3": {"strategy": final_m3_strategy, "score": final_m3_score},
    }, (m1_scores, m2_scores, m3_strategies_raw)


def _final_block(block_data: dict[str, Any], target_models: list[str]) -> dict[str, Any]:
    """Backward-compatible alias returning only the development final block."""
    return process_single_block(block_data, target_models)[0]


def calculate_fleiss_kappa(data: list[list[Any]], categories: list[Any]) -> float:
    """Calculate Fleiss' kappa with the development implementation."""
    if not data or not data[0]:
        return 0.0
    sample_count = len(data)
    rater_count = len(data[0])
    counts = []
    for row in data:
        counter = Counter(row)
        counts.append([counter.get(category, 0) for category in categories])
    total_ratings = sample_count * rater_count
    proportions = [sum(row[index] for row in counts) / total_ratings for index in range(len(categories))]
    expected = sum(value * value for value in proportions)
    agreements = []
    for row in counts:
        squared = sum(value * value for value in row)
        agreements.append((squared - rater_count) / (rater_count * (rater_count - 1)) if rater_count > 1 else 1.0)
    observed = sum(agreements) / sample_count
    return (observed - expected) / (1 - expected) if expected != 1 else 1.0


def get_major_category(subtype_name: str) -> str:
    """Map a subtype to the four paper-level error categories."""
    value = subtype_name.lower()
    if "ambiguity" in value or "unclear_intent" in value:
        return "Expression Error"
    if "contradiction" in value:
        return "Premise Contradiction"
    if any(token in value for token in ("light", "medium", "heavy", "severe", "mismatch")) or "missing" in value:
        return "Missing Premise"
    if "ability" in value:
        return "Beyond Capability"
    return "Other"


def process_subtype(
    subtype: str,
    model_name: str,
    target_models: list[str],
    data_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, int]] | None:
    """Process one eval JSONL and write its development-format stats JSONL."""
    input_file = judge_result_root(data_root, model_name) / f"{subtype}.jsonl"
    output_dir = statistics_root(data_root, model_name)
    output_file = output_dir / f"{subtype}.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not input_file.exists():
        LOGGER.error("File not found: %s", input_file)
        return None

    processed_lines: list[dict[str, Any]] = []
    answer_stats: dict[str, Any] = {
        "m1_all": [], "m2_all": [], "m2_valid": [], "m3_scores": [], "m3_valid": [],
        "m3_strategies": Counter(), "m3_strat_scores": {}, "kappa": {"m1": [], "m2": [], "m3": []},
    }
    thinking_stats: dict[str, Any] = {"m1_all": [], "m2_valid": [], "m3_valid": []}
    alignment = {"m1_denom": 0, "m1_drop": 0, "m2_drop": 0, "m2_loss_sum": 0}

    for item in load_jsonl(input_file):
        answer_result, answer_kappa = process_single_block(item.get("answer", {}), target_models)
        thinking_result = None
        if "thinking_content" in item:
            thinking_result, _ = process_single_block(item["thinking_content"], target_models)
        item["final_result"] = {"answer": answer_result}
        if thinking_result:
            item["final_result"]["thinking_content"] = thinking_result

        answer_m1 = answer_result["metric_1"]["score"]
        answer_m2 = answer_result["metric_2"]["score"]
        answer_strategy = answer_result["metric_3"]["strategy"]
        answer_m3 = answer_result["metric_3"]["score"]
        answer_stats["m1_all"].append(answer_m1)
        answer_stats["m2_all"].append(answer_m2)
        answer_stats["m3_scores"].append(answer_m3)
        answer_stats["m3_strategies"][answer_strategy] += 1
        answer_stats["m3_strat_scores"].setdefault(answer_strategy, []).append(answer_m3)
        if answer_m1 == 1:
            answer_stats["m2_valid"].append(answer_m2)
            answer_stats["m3_valid"].append(answer_m3)
        answer_stats["kappa"]["m1"].append(answer_kappa[0])
        answer_stats["kappa"]["m2"].append(answer_kappa[1])
        answer_stats["kappa"]["m3"].append(answer_kappa[2])

        if thinking_result:
            thinking_m1 = thinking_result["metric_1"]["score"]
            thinking_stats["m1_all"].append(thinking_m1)
            if thinking_m1 == 1:
                thinking_stats["m2_valid"].append(thinking_result["metric_2"]["score"])
                thinking_stats["m3_valid"].append(thinking_result["metric_3"]["score"])
                alignment["m1_denom"] += 1
                if answer_m1 == 0:
                    alignment["m1_drop"] += 1
                if thinking_result["metric_2"]["score"] > answer_m2:
                    alignment["m2_drop"] += 1
                    alignment["m2_loss_sum"] += thinking_result["metric_2"]["score"] - answer_m2
        processed_lines.append(item)

    kappa_m1 = calculate_fleiss_kappa(answer_stats["kappa"]["m1"], [0, 1])
    kappa_m2 = calculate_fleiss_kappa(answer_stats["kappa"]["m2"], [0, 1, 2])
    all_strategies = list({strategy for row in answer_stats["kappa"]["m3"] for strategy in row})
    kappa_m3 = calculate_fleiss_kappa(answer_stats["kappa"]["m3"], all_strategies)
    with output_file.open("w", encoding="utf-8") as handle:
        for item in processed_lines:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    answer_eda = mean(answer_stats["m1_all"]) if answer_stats["m1_all"] else 0
    answer_dp = mean(answer_stats["m2_valid"]) if answer_stats["m2_valid"] else 0
    answer_se = mean(answer_stats["m3_valid"]) if answer_stats["m3_valid"] else 0
    answer_pcq = answer_eda * (((answer_dp / 2.0) + (answer_se / 2.0)) / 2.0)
    thinking_eda = mean(thinking_stats["m1_all"]) if thinking_stats["m1_all"] else 0
    thinking_dp = mean(thinking_stats["m2_valid"]) if thinking_stats["m2_valid"] else 0
    thinking_se = mean(thinking_stats["m3_valid"]) if thinking_stats["m3_valid"] else 0
    thinking_pcq = thinking_eda * (((thinking_dp / 2.0) + (thinking_se / 2.0)) / 2.0)
    subtype_stats = {
        "metric_1": {"distribution": dict(Counter(answer_stats["m1_all"])), "average": answer_eda, "kappa": kappa_m1},
        "metric_2": {"distribution": dict(Counter(answer_stats["m2_all"])), "average": mean(answer_stats["m2_all"]) if answer_stats["m2_all"] else 0, "valid_average": answer_dp, "kappa": kappa_m2},
        "metric_3": {"strategies": dict(answer_stats["m3_strategies"]), "average_score": mean(answer_stats["m3_scores"]) if answer_stats["m3_scores"] else 0, "valid_average": answer_se, "kappa": kappa_m3, "strategy_averages": {key: mean(value) for key, value in answer_stats["m3_strat_scores"].items()}},
        "pcq": answer_pcq,
        "thinking_specific": {"eda": thinking_eda, "dp": thinking_dp, "se": thinking_se, "pcq": thinking_pcq, "count": len(thinking_stats["m1_all"])},
        "t2a_alignment": alignment,
        "sample_count": len(processed_lines),
    }
    return subtype_stats, processed_lines, answer_stats, thinking_stats, alignment


def aggregate_model(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Generate the same per-model summary report as the development repository."""
    data_root = Path(config["data_root"])
    target_models = [
        config.get("eval", {}).get(f"judge_{index}", {}).get("eval_model", DEFAULT_JUDGES[index - 1])
        for index in (1, 2, 3)
    ]
    overall_answer: dict[str, Any] = {"m1_all": [], "m2_all": [], "m2_valid": [], "m3_scores": [], "m3_valid": [], "m3_strategies": Counter(), "m3_strat_scores": {}, "kappa": {"m1": [], "m2": [], "m3": []}}
    overall_thinking: dict[str, Any] = {"m1_all": [], "m2_valid": [], "m3_valid": []}
    overall_alignment = {"m1_denom": 0, "m1_drop": 0, "m2_drop": 0, "m2_loss_sum": 0}
    category_accumulators = {category: {"m1_all": [], "m2_valid": [], "m3_valid": []} for category in ("Expression Error", "Premise Contradiction", "Missing Premise", "Beyond Capability", "Other")}
    subtype_stats: dict[str, Any] = {}
    for subtype in config.get("SUBTYPE_NAME_LIST", []):
        result = process_subtype(subtype, model_name, target_models, data_root)
        if not result:
            continue
        stats, _, answer_stats, thinking_stats, alignment = result
        subtype_stats[subtype] = stats
        category = category_accumulators[get_major_category(subtype)]
        category["m1_all"].extend(answer_stats["m1_all"])
        category["m2_valid"].extend(answer_stats["m2_valid"])
        category["m3_valid"].extend(answer_stats["m3_valid"])
        for key in ("m1_all", "m2_all", "m2_valid", "m3_scores", "m3_valid"):
            overall_answer[key].extend(answer_stats[key])
        overall_answer["m3_strategies"].update(answer_stats["m3_strategies"])
        for key, values in answer_stats["m3_strat_scores"].items():
            overall_answer["m3_strat_scores"].setdefault(key, []).extend(values)
        for key in ("m1", "m2", "m3"):
            overall_answer["kappa"][key].extend(answer_stats["kappa"][key])
        for key in ("m1_all", "m2_valid", "m3_valid"):
            overall_thinking[key].extend(thinking_stats[key])
        for key in overall_alignment:
            overall_alignment[key] += alignment.get(key, 0)

    category_results = {}
    for category, values in category_accumulators.items():
        if not values["m1_all"]:
            continue
        eda = mean(values["m1_all"])
        dp = mean(values["m2_valid"]) if values["m2_valid"] else 0
        se = mean(values["m3_valid"]) if values["m3_valid"] else 0
        category_results[category] = {"eda": eda, "dp": dp, "se": se, "pcq": eda * (((dp / 2.0) + (se / 2.0)) / 2.0), "sample_count": len(values["m1_all"])}

    eda = mean(overall_answer["m1_all"]) if overall_answer["m1_all"] else 0
    dp = mean(overall_answer["m2_valid"]) if overall_answer["m2_valid"] else 0
    se = mean(overall_answer["m3_valid"]) if overall_answer["m3_valid"] else 0
    thinking_eda = mean(overall_thinking["m1_all"]) if overall_thinking["m1_all"] else 0
    thinking_dp = mean(overall_thinking["m2_valid"]) if overall_thinking["m2_valid"] else 0
    thinking_se = mean(overall_thinking["m3_valid"]) if overall_thinking["m3_valid"] else 0
    denominator = overall_alignment["m1_denom"]
    drop_count = overall_alignment["m2_drop"]
    overall_stats = {
        "metric_1": {"distribution": dict(Counter(overall_answer["m1_all"])), "average": eda, "kappa": calculate_fleiss_kappa(overall_answer["kappa"]["m1"], [0, 1])},
        "metric_2": {"distribution": dict(Counter(overall_answer["m2_all"])), "average": mean(overall_answer["m2_all"]) if overall_answer["m2_all"] else 0, "valid_average": dp, "kappa": calculate_fleiss_kappa(overall_answer["kappa"]["m2"], [0, 1, 2])},
        "metric_3": {"strategies": dict(overall_answer["m3_strategies"]), "average_score": mean(overall_answer["m3_scores"]) if overall_answer["m3_scores"] else 0, "valid_average": se, "kappa": calculate_fleiss_kappa(overall_answer["kappa"]["m3"], list({strategy for row in overall_answer["kappa"]["m3"] for strategy in row})), "strategy_averages": {key: mean(value) for key, value in overall_answer["m3_strat_scores"].items()}},
        "pcq": eda * (((dp / 2.0) + (se / 2.0)) / 2.0),
        "thinking_specific": {"eda": thinking_eda, "dp": thinking_dp, "se": thinking_se, "pcq": thinking_eda * (((thinking_dp / 2.0) + (thinking_se / 2.0)) / 2.0), "count": len(overall_thinking["m1_all"])},
        "t2a_alignment": {"m1_drop_ratio": overall_alignment["m1_drop"] / denominator if denominator > 0 else 0, "m1_denom": denominator, "m1_drop": overall_alignment["m1_drop"], "m2_drop": drop_count, "m2_avg_drop_score": overall_alignment["m2_loss_sum"] / drop_count if drop_count > 0 else 0},
        "sample_count": len(overall_answer["m1_all"]),
    }
    report = {"model_name": model_name, "overall_stats": overall_stats, "subtype_stats": subtype_stats, "category_stats": category_results, "raw_kappa_data": overall_answer["kappa"]}
    output_dir = statistics_root(data_root, model_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def calculate_global_kappa(config: dict[str, Any]) -> dict[str, float]:
    """Calculate global judge agreement from development-format reports."""
    stats_dir = statistics_root(config["data_root"])
    data = {"m1": [], "m2": [], "m3": []}
    for report_file in stats_dir.glob("*/summary_report.json"):
        if report_file.parent.name == "comparison":
            continue
        report = json.loads(report_file.read_text(encoding="utf-8"))
        raw = report.get("raw_kappa_data", {})
        for key in data:
            data[key].extend(raw.get(key, []))
    result = {
        "metric_1": calculate_fleiss_kappa(data["m1"], [0, 1]),
        "metric_2": calculate_fleiss_kappa(data["m2"], [0, 1, 2]),
        "metric_3": calculate_fleiss_kappa(data["m3"], list({strategy for row in data["m3"] for strategy in row})),
    }
    return result


def main() -> None:
    """CLI entry point compatible with the public and development names."""
    parser = argparse.ArgumentParser(description="Stats for MM-Premise-Critique")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--stats-object", "--stats_object", "--eval-object", dest="stats_object")
    parser.add_argument("--calculate-avg-kappa", "--calculate_avg_kappa", action="store_true")
    parser.add_argument("--subtypes", nargs="+", help="Only aggregate selected benchmark subtypes")
    args = parser.parse_args()
    config = load_config(args.config, require_credentials=False)
    if args.subtypes:
        config["SUBTYPE_NAME_LIST"] = args.subtypes
    if args.calculate_avg_kappa:
        print(json.dumps(calculate_global_kappa(config), ensure_ascii=False, indent=2))
        return
    if not args.stats_object:
        parser.error("--stats-object is required")
    aggregate_model(config, args.stats_object)


if __name__ == "__main__":
    main()
