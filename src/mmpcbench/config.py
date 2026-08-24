"""Configuration loading and validation for the public pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_SUBTYPES = [
    "ambiguity",
    "unclear_intent",
    "cross_image_contradiction",
    "internal_text_contradiction",
    "text_image_contradiction",
    "missing_visual_premise_light",
    "missing_visual_premise_medium",
    "missing_visual_premise_servere",
    "missing_visual_premise_completely",
    "missing_textual_premise_completely",
    "text_image_mismatch",
    "beyond_ability",
]
PLACEHOLDERS = {"", "REPLACE_WITH_YOUR_API_KEY", "YOUR_API_KEY", "CHANGE_ME"}


def load_config(
    path: str | Path,
    *,
    require_credentials: bool = True,
    required_judges: list[int] | None = None,
) -> dict[str, Any]:
    """Load, normalize, and validate a YAML configuration file."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    config["_config_path"] = str(config_path)
    # ``data_root`` was the original setting. Keep it as a fallback while
    # making the repository-level outputs directory the formal default.
    output_value = config.get("output_root", config.get("data_root", "./outputs"))
    output_root = Path(str(output_value)).expanduser()
    if not output_root.is_absolute():
        output_root = config_path.parent.parent / output_root
    output_root = output_root.resolve()
    config["output_root"] = str(output_root)
    config["data_root"] = str(output_root)  # compatibility alias for callers
    config.setdefault("SUBTYPE_NAME_LIST", DEFAULT_SUBTYPES)
    validate_config(config, require_credentials=require_credentials, required_judges=required_judges)
    return config


def validate_config(
    config: dict[str, Any],
    *,
    require_credentials: bool = True,
    required_judges: list[int] | None = None,
) -> None:
    """Validate the fields required by download, inference, and evaluation."""
    if not config.get("SUBTYPE_NAME_LIST"):
        raise ValueError("SUBTYPE_NAME_LIST must contain at least one subtype")
    if require_credentials:
        infer = config.get("infer", {})
        for name, item in infer.items():
            _validate_endpoint(item, f"infer.{name}")
        evaluation = config.get("eval", {})
        judge_numbers = required_judges if required_judges is not None else [1, 2, 3]
        for index in judge_numbers:
            name = f"judge_{index}"
            if name not in evaluation:
                raise ValueError(f"Missing eval.{name} configuration")
            _validate_endpoint(evaluation[name], f"eval.{name}")


def _validate_endpoint(item: dict[str, Any], name: str) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"{name} must be a mapping")
    for key in ("base_url", "api_key"):
        if str(item.get(key, "")).strip() in PLACEHOLDERS:
            raise ValueError(f"Set {name}.{key} in the local configuration")
    if not item.get("model_name") and not item.get("eval_model"):
        raise ValueError(f"Set {name}.model_name or {name}.eval_model")


def get_infer_config(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Return the configured inference model or raise a useful error."""
    try:
        return dict(config["infer"][model_name])
    except KeyError as exc:
        raise ValueError(f"Unknown inference model: {model_name}") from exc
