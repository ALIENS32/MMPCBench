"""Multimodal message construction and local image encoding."""

from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path
from typing import Any


def image_path_to_data_url(path: str | Path) -> str:
    """Encode a local image as a data URL for an OpenAI-compatible API."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_content_list(
    question: str,
    image_url_dict: dict[str, str] | None,
    data_root: str | Path,
    subtype: str,
) -> list[dict[str, Any]]:
    """Replace ``<image_n>`` markers with ordered multimodal content blocks."""
    image_url_dict = image_url_dict or {}
    content: list[dict[str, Any]] = []
    parts = re.split(r"<(image_\d+)>", question)
    for index, part in enumerate(parts):
        if index % 2 == 0:
            if part.strip():
                content.append({"type": "text", "text": part})
            continue
        image_tag = part
        image_path = image_url_dict.get(image_tag)
        if not image_path:
            continue
        if image_path.startswith(("http://", "https://", "data:")):
            data_url = image_path
        else:
            candidate = (Path(data_root) / "benchmark" / subtype / image_path).resolve()
            benchmark_root = (Path(data_root) / "benchmark" / subtype).resolve()
            if benchmark_root not in candidate.parents:
                raise ValueError(f"Image path escapes benchmark directory: {image_path}")
            data_url = image_path_to_data_url(candidate)
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    if not content:
        return [{"type": "text", "text": question}]
    return content
