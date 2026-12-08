from __future__ import annotations

import json
import re
from typing import Any


class JsonExtractionError(ValueError):
    pass


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise JsonExtractionError("LLM response did not contain a JSON object")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise JsonExtractionError("LLM response JSON root must be an object")
    return value


def require_fields(data: dict[str, Any], fields: list[str], *, context: str) -> None:
    missing = [field for field in fields if field not in data]
    if missing:
        raise ValueError(f"{context} missing required field(s): {', '.join(missing)}")

