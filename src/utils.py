from __future__ import annotations

import json
import ast
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def parse_json_list(value: Any) -> list[dict]:
    """Parse TMDB JSON columns stored as Python-literal strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    s = str(value).strip()
    if not s or s == "[]":
        return []
    try:
        obj = json.loads(s.replace("'", '"'))
    except json.JSONDecodeError:
        try:
            obj = ast.literal_eval(s)
        except (SyntaxError, ValueError):
            return []
    return obj if isinstance(obj, list) else []


def names_from_json(value: Any, key: str = "name", limit: int | None = None) -> list[str]:
    items = parse_json_list(value)
    names = [str(x.get(key, "")).strip() for x in items if isinstance(x, dict) and x.get(key)]
    if limit is not None:
        names = names[:limit]
    return names


def director_from_crew(crew_value: Any) -> str:
    for person in parse_json_list(crew_value):
        if isinstance(person, dict) and person.get("job") == "Director":
            name = str(person.get("name", "")).strip()
            if name:
                return name
    return ""