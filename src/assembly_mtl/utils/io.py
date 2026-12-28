"""Reading and writing JSON results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: str | Path, obj: Any, indent: int = 1) -> None:
    """Write ``obj`` as JSON with the repository convention (indent 1)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=indent)


def read_json(path: str | Path) -> Any:
    """Load a JSON file."""
    with open(path) as fh:
        return json.load(fh)
