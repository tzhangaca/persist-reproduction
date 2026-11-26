"""Manifest loading and configuration errors."""

from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """A frozen rule is invalid or a required decision is unresolved."""


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a YAML implementation manifest."""
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError("Manifest root must be a mapping")
    return value

