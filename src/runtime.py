from __future__ import annotations

import sys

MIN_PYTHON = (3, 11)
MAX_PYTHON_EXCLUSIVE = (3, 14)


def ensure_supported_python() -> None:
    current = sys.version_info[:3]
    if not (MIN_PYTHON <= current < MAX_PYTHON_EXCLUSIVE):
        raise RuntimeError(
            "Unsupported Python version "
            f"{current[0]}.{current[1]}.{current[2]}. "
            "WasteFusion supports Python >=3.11 and <3.14."
        )
