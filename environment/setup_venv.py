"""Verify or initialize an isolated offline-capable Python virtual environment."""

from __future__ import annotations

import importlib.util
import sys

REQUIRED = ["numpy", "pytest", "ruff"]


def main() -> int:
    """Check that all required offline dependencies are importable."""
    missing = [pkg for pkg in REQUIRED if importlib.util.find_spec(pkg) is None]
    if missing:
        print(
            f"Missing packages: {missing}. Install via: "
            "pip install -r environment/requirements-lock.txt"
        )
        return 1
    import numpy

    print(f"ENV OK | Python {sys.version.split()[0]} | numpy {numpy.__version__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
