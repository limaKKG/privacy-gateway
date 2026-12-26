#!/usr/bin/env python3
"""Always execute source from this checkout, including shared-venv worktrees."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from privacy_gateway.research.training_runtime import main  # noqa: E402

if __name__ == "__main__":
    main()
