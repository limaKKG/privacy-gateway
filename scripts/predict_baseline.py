import importlib
import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    return importlib.import_module("privacy_gateway.research.baselines").main()


if __name__ == "__main__":
    raise SystemExit(main())
