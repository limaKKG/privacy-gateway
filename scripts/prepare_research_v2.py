import argparse
import importlib
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    corpus = importlib.import_module("privacy_gateway.research.corpus_v2")
    parser = argparse.ArgumentParser(description="Prepare versioned extraction and candidate-policy inputs")
    parser.add_argument("command", choices=("prepare", "audit"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-data", type=Path)
    parser.add_argument("--core-v1", type=Path)
    parser.add_argument("--aux-intake-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--personas", type=int, default=10)
    parser.add_argument("--legacy-train-limit", type=int, default=2000)
    parser.add_argument("--intake-limit", type=int, default=100)
    args = parser.parse_args()
    if args.command == "audit":
        result = corpus.audit(args.output)
    else:
        result = corpus.prepare(args.output, args.legacy_data, args.core_v1, args.aux_intake_dir,
                                args.seed, args.personas, args.legacy_train_limit, args.intake_limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
