from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlforge.data.loader import load_dataframe
from mlforge.data.profiling import profile_dataset, quality_report


def main() -> None:
    parser = argparse.ArgumentParser(description="MLForge helper commands")
    subparsers = parser.add_subparsers(dest="command", required=True)
    profile_parser = subparsers.add_parser("profile", help="Generate a JSON dataset profile")
    profile_parser.add_argument("--input", required=True)
    profile_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "profile":
        frame = load_dataframe(args.input)
        result = {"profile": profile_dataset(frame), "quality": quality_report(frame)}
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"Wrote profile to {output}")


if __name__ == "__main__":
    main()
