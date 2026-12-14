#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ggufusion.signature import compare_signature_lists


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_paths(
    reference_path: Path,
    candidate_path: Path,
    *,
    mean_abs_tolerance: float,
    value_abs_tolerance: float | None,
) -> dict[str, Any]:
    reference = _load(reference_path)
    candidate = _load(candidate_path)
    result = compare_signature_lists(
        reference.get("output_signature") or [],
        candidate.get("output_signature") or [],
        mean_abs_tolerance=mean_abs_tolerance,
        value_abs_tolerance=value_abs_tolerance,
    )
    result["reference_path"] = str(reference_path)
    result["candidate_path"] = str(candidate_path)
    result["reference_ok"] = reference.get("ok")
    result["candidate_ok"] = candidate.get("ok")
    if reference.get("ok") is not True:
        result["issues"].append("reference_artifact_not_ok")
        result["ok"] = False
    if candidate.get("ok") is not True:
        result["issues"].append("candidate_artifact_not_ok")
        result["ok"] = False
    if not reference.get("output_signature"):
        result["issues"].append("reference_missing_output_signature")
        result["ok"] = False
    if not candidate.get("output_signature"):
        result["issues"].append("candidate_missing_output_signature")
        result["ok"] = False
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare GGUFusion sampler output signatures.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--mean-abs-tolerance", type=float, default=1e-4)
    parser.add_argument("--value-abs-tolerance", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-match", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = compare_paths(
        args.reference,
        args.candidate,
        mean_abs_tolerance=args.mean_abs_tolerance,
        value_abs_tolerance=args.value_abs_tolerance,
    )
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    if args.require_match and not payload["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
