"""Anamnesis command-line interface (`anamnesis verify-claim <capsule.json>`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from anamnesis.billing.ncci import verify_claim_capsule


def _cmd_verify_claim(path_str: str) -> int:
    path = Path(path_str)
    if not path.exists():
        print(f"ERROR: Claim capsule file not found: {path}", file=sys.stderr)
        return 2
    try:
        capsule = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: Invalid JSON in claim capsule: {exc}", file=sys.stderr)
        return 2

    res = verify_claim_capsule(capsule)
    if res.valid:
        print(
            f"OK: Claim capsule verified | session={capsule.get('session_id')} "
            f"| version={capsule.get('claim_version')} "
            f"| sha256={res.computed_hash}"
        )
        return 0

    print(
        f"FAILED: {res.reason} | expected={res.expected_hash} | computed={res.computed_hash}",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anamnesis", description="Anamnesis operational CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    ver_p = sub.add_parser(
        "verify-claim",
        help="Verify cryptographic SHA-256 and deterministic unit math of a Claim Time-Capsule.",
    )
    ver_p.add_argument("capsule_json", help="Path to finalized claim capsule JSON file.")

    args = parser.parse_args(argv)
    if args.command == "verify-claim":
        return _cmd_verify_claim(str(args.capsule_json))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
