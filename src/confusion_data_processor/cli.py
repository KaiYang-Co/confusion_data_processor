from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .manifest import build_manifest, discover_sessions, write_manifest
from .schema import LATENCY_500_LABEL_VERSION, RAW_LABEL_VERSION


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="confusion-data",
        description="Prepare raw confusion-face sessions for model training.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser("scan", help="Discover raw data sessions.")
    scan_parser.add_argument("--input", required=True, type=Path, help="Raw data root directory.")

    manifest_parser = subparsers.add_parser(
        "make-manifest",
        help="Generate a sliding-window label manifest without decoding videos.",
    )
    manifest_parser.add_argument("--input", required=True, type=Path, help="Raw data root directory.")
    manifest_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    manifest_parser.add_argument(
        "--label-version",
        default=LATENCY_500_LABEL_VERSION,
        choices=[RAW_LABEL_VERSION, LATENCY_500_LABEL_VERSION],
        help="Label timing strategy.",
    )
    manifest_parser.add_argument(
        "--include-ignored",
        action="store_true",
        help="Also write boundary windows with label=-1.",
    )

    preprocess_parser = subparsers.add_parser(
        "preprocess",
        help="Reserved for face crop and 32-frame tensor generation.",
    )
    preprocess_parser.add_argument("--manifest", required=True, type=Path)
    preprocess_parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()

    if args.command == "scan":
        sessions = discover_sessions(args.input)
        print(f"Found {len(sessions)} usable session(s).")
        for session in sessions:
            print(
                f"{session.session_id}\t{session.subject_id}\t"
                f"{session.reading_id}\t{session.duration_ms} ms\t{session.video_path}"
            )
        return

    if args.command == "make-manifest":
        samples = build_manifest(
            input_root=args.input,
            label_version=args.label_version,
            include_ignored=args.include_ignored,
        )
        write_manifest(samples, args.output)
        counts = Counter(sample.label for sample in samples)
        print(f"Wrote {len(samples)} row(s): {args.output}")
        print(f"label=0 Normal:   {counts.get(0, 0)}")
        print(f"label=1 Confused: {counts.get(1, 0)}")
        print(f"label=-1 Ignored: {counts.get(-1, 0)}")
        return

    if args.command == "preprocess":
        raise SystemExit(
            "Video preprocessing is intentionally not enabled in this scaffold yet. "
            "Next step: implement face detection/cropping and 32-frame sampling."
        )
