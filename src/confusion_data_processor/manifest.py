from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from .schema import (
    CONFUSED_OVERLAP_THRESHOLD,
    LATENCY_500_LABEL_VERSION,
    RAW_LABEL_VERSION,
    STEP_MS,
    WINDOW_MS,
    ConfusionInterval,
    SessionRecord,
    WindowSample,
)


VIDEO_NAMES = ("face.webm", "face.mp4", "face.mov", "face.avi")
INTERVAL_CSV_NAME = "confusion_intervals.csv"
METADATA_NAME = "metadata.json"

MANIFEST_FIELDS = [
    "clip_id",
    "video_path",
    "subject_id",
    "reading_id",
    "session_id",
    "start_ms",
    "end_ms",
    "label",
    "overlap_ms",
    "overlap_ratio",
    "label_version",
    "status",
    "reason",
    "label_quality",
]


def discover_sessions(input_root: Path) -> list[SessionRecord]:
    """Find directories containing a usable raw collection session."""

    sessions: list[SessionRecord] = []
    for metadata_path in input_root.rglob(METADATA_NAME):
        session_dir = metadata_path.parent
        intervals_path = session_dir / INTERVAL_CSV_NAME
        if not intervals_path.exists():
            continue

        video_path = _find_video(session_dir)
        if video_path is None:
            continue

        metadata = read_metadata(metadata_path)
        sessions.append(
            SessionRecord(
                session_dir=session_dir,
                video_path=video_path,
                session_id=str(metadata.get("session_id") or session_dir.name),
                subject_id=str(metadata.get("subject_id") or "unknown_subject"),
                reading_id=str(metadata.get("reading_id") or "unknown_reading"),
                duration_ms=int(metadata.get("duration_ms") or 0),
                metadata_path=metadata_path,
                intervals_path=intervals_path,
            )
        )
    return sorted(sessions, key=lambda item: item.session_id)


def read_metadata(metadata_path: Path) -> dict:
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def read_intervals(intervals_path: Path) -> list[ConfusionInterval]:
    intervals: list[ConfusionInterval] = []
    with intervals_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            start_ms = int(float(row["start_time_ms"]))
            end_ms = int(float(row["end_time_ms"]))
            intervals.append(
                ConfusionInterval(
                    event_id=str(row.get("event_id") or ""),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    duration_ms=int(float(row.get("duration_ms") or end_ms - start_ms)),
                    input_source=str(row.get("input_source") or ""),
                    end_reason=str(row.get("end_reason") or ""),
                )
            )
    return [item for item in intervals if item.end_ms > item.start_ms]


def build_manifest(
    input_root: Path,
    label_version: str,
    include_ignored: bool = False,
    window_ms: int = WINDOW_MS,
    step_ms: int = STEP_MS,
    confused_threshold: float = CONFUSED_OVERLAP_THRESHOLD,
) -> list[WindowSample]:
    samples: list[WindowSample] = []
    for session in discover_sessions(input_root):
        intervals = read_intervals(session.intervals_path)
        intervals = adjust_intervals(intervals, label_version)
        label_quality = summarize_label_quality(intervals)

        for start_ms, end_ms in iter_windows(session.duration_ms, window_ms, step_ms):
            overlap_ms = calculate_union_overlap_ms(start_ms, end_ms, intervals)
            overlap_ratio = overlap_ms / window_ms
            label, status, reason = decide_label(
                overlap_ms=overlap_ms,
                overlap_ratio=overlap_ratio,
                confused_threshold=confused_threshold,
            )
            if status == "ignored" and not include_ignored:
                continue

            clip_id = make_clip_id(session, start_ms, end_ms)
            samples.append(
                WindowSample(
                    clip_id=clip_id,
                    video_path=session.video_path,
                    subject_id=session.subject_id,
                    reading_id=session.reading_id,
                    session_id=session.session_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    label=label,
                    overlap_ms=overlap_ms,
                    overlap_ratio=round(overlap_ratio, 6),
                    label_version=label_version,
                    status=status,
                    reason=reason,
                    label_quality=label_quality,
                )
            )
    return samples


def write_manifest(samples: Iterable[WindowSample], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "clip_id": sample.clip_id,
                    "video_path": str(sample.video_path),
                    "subject_id": sample.subject_id,
                    "reading_id": sample.reading_id,
                    "session_id": sample.session_id,
                    "start_ms": sample.start_ms,
                    "end_ms": sample.end_ms,
                    "label": sample.label,
                    "overlap_ms": sample.overlap_ms,
                    "overlap_ratio": sample.overlap_ratio,
                    "label_version": sample.label_version,
                    "status": sample.status,
                    "reason": sample.reason,
                    "label_quality": sample.label_quality,
                }
            )


def adjust_intervals(
    intervals: list[ConfusionInterval],
    label_version: str,
) -> list[ConfusionInterval]:
    if label_version == RAW_LABEL_VERSION:
        shift_ms = 0
    elif label_version == LATENCY_500_LABEL_VERSION:
        shift_ms = 500
    else:
        raise ValueError(f"Unsupported label_version: {label_version}")

    return [
        ConfusionInterval(
            event_id=item.event_id,
            start_ms=max(0, item.start_ms - shift_ms),
            end_ms=item.end_ms,
            duration_ms=item.duration_ms + shift_ms,
            input_source=item.input_source,
            end_reason=item.end_reason,
        )
        for item in intervals
    ]


def iter_windows(
    duration_ms: int,
    window_ms: int = WINDOW_MS,
    step_ms: int = STEP_MS,
) -> Iterable[tuple[int, int]]:
    start_ms = 0
    while start_ms + window_ms <= duration_ms:
        yield start_ms, start_ms + window_ms
        start_ms += step_ms


def calculate_union_overlap_ms(
    start_ms: int,
    end_ms: int,
    intervals: list[ConfusionInterval],
) -> int:
    overlapping: list[tuple[int, int]] = []
    for interval in intervals:
        overlap_start = max(start_ms, interval.start_ms)
        overlap_end = min(end_ms, interval.end_ms)
        if overlap_end > overlap_start:
            overlapping.append((overlap_start, overlap_end))

    if not overlapping:
        return 0

    overlapping.sort()
    merged: list[list[int]] = [[overlapping[0][0], overlapping[0][1]]]
    for current_start, current_end in overlapping[1:]:
        last = merged[-1]
        if current_start <= last[1]:
            last[1] = max(last[1], current_end)
        else:
            merged.append([current_start, current_end])

    return sum(end - start for start, end in merged)


def decide_label(
    overlap_ms: int,
    overlap_ratio: float,
    confused_threshold: float = CONFUSED_OVERLAP_THRESHOLD,
) -> tuple[int, str, str]:
    if overlap_ratio >= confused_threshold:
        return 1, "accepted", "confused"
    if overlap_ms == 0:
        return 0, "accepted", "normal"
    return -1, "ignored", "label_boundary"


def summarize_label_quality(intervals: list[ConfusionInterval]) -> str:
    review_reasons = {"collection_stopped", "window_blurred", "pointer_cancelled"}
    if any(item.end_reason in review_reasons for item in intervals):
        return "review"
    if any(item.duration_ms < 200 for item in intervals):
        return "review"
    return "normal"


def make_clip_id(session: SessionRecord, start_ms: int, end_ms: int) -> str:
    safe_session = _safe_token(session.session_id)
    return f"{safe_session}_{start_ms:06d}_{end_ms:06d}"


def _find_video(session_dir: Path) -> Path | None:
    for name in VIDEO_NAMES:
        path = session_dir / name
        if path.exists():
            return path
    return None


def _safe_token(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value)
