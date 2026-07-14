from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


WINDOW_MS = 2_000
STEP_MS = 500
CONFUSED_OVERLAP_THRESHOLD = 0.50

RAW_LABEL_VERSION = "raw_interval_v1"
LATENCY_500_LABEL_VERSION = "latency_500ms_v1"


@dataclass(frozen=True)
class ConfusionInterval:
    event_id: str
    start_ms: int
    end_ms: int
    duration_ms: int
    input_source: str = ""
    end_reason: str = ""


@dataclass(frozen=True)
class SessionRecord:
    session_dir: Path
    video_path: Path
    session_id: str
    subject_id: str
    reading_id: str
    duration_ms: int
    metadata_path: Path
    intervals_path: Path


@dataclass(frozen=True)
class WindowSample:
    clip_id: str
    video_path: Path
    subject_id: str
    reading_id: str
    session_id: str
    start_ms: int
    end_ms: int
    label: int
    overlap_ms: int
    overlap_ratio: float
    label_version: str
    status: str
    reason: str
    label_quality: str
