from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Iterable

import cv2
import numpy as np

from .manifest import MANIFEST_FIELDS, build_manifest
from .schema import (
    LATENCY_500_LABEL_VERSION,
    STEP_MS,
    WINDOW_MS,
    WindowSample,
)


TARGET_FRAMES = 32
TARGET_SIZE = 224
MIN_DECODED_FRAMES = 20
MIN_FACE_DETECTION_RATIO = 0.30
DETECTION_INTERVAL_MS = 500
OUTPUT_FPS = TARGET_FRAMES / (WINDOW_MS / 1000)

ACCEPTED_FIELDS = [
    "clip_path",
    "label",
    "subject_id",
    "reading_id",
    "session_id",
    "start_ms",
    "end_ms",
    "overlap_ms",
    "overlap_ratio",
    "label_version",
    "face_detection_ratio",
    "decoded_frames",
]

IGNORED_FIELDS = MANIFEST_FIELDS

REPORT_FIELDS = [
    "clip_id",
    "video_path",
    "clip_path",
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
    "decoded_frames",
    "face_detection_ratio",
]


def preprocess_dataset(
    input_root: Path,
    output_root: Path,
    label_version: str = LATENCY_500_LABEL_VERSION,
    max_sessions: int | None = None,
    max_samples: int | None = None,
    overwrite: bool = False,
) -> dict[str, int | float | str]:
    start_time = perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    clips_root = output_root / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    all_windows = build_manifest(
        input_root=input_root,
        label_version=label_version,
        include_ignored=True,
        window_ms=WINDOW_MS,
        step_ms=STEP_MS,
    )

    if max_sessions is not None:
        allowed_sessions = []
        for sample in all_windows:
            if sample.session_id not in allowed_sessions:
                allowed_sessions.append(sample.session_id)
            if len(allowed_sessions) >= max_sessions:
                break
        all_windows = [sample for sample in all_windows if sample.session_id in set(allowed_sessions)]

    accepted_candidates = [sample for sample in all_windows if sample.status == "accepted"]
    if max_samples is not None:
        accepted_ids = {sample.clip_id for sample in accepted_candidates[:max_samples]}
        all_windows = [
            sample
            for sample in all_windows
            if sample.status != "accepted" or sample.clip_id in accepted_ids
        ]

    accepted_rows: list[dict] = []
    ignored_rows: list[dict] = []
    report_rows: list[dict] = []

    samples_by_session: dict[str, list[WindowSample]] = defaultdict(list)
    for sample in all_windows:
        samples_by_session[sample.session_id].append(sample)

    for session_index, (session_id, samples) in enumerate(samples_by_session.items(), start=1):
        samples = sorted(samples, key=lambda item: item.start_ms)
        print(
            f"[{session_index}/{len(samples_by_session)}] {session_id}: "
            f"{sum(item.status == 'accepted' for item in samples)} accepted candidate(s)"
        )

        video_path = samples[0].video_path
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            for sample in samples:
                report_rows.append(
                    make_report_row(
                        sample=sample,
                        status="rejected",
                        reason="video_open_failed",
                    )
                )
            continue

        accepted_results = process_accepted_samples_streaming(
            cap=cap,
            samples=[sample for sample in samples if sample.status == "accepted"],
            output_root=output_root,
            overwrite=overwrite,
        )

        for sample in samples:
            if sample.status == "ignored":
                ignored_rows.append(sample_to_manifest_row(sample))
                report_rows.append(make_report_row(sample=sample))
                continue

            result = accepted_results[sample.clip_id]
            clip_rel_path = make_clip_rel_path(sample)
            if result.status == "accepted":
                accepted_rows.append(
                    make_accepted_row(
                        sample=sample,
                        clip_rel_path=clip_rel_path,
                        decoded_frames=result.decoded_frames,
                        face_detection_ratio=result.face_detection_ratio,
                    )
                )
                report_rows.append(
                    make_report_row(
                        sample=sample,
                        clip_rel_path=clip_rel_path,
                        decoded_frames=result.decoded_frames,
                        face_detection_ratio=result.face_detection_ratio,
                    )
                )
            else:
                report_rows.append(
                    make_report_row(
                        sample=sample,
                        status="rejected",
                        reason=result.reason,
                        decoded_frames=result.decoded_frames,
                        face_detection_ratio=result.face_detection_ratio,
                    )
                )
        cap.release()

    write_csv(output_root / "samples.csv", ACCEPTED_FIELDS, accepted_rows)
    write_csv(output_root / "ignored_samples.csv", IGNORED_FIELDS, ignored_rows)
    write_csv(output_root / "processing_report.csv", REPORT_FIELDS, report_rows)

    label_counts = Counter(row["label"] for row in accepted_rows)
    status_counts = Counter(row["status"] for row in report_rows)
    reason_counts = Counter(row["reason"] for row in report_rows)

    summary: dict[str, int | float | str] = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "label_version": label_version,
        "total_windows": len(all_windows),
        "accepted_clips": len(accepted_rows),
        "normal_clips": label_counts.get(0, 0),
        "confused_clips": label_counts.get(1, 0),
        "ignored_windows": len(ignored_rows),
        "rejected_windows": status_counts.get("rejected", 0),
        "elapsed_seconds": round(perf_counter() - start_time, 2),
    }

    summary_path = output_root / "dataset_summary.json"
    summary_payload = {
        **summary,
        "status_counts": dict(status_counts),
        "reason_counts": dict(reason_counts),
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


class WindowProcessingResult:
    def __init__(
        self,
        status: str,
        reason: str,
        decoded_frames: int = 0,
        face_detection_ratio: float = 0.0,
    ) -> None:
        self.status = status
        self.reason = reason
        self.decoded_frames = decoded_frames
        self.face_detection_ratio = face_detection_ratio


def process_accepted_samples_streaming(
    cap: cv2.VideoCapture,
    samples: list[WindowSample],
    output_root: Path,
    overwrite: bool,
) -> dict[str, WindowProcessingResult]:
    """Decode a session once and process accepted samples from a rolling frame buffer.

    WebM/VP9 random seeking can be unreliable in OpenCV, so this function avoids
    repeatedly setting CAP_PROP_POS_FRAMES. It reads frames in chronological order
    and keeps only the frames needed for the current 2-second window.
    """

    results: dict[str, WindowProcessingResult] = {}
    samples = sorted(samples, key=lambda item: item.start_ms)
    fps = get_video_fps(cap)
    frame_buffer: list[tuple[float, np.ndarray, tuple[int, int, int, int] | None, bool]] = []
    last_msec = -1.0
    next_detection_msec = 0.0
    eof = False

    for sample_index, sample in enumerate(samples, start=1):
        clip_rel_path = make_clip_rel_path(sample)
        clip_abs_path = output_root / clip_rel_path

        if clip_abs_path.exists() and not overwrite:
            results[sample.clip_id] = WindowProcessingResult(
                status="accepted",
                reason="already_exists",
                decoded_frames=TARGET_FRAMES,
                face_detection_ratio=1.0,
            )
            continue

        while not eof and last_msec < sample.end_ms:
            ok, frame = cap.read()
            if not ok or frame is None:
                eof = True
                break
            frame_no = float(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0) - 1.0
            raw_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0)
            if raw_msec <= last_msec and frame_no > 0:
                raw_msec = frame_no / fps * 1000.0
            last_msec = raw_msec
            face_box = None
            detection_attempted = False
            if raw_msec + 1 >= next_detection_msec:
                face_box = detect_face_box(frame)
                detection_attempted = True
                while next_detection_msec <= raw_msec:
                    next_detection_msec += DETECTION_INTERVAL_MS
            frame_buffer.append((raw_msec, frame, face_box, detection_attempted))
            drop_old_frames(frame_buffer, sample.start_ms)

        if last_msec < sample.end_ms:
            results[sample.clip_id] = WindowProcessingResult(
                status="rejected",
                reason="video_ended_before_window",
                decoded_frames=len(frame_buffer),
            )
        else:
            frames, unique_frame_count = select_window_frames(
                frame_buffer,
                sample.start_ms,
                sample.end_ms,
            )
            boxes, expected_box_count = collect_window_boxes(
                frame_buffer,
                sample.start_ms,
                sample.end_ms,
            )
            results[sample.clip_id] = process_window_frames(
                frames=frames,
                decoded_frame_count=unique_frame_count,
                boxes=boxes,
                expected_box_count=expected_box_count,
                output_path=clip_abs_path,
            )

        if sample_index % 100 == 0:
            print(f"  processed {sample_index}/{len(samples)} accepted candidate(s)")

        next_start = samples[sample_index].start_ms if sample_index < len(samples) else sample.start_ms
        drop_old_frames(frame_buffer, next_start)

    return results


def process_window_frames(
    frames: list[np.ndarray],
    decoded_frame_count: int,
    boxes: list[tuple[int, int, int, int]],
    expected_box_count: int,
    output_path: Path,
) -> WindowProcessingResult:
    if decoded_frame_count < MIN_DECODED_FRAMES:
        return WindowProcessingResult(
            status="rejected",
            reason="too_few_decoded_frames",
            decoded_frames=decoded_frame_count,
        )

    frames = pad_or_trim_frames(frames, TARGET_FRAMES)
    face_detection_ratio = len(boxes) / max(expected_box_count, 1)

    if face_detection_ratio < MIN_FACE_DETECTION_RATIO:
        return WindowProcessingResult(
            status="rejected",
            reason="face_missing",
            decoded_frames=decoded_frame_count,
            face_detection_ratio=round(face_detection_ratio, 6),
        )

    crop_box = stable_crop_box(boxes, frames[0].shape)
    cropped_frames = [crop_resize(frame, crop_box) for frame in frames]

    if not write_clip(output_path, cropped_frames):
        return WindowProcessingResult(
            status="rejected",
            reason="video_write_failed",
            decoded_frames=decoded_frame_count,
            face_detection_ratio=round(face_detection_ratio, 6),
        )

    return WindowProcessingResult(
        status="accepted",
        reason="processed",
        decoded_frames=decoded_frame_count,
        face_detection_ratio=round(face_detection_ratio, 6),
    )


def select_window_frames(
    frame_buffer: list[tuple[float, np.ndarray, tuple[int, int, int, int] | None, bool]],
    start_ms: int,
    end_ms: int,
) -> tuple[list[np.ndarray], int]:
    target_times = np.linspace(start_ms, end_ms, TARGET_FRAMES, endpoint=False)
    frames: list[np.ndarray] = []
    selected_indices: set[int] = set()
    if not frame_buffer:
        return frames, 0
    times = np.array([item[0] for item in frame_buffer], dtype=np.float32)
    for target_ms in target_times:
        nearest_index = int(np.argmin(np.abs(times - target_ms)))
        if abs(float(times[nearest_index]) - float(target_ms)) <= 250:
            frames.append(frame_buffer[nearest_index][1])
            selected_indices.add(nearest_index)
    return frames, len(selected_indices)


def collect_window_boxes(
    frame_buffer: list[tuple[float, np.ndarray, tuple[int, int, int, int] | None, bool]],
    start_ms: int,
    end_ms: int,
) -> tuple[list[tuple[int, int, int, int]], int]:
    expected = 0
    boxes: list[tuple[int, int, int, int]] = []
    for msec, _, box, detection_attempted in frame_buffer:
        if start_ms - 1 <= msec <= end_ms + 1 and detection_attempted:
            expected += 1
            if box is not None:
                boxes.append(box)
    if expected == 0:
        expected = max(1, int(math.ceil((end_ms - start_ms) / DETECTION_INTERVAL_MS)))
    return boxes, expected


def drop_old_frames(
    frame_buffer: list[tuple[float, np.ndarray, tuple[int, int, int, int] | None, bool]],
    next_start_ms: int,
) -> None:
    keep_after = next_start_ms - 350
    while frame_buffer and frame_buffer[0][0] < keep_after:
        frame_buffer.pop(0)


def pad_or_trim_frames(frames: list[np.ndarray], target_count: int) -> list[np.ndarray]:
    if len(frames) == target_count:
        return frames
    if len(frames) > target_count:
        indices = np.linspace(0, len(frames) - 1, target_count).round().astype(int)
        return [frames[index] for index in indices]
    padded = list(frames)
    while len(padded) < target_count:
        padded.append(padded[-1].copy())
    return padded


def detect_face_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    cascades = get_face_cascades()
    height, width = frame.shape[:2]
    scale = min(1.0, 480.0 / max(width, 1))
    if scale < 1.0:
        small = cv2.resize(frame, (int(width * scale), int(height * scale)))
    else:
        small = frame

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = []
    for cascade in cascades:
        detected = cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(32, 32),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        faces.extend(detected)
    if len(faces) == 0:
        return None

    small_h, small_w = small.shape[:2]
    center_x = small_w / 2
    center_y = small_h / 2

    def score(face: Iterable[int]) -> float:
        x, y, w, h = face
        area = w * h
        face_cx = x + w / 2
        face_cy = y + h / 2
        dist = math.hypot((face_cx - center_x) / small_w, (face_cy - center_y) / small_h)
        return area - area * dist * 0.35

    x, y, w, h = max(faces, key=score)
    inv_scale = 1.0 / scale
    return (
        int(round(x * inv_scale)),
        int(round(y * inv_scale)),
        int(round(w * inv_scale)),
        int(round(h * inv_scale)),
    )


def stable_crop_box(
    boxes: list[tuple[int, int, int, int]],
    frame_shape: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    xs = np.array([box[0] for box in boxes], dtype=np.float32)
    ys = np.array([box[1] for box in boxes], dtype=np.float32)
    ws = np.array([box[2] for box in boxes], dtype=np.float32)
    hs = np.array([box[3] for box in boxes], dtype=np.float32)

    x = float(np.median(xs))
    y = float(np.median(ys))
    w = float(np.median(ws))
    h = float(np.median(hs))

    cx = x + w / 2
    cy = y + h / 2
    side = max(w, h) * 1.75
    cy -= side * 0.05

    x1 = int(round(cx - side / 2))
    y1 = int(round(cy - side / 2))
    x2 = int(round(cx + side / 2))
    y2 = int(round(cy + side / 2))

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    if x2 <= x1 or y2 <= y1:
        return 0, 0, width, height
    return x1, y1, x2, y2


def crop_resize(frame: np.ndarray, crop_box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = crop_box
    crop = frame[y1:y2, x1:x2]
    return cv2.resize(crop, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)


def write_clip(output_path: Path, frames: list[np.ndarray]) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        OUTPUT_FPS,
        (TARGET_SIZE, TARGET_SIZE),
    )
    if not writer.isOpened():
        return False
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return output_path.exists() and output_path.stat().st_size > 0


def get_video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if fps <= 0 or math.isnan(fps):
        return 15.0
    return fps


def get_face_cascades() -> list[cv2.CascadeClassifier]:
    if not hasattr(get_face_cascades, "_cascades"):
        cascade_names = [
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_frontalface_alt.xml",
            "haarcascade_frontalface_default.xml",
        ]
        cascades = []
        for cascade_name in cascade_names:
            cascade_path = Path(cv2.data.haarcascades) / cascade_name
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if cascade.empty():
                raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
            cascades.append(cascade)
        setattr(get_face_cascades, "_cascades", cascades)
    return getattr(get_face_cascades, "_cascades")


def make_clip_rel_path(sample: WindowSample) -> Path:
    return (
        Path("clips")
        / sanitize_path_token(sample.subject_id)
        / sanitize_path_token(sample.session_id)
        / f"{sample.clip_id}.mp4"
    )


def make_accepted_row(
    sample: WindowSample,
    clip_rel_path: Path,
    decoded_frames: int,
    face_detection_ratio: float,
) -> dict:
    return {
        "clip_path": str(clip_rel_path).replace("\\", "/"),
        "label": sample.label,
        "subject_id": sample.subject_id,
        "reading_id": sample.reading_id,
        "session_id": sample.session_id,
        "start_ms": sample.start_ms,
        "end_ms": sample.end_ms,
        "overlap_ms": sample.overlap_ms,
        "overlap_ratio": sample.overlap_ratio,
        "label_version": sample.label_version,
        "face_detection_ratio": face_detection_ratio,
        "decoded_frames": decoded_frames,
    }


def make_report_row(
    sample: WindowSample,
    clip_rel_path: Path | None = None,
    status: str | None = None,
    reason: str | None = None,
    decoded_frames: int = 0,
    face_detection_ratio: float = 0.0,
) -> dict:
    return {
        "clip_id": sample.clip_id,
        "video_path": str(sample.video_path),
        "clip_path": "" if clip_rel_path is None else str(clip_rel_path).replace("\\", "/"),
        "subject_id": sample.subject_id,
        "reading_id": sample.reading_id,
        "session_id": sample.session_id,
        "start_ms": sample.start_ms,
        "end_ms": sample.end_ms,
        "label": sample.label,
        "overlap_ms": sample.overlap_ms,
        "overlap_ratio": sample.overlap_ratio,
        "label_version": sample.label_version,
        "status": sample.status if status is None else status,
        "reason": sample.reason if reason is None else reason,
        "label_quality": sample.label_quality,
        "decoded_frames": decoded_frames,
        "face_detection_ratio": face_detection_ratio,
    }


def sample_to_manifest_row(sample: WindowSample) -> dict:
    row = asdict(sample)
    row["video_path"] = str(row["video_path"])
    return row


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sanitize_path_token(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in value)
    return safe or "unknown"
