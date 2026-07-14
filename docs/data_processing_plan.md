# Data Processing Plan

The raw collector stores full webcam recordings plus confusion intervals. The processing project should convert those sessions into stable 2-second training samples.

## Input

```text
face.webm
confusion_intervals.csv
confusion_intervals.json
metadata.json
```

## Output

```text
samples.csv
ignored_samples.csv
processing_report.csv
clips/
```

## Processing stages

1. Discover valid raw sessions.
2. Generate 2-second windows every 500 ms.
3. Assign labels from overlap with confusion intervals.
4. Decode each accepted window using video timestamps.
5. Detect and track one face.
6. Smooth the crop box.
7. Resize to 224 x 224.
8. Sample or pad to 32 RGB frames.
9. Save either cropped clips or tensor files.
10. Record failures in `processing_report.csv`.

## First label versions

```text
raw_interval_v1
latency_500ms_v1
```

Use `latency_500ms_v1` as the first training candidate, but keep raw labels for comparison.
