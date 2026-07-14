# Confusion Data Processor

This repository prepares raw confusion-face collection sessions for later Video Swin training.

It is intentionally separated from the data collector and from model training. The raw dataset should stay outside this repository.

Default raw data location:

```text
C:\Users\86133\Desktop\original data
```

Expected raw session files:

```text
face.webm or face.mp4
confusion_intervals.csv
confusion_intervals.json
metadata.json
```

The processor will eventually produce:

```text
processed_data/
  clips/
  samples.csv
  ignored_samples.csv
  processing_report.csv
```

## Current scope

This initial project scaffold includes:

- session discovery
- confusion interval parsing
- 2-second sliding-window label generation
- raw and latency-adjusted label versions
- a CLI entry point
- unit tests for window labeling

It does not automatically process the downloaded dataset unless you explicitly run a command.

## Labeling rule

Window length:

```text
2000 ms
```

Window step:

```text
500 ms
```

Label rule:

```text
overlap_ratio >= 0.50  -> label = 1, Confused
overlap_ratio == 0     -> label = 0, Normal
0 < overlap_ratio < .50 -> ignored boundary sample
```

Recommended first experiment:

```text
latency_500ms_v1
```

This shifts each confusion interval start time 500 ms earlier to compensate for human reaction delay.

## Setup

```powershell
cd C:\Users\86133\Desktop\mywork\confusion_data_processor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Optional development install:

```powershell
pip install -e ".[dev]"
```

## Commands

Preview discovered sessions:

```powershell
confusion-data scan --input "C:\Users\86133\Desktop\original data"
```

Generate a manifest only:

```powershell
confusion-data make-manifest --input "C:\Users\86133\Desktop\original data" --output "work\samples_latency_500ms_v1.csv" --label-version latency_500ms_v1
```

Generate raw-label manifest:

```powershell
confusion-data make-manifest --input "C:\Users\86133\Desktop\original data" --output "work\samples_raw_interval_v1.csv" --label-version raw_interval_v1
```

Generate face-cropped 224 x 224 clips:

```powershell
confusion-data preprocess --input "C:\Users\86133\Desktop\original data" --output "C:\Users\86133\Desktop\processed data" --label-version latency_500ms_v1
```

## Important data-splitting rule

Do not split train/validation/test randomly by clip.

Split by `subject_id`, otherwise neighboring windows from the same person and the same recording can leak into validation/test and inflate accuracy.

## Planned pipeline

```text
raw sessions
-> samples.csv / ignored_samples.csv
-> face-cropped 2-second clips
-> 32-frame RGB tensors [3, 32, 224, 224]
-> Video Swin training project
```
