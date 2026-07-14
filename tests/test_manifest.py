from confusion_data_processor.manifest import (
    calculate_union_overlap_ms,
    decide_label,
    iter_windows,
)
from confusion_data_processor.schema import ConfusionInterval


def test_iter_windows_uses_two_second_window_and_half_second_step():
    assert list(iter_windows(3_000)) == [
        (0, 2_000),
        (500, 2_500),
        (1_000, 3_000),
    ]


def test_overlap_ratio_accepts_confused_window():
    overlap_ms = calculate_union_overlap_ms(
        14_000,
        16_000,
        [ConfusionInterval("1", 14_200, 15_840, 1_640)],
    )
    label, status, reason = decide_label(overlap_ms, overlap_ms / 2_000)

    assert overlap_ms == 1_640
    assert label == 1
    assert status == "accepted"
    assert reason == "confused"


def test_zero_overlap_accepts_normal_window():
    overlap_ms = calculate_union_overlap_ms(
        20_000,
        22_000,
        [ConfusionInterval("1", 14_200, 15_840, 1_640)],
    )
    label, status, reason = decide_label(overlap_ms, overlap_ms / 2_000)

    assert overlap_ms == 0
    assert label == 0
    assert status == "accepted"
    assert reason == "normal"


def test_small_boundary_overlap_is_ignored():
    overlap_ms = calculate_union_overlap_ms(
        15_500,
        17_500,
        [ConfusionInterval("1", 14_200, 15_840, 1_640)],
    )
    label, status, reason = decide_label(overlap_ms, overlap_ms / 2_000)

    assert overlap_ms == 340
    assert label == -1
    assert status == "ignored"
    assert reason == "label_boundary"


def test_multiple_intervals_do_not_double_count_overlap():
    overlap_ms = calculate_union_overlap_ms(
        1_000,
        3_000,
        [
            ConfusionInterval("1", 1_000, 2_200, 1_200),
            ConfusionInterval("2", 2_000, 3_000, 1_000),
        ],
    )

    assert overlap_ms == 2_000
