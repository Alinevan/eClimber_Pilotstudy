#!/usr/bin/env python3
"""Describe automatic/manual climbing-window differences from saved CSVs.

This module intentionally uses only the Python standard library. It can be
run after manual_window_review has produced paired automatic/manual EMG
outcome tables:

    python -m emg_force.analyze_window_comparison \
        --source-summaries /path/to/output_manual_window_comparison/summaries \
        --output analysis_outputs/window_comparison

The analysis is descriptive. It does not decide whether a difference is
acceptable and does not apply a predefined cutoff.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


KEYS = ("participant", "direction", "bws_percent", "muscle", "side")
CONDITION_KEYS = ("participant", "direction", "bws_percent")
METRICS = (
    "mean_envelope_raw",
    "mean_envelope_normalized",
    "rms_raw",
    "rms_normalized",
    "iemg_raw",
    "iemg_normalized",
    "iemg_raw_per_s",
    "iemg_normalized_per_s",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def fmt(value: object, digits: int = 2) -> str:
    result = number(value)
    return "NA" if result is None else f"{result:.{digits}f}"


def percentage_change(automatic: float | None, manual: float | None) -> float | None:
    if automatic is None or manual is None or automatic == 0:
        return None
    return 100.0 * (manual - automatic) / abs(automatic)


def metric_value(row: dict[str, str], metric: str) -> float | None:
    if metric.endswith("_per_s"):
        base_metric = metric.removesuffix("_per_s")
        value = number(row.get(base_metric))
        duration = number(row.get("window_duration_s"))
        if value is None or duration is None or duration <= 0:
            return None
        return value / duration
    return number(row.get(metric))


def paired_rows(source: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    automatic_files = sorted(source.glob("emg_outcomes_automatic_windows_P*.csv"))
    if not automatic_files:
        raise SystemExit(f"No automatic outcome tables found in {source}")

    comparison_rows: list[dict[str, object]] = []
    reference_rows: list[dict[str, object]] = []
    seen_references: set[tuple[str, str, str, str]] = set()

    for automatic_path in automatic_files:
        tag = automatic_path.stem.rsplit("_", 1)[-1]
        manual_path = source / f"emg_outcomes_manual_windows_{tag}.csv"
        if not manual_path.exists():
            continue

        automatic = {
            tuple(row.get(key, "") for key in KEYS): row
            for row in read_csv(automatic_path)
        }
        manual = {
            tuple(row.get(key, "") for key in KEYS): row
            for row in read_csv(manual_path)
        }

        for key in sorted(set(automatic) & set(manual)):
            a, m = automatic[key], manual[key]
            duration_a = number(a.get("window_duration_s"))
            duration_m = number(m.get("window_duration_s"))
            duration_diff = (
                duration_m - duration_a
                if duration_a is not None and duration_m is not None
                else None
            )

            for metric in METRICS:
                automatic_value = metric_value(a, metric)
                manual_value = metric_value(m, metric)
                difference = (
                    manual_value - automatic_value
                    if automatic_value is not None and manual_value is not None
                    else None
                )
                comparison_rows.append({
                    **dict(zip(KEYS, key)),
                    "metric": metric,
                    "automatic": automatic_value,
                    "manual": manual_value,
                    "signed_difference_manual_minus_automatic": difference,
                    "absolute_difference": abs(difference) if difference is not None else None,
                    "percentage_change": percentage_change(automatic_value, manual_value),
                    "window_duration_s_automatic": duration_a,
                    "window_duration_s_manual": duration_m,
                    "window_duration_s_difference": duration_diff,
                    "window_duration_s_absolute_difference": abs(duration_diff)
                    if duration_diff is not None else None,
                    "window_duration_s_percentage_change": percentage_change(
                        duration_a, duration_m
                    ),
                    "unit": a.get("unit", ""),
                })

            reference_specs = (
                ("envelope_normalization_peak", "envelope_reference"),
                ("rms_normalization_reference", "rms_reference"),
            )
            for column, reference_type in reference_specs:
                reference_key = (key[0], key[3], key[4], reference_type)
                if reference_key in seen_references:
                    continue
                seen_references.add(reference_key)
                reference_a = number(a.get(column))
                reference_m = number(m.get(column))
                difference = (
                    reference_m - reference_a
                    if reference_a is not None and reference_m is not None
                    else None
                )
                reference_rows.append({
                    "participant": key[0],
                    "muscle": key[3],
                    "side": key[4],
                    "reference_type": reference_type,
                    "automatic": reference_a,
                    "manual": reference_m,
                    "signed_difference_manual_minus_automatic": difference,
                    "absolute_difference": abs(difference) if difference is not None else None,
                    "percentage_change": percentage_change(reference_a, reference_m),
                })

    return comparison_rows, reference_rows


def duration_rows(comparison_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in comparison_rows:
        key = tuple(str(row.get(column, "")) for column in CONDITION_KEYS)
        if key in rows:
            continue
        rows[key] = {
            **dict(zip(CONDITION_KEYS, key)),
            "automatic_duration_s": row.get("window_duration_s_automatic"),
            "manual_duration_s": row.get("window_duration_s_manual"),
            "signed_difference_manual_minus_automatic_s": row.get(
                "window_duration_s_difference"
            ),
            "absolute_difference_s": row.get("window_duration_s_absolute_difference"),
            "percentage_change": row.get("window_duration_s_percentage_change"),
        }
    return list(rows.values())


def summaries(comparison_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    group_keys = ("participant", "muscle", "side", "metric")
    grouped: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    for row in comparison_rows:
        key = tuple(str(row.get(column, "")) for column in group_keys)
        grouped[key].append(row)

    output = []
    for key, rows in sorted(grouped.items()):
        signed = [
            value for value in
            (number(row.get("signed_difference_manual_minus_automatic")) for row in rows)
            if value is not None
        ]
        absolute = [
            value for value in
            (number(row.get("absolute_difference")) for row in rows)
            if value is not None
        ]
        percent = [
            value for value in
            (number(row.get("percentage_change")) for row in rows)
            if value is not None
        ]
        participant, muscle, side, metric = key
        output.append({
            "participant": participant,
            "muscle": muscle,
            "side": side,
            "metric": metric,
            "n": len(signed),
            "mean_signed_difference": statistics.fmean(signed) if signed else None,
            "median_signed_difference": statistics.median(signed) if signed else None,
            "minimum_signed_difference": min(signed) if signed else None,
            "maximum_signed_difference": max(signed) if signed else None,
            "mean_absolute_difference": statistics.fmean(absolute) if absolute else None,
            "median_absolute_difference": statistics.median(absolute) if absolute else None,
            "mean_percentage_change": statistics.fmean(percent) if percent else None,
            "median_percentage_change": statistics.median(percent) if percent else None,
            "minimum_percentage_change": min(percent) if percent else None,
            "maximum_percentage_change": max(percent) if percent else None,
        })
    return output


def wide_comparison_rows(
    comparison_rows: list[dict[str, object]],
    reference_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], dict[str, object]] = {}
    for row in comparison_rows:
        key = tuple(str(row.get(column, "")) for column in KEYS)
        wide = grouped.setdefault(key, dict(zip(KEYS, key)))
        metric = str(row["metric"])
        wide[f"{metric}_automatic"] = row.get("automatic")
        wide[f"{metric}_manual"] = row.get("manual")
        wide[f"{metric}_signed_difference"] = row.get(
            "signed_difference_manual_minus_automatic"
        )
        wide[f"{metric}_absolute_difference"] = row.get("absolute_difference")
        wide[f"{metric}_percentage_change"] = row.get("percentage_change")
        wide["window_duration_s_automatic"] = row.get("window_duration_s_automatic")
        wide["window_duration_s_manual"] = row.get("window_duration_s_manual")
        wide["window_duration_s_signed_difference"] = row.get(
            "window_duration_s_difference"
        )
        wide["window_duration_s_absolute_difference"] = row.get(
            "window_duration_s_absolute_difference"
        )
        wide["window_duration_s_percentage_change"] = row.get(
            "window_duration_s_percentage_change"
        )
        wide["unit"] = row.get("unit", "")

    reference_lookup = {
        (str(row["participant"]), str(row["muscle"]), str(row["side"]), str(row["reference_type"])): row
        for row in reference_rows
    }
    for key, wide in grouped.items():
        participant, _direction, _bws, muscle, side = key
        for reference_type in ("envelope_reference", "rms_reference"):
            reference = reference_lookup.get((participant, muscle, side, reference_type))
            if reference is None:
                continue
            prefix = reference_type
            wide[f"{prefix}_automatic"] = reference.get("automatic")
            wide[f"{prefix}_manual"] = reference.get("manual")
            wide[f"{prefix}_signed_difference"] = reference.get(
                "signed_difference_manual_minus_automatic"
            )
            wide[f"{prefix}_absolute_difference"] = reference.get("absolute_difference")
            wide[f"{prefix}_percentage_change"] = reference.get("percentage_change")
    return [grouped[key] for key in sorted(grouped)]


def bilateral_comparison_rows(
    wide_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows = []
    for source_row in wide_rows:
        if str(source_row.get("side", "")).lower() != "bilateral":
            continue
        row = dict(source_row)
        reference_flags = []
        for reference_type in ("envelope_reference", "rms_reference"):
            percentage = number(row.get(f"{reference_type}_percentage_change"))
            absolute_percentage = abs(percentage) if percentage is not None else None
            row[f"{reference_type}_absolute_percentage_change"] = absolute_percentage
            flag = "FLAG" if absolute_percentage is not None and absolute_percentage > 5.0 else ""
            row[f"{reference_type}_over_5_percent"] = flag
            if flag:
                reference_flags.append(reference_type)
        row["normalization_reference_over_5_percent"] = (
            "FLAG" if reference_flags else ""
        )
        row["normalization_reference_status"] = (
            "CHECK RAW" if reference_flags else "OK"
        )
        for metric in ("iemg_raw_per_s", "iemg_normalized_per_s"):
            for suffix in (
                "automatic",
                "manual",
                "signed_difference",
                "absolute_difference",
                "percentage_change",
            ):
                row.pop(f"{metric}_{suffix}", None)
        rows.append(row)
    return rows


def bilateral_normalization_rows(
    bilateral_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    columns = [
        "participant",
        "direction",
        "bws_percent",
        "muscle",
        "envelope_reference_automatic",
        "envelope_reference_manual",
        "envelope_reference_signed_difference",
        "envelope_reference_absolute_difference",
        "envelope_reference_percentage_change",
        "envelope_reference_absolute_percentage_change",
        "envelope_reference_over_5_percent",
        "rms_reference_automatic",
        "rms_reference_manual",
        "rms_reference_signed_difference",
        "rms_reference_absolute_difference",
        "rms_reference_percentage_change",
        "rms_reference_absolute_percentage_change",
        "rms_reference_over_5_percent",
        "normalization_reference_over_5_percent",
        "normalization_reference_status",
    ]
    return [{column: row.get(column) for column in columns} for row in bilateral_rows]


REFERENCE_COLUMNS = [
    "participant",
    "muscle",
    "envelope_reference_automatic",
    "envelope_reference_manual",
    "envelope_reference_signed_difference",
    "envelope_reference_absolute_difference",
    "envelope_reference_percentage_change",
    "envelope_reference_absolute_percentage_change",
    "envelope_reference_over_5_percent",
    "rms_reference_automatic",
    "rms_reference_manual",
    "rms_reference_signed_difference",
    "rms_reference_absolute_difference",
    "rms_reference_percentage_change",
    "rms_reference_absolute_percentage_change",
    "rms_reference_over_5_percent",
    "normalization_reference_over_5_percent",
    "normalization_reference_status",
]

OUTCOME_COLUMNS = [
    "participant",
    "direction",
    "bws_percent",
    "muscle",
    "unit",
    "normalization_reference_status",
    "window_duration_s_automatic",
    "window_duration_s_manual",
    "window_duration_s_signed_difference",
    "window_duration_s_absolute_difference",
    "window_duration_s_percentage_change",
]

for _metric in (
    "mean_envelope_raw",
    "mean_envelope_normalized",
    "iemg_raw",
    "iemg_normalized",
    "rms_raw",
    "rms_normalized",
):
    for _suffix in (
        "automatic",
        "manual",
        "signed_difference",
        "absolute_difference",
        "percentage_change",
    ):
        OUTCOME_COLUMNS.append(f"{_metric}_{_suffix}")


def write_participant_tables(source: Path, output: Path) -> None:
    """Write separate reference and bilateral outcome tables per participant."""
    comparison_rows, reference_rows = paired_rows(source)
    wide_rows = wide_comparison_rows(comparison_rows, reference_rows)
    bilateral_rows = bilateral_comparison_rows(wide_rows)
    output.mkdir(parents=True, exist_ok=True)

    references_by_participant: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    outcomes_by_participant: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in bilateral_rows:
        participant = str(row.get("participant", ""))
        muscle = str(row.get("muscle", ""))
        references_by_participant[participant].setdefault(muscle, {
            column: row.get(column, "") for column in REFERENCE_COLUMNS
        })
        outcomes_by_participant[participant].append({
            column: row.get(column, "") for column in OUTCOME_COLUMNS
        })

    for participant in sorted(references_by_participant):
        reference_path = output / f"normalization_references_{participant}.csv"
        outcome_path = output / f"bilateral_outcomes_{participant}.csv"
        legacy_path = output / f"comparison_{participant}.csv"
        if legacy_path.exists():
            legacy_path.unlink()
        write_csv(
            reference_path,
            [
                references_by_participant[participant][muscle]
                for muscle in sorted(references_by_participant[participant])
            ],
        )
        write_csv(
            outcome_path,
            sorted(
                outcomes_by_participant[participant],
                key=lambda row: (
                    str(row.get("direction", "")),
                    int(str(row.get("bws_percent", "0")))
                    if str(row.get("bws_percent", "")).isdigit()
                    else str(row.get("bws_percent", "")),
                    str(row.get("muscle", "")),
                ),
            ),
        )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-summaries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_participant_tables(args.source_summaries, args.output)
    print(f"Saved bilateral comparison tables to {args.output}")


if __name__ == "__main__":
    main()
