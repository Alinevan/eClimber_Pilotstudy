#!/usr/bin/env python3
"""Create an Excel workbook for bilateral automatic/manual comparisons.

The input folder must contain bilateral_outcomes_P##.csv and
normalization_references_P##.csv files. The workbook contains separate sheets
for window length, normalized envelope, normalized iEMG, raw RMS, their
summary statistics, and normalization references.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_TYPES_NS = "http://schemas.openxmlformats.org/package/2006/content-types"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def numeric(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percentage_difference(automatic: float | None, manual: float | None) -> float | None:
    if automatic is None or manual is None or automatic == 0:
        return None
    return 100.0 * (manual - automatic) / abs(automatic)


def include_in_summary_and_plots(row: dict[str, object]) -> bool:
    """Return whether a row remains in pooled summaries and visualizations."""
    participant = str(row.get("participant", ""))
    direction = str(row.get("direction", "")).lower()
    bws = str(row.get("bws_percent", ""))
    if participant == "P05":
        return False
    if participant == "P04" and (
        (direction == "horizontal" and bws == "50")
        or (direction == "vertical" and bws == "25")
    ):
        return False
    return not (
        participant == "P03"
        and (
            (direction == "horizontal" and bws == "75")
            or (direction == "vertical" and bws == "25")
        )
    )


def _sort_condition(row: dict[str, object]) -> tuple[object, ...]:
    bws = str(row.get("bws_percent", ""))
    direction = str(row.get("direction", ""))
    direction_order = {"horizontal": 0, "vertical": 1}
    return (
        direction_order.get(direction.lower(), 99),
        int(bws) if bws.isdigit() else 999,
        str(row.get("participant", "")),
        str(row.get("muscle", "")),
    )


def load_rows(source: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    outcomes: list[dict[str, object]] = []
    references: list[dict[str, object]] = []

    for path in sorted(source.glob("bilateral_outcomes_P*.csv")):
        outcomes.extend(
            {
                key: (numeric(value) if key not in {
                    "participant", "direction", "bws_percent", "muscle",
                    "unit", "normalization_reference_status",
                } else value)
                for key, value in row.items()
            }
            for row in read_csv(path)
        )

    seen_references: set[tuple[str, str]] = set()
    for path in sorted(source.glob("normalization_references_P*.csv")):
        for raw in read_csv(path):
            key = (raw.get("participant", ""), raw.get("muscle", ""))
            if key in seen_references:
                continue
            seen_references.add(key)
            references.append({
                column: (
                    numeric(value)
                    if column not in {"participant", "muscle", "envelope_reference_over_5_percent",
                                      "rms_reference_over_5_percent",
                                      "normalization_reference_over_5_percent",
                                      "normalization_reference_status"}
                    else value
                )
                for column, value in raw.items()
            })

    if not outcomes:
        raise SystemExit(f"No bilateral outcome files found in {source}")
    return outcomes, references


def window_rows(outcomes: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in outcomes:
        key = (
            str(row["participant"]),
            str(row["direction"]),
            str(row["bws_percent"]),
        )
        grouped.setdefault(key, {
            "direction": row["direction"],
            "bws_percent": row["bws_percent"],
            "participant": row["participant"],
            "percentage_difference_manual_minus_automatic": row.get(
                "window_duration_s_percentage_change"
            ),
        })
    return sorted(grouped.values(), key=_sort_condition)


def measure_rows(
    outcomes: list[dict[str, object]],
    metric: str,
    label: str,
) -> list[dict[str, object]]:
    rows = []
    for row in outcomes:
        rows.append({
            "participant": row["participant"],
            "direction": row["direction"],
            "bws_percent": row["bws_percent"],
            "muscle": row["muscle"],
            "measure": label,
            "automatic": row.get(f"{metric}_automatic"),
            "manual": row.get(f"{metric}_manual"),
            "signed_difference_manual_minus_automatic": row.get(
                f"{metric}_signed_difference"
            ),
            "absolute_difference": row.get(f"{metric}_absolute_difference"),
            "percentage_difference_manual_minus_automatic": row.get(
                f"{metric}_percentage_change"
            ),
            "normalization_reference_status": row.get(
                "normalization_reference_status", ""
            ),
        })
    return sorted(rows, key=_sort_condition)


def emg_percentage_rows(
    outcomes: list[dict[str, object]],
    metric: str,
) -> list[dict[str, object]]:
    rows = []
    for row in outcomes:
        rows.append({
            "direction": row["direction"],
            "bws_percent": row["bws_percent"],
            "muscle": row["muscle"],
            "participant": row["participant"],
            "percentage_difference_manual_minus_automatic": row.get(
                f"{metric}_percentage_change"
            ),
        })
    return sorted(rows, key=_sort_emg_condition)


def _sort_emg_condition(row: dict[str, object]) -> tuple[object, ...]:
    bws = str(row.get("bws_percent", ""))
    direction = str(row.get("direction", ""))
    direction_order = {"horizontal": 0, "vertical": 1}
    return (
        direction_order.get(direction.lower(), 99),
        int(bws) if bws.isdigit() else 999,
        str(row.get("muscle", "")),
        str(row.get("participant", "")),
    )


def summary_rows(
    rows: list[dict[str, object]],
    group_columns: tuple[str, ...],
) -> list[dict[str, object]]:
    series = (
        ("automatic", "automatic"),
        ("manual", "manual"),
        ("signed_difference_manual_minus_automatic", "signed_difference"),
        ("absolute_difference", "absolute_difference"),
        ("percentage_difference_manual_minus_automatic", "percentage_difference"),
    )
    grouped: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(column, "")) for column in group_columns)].append(row)

    result = []
    for key, group in sorted(grouped.items(), key=lambda item: _sort_group_key(
        item[0], group_columns
    )):
        summary: dict[str, object] = dict(zip(group_columns, key))
        summary["n"] = len(group)
        for source, label in series:
            values = [
                value for value in (numeric(row.get(source)) for row in group)
                if value is not None
            ]
            summary[f"{label}_mean"] = statistics.fmean(values) if values else None
            summary[f"{label}_median"] = statistics.median(values) if values else None
            summary[f"{label}_minimum"] = min(values) if values else None
            summary[f"{label}_maximum"] = max(values) if values else None
        result.append(summary)
    return result


def percentage_summary_rows(
    rows: list[dict[str, object]],
    group_columns: tuple[str, ...],
    include_outside_5_count: bool = False,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in rows:
        value = numeric(row.get("percentage_difference_manual_minus_automatic"))
        if value is not None:
            grouped[
                tuple(str(row.get(column, "")) for column in group_columns)
            ].append(value)

    result = []
    for key, values in sorted(grouped.items(), key=lambda item: _sort_group_key(
        item[0], group_columns
    )):
        summary: dict[str, object] = dict(zip(group_columns, key))
        summary.update({
            "n": len(values),
            "percentage_difference_mean": statistics.fmean(values),
            "percentage_difference_median": statistics.median(values),
            "percentage_difference_minimum": min(values),
            "percentage_difference_maximum": max(values),
        })
        if include_outside_5_count:
            outside_count = sum(
                abs(value) > 5.0 for value in values
            )
            summary["n_outside_minus5_to_plus5_percent"] = outside_count
            summary["outside_minus5_to_plus5_percent_of_total"] = (
                100.0 * outside_count / len(values) if values else None
            )
        result.append(summary)
    return result


def _sort_group_key(
    key: tuple[str, ...],
    group_columns: tuple[str, ...],
) -> tuple[object, ...]:
    direction_order = {"horizontal": 0, "vertical": 1}
    result: list[object] = []
    for column, value in zip(group_columns, key):
        if column == "direction":
            result.append(direction_order.get(value.lower(), 99))
        elif column == "bws_percent":
            result.append(int(value) if value.isdigit() else 999)
        else:
            result.append(value)
    return tuple(result)


def _tag(namespace: str, name: str) -> str:
    return f"{{{namespace}}}{name}"


def _column_letter(number: int) -> str:
    result = ""
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _xlsx_cell(value: object) -> tuple[str, str] | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return "inlineStr", "TRUE" if value else "FALSE"
    value_number = numeric(value)
    if value_number is not None and not isinstance(value, str):
        return "number", format(value_number, ".15g")
    return "inlineStr", str(value)


def _sheet_xml(rows: list[list[object]]) -> bytes:
    root = ET.Element(_tag(MAIN_NS, "worksheet"))
    if rows and rows[0]:
        sheet_views = ET.SubElement(root, _tag(MAIN_NS, "sheetViews"))
        sheet_view = ET.SubElement(
            sheet_views, _tag(MAIN_NS, "sheetView"), {"workbookViewId": "0"}
        )
        ET.SubElement(
            sheet_view, _tag(MAIN_NS, "pane"),
            {"ySplit": "1", "topLeftCell": "A2", "activePane": "bottomLeft",
             "state": "frozen"},
        )
    if rows:
        max_columns = max(len(row) for row in rows)
        columns = ET.SubElement(root, _tag(MAIN_NS, "cols"))
        for column in range(1, max_columns + 1):
            widths = [
                len(str(row[column - 1]))
                for row in rows[1:]
                if column <= len(row) and row[column - 1] not in (None, "")
            ]
            width = min(34, max(12, max(widths, default=12) + 2))
            ET.SubElement(
                columns,
                _tag(MAIN_NS, "col"),
                {"min": str(column), "max": str(column),
                 "width": str(width), "customWidth": "1"},
            )
    sheet_data = ET.SubElement(root, _tag(MAIN_NS, "sheetData"))
    for row_number, values in enumerate(rows, start=1):
        row_element = ET.SubElement(
            sheet_data, _tag(MAIN_NS, "row"), {"r": str(row_number)}
        )
        for column_number, value in enumerate(values, start=1):
            encoded = _xlsx_cell(value)
            if encoded is None:
                continue
            cell_type, text_value = encoded
            attributes = {"r": f"{_column_letter(column_number)}{row_number}"}
            if row_number == 1:
                attributes["s"] = "1"
            cell = ET.SubElement(root_element := row_element, _tag(MAIN_NS, "c"), attributes)
            if cell_type == "inlineStr":
                attributes["t"] = "inlineStr"
                cell.set("t", "inlineStr")
                inline = ET.SubElement(cell, _tag(MAIN_NS, "is"))
                text_element = ET.SubElement(inline, _tag(MAIN_NS, "t"))
                text_element.text = text_value
            else:
                value_element = ET.SubElement(cell, _tag(MAIN_NS, "v"))
                value_element.text = text_value
    if rows and rows[0]:
        ET.SubElement(root, _tag(MAIN_NS, "autoFilter"), {
            "ref": f"A1:{_column_letter(len(rows[0]))}{len(rows)}"
        })
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _styles_xml() -> bytes:
    root = ET.Element(_tag(MAIN_NS, "styleSheet"))
    fonts = ET.SubElement(root, _tag(MAIN_NS, "fonts"), {"count": "2"})
    ET.SubElement(fonts, _tag(MAIN_NS, "font"))
    bold_font = ET.SubElement(fonts, _tag(MAIN_NS, "font"))
    ET.SubElement(bold_font, _tag(MAIN_NS, "b"))
    fills = ET.SubElement(root, _tag(MAIN_NS, "fills"), {"count": "2"})
    ET.SubElement(fills, _tag(MAIN_NS, "fill"))
    ET.SubElement(fills, _tag(MAIN_NS, "fill"))
    borders = ET.SubElement(root, _tag(MAIN_NS, "borders"), {"count": "1"})
    ET.SubElement(borders, _tag(MAIN_NS, "border"))
    cell_style_xfs = ET.SubElement(root, _tag(MAIN_NS, "cellStyleXfs"), {"count": "1"})
    ET.SubElement(cell_style_xfs, _tag(MAIN_NS, "xf"))
    cell_xfs = ET.SubElement(root, _tag(MAIN_NS, "cellXfs"), {"count": "2"})
    ET.SubElement(cell_xfs, _tag(MAIN_NS, "xf"), {"xfId": "0"})
    ET.SubElement(
        cell_xfs, _tag(MAIN_NS, "xf"),
        {"xfId": "0", "fontId": "1", "applyFont": "1"},
    )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def write_workbook(path: Path, sheets: list[tuple[str, list[dict[str, object]]]]) -> None:
    ET.register_namespace("", MAIN_NS)
    ET.register_namespace("r", REL_NS)
    workbook = ET.Element(_tag(MAIN_NS, "workbook"))
    workbook_sheets = ET.SubElement(workbook, _tag(MAIN_NS, "sheets"))
    workbook_rels = ET.Element(_tag(PACKAGE_REL_NS, "Relationships"))
    content_types = ET.Element(_tag(CONTENT_TYPES_NS, "Types"))

    ET.SubElement(
        content_types, _tag(CONTENT_TYPES_NS, "Default"),
        {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"},
    )
    ET.SubElement(
        content_types, _tag(CONTENT_TYPES_NS, "Default"),
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        content_types, _tag(CONTENT_TYPES_NS, "Override"),
        {"PartName": "/xl/workbook.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"},
    )
    ET.SubElement(
        content_types, _tag(CONTENT_TYPES_NS, "Override"),
        {"PartName": "/xl/styles.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"},
    )

    worksheet_files: list[tuple[str, bytes]] = []
    for index, (sheet_name, rows) in enumerate(sheets, start=1):
        relationship_id = f"rId{index}"
        ET.SubElement(
            workbook_sheets, _tag(MAIN_NS, "sheet"),
            {"name": sheet_name[:31], "sheetId": str(index),
             _tag(REL_NS, "id"): relationship_id},
        )
        ET.SubElement(
            workbook_rels, _tag(PACKAGE_REL_NS, "Relationship"),
            {"Id": relationship_id,
             "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
             "Target": f"worksheets/sheet{index}.xml"},
        )
        ET.SubElement(
            content_types, _tag(CONTENT_TYPES_NS, "Override"),
            {"PartName": f"/xl/worksheets/sheet{index}.xml",
             "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"},
        )
        columns = list(rows[0]) if rows else []
        matrix = [columns] + [[row.get(column, "") for column in columns] for row in rows]
        worksheet_files.append((f"xl/worksheets/sheet{index}.xml", _sheet_xml(matrix)))

    styles_id = f"rId{len(sheets) + 1}"
    ET.SubElement(
        workbook_rels, _tag(PACKAGE_REL_NS, "Relationship"),
        {"Id": styles_id,
         "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
         "Target": "styles.xml"},
    )
    package_rels = ET.Element(_tag(PACKAGE_REL_NS, "Relationships"))
    ET.SubElement(
        package_rels, _tag(PACKAGE_REL_NS, "Relationship"),
        {"Id": "rId1",
         "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
         "Target": "xl/workbook.xml"},
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            ET.tostring(content_types, encoding="utf-8", xml_declaration=True),
        )
        archive.writestr(
            "_rels/.rels",
            ET.tostring(package_rels, encoding="utf-8", xml_declaration=True),
        )
        archive.writestr(
            "xl/workbook.xml",
            ET.tostring(workbook, encoding="utf-8", xml_declaration=True),
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            ET.tostring(workbook_rels, encoding="utf-8", xml_declaration=True),
        )
        archive.writestr("xl/styles.xml", _styles_xml())
        for filename, contents in worksheet_files:
            archive.writestr(filename, contents)


def make_sheets(
    outcomes: list[dict[str, object]],
    references: list[dict[str, object]],
) -> list[tuple[str, list[dict[str, object]]]]:
    windows = window_rows(outcomes)
    envelope = measure_rows(
        outcomes,
        "mean_envelope_normalized",
        "normalized mean envelope",
    )
    iemg = measure_rows(
        outcomes,
        "iemg_normalized",
        "normalized iEMG",
    )
    rms = measure_rows(
        outcomes,
        "rms_raw",
        "raw RMS",
    )
    envelope_percentages = emg_percentage_rows(
        outcomes, "mean_envelope_normalized"
    )
    iemg_percentages = emg_percentage_rows(outcomes, "iemg_normalized")
    rms_percentages = emg_percentage_rows(outcomes, "rms_raw")
    summary_outcomes = [
        row for row in outcomes if include_in_summary_and_plots(row)
    ]
    summary_windows = window_rows(summary_outcomes)
    summary_envelope = measure_rows(
        summary_outcomes,
        "mean_envelope_normalized",
        "normalized mean envelope",
    )
    summary_iemg = measure_rows(
        summary_outcomes,
        "iemg_normalized",
        "normalized iEMG",
    )
    summary_rms = measure_rows(
        summary_outcomes,
        "rms_raw",
        "raw RMS",
    )
    return [
        ("Window_Length", windows),
        (
            "Window_Summary",
            percentage_summary_rows(summary_windows, ("direction",)),
        ),
        ("Normalized_Envelope", envelope_percentages),
        (
            "Envelope_Summary",
            percentage_summary_rows(
                summary_envelope,
                ("muscle",),
                include_outside_5_count=True,
            ),
        ),
        ("Normalized_iEMG", iemg_percentages),
        (
            "iEMG_Summary",
            percentage_summary_rows(
                summary_iemg,
                ("direction", "muscle"),
                include_outside_5_count=True,
            ),
        ),
        ("Raw_RMS", rms_percentages),
        (
            "RMS_Summary",
            percentage_summary_rows(
                summary_rms,
                ("muscle",),
                include_outside_5_count=True,
            ),
        ),
        ("Normalization_Refs", references),
    ]


def write_comparison_outputs(source: Path, output: Path) -> None:
    """Write the pooled workbook and all pooled comparison plots."""
    outcomes, references = load_rows(source)
    write_workbook(output, make_sheets(outcomes, references))
    print(f"Saved comparison workbook to {output}")
    from .window_length_plot import write_plot

    html_output = output.with_name(
        "window_length_percentage_difference_scatter.html"
    )
    write_plot(outcomes, html_output)
    from .percentage_difference_plots import write_plot as write_muscle_window_plot

    envelope_html_output = output.with_name(
        "normalized_envelope_percentage_difference_scatter.html"
    )
    write_muscle_window_plot(
        outcomes,
        envelope_html_output,
        include_window=False,
        title="Normalized mean-envelope percentage differences",
    )
    iemg_html_output = output.with_name(
        "normalized_iemg_percentage_difference_scatter.html"
    )
    write_muscle_window_plot(
        outcomes,
        iemg_html_output,
        metric="iemg_normalized_percentage_change",
        measure="Normalized iEMG percentage difference",
        include_window=False,
        title="Normalized iEMG percentage differences",
    )
    rms_html_output = output.with_name(
        "raw_rms_percentage_difference_scatter.html"
    )
    write_muscle_window_plot(
        outcomes,
        rms_html_output,
        metric="rms_raw_percentage_change",
        measure="Raw RMS percentage difference",
        include_window=False,
        title="Raw RMS percentage differences",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_comparison_outputs(args.source, args.output)


if __name__ == "__main__":
    main()
