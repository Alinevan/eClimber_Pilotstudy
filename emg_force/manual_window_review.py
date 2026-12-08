#!/usr/bin/env python3
"""Optional comparison branch for manually selected climbing windows.

The automatic peak/valley detections and their force offset are kept fixed.
The EMG climbing window is selected manually; its start delay and duration are
transferred to the synchronized force/position signal. The automatic report is
never overwritten.

Run after the normal workflow has produced a complete automatic report:

    python -m emg_force.manual_window_review --participant 3
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, ctx, dcc, html

from common.paths import output_subdirectory

from . import config as cfg
from . import io as data_loading
from . import output_calculations as outcalc
from . import plotting
from . import synchronisation
from .cli import _load_saved_crops, _manual_report_is_reusable, ask_participant, get_data_folder
from .manual_synchronisation import (
    _condition_crop_bounds,
    _condition_label,
    _condition_values,
    _make_stage_figure,
    _parse_condition,
    _report_path,
    _save_report,
    _saved_sync_result,
)
from . import emg_processing


DEFAULT_REVIEW_OUTPUT_FOLDER = "output_manual_window_comparison"


def _review_report_path(output_dir, participant):
    return output_dir / f"manual_climbing_window_review_{cfg.PARTICIPANT_PREFIX}{participant:02d}.csv"


def _auto_result(report_path, condition):
    result = _saved_sync_result(report_path, condition)
    if result is None:
        return None, "No synchronized automatic result is available."
    if not result.get("emg_peaks_s") or not result.get("force_peaks_s"):
        return None, "Automatic EMG peaks and force/position valleys are required."
    return result, None


def _clamp(window, bounds):
    start, end = sorted((float(bounds[0]), float(bounds[1])))
    selected_start, selected_end = sorted((float(window[0]), float(window[1])))
    selected_start = min(max(selected_start, start), end)
    selected_end = min(max(selected_end, start), end)
    return [min(selected_start, selected_end), max(selected_start, selected_end)]


def _review_windows(data, condition, automatic, saved=None, already_synchronised=False):
    crop = _condition_crop_bounds(data, condition)
    offset = 0.0 if already_synchronised else float(automatic.get("offset_s", 0.0))
    direction, bws = _parse_condition(condition)
    last_peak = float(automatic["emg_peaks_s"][-1])
    emg_bounds = [max(crop["emg"][0], last_peak), crop["emg"][1]]
    # Manual-review default: anchor the shared window directly on the final
    # synchronized EMG peak / force-position dip. The automatic workflow keeps
    # its own one-second calculation delay unchanged.
    analysis_start = min(max(last_peak, emg_bounds[0]), emg_bounds[1])

    # The EMG slider is the single source of truth for the manual climbing
    # window. Its start is transferred as the same delay after the aligned
    # last peak to the force signal; its end is transferred unchanged too.
    emg_default_end = min(
        analysis_start + float(cfg.MANUAL_REVIEW_HORIZONTAL_WINDOW_S),
        emg_bounds[1],
    )
    if direction == "vertical":
        force_entry = data[direction]["force"][bws]
        force_bounds = [crop["force"][0], crop["force"][1]]
        position_channel = (
            automatic.get("position_channel")
            or automatic.get("force_channel")
        )
        if position_channel in force_entry["forces"]:
            raw_t = np.asarray(force_entry["t"], dtype=float)
            position = force_entry["forces"][position_channel].to_numpy(dtype=float)
            aligned_t = raw_t + offset
            valid = (
                np.isfinite(aligned_t) & np.isfinite(position)
                & (aligned_t >= analysis_start)
            )
            if valid.any():
                valid_indices = np.flatnonzero(valid)
                candidate_end = float(aligned_t[valid_indices[np.argmax(position[valid])]])
                if candidate_end > analysis_start:
                    emg_default_end = min(max(candidate_end, emg_bounds[0]), emg_bounds[1])

    default_emg = [analysis_start, emg_default_end]
    if saved:
        emg = [
            float(saved.get("manual_emg_window_start_s", default_emg[0])),
            float(saved.get("manual_emg_window_end_s", default_emg[1])),
        ]
    else:
        emg = default_emg
    return _clamp(emg, emg_bounds), crop, emg_bounds


def _manual_result(automatic, emg_window):
    emg_start, emg_end = sorted(map(float, emg_window))
    last_peak = float(automatic["emg_peaks_s"][-1])
    if emg_start < last_peak:
        return None, (
            f"The climbing-window start must be at or after the synchronized last "
            f"EMG peak at {last_peak:.3f} s."
        )
    if emg_end <= emg_start:
        return None, "The selected EMG climbing window must have a positive duration."
    result = dict(automatic)
    result.update({
        "sync_method": "manual_climbing_window_review",
        "manual_climbing_window": True,
        "manual_window_review": True,
        "peak_detection_used": True,
        "manual_window_note": "Climbing window was selected manually after peak/valley detection.",
        "manual_emg_window_start_s": emg_start,
        "manual_emg_window_end_s": emg_end,
        "manual_force_window_start_aligned_s": emg_start,
        "manual_force_window_end_aligned_s": emg_end,
        "manual_start_delay_after_last_peak_s": emg_start - last_peak,
        "analysis_start_s": emg_start,
        "analysis_end_s": emg_end,
        "analysis_window_method": "manual climbing window selected after automatic peak/valley synchronization",
        "synchronised": True,
    })
    return result, None


def _synchronization_note(automatic, saved=False):
    """Describe the fixed peak-based alignment shown in the review plots."""
    emg_peak = float(automatic["emg_peaks_s"][-1])
    force_dip = float(automatic["force_peaks_s"][-1])
    offset = float(automatic.get("offset_s", 0.0))
    aligned_force_dip = force_dip + offset
    prefix = "Saved manual window loaded. " if saved else ""
    return (
        prefix
        + "Automatic synchronization is fixed: the last EMG peak "
        f"({emg_peak:.3f} s) is aligned with the last force/position dip "
        f"({aligned_force_dip:.3f} s after shifting force by {offset:+.3f} s). "
        "The green crosses show the detected synchronization events; the green "
        "shading shows the shared manual climbing window."
    )


def create_review_app(data, auto_report_path, review_report_path):
    # Apply exactly the same synchronization transformation as the main
    # workflow before constructing any review plots or selecting windows.
    data = copy.deepcopy(data)
    synchronized_report = synchronisation.synchronize_from_report(
        data, auto_report_path
    )
    synchronized_status = synchronized_report["synchronised"].astype(str).str.lower()
    if synchronized_report.empty or not synchronized_status.isin({"true", "1", "yes"}).all():
        raise SystemExit("The automatic report could not be applied to all review conditions.")

    conditions = _condition_values(data)
    if not conditions:
        raise SystemExit("No cropped EMG/force conditions are available.")
    automatic = {}
    for condition in conditions:
        result, error = _auto_result(auto_report_path, condition)
        if error:
            raise SystemExit(f"{_condition_label(condition)}: {error}")
        automatic[condition] = result

    first = conditions[0]
    first_saved = _saved_sync_result(review_report_path, first)
    first_emg, first_crop, first_emg_bounds = _review_windows(
        data, first, automatic[first], first_saved, already_synchronised=True
    )
    first_preview, _first_error = _manual_result(automatic[first], first_emg)
    first_preview = first_preview or automatic[first]

    app = Dash(__name__)
    app.title = "Manual climbing-window comparison"
    app.layout = html.Div([
        html.H2("Optional branch — manually select climbing windows"),
        html.P(
            "Automatic peaks, valleys, and force alignment remain fixed. Select "
            "one climbing-window start and end in the EMG plot; the same window "
            "is transferred to the synchronized force/position plot. The "
            "automatic report is not overwritten."
        ),
        html.Div(id="review-progress", style={"fontWeight": "bold", "marginBottom": "4px"}),
        html.H3(id="review-condition"),
        html.Div(id="review-note", style={"marginBottom": "12px"}),
        html.H4("Manual climbing window — select it in the EMG"),
        dcc.Graph(
            id="review-emg-graph",
            figure=_make_stage_figure(
                data, first, "emg", crop_window=first_crop["emg"],
                sync_result=first_preview, already_synchronised=True,
                show_all_sync_events=True,
            ),
            config={"displaylogo": False, "scrollZoom": True},
        ),
        html.Label("Climbing-window start and end — applied to all synchronized signals"),
        dcc.RangeSlider(
            id="review-climbing-window", min=first_emg_bounds[0],
            max=max(first_emg_bounds[1], first_emg_bounds[0] + 1.0),
            value=first_emg, allowCross=False,
            tooltip={"placement": "bottom", "always_visible": True},
        ),
        html.P(
            "The synchronized force/position window follows this EMG selection "
            "exactly: the delay after the last detected peak and the selected "
            "window length are transferred to force.",
            style={"marginTop": "12px", "color": "#444"},
        ),
        html.H4("Synchronized force/position climbing window"),
        dcc.Graph(
            id="review-force-graph",
            figure=_make_stage_figure(
                data, first, "force", crop_window=first_crop["force"],
                force_channel=automatic[first].get("position_channel")
                or automatic[first].get("force_channel"),
                sync_result=first_preview, already_synchronised=True,
            ),
            config={"displaylogo": False, "scrollZoom": True},
        ),
        html.Div([
            html.Button("Previous condition", id="review-previous", n_clicks=0),
            html.Button(
                "Save manual climbing window and go to next",
                id="review-save-next", n_clicks=0,
                style={"backgroundColor": "#2e7d32", "color": "white"},
            ),
        ], style={"display": "flex", "gap": "10px", "margin": "16px 0"}),
        html.Div(id="review-status", style={"whiteSpace": "pre-wrap", "fontWeight": "bold"}),
        dcc.Store(id="review-index", data=0),
    ])

    @app.callback(
        Output("review-condition", "children"), Output("review-progress", "children"),
        Output("review-note", "children"), Output("review-climbing-window", "min"),
        Output("review-climbing-window", "max"), Output("review-climbing-window", "value"),
        Output("review-save-next", "children"),
        Output("review-previous", "disabled"), Input("review-index", "data"),
    )
    def render_review(index):
        index = min(max(int(index or 0), 0), len(conditions) - 1)
        condition = conditions[index]
        saved = _saved_sync_result(review_report_path, condition)
        emg, crop, emg_bounds = _review_windows(
            data, condition, automatic[condition], saved, already_synchronised=True
        )
        note = _synchronization_note(automatic[condition], saved=saved)
        return (
            _condition_label(condition),
            f"Condition {index + 1} of {len(conditions)} — save each manual window",
            note,
            emg_bounds[0], max(emg_bounds[1], emg_bounds[0] + 1.0), emg,
            "Save manual climbing window and finish" if index == len(conditions) - 1
            else "Save manual climbing window and go to next",
            index == 0,
        )

    @app.callback(
        Output("review-emg-graph", "figure"), Output("review-force-graph", "figure"),
        Input("review-index", "data"), Input("review-climbing-window", "value"),
    )
    def redraw_review(index, emg_window):
        condition = conditions[min(max(int(index or 0), 0), len(conditions) - 1)]
        auto = automatic[condition]
        crop = _condition_crop_bounds(data, condition)
        preview = auto
        if emg_window:
            candidate, error = _manual_result(auto, emg_window)
            if error is None:
                preview = candidate
        return (
            _make_stage_figure(data, condition, "emg", crop_window=crop["emg"],
                               sync_result=preview, already_synchronised=True,
                               show_all_sync_events=True),
            _make_stage_figure(data, condition, "force", crop_window=crop["force"],
                               force_channel=auto.get("position_channel") or auto.get("force_channel"),
                               sync_result=preview, already_synchronised=True),
        )

    @app.callback(
        Output("review-index", "data"), Output("review-status", "children"),
        Input("review-save-next", "n_clicks"), Input("review-previous", "n_clicks"),
        State("review-index", "data"), State("review-climbing-window", "value"),
        prevent_initial_call=True,
    )
    def navigate(_save_clicks, _previous_clicks, index, emg_window):
        index = min(max(int(index or 0), 0), len(conditions) - 1)
        if ctx.triggered_id == "review-previous":
            return max(0, index - 1), "Moved back. The saved manual window will be loaded."
        condition = conditions[index]
        result, error = _manual_result(automatic[condition], emg_window)
        if error:
            return index, error
        _save_report(review_report_path, result)
        status = (
            f"Saved {_condition_label(condition)}.\n"
            f"Automatic force offset retained: {result['offset_s']:+.3f} s\n"
            f"Delay after synchronized last peak: "
            f"{result['manual_start_delay_after_last_peak_s']:.3f} s\n"
            f"Manual climbing window: {result['analysis_start_s']:.3f}–"
            f"{result['analysis_end_s']:.3f} s"
        )
        if index < len(conditions) - 1:
            return index + 1, status + "\nContinue with the next condition."
        return index, status + "\nAll manual windows saved. Close the server to calculate comparisons."

    return app


def _comparison_table(automatic, manual, keys):
    if automatic.empty and manual.empty:
        return pd.DataFrame()
    keys = [key for key in keys if key in automatic.columns and key in manual.columns]
    merged = automatic.merge(manual, on=keys, how="outer", suffixes=("_automatic", "_manual"))
    for column in sorted(set(automatic.columns) & set(manual.columns) - set(keys)):
        a_name, m_name = f"{column}_automatic", f"{column}_manual"
        if a_name not in merged or m_name not in merged:
            continue
        a = pd.to_numeric(merged[a_name], errors="coerce")
        m = pd.to_numeric(merged[m_name], errors="coerce")
        if not (a.notna().any() or m.notna().any()):
            continue
        difference = m - a
        merged[f"{column}_difference_manual_minus_automatic"] = difference
        merged[f"{column}_percent_change"] = np.where(
            a.notna() & (a != 0), 100.0 * difference / a.abs(), np.nan
        )
    return merged


def _review_complete(path, data):
    return bool(_condition_values(data)) and all(
        _saved_sync_result(path, condition) is not None
        for condition in _condition_values(data)
    )


def _ask_reuse_manual_windows(path):
    """Ask whether a complete manual review should be reused."""
    answer = input(
        f"Existing manual climbing windows found at {path}. "
        "Reuse them and run the remaining calculations/plots? [y/N]: "
    ).strip().lower()
    return answer in {"y", "yes"}


def _run_comparison(
    data, auto_report, manual_report, summaries, force_dir, participant,
    plots=None, normalize=False, emg_unit=None, show=False,
):
    automatic_data, manual_data = copy.deepcopy(data), copy.deepcopy(data)
    automatic_sync = synchronisation.synchronize_from_report(automatic_data, auto_report)
    manual_sync = synchronisation.synchronize_from_report(manual_data, manual_report)
    emg_processing.calculate_outcomes_from_sync_report(automatic_data, automatic_sync)
    emg_processing.calculate_outcomes_from_sync_report(manual_data, manual_sync)
    auto_emg, manual_emg = outcalc.emg_outcomes_table(automatic_data, participant), outcalc.emg_outcomes_table(manual_data, participant)
    auto_cci, manual_cci = outcalc.cci_table(automatic_data, participant), outcalc.cci_table(manual_data, participant)
    auto_force, _ = outcalc.force_outcomes_table(automatic_data, automatic_sync, force_dir, participant)
    manual_force, _ = outcalc.force_outcomes_table(manual_data, manual_sync, force_dir, participant)
    tag = f"{cfg.PARTICIPANT_PREFIX}{participant:02d}"
    tables = {
        f"emg_outcomes_automatic_windows_{tag}.csv": auto_emg,
        f"emg_outcomes_manual_windows_{tag}.csv": manual_emg,
        f"cci_outcomes_automatic_windows_{tag}.csv": auto_cci,
        f"cci_outcomes_manual_windows_{tag}.csv": manual_cci,
        f"force_outcomes_automatic_windows_{tag}.csv": auto_force,
        f"force_outcomes_manual_windows_{tag}.csv": manual_force,
        f"emg_window_comparison_{tag}.csv": _comparison_table(auto_emg, manual_emg, ["direction", "bws_percent", "muscle", "side"]),
        f"cci_window_comparison_{tag}.csv": _comparison_table(auto_cci, manual_cci, ["direction", "bws_percent"]),
        f"force_window_comparison_{tag}.csv": _comparison_table(auto_force, manual_force, ["direction", "bws_percent"]),
    }
    for filename, table in tables.items():
        outcalc.save_table(table, summaries / filename)

    # Use the same final plotting function as the main workflow, but plot the
    # manually selected windows and write them into the separate comparison
    # output tree. This keeps the visualization directly comparable to the
    # automatic plots without touching the main output folder.
    if plots is None:
        plots = summaries.parent / "plots" / "final"
    plots.mkdir(parents=True, exist_ok=True)
    for direction in cfg.DIRECTIONS:
        if direction not in manual_data:
            continue
        fig = plotting.make_figure(
            direction,
            manual_data[direction],
            normalize=normalize,
            emg_unit=emg_unit,
            emg_outcomes=manual_emg,
            cci_outcomes=manual_cci,
            force_outcomes=manual_force,
        )
        html = plots / f"{direction}_climbing_{tag}.html"
        fig.write_html(html, include_plotlyjs="cdn")
        print(f"Saved manual-result plot {html}")
        if show:
            fig.show()


def _run_bilateral_table_analysis(
    root, automatic_summaries, manual_summaries, participant, output_folder
):
    """Refresh the bilateral comparison table when both result sets exist."""
    tag = f"{cfg.PARTICIPANT_PREFIX}{participant:02d}"
    required = (
        automatic_summaries / f"emg_outcomes_{tag}.csv",
        manual_summaries / f"emg_outcomes_automatic_windows_{tag}.csv",
        manual_summaries / f"emg_outcomes_manual_windows_{tag}.csv",
    )
    missing = [path for path in required if not path.exists()]
    if missing:
        print(
            "Bilateral comparison table not refreshed; missing result file(s): "
            + ", ".join(str(path) for path in missing)
        )
        return None

    from .analyze_window_comparison import write_participant_tables

    output = output_subdirectory(
        root, "bilateral_comparison_tables", output_folder
    )
    write_participant_tables(manual_summaries, output)
    table = output / f"comparison_{tag}.csv"
    print(f"Saved bilateral comparison table: {table}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="optional override for the configured data folder")
    parser.add_argument("--participant", type=int, help="participant number")
    parser.add_argument("--auto-report", type=Path, help="automatic report to use")
    parser.add_argument(
        "--source-output-folder",
        default=cfg.OUTPUT_FOLDER,
        help="folder containing the automatic crops/report (default: output)",
    )
    parser.add_argument(
        "--output-folder",
        default=DEFAULT_REVIEW_OUTPUT_FOLDER,
        help=(
            "separate folder for manual-review outputs "
            f"(default: {DEFAULT_REVIEW_OUTPUT_FOLDER})"
        ),
    )
    parser.add_argument("--normalize", action="store_true",
                        help="normalise envelopes to peak per muscle in manual-result plots")
    parser.add_argument("--emg-unit", default=None,
                        help="unit label for EMG axes in manual-result plots")
    parser.add_argument("--show", action="store_true",
                        help="also open the manual-result plots in the browser")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8051)
    args = parser.parse_args()
    root = get_data_folder(args.data)
    emg_dir, force_dir = data_loading.find_data_folders(root)
    available = data_loading.list_participants(emg_dir, force_dir)
    if not available:
        raise SystemExit("No participants found.")
    participant = args.participant if args.participant is not None else ask_participant(available)
    if participant not in available:
        raise SystemExit(f"Participant {participant} not found.")
    source_summaries = output_subdirectory(root, "summaries", args.source_output_folder)
    summaries = output_subdirectory(root, "summaries", args.output_folder)
    data = data_loading.load_all(emg_dir, force_dir, participant)
    if not data:
        raise SystemExit("No recognised condition files for this participant.")
    from .manual_synchronisation import all_crops_saved
    if not all_crops_saved(data, source_summaries, participant):
        raise SystemExit("Complete Stage 1 crops first with the normal workflow.")
    _loaded, missing = _load_saved_crops(data, source_summaries, participant)
    if missing:
        raise SystemExit("Saved crop files could not be loaded for: " + ", ".join(missing))
    auto_report = args.auto_report or _report_path(source_summaries, participant)
    if not _manual_report_is_reusable(auto_report, data):
        raise SystemExit(f"Automatic report is incomplete: {auto_report}")
    manual_report = _review_report_path(summaries, participant)
    reuse_manual_windows = False
    if manual_report.exists() and _review_complete(manual_report, data):
        reuse_manual_windows = _ask_reuse_manual_windows(manual_report)
        if reuse_manual_windows:
            print("Reusing the saved manual windows; the review interface will be skipped.")
        else:
            print("Opening the manual review so the windows can be redone.")
    elif manual_report.exists():
        print(f"Existing manual climbing-window selections found: {manual_report}")
        print(
            "The saved file is incomplete, so it will be loaded into the review interface. "
            "Saving a condition "
            "again replaces only that condition's previous manual window."
        )
    else:
        print("No saved manual climbing-window selections found; fresh defaults will be shown.")
    if not reuse_manual_windows:
        app = create_review_app(data, auto_report, manual_report)
        print(f"Automatic input folder: {source_summaries.parent}")
        print(f"Manual-review output folder: {summaries.parent}")
        print(f"Automatic report: {auto_report}")
        print(f"Manual comparison report: {manual_report}")
        print("Save every condition, then stop the server with Ctrl+C to calculate comparisons.")
        try:
            app.run(host=args.host, port=args.port, debug=False)
        except KeyboardInterrupt:
            print("\nManual comparison interface closed.")
    else:
        print(f"Automatic input folder: {source_summaries.parent}")
        print(f"Manual-review output folder: {summaries.parent}")
        print(f"Automatic report: {auto_report}")
        print(f"Manual comparison report: {manual_report}")
    if not _review_complete(manual_report, data):
        raise SystemExit("Comparison not calculated: not every condition has a saved manual window.")
    plots = output_subdirectory(root, "plots/final", args.output_folder)
    _run_comparison(
        data,
        auto_report,
        manual_report,
        summaries,
        force_dir,
        participant,
        plots=plots,
        normalize=args.normalize,
        emg_unit=args.emg_unit,
        show=args.show,
    )
    _run_bilateral_table_analysis(
        root,
        source_summaries,
        summaries,
        participant,
        args.output_folder,
    )
    print(f"Saved automatic/manual comparisons under {summaries}.")


if __name__ == "__main__":
    main()
