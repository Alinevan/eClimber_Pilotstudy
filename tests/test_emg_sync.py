import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from emg_force.cli import _manual_report_is_reusable
from emg_force.manual_window_review import (
    _comparison_table,
    _manual_result,
    _review_windows,
)
from emg_force.manual_synchronisation import (
    _make_stage_figure,
    _manual_climbing_window_result,
    _saved_sync_result,
)
from emg_force import plotting
from emg_force.synchronisation import synchronize_from_report


class EmgSyncCheckpointTests(unittest.TestCase):
    def test_synchronized_review_figures_show_all_detected_events(self):
        t = np.linspace(0.0, 10.0, 101)
        data = {
            "vertical": {
                "emg": {25: {
                    "t": t,
                    "rectified": {"R.Biceps Br.": np.sin(t)},
                }},
                "force": {25: {
                    "t": t + 1.0,
                    "forces": pd.DataFrame({
                        "Position": np.cos(t), "Other": np.sin(t),
                    }),
                }},
            }
        }
        synchronized_result = {
            "emg_channel": "R.Biceps Br.",
            "force_channel": "Position",
            "position_channel": "Position",
            "emg_peaks_s": [2.0, 3.0, 4.0],
            "force_peaks_s": [1.0, 2.0, 3.0],
            "offset_s": 1.0,
            "analysis_start_s": 5.0,
            "analysis_end_s": 8.0,
            "manual_climbing_window": True,
            "peak_detection_used": True,
        }

        emg_figure = _make_stage_figure(
            data, "vertical|25", "emg", sync_result=synchronized_result,
            already_synchronised=True, show_all_sync_events=True,
        )
        force_figure = _make_stage_figure(
            data, "vertical|25", "force", sync_result=synchronized_result,
            already_synchronised=True,
        )

        self.assertTrue(any(trace.name == "Detected EMG peaks (3)" for trace in emg_figure.data))
        self.assertTrue(any(trace.name == "Detected position dips (3)" for trace in force_figure.data))

    def test_manual_review_defaults_vertical_endpoints_to_requested_signals(self):
        t = np.arange(0.0, 11.0, 1.0)
        data = {
            "vertical": {
                "emg": {25: {"t": t}},
                "force": {25: {
                    "t": t,
                    "forces": pd.DataFrame({"Position": [0, 1, 2, 3, 4, 5, 6, 9, 7, 6, 5]}),
                }},
            }
        }
        automatic = {
            "offset_s": 1.0,
            "analysis_start_s": 4.0,
            "analysis_end_s": 7.0,
            "emg_peaks_s": [1.0, 2.0, 3.0],
            "force_channel": "Position",
            "position_channel": "Position",
        }

        emg, _crop, _bounds = _review_windows(
            data, "vertical|25", automatic
        )

        self.assertEqual(emg, [3.0, 8.0])

    def test_manual_review_defaults_horizontal_end_to_20_seconds_after_start(self):
        t = np.arange(0.0, 31.0, 1.0)
        data = {
            "horizontal": {
                "emg": {25: {"t": t}},
                "force": {25: {
                    "t": t,
                    "forces": pd.DataFrame({"Position": np.arange(11.0)}),
                }},
            }
        }
        automatic = {
            "offset_s": 1.0,
            "analysis_start_s": 4.0,
            "analysis_end_s": 7.0,
            "emg_peaks_s": [1.0, 2.0, 3.0],
            "force_channel": "Position",
            "position_channel": "Position",
        }

        emg, _crop, _bounds = _review_windows(
            data, "horizontal|25", automatic
        )

        self.assertEqual(emg, [3.0, 23.0])

    def test_manual_review_inherits_automatic_no_peak_window(self):
        t = np.arange(0.0, 41.0, 1.0)
        data = {
            "horizontal": {
                "emg": {75: {"t": t}},
                "force": {75: {
                    "t": t,
                    "forces": pd.DataFrame({"Position": np.arange(41.0)}),
                }},
            }
        }
        automatic = {
            "offset_s": 19.5,
            "analysis_start_s": 23.0,
            "analysis_end_s": 35.0,
            "emg_window_start_s": 23.0,
            "emg_window_end_s": 35.0,
            "manual_climbing_window": True,
            "peak_detection_used": False,
            "position_channel": "Position",
        }

        emg, _crop, _bounds = _review_windows(
            data, "horizontal|75", automatic
        )
        result, error = _manual_result(automatic, emg)

        self.assertEqual(emg, [23.0, 35.0])
        self.assertIsNone(error)
        self.assertFalse(result["peak_detection_used"])
        self.assertIn("without peak detection", result["manual_window_note"])

    def test_manual_review_keeps_peak_alignment_and_changes_window(self):
        automatic = {
            "offset_s": 2.0,
            "analysis_start_s": 5.0,
            "analysis_end_s": 8.0,
            "emg_peaks_s": [1.0, 2.0, 3.0],
            "force_peaks_s": [0.0, 1.0, 2.0],
            "synchronised": True,
        }

        result, error = _manual_result(automatic, [5.0, 7.0])

        self.assertIsNone(error)
        self.assertEqual(result["offset_s"], 2.0)
        self.assertEqual(result["analysis_start_s"], 5.0)
        self.assertEqual(result["analysis_end_s"], 7.0)
        self.assertEqual(result["manual_force_window_start_aligned_s"], 5.0)
        self.assertEqual(result["manual_force_window_end_aligned_s"], 7.0)
        self.assertEqual(result["manual_start_delay_after_last_peak_s"], 2.0)
        self.assertEqual(result["emg_peaks_s"], [1.0, 2.0, 3.0])
        self.assertTrue(result["manual_climbing_window"])
        self.assertTrue(result["peak_detection_used"])

    def test_comparison_table_contains_manual_minus_automatic_difference(self):
        automatic = pd.DataFrame([{
            "direction": "vertical", "bws_percent": 25,
            "side": "bilateral", "mean_envelope_raw": 10.0,
        }])
        manual = pd.DataFrame([{
            "direction": "vertical", "bws_percent": 25,
            "side": "bilateral", "mean_envelope_raw": 12.0,
        }])

        comparison = _comparison_table(
            automatic, manual, ["direction", "bws_percent", "side"]
        )

        self.assertEqual(
            comparison.iloc[0]["mean_envelope_raw_difference_manual_minus_automatic"],
            2.0,
        )

    def test_final_plot_notes_manual_condition_without_marking_sync_failed(self):
        t = np.linspace(0.0, 10.0, 101)
        data = {
            "emg": {
                25: {
                    "filtered": {"R.Biceps Br.": np.sin(t)},
                    "fs": 10.0,
                    "time_origin_s": 0.0,
                    "crop_start_s": 0.0,
                    "crop_end_s": 10.0,
                    "manual_climbing_window": True,
                }
            },
            "force": {
                25: {
                    "t": t,
                    "forces": pd.DataFrame({"Position": np.cos(t)}),
                    "manual_climbing_window": True,
                }
            },
        }

        figure = plotting.make_figure("vertical", data)

        self.assertIn(
            "Climbing window selected manually without peak detection",
            figure.layout.title.text,
        )
        self.assertNotIn("Synchronization failed", figure.layout.title.text)

    def test_manual_climbing_window_uses_window_starts_without_peaks(self):
        t = np.arange(0.0, 10.0, 1.0)
        data = {
            "vertical": {
                "emg": {
                    25: {
                        "file": "emg.c3d",
                        "t": t,
                    }
                },
                "force": {
                    25: {
                        "file": "force.csv",
                        "t": t.copy(),
                        "forces": pd.DataFrame({"Position": np.arange(10.0)}),
                    }
                },
            }
        }

        result, error = _manual_climbing_window_result(
            data,
            "vertical|25",
            "R.Biceps Br.",
            "Position",
            [4.0, 7.0],
            [1.5, 4.0],
        )

        self.assertIsNone(error)
        self.assertEqual(result["offset_s"], 2.5)
        self.assertEqual(result["analysis_start_s"], 4.0)
        self.assertEqual(result["analysis_end_s"], 6.5)
        self.assertTrue(result["manual_climbing_window"])
        self.assertFalse(result["peak_detection_used"])
        self.assertNotIn("emg_peaks_s", result)
        self.assertNotIn("force_peaks_s", result)

    def test_manual_report_applies_force_shift_and_keeps_manual_metadata(self):
        t = np.arange(0.0, 10.0, 1.0)
        data = {
            "vertical": {
                "emg": {
                    25: {
                        "file": "emg.c3d",
                        "t": t.copy(),
                        "fs": 1.0,
                        "duration": 10.0,
                        "time_origin_s": 0.0,
                    }
                },
                "force": {
                    25: {
                        "file": "force.csv",
                        "t": t.copy(),
                        "forces": pd.DataFrame({"Position": np.arange(10.0)}),
                    }
                },
            }
        }

        with TemporaryDirectory() as directory:
            path = Path(directory) / "manual_sync_report_P03.csv"
            pd.DataFrame([{
                "direction": "vertical",
                "bws_percent": 25,
                "synchronised": True,
                "sync_method": "manual_climbing_window",
                "manual_climbing_window": True,
                "offset_s": 2.5,
                "analysis_start_s": 4.0,
                "analysis_end_s": 7.0,
                "emg_crop_start_s": 0.0,
                "emg_crop_end_s": 9.0,
                "force_crop_start_s": 0.0,
                "force_crop_end_s": 9.0,
                "emg_window_start_s": 4.0,
                "emg_window_end_s": 7.0,
                "force_window_start_s": 1.5,
                "force_window_end_s": 4.5,
            }]).to_csv(path, index=False)

            report = synchronize_from_report(data, path)

        self.assertTrue(bool(report.iloc[0]["synchronised"]))
        self.assertEqual(report.iloc[0]["sync_method"], "manual_climbing_window")
        self.assertTrue(bool(report.iloc[0]["manual_climbing_window"]))
        np.testing.assert_allclose(data["vertical"]["force"][25]["t"], [2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5])
        self.assertNotIn("sync_peaks", data["vertical"]["emg"][25])
        self.assertNotIn("position_sync_peaks", data["vertical"]["force"][25])

    def test_pending_report_row_is_not_loaded_as_synchronised(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manual_sync_report_P03.csv"
            pd.DataFrame([{
                "direction": "vertical",
                "bws_percent": 25,
                "synchronised": False,
                "sync_status": "not_synchronised",
                "offset_s": np.nan,
                "reason": "Data available but not yet synchronized",
            }]).to_csv(path, index=False)

            self.assertIsNone(_saved_sync_result(path, "vertical|25"))

    def test_partial_report_can_be_reused_when_successful_rows_cover_data(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manual_sync_report_P03.csv"
            pd.DataFrame([
                {
                    "direction": "vertical", "bws_percent": 25,
                    "synchronised": True, "offset_s": 0.12,
                    "analysis_start_s": 1.0, "analysis_end_s": 4.0,
                },
                {
                    "direction": "horizontal", "bws_percent": 50,
                    "synchronised": False, "offset_s": np.nan,
                    "analysis_start_s": np.nan, "analysis_end_s": np.nan,
                },
            ]).to_csv(path, index=False)

            data = {
                "vertical": {"emg": {25: {}}, "force": {25: {}}},
                "horizontal": {"emg": {}, "force": {50: {}}},
            }
            self.assertTrue(_manual_report_is_reusable(path, data))

    def test_final_sync_report_marks_available_pending_data(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "manual_sync_report_P03.csv"
            pd.DataFrame([{
                "direction": "vertical",
                "bws_percent": 25,
                "synchronised": False,
                "sync_status": "not_synchronised",
                "offset_s": np.nan,
                "reason": "Data available but not yet synchronized",
            }]).to_csv(path, index=False)
            data = {
                "vertical": {
                    "emg": {25: {"file": "emg.c3d"}},
                    "force": {
                        25: {
                            "file": "force.csv",
                            "t": np.array([0.0, 1.0]),
                            "forces": pd.DataFrame({"Position": [0.0, 1.0]}),
                        }
                    },
                }
            }

            report = synchronize_from_report(data, path)

            self.assertEqual(len(report), 1)
            self.assertFalse(bool(report.iloc[0]["synchronised"]))
            self.assertEqual(report.iloc[0]["sync_status"], "not_synchronised")
            self.assertIn("Data available but not yet synchronized", report.iloc[0]["reason"])


if __name__ == "__main__":
    unittest.main()
