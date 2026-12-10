import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from emg_force.output_calculations import (
    force_outcomes_table,
    load_nominal_force_values,
)
from emg_force.force_plotting import (
    make_force_figure,
    make_force_summary_figure,
)


class ForceOutcomeTests(unittest.TestCase):
    def _write_nominal_table(self, directory):
        table = pd.DataFrame([
            ["P01", 18, 35, 53, 18, 35, 53, 70],
            ["P02", 13, 27, 40, 13, 27, 40, 53],
            ["P03", 21, 41, 62, 21, 41, 62, 82],
            ["P04", 15, 31, 46, 15, 31, 46, 61],
            ["P05", 19, 39, 56, 24, 39, 56, 77],
        ])
        table.to_excel(
            Path(directory) / "Nominal_Forces.xlsx",
            header=["", "HOR25", "HOR50", "HOR75", "VERT25", "VERT50", "VERT75", "Body weight"],
            index=False,
        )

    def test_lookup_uses_participant_and_direction_specific_columns(self):
        with TemporaryDirectory() as directory:
            self._write_nominal_table(directory)
            values = load_nominal_force_values(directory)

        self.assertEqual(values[1]["horizontal"][25], 18.0)
        self.assertEqual(values[5]["horizontal"][25], 19.0)
        self.assertEqual(values[5]["vertical"][25], 24.0)
        self.assertEqual(values[3]["body_weight_kg"], 82.0)

    def test_force_outcomes_use_nominal_setting_for_every_direction_and_bws(self):
        with TemporaryDirectory() as directory:
            self._write_nominal_table(directory)
            times = np.array([0.0, 1.0, 2.0])
            data = {
                "horizontal": {"force": {
                    25: {"t": times, "forces": pd.DataFrame({"Force Actual__N": [19.0, 19.0, 19.0]})},
                    50: {"t": times, "forces": pd.DataFrame({"Force Actual__N": [39.0, 39.0, 39.0]})},
                    75: {"t": times, "forces": pd.DataFrame({"Force Actual__N": [56.0, 56.0, 56.0]})},
                }},
                "vertical": {"force": {
                    25: {"t": times, "forces": pd.DataFrame({"Force Actual__N": [24.0, 24.0, 24.0]})},
                    50: {"t": times, "forces": pd.DataFrame({"Force Actual__N": [39.0, 39.0, 39.0]})},
                    75: {"t": times, "forces": pd.DataFrame({"Force Actual__N": [56.0, 56.0, 56.0]})},
                }},
            }
            sync_report = pd.DataFrame([
                {
                    "direction": direction,
                    "bws_percent": bws,
                    "analysis_start_s": 0.0,
                    "analysis_end_s": 2.0,
                }
                for direction in ("horizontal", "vertical")
                for bws in (25, 50, 75)
            ])

            outcomes, issues = force_outcomes_table(data, sync_report, directory, 5)

        self.assertEqual(issues, [])
        self.assertEqual(len(outcomes), 6)
        self.assertTrue(np.allclose(outcomes["actual_to_nominal_ratio"], 1.0))
        self.assertEqual(
            outcomes.loc[
                (outcomes["direction"] == "horizontal") & (outcomes["bws_percent"] == 25),
                "nominal_force_N",
            ].iloc[0],
            190.0,
        )
        self.assertEqual(
            outcomes.loc[
                (outcomes["direction"] == "vertical") & (outcomes["bws_percent"] == 25),
                "nominal_force_N",
            ].iloc[0],
            240.0,
        )

    def test_force_figure_contains_target_sd_and_cv_views(self):
        outcomes = pd.DataFrame([
            {
                "participant": "P05", "direction": direction,
                "bws_percent": bws, "nominal_force_N": nominal,
                "mean_force_N": nominal + 1.0, "force_SD_N": 10.0,
                "actual_to_nominal_ratio": (nominal + 1.0) / nominal,
                "force_CV_percent": 5.0,
            }
            for direction in ("horizontal", "vertical")
            for bws, nominal in ((25, 190.0), (50, 390.0), (75, 560.0))
        ])

        figure = make_force_figure(outcomes, participant="P05")

        titles = [annotation.text for annotation in figure.layout.annotations
                  if annotation.text and annotation.text[0].isdigit()]
        self.assertEqual(len(titles), 3)
        self.assertIn("Target attainment", titles[0])
        self.assertIn("with SD", titles[1])
        self.assertIn("coefficient of variation", titles[2])
        self.assertTrue(any(trace.error_y.visible for trace in figure.data))

        summary = pd.concat(
            [outcomes, outcomes.assign(participant="P04")],
            ignore_index=True,
        )
        summary_figure = make_force_summary_figure(summary)
        cv_traces = [trace for trace in summary_figure.data if trace.yaxis == "y3"]
        self.assertTrue(cv_traces)
        self.assertTrue(all(trace.type == "scatter" for trace in cv_traces))
        self.assertTrue(all(trace.mode == "markers" for trace in cv_traces))


if __name__ == "__main__":
    unittest.main()
